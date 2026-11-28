import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.models.compare_stages import (
    _ci,
    block_ids,
    bootstrap_counts,
    check_run_compat,
    load_aligned_predictions,
    paired_additive,
    row_losses,
)
from src.models.features import load_yaml
from src.models.final_guard import check_stage_open, mark_stage_done
from src.models.metrics import all_metrics, brier, log_loss
from src.models.train import TARGET
from src.weather.asos import latest_block_end

log = logging.getLogger(__name__)

CONFIG = "configs/eval_conditions.yaml"
METRICS = ("brier", "log_loss", "citl", "slope", "auc")
NOTE_AUC = "해석 안 함"
NOTE_SMALL = "표본 작음"
NOTE_NODATA = "자료 없음"
FINAL_BLOCKED = (
    "eval_conditions --final은 막혀 있다. 시험 구간은 "
    "python -m src.models.run_stages --final-eval만 연다(D-023, D-027)"
)
OPS = ("ge", "gt", "le", "lt", "eq", "between", "in")


def eval_clause(df: pd.DataFrame, clause: dict) -> np.ndarray:
    """절 하나(또는 any/all 묶음)를 불리언 마스크로 계산한다. 결측은 항상 False."""
    if "any" in clause:
        masks = [eval_clause(df, c) for c in clause["any"]]
        return np.logical_or.reduce(masks) if masks else np.zeros(len(df), bool)
    if "all" in clause:
        masks = [eval_clause(df, c) for c in clause["all"]]
        return np.logical_and.reduce(masks) if masks else np.ones(len(df), bool)
    col, op, value = clause["col"], clause["op"], clause["value"]
    if op not in OPS:
        raise ValueError(f"알 수 없는 연산: {op}")
    x = df[col]
    if op == "ge":
        out = x >= value
    elif op == "gt":
        out = x > value
    elif op == "le":
        out = x <= value
    elif op == "lt":
        out = x < value
    elif op == "eq":
        out = x == value
    elif op == "between":
        out = x.between(value[0], value[1])
    else:
        out = x.isin(value)
    return (out & x.notna()).to_numpy()


def subgroup_masks(df: pd.DataFrame, subgroups: list[dict]) -> dict[str, np.ndarray]:
    """설정의 하위 집단 이름 -> 행 마스크."""
    return {g["name"]: eval_clause(df, {"all": g["all"]}) for g in subgroups}


def add_snow_flag(df: pd.DataFrame, weather: pd.DataFrame, wcfg: dict) -> pd.DataFrame:
    """신고 시각보다 공개 지연 이상 앞서 끝난 3시간 블록 끝 시각의 적설(snow_cm)>0을 snow_flag(1/0)로 붙인다. 자료 없으면 NaN."""
    out = df.copy()
    end = latest_block_end(pd.to_datetime(out["dclr_ts"]), wcfg)
    snow = weather.drop_duplicates("ts").set_index("ts")["snow_cm"]
    val = end.map(snow)
    out["snow_flag"] = np.where(val.isna(), np.nan, (val > 0).astype(float))
    return out


def add_derived(
    df: pd.DataFrame, train_centers: set, weather: pd.DataFrame | None, wcfg: dict
) -> pd.DataFrame:
    """seen_center·is_weekday·snow_flag 열을 붙인다. 적설 자료가 없으면 snow_flag는 전부 NaN(자료 없음)."""
    out = df.copy()
    out["seen_center"] = out["center_id"].isin(train_centers).astype(int)
    out["is_weekday"] = ((out["dow"] <= 4) & (out["is_holiday"] == 0)).astype(int)
    if weather is None:
        out["snow_flag"] = np.nan
    else:
        out = add_snow_flag(out, weather, wcfg)
    return out


def group_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """집단 하나의 지표. 한 클래스뿐이면 보정 지표는 NaN."""
    if len(y) == 0:
        return {m: float("nan") for m in METRICS}
    try:
        m = all_metrics(y, p)
    except np.linalg.LinAlgError:  # 예측이 상수면 기울기를 못 구한다
        nan = float("nan")
        m = {
            "brier": brier(y, p),
            "log_loss": log_loss(y, p),
            "citl": nan,
            "slope": nan,
            "auc": nan,
        }
    if y.min() == y.max():
        m["slope"] = m["citl"] = m["auc"] = float("nan")
    return {k: m[k] for k in METRICS}


def evaluate_groups(
    df: pd.DataFrame,
    preds: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    meta: dict,
    small: dict,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """집단별 모델 지표와 쌍별 ΔBrier·Δlog loss(집단 안 일 블록 부트스트랩)를 긴 형식으로 낸다."""
    y_all = df[TARGET].to_numpy()
    rows = []
    cache: dict[int, np.ndarray] = {}
    for name, mask in masks.items():
        n = int(mask.sum())
        y = y_all[mask]
        blocks = block_ids(df["date"].to_numpy()[mask], "day") if n else np.empty(0, int)
        n_blocks = int(blocks.max()) + 1 if n else 0
        notes = [NOTE_NODATA] if n == 0 else []
        if n < small["min_rows"] or n_blocks < small["min_blocks"]:
            notes.append(NOTE_SMALL)
        base = {
            **meta,
            "subgroup": name,
            "n_rows": n,
            "n_blocks": n_blocks,
            "base_rate": float(y.mean()) if n else float("nan"),
            "n_boot": n_boot,
            "seed": seed,
        }
        point = {m: group_metrics(y, p[mask]) for m, p in preds.items()}
        for model, vals in point.items():
            for metric, value in vals.items():
                note = list(notes) + ([NOTE_AUC] if metric == "auc" else [])
                rows.append(
                    {
                        **base,
                        "model": model,
                        "ref": "",
                        "metric": metric,
                        "value": value,
                        "delta": np.nan,
                        "ci_lo": np.nan,
                        "ci_hi": np.nan,
                        "p_model_better": np.nan,
                        "note": "; ".join(note),
                    }
                )
        if n == 0 or n_blocks < 2:
            continue
        if n_blocks not in cache:
            cache[n_blocks] = bootstrap_counts(n_blocks, n_boot, seed)
        counts = cache[n_blocks]
        needed = {m for pair in pairs for m in pair}
        losses = {m: row_losses(y, preds[m][mask]) for m in needed}
        boot = {
            metric: paired_additive({m: losses[m][metric] for m in needed}, blocks, counts)
            for metric in ("brier", "log_loss")
        }
        for model, ref in pairs:
            for metric in ("brier", "log_loss"):
                delta = point[model][metric] - point[ref][metric]
                lo, hi, p_better = _ci(boot[metric][model] - boot[metric][ref], metric)
                rows.append(
                    {
                        **base,
                        "model": model,
                        "ref": ref,
                        "metric": metric,
                        "value": point[model][metric],
                        "delta": delta,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "p_model_better": p_better,
                        "note": "; ".join(notes),
                    }
                )
    return pd.DataFrame(rows)


def load_weather(path: str | Path) -> pd.DataFrame | None:
    """적설(snow_cm)이 든 시간별 기상 표. 파일이 없거나 ts·snow_cm 열이 없으면 None(자료 없음)."""
    path = Path(path)
    if not path.exists():
        log.warning("적설 자료 없음: %s", path)
        return None
    have = set(pq.read_schema(path).names)
    if not {"ts", "snow_cm"} <= have:
        log.warning("적설 열(ts·snow_cm) 없음: %s", path)
        return None
    return pd.read_parquet(path, columns=["ts", "snow_cm"])


def run_conditions(
    runs_file: str | Path,
    splits_dir: str,
    calib_from: str | None,
    out_path: Path,
    cfg: dict,
    data_cfg: dict,
    stages_cfg: dict,
    tune_cfg: dict,
) -> pd.DataFrame:
    """calib cross-fit 예측으로 조건별 평가표를 만들어 out_path에 쓴다(시험 구간은 열지 않는다)."""
    info = json.loads(Path(runs_file).read_text("utf-8"))
    dist = cfg["dist"]
    train_centers = set(
        pd.read_parquet(Path(splits_dir) / "train.parquet", columns=["center_id"])["center_id"]
    )
    weather = load_weather(data_cfg["weather"]["out"])
    tables = []
    for family, names in stages_cfg["families"].items():
        runs = {
            s: Path(info["runs"][names[s]][dist])
            for s in cfg["stages"]
            if dist in info["runs"].get(names[s], {})
        }
        pairs = [(a, b) for a, b in cfg["pairs"] if a in runs and b in runs]
        check_run_compat(runs, splits_dir)
        t0 = time.time()
        df, preds = load_aligned_predictions(
            runs, splits_dir, "calib", "crossfit", tune_cfg["calibration"], False, None, calib_from
        )
        df = add_derived(df, train_centers, weather, data_cfg["weather"])
        masks = subgroup_masks(df, cfg["subgroups"])
        meta = {
            "split": "calib",
            "stage": "crossfit",
            "dist": dist,
            "family": family,
            "calib_from": calib_from or "",
        }
        table = evaluate_groups(
            df, preds, masks, pairs, meta, cfg["small_sample"],
            cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["seed"],
        )  # fmt: skip
        table["run"] = table["model"].map({s: str(r) for s, r in runs.items()})
        tables.append(table)
        log.info(
            "conditions %s rows=%d out=%d sec=%.1f", family, len(df), len(table), time.time() - t0
        )
    out = pd.concat(tables, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    log.info("conditions -> %s rows=%d", out_path, len(out))
    return out


def run_final_conditions(
    out_path: Path, cfg: dict, data_cfg: dict, stages_cfg: dict, tune_cfg: dict, manifest: dict
) -> pd.DataFrame:
    """시험 구간 조건별 평가. run_stages.run_final만 부른다(manifest는 check_ready_for_final을 이미 통과한 것).

    단계 완료 표시가 있으면 거부하고, 끝나면 conditions 완료 표시를 쓴다.
    """
    check_stage_open(data_cfg, "conditions")
    splits_dir = manifest["splits_dir"]
    dist = cfg["dist"]
    train_centers = set(
        pd.read_parquet(Path(splits_dir) / "train.parquet", columns=["center_id"])["center_id"]
    )
    weather = load_weather(data_cfg["final"]["test_weather"])
    tables = []
    for family, names in stages_cfg["families"].items():
        runs = {
            s: Path(manifest["runs"][names[s]][dist])
            for s in cfg["stages"]
            if dist in manifest["runs"].get(names[s], {})
        }
        pairs = [(a, b) for a, b in cfg["pairs"] if a in runs and b in runs]
        df, preds = load_aligned_predictions(
            runs, splits_dir, "test", "calibrated", tune_cfg["calibration"], True,
            data_cfg["freeze_tag"],
        )  # fmt: skip
        df = add_derived(df, train_centers, weather, data_cfg["weather"])
        meta = {"split": "test", "stage": "calibrated", "dist": dist, "family": family,
                "calib_from": ""}  # fmt: skip
        table = evaluate_groups(
            df, preds, subgroup_masks(df, cfg["subgroups"]), pairs, meta, cfg["small_sample"],
            cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["seed"],
        )  # fmt: skip
        table["run"] = table["model"].map({s: str(r) for s, r in runs.items()})
        tables.append(table)
    out = pd.concat(tables, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    mark_stage_done(data_cfg, "conditions", {"manifest": str(data_cfg["final"]["manifest"])})
    return out


def csv_name(calib_from: str | None) -> str:
    """calib_from 월에 맞는 결과 파일 이름(conditions_calib{월}_12.csv)."""
    month = pd.Timestamp(calib_from).month if calib_from else 1
    return f"conditions_calib{month}_12.csv"


def main() -> None:
    """CLI: calib cross-fit 조건별 평가표를 만든다. --final은 동결 후 시험 1회 전용(가드 필수)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", help="work/stage_runs_*.json")
    parser.add_argument("--splits-dir")
    parser.add_argument("--calib-from", help="calib 행을 이 날짜 이후로 거른다(D-025)")
    parser.add_argument("--also-full", action="store_true", help="calib 1~12월 표도 같이 낸다")
    parser.add_argument("--results-dir", default="results/conditions")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument(
        "--final", action="store_true", help="막혀 있다. 시험 진입점은 run_stages --final-eval뿐"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = yaml.safe_load(Path(args.config).read_text("utf-8"))
    data_cfg = load_yaml("configs/data.yaml")
    stages_cfg = load_yaml("configs/models/stages.yaml")
    tune_cfg = load_yaml("configs/models/tuning.yaml")
    results = Path(args.results_dir)
    if args.final:
        parser.error(FINAL_BLOCKED)
    if not args.runs:
        parser.error("--runs가 필요하다")
    info = json.loads(Path(args.runs).read_text("utf-8"))
    splits_dir = args.splits_dir or info["splits_dir"]
    starts = [args.calib_from] + ([None] if args.also_full else [])
    for start in starts:
        run_conditions(
            args.runs, splits_dir, start, results / csv_name(start), cfg, data_cfg, stages_cfg,
            tune_cfg,
        )  # fmt: skip


if __name__ == "__main__":
    main()
