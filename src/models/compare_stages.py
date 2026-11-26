import argparse
import json
import logging
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.models.calibrate import apply_calibrator, crossfit_calibrate
from src.models.evaluate import freeze_tag_exists
from src.models.features import load_yaml
from src.models.final_guard import check_ready_for_final, check_stage_open, mark_stage_done
from src.models.metrics import EPS, auc, brier, log_loss
from src.models.splits import load_split
from src.models.train import TARGET, Predictor

log = logging.getLogger(__name__)

ALLOWED = {
    ("valid", "raw"),
    ("calib", "raw"),
    ("calib", "crossfit"),
    ("test", "raw"),
    ("test", "calibrated"),
}
DELTA_KEY = ["dist", "split", "stage", "block", "family", "pair_type", "model", "ref", "metric"]


def block_ids(dates: pd.Series, block: str, week_days: int = 7) -> np.ndarray:
    """날짜를 일 또는 week_days일 블록 번호(0부터, 처음 나온 순서)로 바꾼다."""
    if block == "day":
        return pd.factorize(np.asarray(dates))[0]
    if block == "week":
        d = pd.to_datetime(pd.Series(np.asarray(dates)))
        return pd.factorize(((d - d.min()).dt.days // week_days).to_numpy())[0]
    raise ValueError(f"알 수 없는 블록: {block}")


def bootstrap_counts(n_blocks: int, n_boot: int, seed: int = 42) -> np.ndarray:
    """블록별 뽑힌 횟수 (n_boot, n_blocks). metrics.block_bootstrap과 같은 rng 호출 순서다."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, n_blocks), dtype=np.int32)
    for i in range(n_boot):
        out[i] = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
    return out


def row_losses(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """행별 Brier·로그 손실(metrics와 같은 클리핑)."""
    y = np.asarray(y, dtype=float)
    q = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return {
        "brier": (y - np.asarray(p, dtype=float)) ** 2,
        "log_loss": -(y * np.log(q) + (1 - y) * np.log(1 - q)),
    }


def paired_additive(
    loss: dict[str, np.ndarray], blocks: np.ndarray, counts: np.ndarray
) -> dict[str, np.ndarray]:
    """모델별 행 손실의 블록 재표본 평균 분포 (n_boot,). 모든 모델이 같은 counts를 쓴다."""
    n_blocks = counts.shape[1]
    n_b = np.bincount(blocks, minlength=n_blocks).astype(float)
    denom = counts @ n_b
    return {
        name: (counts @ np.bincount(blocks, weights=v, minlength=n_blocks)) / denom
        for name, v in loss.items()
    }


def weighted_auc(
    y: np.ndarray, p: np.ndarray, w: np.ndarray, inverse: np.ndarray | None = None
) -> float:
    """행 가중치 ROC-AUC(동점은 평균 순위). 가중치는 재표본의 뽑힌 횟수다."""
    y, w = np.asarray(y, dtype=float), np.asarray(w, dtype=float)
    if inverse is None:
        inverse = np.unique(np.asarray(p, dtype=float), return_inverse=True)[1]
    m = inverse.max() + 1
    w_pos = np.bincount(inverse, weights=w * y, minlength=m)
    w_neg = np.bincount(inverse, weights=w * (1 - y), minlength=m)
    if w_pos.sum() == 0 or w_neg.sum() == 0:
        return float("nan")
    below = np.cumsum(w_neg) - w_neg
    return float((w_pos * (below + 0.5 * w_neg)).sum() / (w_pos.sum() * w_neg.sum()))


def check_same_ids(ids: dict[str, np.ndarray]) -> None:
    """모델마다 call_id 순서가 같지 않으면 ValueError."""
    names = list(ids)
    for name in names[1:]:
        if not np.array_equal(ids[names[0]], ids[name]):
            raise ValueError(f"call_id 순서가 {names[0]}과(와) {name}에서 다르다")


def load_aligned_predictions(
    runs: dict[str, Path],
    splits_dir: str | dict[str, str],
    split: str,
    stage: str,
    cal_cfg: dict,
    final_eval: bool = False,
    freeze_tag: str | None = None,
    calib_from: str | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """모델마다 같은 행 순서의 예측(raw|crossfit|calibrated)을 만든다. test는 동결 후 1회만.

    calib_from을 주면 calib 행을 그 날짜 이후로 거른다(D-015 4번 보정 구간 비교, D-025).
    """
    if (split, stage) not in ALLOWED:
        raise ValueError(f"지원하지 않는 조합: {split}/{stage}")
    if calib_from and split != "calib":
        raise ValueError("calib_from은 calib 구간에서만 쓴다")
    if split == "test":
        if not final_eval:
            raise ValueError("시험 구간은 --final-eval에서만 열 수 있다")
        if freeze_tag is None or not freeze_tag_exists(freeze_tag):
            raise RuntimeError("freeze 태그가 없어 시험 구간을 열 수 없다")
    dirs = {m: splits_dir if isinstance(splits_dir, str) else splits_dir[m] for m in runs}
    frames: dict[str, pd.DataFrame] = {}
    for d in set(dirs.values()):
        frame = load_split(split, d, final_eval=final_eval)
        if calib_from:
            keep = pd.to_datetime(frame["date"]) >= pd.Timestamp(calib_from)
            frame = frame[keep.to_numpy()].reset_index(drop=True)
            log.info("calib_from %s rows=%d", calib_from, len(frame))
        frames[d] = frame
    ids = {m: frames[dirs[m]]["call_id"].to_numpy() for m in runs}
    check_same_ids(ids)
    df = frames[next(iter(dirs.values()))]
    y = df[TARGET].to_numpy()
    preds = {}
    for name, run in runs.items():
        t0 = time.time()
        p = Predictor(run).predict(frames[dirs[name]])
        if stage == "crossfit":
            p = crossfit_calibrate(
                p, y, df["date"], cal_cfg["block_days"], cal_cfg["crossfit_folds"]
            )
        elif stage == "calibrated":
            p = apply_calibrator(pickle.loads((Path(run) / "calibrator.pkl").read_bytes()), p)
        preds[name] = p
        log.info("predict %s %s/%s rows=%d sec=%.1f", name, split, stage, len(df), time.time() - t0)
    return df, preds


def _ci(delta: np.ndarray, metric: str) -> tuple[float, float, float]:
    """(2.5%, 97.5%, p_model_better). Brier·log loss는 Δ<0, AUC는 Δ>0이 모델이 나은 쪽이다."""
    lo, hi = np.percentile(delta, [2.5, 97.5])
    better = delta > 0 if metric == "auc" else delta < 0
    return float(lo), float(hi), float(np.mean(better))


def stage_delta_table(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    dates: pd.Series,
    pairs: list[tuple[str, str, str]],
    block: str,
    counts: np.ndarray,
    meta: dict,
    runs: dict[str, str] | None = None,
    week_days: int = 7,
    seed: int = 42,
    interpret_min_auc: float = 0.005,
) -> pd.DataFrame:
    """pairs=(model, ref, pair_type)마다 Brier·log loss·AUC 차(model−ref)와 블록 부트스트랩 구간."""
    blocks = block_ids(dates, block, week_days)
    n_blocks = int(blocks.max()) + 1
    if counts.shape[1] != n_blocks:
        raise ValueError(f"counts 블록 수 {counts.shape[1]} != 데이터 블록 수 {n_blocks}")
    y = np.asarray(y)
    needed = {m for pair in pairs for m in pair[:2]}
    losses = {m: row_losses(y, preds[m]) for m in needed}
    boot = {
        metric: paired_additive({m: losses[m][metric] for m in needed}, blocks, counts)
        for metric in ("brier", "log_loss")
    }
    point = {
        "brier": {m: brier(y, preds[m]) for m in needed},
        "log_loss": {m: log_loss(y, preds[m]) for m in needed},
        "auc": {m: auc(y, preds[m]) for m in needed},
    }
    invs = {m: np.unique(preds[m], return_inverse=True)[1] for m in needed}
    boot["auc"] = {m: np.empty(len(counts)) for m in needed}
    for i in range(len(counts)):
        w = counts[i][blocks]
        for m in needed:
            boot["auc"][m][i] = weighted_auc(y, preds[m], w, invs[m])
    rows = []
    for model, ref, pair_type in pairs:
        for metric in ("brier", "log_loss", "auc"):
            delta = point[metric][model] - point[metric][ref]
            lo, hi, p_better = _ci(boot[metric][model] - boot[metric][ref], metric)
            notes = []
            if meta.get("split") == "valid":
                notes.append("selection_set")
            if metric == "auc" and abs(delta) < interpret_min_auc:
                notes.append("해석 안 함")
            rows.append(
                {
                    **meta,
                    "block": block,
                    "pair_type": pair_type,
                    "model": model,
                    "ref": ref,
                    "metric": metric,
                    "value_model": point[metric][model],
                    "value_ref": point[metric][ref],
                    "delta": delta,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "p_model_better": p_better,
                    "n_rows": len(y),
                    "n_blocks": n_blocks,
                    "n_boot": len(counts),
                    "seed": seed,
                    "run_model": (runs or {}).get(model, ""),
                    "run_ref": (runs or {}).get(ref, ""),
                    "note": "; ".join(notes),
                }
            )
    return pd.DataFrame(rows)


def upsert_delta(table: pd.DataFrame, path: Path) -> None:
    """같은 키(거리·구간·단계·블록·계열·쌍·지표) 행을 바꿔 delta CSV에 합친다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, dtype={k: str for k in DELTA_KEY})
        keys = table[DELTA_KEY].astype(str).drop_duplicates()
        merged = old.merge(keys, on=DELTA_KEY, how="left", indicator=True)
        table = pd.concat([old[merged["_merge"] == "left_only"], table], ignore_index=True)
    table.to_csv(path, index=False)


def check_run_compat(runs: dict[str, Path], splits_dir: str) -> None:
    """비교할 run이 모두 같은 분할 폴더·시행 횟수·시드·탐색 공간(해시)이 아니면 ValueError(규칙 6)."""
    want = os.path.normpath(splits_dir)
    first: tuple[str, dict] | None = None
    for stage, run in runs.items():
        params = json.loads((Path(run) / "params.json").read_text("utf-8"))
        if not params.get("splits_dir") or "search" not in params:
            raise ValueError(
                f"{stage}: params.json에 splits_dir·search가 없다(구버전·중간발표 run)"
            )
        if os.path.normpath(params["splits_dir"]) != want:
            raise ValueError(f"{stage}: 분할 {params['splits_dir']} != {splits_dir}")
        if first is None:
            first = (stage, params["search"])
        elif params["search"] != first[1]:
            diff = sorted(k for k in first[1] if first[1][k] != params["search"].get(k))
            raise ValueError(f"{stage}와 {first[0]}의 탐색 설정이 다르다: {diff}")


def stage_pairs(stages_cfg: dict, include_supplementary: bool = True) -> list[tuple[str, str, str]]:
    """stages.yaml의 비교 쌍 (모델 단계, 기준 단계, main|supplementary)."""
    pairs = [(a, b, "main") for a, b in stages_cfg["compare"]]
    if include_supplementary:
        pairs += [(a, b, "supplementary") for a, b in stages_cfg["supplementary"]]
    return pairs


def available_runs(info: dict, names: dict[str, str], dist: str) -> dict[str, Path]:
    """계열의 단계 이름 -> run 폴더. 그 거리 설정의 run이 없는 단계(G6의 D−)는 빠진다."""
    out = {}
    for stage, model in names.items():
        path = info["runs"].get(model, {}).get(dist)
        if path:
            out[stage] = Path(path)
    return out


def pairs_for(runs: dict[str, Path], stages_cfg: dict) -> list[tuple[str, str, str]]:
    """run이 둘 다 있는 비교 쌍만(D+ 전용 G6 쌍은 D−에서 사라진다)."""
    return [p for p in stage_pairs(stages_cfg) if p[0] in runs and p[1] in runs]


def run_compare(
    runs_file: str | Path,
    dist: str,
    split: str,
    stage: str,
    families: list[str],
    data_cfg: dict,
    tune_cfg: dict,
    stages_cfg: dict,
    final_eval: bool = False,
    n_boot: int | None = None,
    splits_dir: str | None = None,
    delta_path: Path | None = None,
    calib_from: str | None = None,
) -> pd.DataFrame:
    """stage_runs 파일(또는 동결 매니페스트)의 run으로 단계 비교표를 만들어 delta.csv에 합친다."""
    if calib_from and delta_path is None:
        raise ValueError("calib_from 비교는 기본 delta.csv와 섞이지 않게 --results-dir를 따로 준다")
    info = yaml.safe_load(Path(runs_file).read_text("utf-8"))
    splits_dir = splits_dir or info["splits_dir"]
    if split == "test" or final_eval:
        if not (split == "test" and stage == "calibrated" and final_eval):
            raise ValueError("시험 비교는 --split test --stage calibrated --final-eval 이다")
        if dist != "both" or set(families) != set(stages_cfg["families"]):
            raise ValueError(
                "시험 비교는 한 번뿐이다: --dist both --family all 로 전부 한꺼번에 낸다"
            )
        check_ready_for_final(data_cfg, runs_file)
        check_stage_open(data_cfg, "compare")
    boot_cfg = stages_cfg["bootstrap"]
    n_boot = n_boot or boot_cfg["n_boot"]
    dists = ["plus", "minus"] if dist == "both" else [dist]
    cache: dict[tuple[str, int], np.ndarray] = {}
    tables = []
    for d in dists:
        for family in families:
            runs = available_runs(info, stages_cfg["families"][family], d)
            pairs = pairs_for(runs, stages_cfg)
            if not pairs:
                log.warning("비교할 쌍이 없다: %s %s", family, d)
                continue
            check_run_compat(runs, splits_dir)
            df, preds = load_aligned_predictions(
                runs,
                splits_dir,
                split,
                stage,
                tune_cfg["calibration"],
                final_eval,
                data_cfg["freeze_tag"],
                calib_from,
            )
            for block in boot_cfg["blocks"]:
                ids = block_ids(df["date"], block, boot_cfg["week_days"])
                key = (block, int(ids.max()) + 1)
                if key not in cache:
                    cache[key] = bootstrap_counts(key[1], n_boot, boot_cfg["seed"])
                t0 = time.time()
                meta = {"dist": d, "split": split, "stage": stage, "family": family}
                tables.append(
                    stage_delta_table(
                        df[TARGET].to_numpy(),
                        preds,
                        df["date"],
                        pairs,
                        block,
                        cache[key],
                        meta,
                        {s: str(r) for s, r in runs.items()},
                        boot_cfg["week_days"],
                        boot_cfg["seed"],
                        stages_cfg["interpret_min_auc"],
                    )
                )
                log.info("delta %s %s %s block=%s rows=%d sec=%.1f", family, d, split, block,
                         len(df), time.time() - t0)  # fmt: skip
    if not tables:
        raise ValueError("비교표를 만들 run이 없다. stage_runs 파일과 --family를 확인한다")
    table = pd.concat(tables, ignore_index=True)
    upsert_delta(table, delta_path or Path(data_cfg["paths"]["results"]) / stages_cfg["delta_file"])
    if final_eval:
        mark_stage_done(
            data_cfg, "compare", {"manifest": str(runs_file), "n_delta_rows": len(table)}
        )
    return table


def main() -> None:
    """CLI: 단계별 모델을 같은 재표본으로 비교해 results/delta.csv를 갱신한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs", help="run_stages가 쓴 work/stage_runs_*.json(--final-eval은 동결 매니페스트)"
    )
    parser.add_argument("--dist", choices=["plus", "minus", "both"], default="both")
    parser.add_argument("--split", choices=["valid", "calib", "test"], default="calib")
    parser.add_argument("--stage", choices=["raw", "crossfit", "calibrated"], default="crossfit")
    parser.add_argument("--family", choices=["lgb", "lr", "all"], default="lgb")
    parser.add_argument("--final-eval", action="store_true")
    parser.add_argument("--n-boot", type=int)
    parser.add_argument("--splits-dir")
    parser.add_argument("--results-dir", help="delta.csv를 쓸 폴더(기본: configs의 results)")
    parser.add_argument("--calib-from", help="calib 행을 이 날짜(YYYY-MM-DD) 이후로 거른다(D-025)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    stages_cfg = load_yaml("configs/models/stages.yaml")
    data_cfg = load_yaml("configs/data.yaml")
    runs_file = args.runs or (data_cfg["final"]["manifest"] if args.final_eval else None)
    if not runs_file:
        parser.error("--runs가 필요하다")
    delta_path = None
    if args.results_dir:
        delta_path = Path(args.results_dir) / stages_cfg["delta_file"]
    families = list(stages_cfg["families"]) if args.family == "all" else [args.family]
    run_compare(
        runs_file,
        args.dist,
        args.split,
        args.stage,
        families,
        data_cfg,
        load_yaml("configs/models/tuning.yaml"),
        stages_cfg,
        args.final_eval,
        args.n_boot,
        args.splits_dir,
        delta_path,
        args.calib_from,
    )


if __name__ == "__main__":
    main()
