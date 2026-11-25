import argparse
import json
import logging
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.calibrate import (
    apply_calibrator,
    calibrate_raw,
    crossfit_calibrate,
    extreme_counts,
)
from src.models.features import load_yaml
from src.models.final_guard import check_ready_for_final
from src.models.metrics import all_metrics, brier, log_loss
from src.models.splits import load_split, read_variant
from src.models.train import TARGET, Predictor

log = logging.getLogger(__name__)

KEY = ["model", "dist", "train_years", "calib_months", "split", "stage", "group"]
AGNOSTIC = "D무관"


def freeze_tag_exists(tag: str) -> bool:
    """git에 freeze 태그가 있는지 확인한다."""
    out = subprocess.run(["git", "tag", "--list", tag], capture_output=True, text=True, check=True)
    return tag in out.stdout.split()


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int) -> pd.DataFrame:
    """예측 확률 분위수 구간별 평균 예측과 실제 지연율."""
    bins = pd.qcut(pd.Series(p), n_bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"y": y, "p": p, "bin": bins})
    out = df.groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"), obs_rate=("y", "mean"))
    return out.reset_index()


def evaluate_run(
    run_dir: str | Path, data_cfg: dict, tune_cfg: dict, final_eval: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """valid·calib(final_eval이면 test)의 지표표와 신뢰도표를 만든다."""
    run_dir = Path(run_dir)
    if final_eval:
        if not freeze_tag_exists(data_cfg["freeze_tag"]):
            raise RuntimeError(f"{data_cfg['freeze_tag']} 태그가 없어 시험 구간을 열 수 없다")
        check_ready_for_final(data_cfg, verify_hashes=False)
    cal_cfg = tune_cfg["calibration"]
    eps = float(cal_cfg["clip_eps"])
    predictor = Predictor(run_dir)
    cal = pickle.loads((run_dir / "calibrator.pkl").read_bytes())
    name, dist = run_dir.parent.parent.name, run_dir.parent.name
    dist_mode = AGNOSTIC if name in tune_cfg["dist_agnostic_models"] else dist
    params = json.loads((run_dir / "params.json").read_text("utf-8"))
    variant = read_variant(data_cfg["splits_dir"])
    train_centers = set(load_split("train", data_cfg["splits_dir"])["center_id"].unique())
    meta = {
        "model": name,
        "dist": dist,
        "dist_mode": dist_mode,
        "cohort": variant["cohort"],
        "train_years": "-".join(map(str, variant["train_years"] or [])),
        "calib_months": "-".join(map(str, variant["calib_months"] or [])),
        "n_trials": len(params.get("trials", [])),
    }

    metric_rows, rel_rows = [], []

    def add(
        split: str,
        stage: str,
        df: pd.DataFrame,
        p: np.ndarray,
        note: str = "",
        extreme: tuple[int, int] | None = None,
    ) -> None:
        y = df[TARGET].to_numpy()
        extra = {
            "selection_set": split == "valid",
            "note": note or ("조기 종료·시행 선택에 사용됨" if split == "valid" else ""),
        }
        row = {**meta, "split": split, "stage": stage, "group": "all", **extra}
        if extreme is not None:
            row = {**row, "n_p0": extreme[0], "n_p1": extreme[1]}
        metric_rows.append(
            {**row, "n": len(y), "base_rate": float(np.mean(y)), **all_metrics(y, p)}
        )
        unseen = ~df["center_id"].isin(train_centers).to_numpy()
        for group, mask in (("seen_center", ~unseen), ("unseen_center", unseen)):
            if mask.any():
                yg, pg = y[mask], p[mask]
                metric_rows.append(
                    {
                        **row,
                        "group": group,
                        "n": int(mask.sum()),
                        "base_rate": float(np.mean(yg)),
                        "brier": brier(yg, pg),
                        "log_loss": log_loss(yg, pg),
                    }
                )
        rel = reliability_table(y, p, cal_cfg["reliability_bins"])
        rel_rows.append(
            rel.assign(
                model=name,
                dist=dist,
                train_years=meta["train_years"],
                calib_months=meta["calib_months"],
                split=split,
                stage=stage,
            )
        )

    names = ["valid", "calib"] + (["test"] if final_eval else [])
    for split in names:
        df = load_split(split, data_cfg["splits_dir"], final_eval=final_eval)
        p = predictor.predict(df)
        add(split, "raw", df, p)
        if split == "calib":
            y = df[TARGET].to_numpy()
            cnt: dict = {}
            p_cal = crossfit_calibrate(
                p, y, df["date"], cal_cfg["block_days"], cal_cfg["crossfit_folds"], eps, cnt
            )
            add(split, "crossfit", df, p_cal, extreme=(cnt["n_p0"], cnt["n_p1"]))
        elif split == "test":
            ext = extreme_counts(calibrate_raw(cal, p))
            add(split, "calibrated", df, apply_calibrator(cal, p, eps=eps), extreme=ext)
        log.info("evaluate %s %s %s rows=%d", name, dist, split, len(df))

    metrics = pd.DataFrame(metric_rows)
    rel = pd.concat(rel_rows, ignore_index=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics.to_dict("records"), ensure_ascii=False, indent=1), "utf-8"
    )
    return metrics, rel


def append_results(table: pd.DataFrame, path: Path) -> None:
    """같은 키(모델·거리·구간·단계·그룹) 행을 바꿔 결과 CSV에 합친다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    key = [k for k in KEY if k in table.columns]
    if path.exists():
        old = pd.read_csv(path, dtype={k: str for k in key})
        keys = table[key].astype(str).drop_duplicates()
        merged = old.merge(keys, on=key, how="left", indicator=True)
        table = pd.concat([old[merged["_merge"] == "left_only"], table], ignore_index=True)
    table.to_csv(path, index=False)


def result_paths(tune_cfg: dict, results_dir: str | Path, tag: str) -> tuple[Path, Path]:
    """결과 태그(midterm|final)에 해당하는 (지표 CSV, 신뢰도 CSV) 경로."""
    files = tune_cfg["results_files"]
    if tag not in files:
        raise ValueError(f"알 수 없는 results-tag: {tag} (가능: {sorted(files)})")
    base = Path(results_dir)
    return base / files[tag]["metrics"], base / files[tag]["calibration"]


def main() -> None:
    """CLI: --run 폴더를 평가해 results-tag에 맞는 results/*.csv를 갱신한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--final-eval", action="store_true", help="막혀 있다: run_stages --final-eval"
    )
    parser.add_argument("--splits-dir", help="분할 변형 폴더(기본: configs의 splits_dir)")
    parser.add_argument("--results-tag", default="midterm", help="midterm(기본) | final")
    args = parser.parse_args()
    if args.final_eval:
        parser.error(
            "evaluate --final-eval은 막혀 있다. 시험은 한 번에 한 진입점으로만 연다: "
            "python -m src.models.run_stages --final-eval (D-023 4번)"
        )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_cfg = load_yaml("configs/data.yaml")
    if args.splits_dir:
        data_cfg["splits_dir"] = args.splits_dir
    tune_cfg = load_yaml("configs/models/tuning.yaml")
    metrics_path, calib_path = result_paths(
        tune_cfg, data_cfg["paths"]["results"], args.results_tag
    )
    metrics, rel = evaluate_run(args.run, data_cfg, tune_cfg, args.final_eval)
    append_results(metrics, metrics_path)
    append_results(rel, calib_path)


if __name__ == "__main__":
    main()
