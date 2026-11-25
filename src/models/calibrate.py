import argparse
import json
import logging
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.models.features import load_yaml
from src.models.metrics import EPS
from src.models.splits import load_split
from src.models.train import TARGET, Predictor

log = logging.getLogger(__name__)


def fit_calibrators(p: np.ndarray, y: np.ndarray) -> dict:
    """보정 구간 예측으로 isotonic(기본)과 Platt(비교용)를 맞춘다."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    platt = LogisticRegression(C=1e6).fit(np.log(p / (1 - p)).reshape(-1, 1), y)
    return {"isotonic": iso, "platt": platt, "default": "isotonic"}


TUNING_YAML = Path(__file__).resolve().parents[2] / "configs" / "models" / "tuning.yaml"


@lru_cache(maxsize=1)
def default_clip_eps() -> float:
    """configs/models/tuning.yaml calibration.clip_eps (D-023 1번)."""
    return float(load_yaml(str(TUNING_YAML))["calibration"]["clip_eps"])


def calibrate_raw(cal: dict, p: np.ndarray, method: str | None = None) -> np.ndarray:
    """보정기 출력 그대로(자르기 전). 0 또는 1이 나올 수 있다."""
    method = method or cal["default"]
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    if method == "isotonic":
        return cal["isotonic"].predict(p)
    return cal["platt"].predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]


def extreme_counts(q: np.ndarray) -> tuple[int, int]:
    """보정 출력 중 정확히 0 이하, 1 이상인 행 수 (자르기 전 값)."""
    q = np.asarray(q, dtype=float)
    return int((q <= 0.0).sum()), int((q >= 1.0).sum())


def apply_calibrator(
    cal: dict, p: np.ndarray, method: str | None = None, eps: float | None = None
) -> np.ndarray:
    """보정기로 확률을 바꾸고 [eps, 1-eps]로 자른다(D-023). 평가·비교·서비스 공용."""
    eps = default_clip_eps() if eps is None else eps
    return np.clip(calibrate_raw(cal, p, method), eps, 1 - eps)


def block_folds(dates: pd.Series, block_days: int, n_folds: int) -> np.ndarray:
    """날짜를 block_days 단위 블록으로 묶어 번갈아 fold에 배정한다."""
    day = (pd.to_datetime(dates) - pd.to_datetime(dates).min()).dt.days.to_numpy()
    return (day // block_days) % n_folds


def crossfit_calibrate(
    p: np.ndarray,
    y: np.ndarray,
    dates: pd.Series,
    block_days: int,
    n_folds: int,
    eps: float | None = None,
    counts: dict | None = None,
) -> np.ndarray:
    """날짜 블록 cross-fit 보정(자르기 적용). counts를 주면 자르기 전 0·1 행 수를 n_p0·n_p1에 더한다."""
    folds = block_folds(dates, block_days, n_folds)
    out = np.empty(len(p))
    for k in range(n_folds):
        test = folds == k
        raw = calibrate_raw(fit_calibrators(p[~test], y[~test]), p[test])
        if counts is not None:
            n0, n1 = extreme_counts(raw)
            counts["n_p0"] = counts.get("n_p0", 0) + n0
            counts["n_p1"] = counts.get("n_p1", 0) + n1
        eps_ = default_clip_eps() if eps is None else eps
        out[test] = np.clip(raw, eps_, 1 - eps_)
    return out


def calibrate_run(run_dir: str | Path, data_cfg: dict, tune_cfg: dict) -> dict:
    """calib 2024(fit_from이 있으면 그 날짜 이후)로 보정기를 맞춰 calibrator.pkl, threshold.json을 저장한다."""
    run_dir = Path(run_dir)
    calib = load_split("calib", data_cfg["splits_dir"])
    fit_from = tune_cfg["calibration"].get("fit_from")
    if fit_from:
        keep = pd.to_datetime(calib["date"]) >= pd.Timestamp(fit_from)
        calib = calib[keep.to_numpy()].reset_index(drop=True)
    p = Predictor(run_dir).predict(calib)
    y = calib[TARGET].to_numpy()
    cal = fit_calibrators(p, y)
    (run_dir / "calibrator.pkl").write_bytes(pickle.dumps(cal))
    top_frac = tune_cfg["calibration"]["top_frac"]
    p_cal = apply_calibrator(cal, p)
    threshold = float(np.quantile(p_cal, 1 - top_frac))
    info = {
        "top_frac": top_frac,
        "threshold": threshold,
        "actual_alert_frac": float(np.mean(p_cal >= threshold)),
        "fit_split": "calib",
        "fit_from": fit_from,
        "n": len(calib),
    }
    (run_dir / "threshold.json").write_text(json.dumps(info), "utf-8")
    log.info("calibrate %s rows=%d threshold=%.4f alert_frac=%.4f", run_dir, len(calib), threshold,
             info["actual_alert_frac"])  # fmt: skip
    return info


def main() -> None:
    """CLI: --run 폴더의 모델을 calib 구간으로 보정한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--splits-dir", help="분할 변형 폴더(기본: configs의 splits_dir)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_cfg = load_yaml("configs/data.yaml")
    if args.splits_dir:
        data_cfg["splits_dir"] = args.splits_dir
    calibrate_run(args.run, data_cfg, load_yaml("configs/models/tuning.yaml"))


if __name__ == "__main__":
    main()
