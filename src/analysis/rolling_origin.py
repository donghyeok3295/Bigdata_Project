import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.year_transfer import (
    brier_ci,
    check_years,
    drop_features,
    filter_year_start,
    fixed_c,
    load_years,
    paired_brier_diff_ci,
    split_year_frame,
)
from src.models.calibrate import apply_calibrator, fit_calibrators
from src.models.features import load_yaml
from src.models.metrics import all_metrics
from src.models.splits import train_categories
from src.models.train import TARGET, build_lr, lr_frame, resolve_features

log = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/analysis/rolling_origin.yaml"


def window_years(test_year: int, window: str, first_year: int, roll_len: int) -> list[int] | None:
    """시험 연도 t의 학습 창 연도 목록. 가능하지 않으면 None."""
    last = test_year - 2
    if window == "expand":
        years = list(range(first_year, last + 1))
    elif window == "roll2":
        years = list(range(last - roll_len + 1, last + 1))
    elif window == "one":
        years = [last]
    else:
        raise ValueError(f"알 수 없는 창: {window}")
    if not years or years[0] < first_year:
        return None
    return years


def check_windows(test_year: int, train_years: list[int], forbidden: list[int]) -> None:
    """학습·보정·시험 연도가 겹치지 않고 시험 구간 연도가 없는지 확인한다."""
    check_years([test_year, test_year - 1, *train_years], forbidden)
    if max(train_years) >= test_year - 1:
        raise ValueError(f"학습 연도가 보정·시험 연도와 겹친다: {train_years} t={test_year}")


def brier_skill_score(brier_value: float, base_rate: float) -> float:
    """Brier skill score = 1 - Brier / (p(1-p)), p는 시험 연도 지연율."""
    return 1.0 - brier_value / (base_rate * (1.0 - base_rate))


def metric_row(
    y: np.ndarray, p: np.ndarray, p_raw: np.ndarray, dates: np.ndarray, cfg: dict
) -> dict[str, float | int]:
    """보정 후·보정 전 지표, BSS, Brier 날짜 블록 구간을 한 행으로 만든다."""
    m, r = all_metrics(y, p), all_metrics(y, p_raw)
    lo, hi = brier_ci(y, p, dates, cfg["n_boot"], cfg["ci_level"], cfg["seed"])
    base = float(np.mean(y))
    return {
        "n": len(y),
        "base_rate": base,
        "brier": m["brier"],
        "brier_ci_lo": lo,
        "brier_ci_hi": hi,
        "log_loss": m["log_loss"],
        "auc": m["auc"],
        "citl": m["citl"],
        "slope": m["slope"],
        "bss": brier_skill_score(m["brier"], base),
        "brier_raw": r["brier"],
        "log_loss_raw": r["log_loss"],
        "auc_raw": r["auc"],
        "citl_raw": r["citl"],
        "slope_raw": r["slope"],
    }


def fit_predict(
    spec: dict,
    c: float,
    seed: int,
    train: pd.DataFrame,
    cal_df: pd.DataFrame,
    tests: list[pd.DataFrame],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """train로 LR을 학습하고 cal_df로 isotonic을 맞춰 각 평가 표의 (보정 후, 보정 전) 확률을 낸다."""
    cats = train_categories(train, spec["categorical"])
    model = build_lr(spec, c, seed).fit(lr_frame(train, spec, cats), train[TARGET])
    raw_c = model.predict_proba(lr_frame(cal_df, spec, cats))[:, 1]
    cal = fit_calibrators(raw_c, cal_df[TARGET].to_numpy())
    out = []
    for df in tests:
        raw = model.predict_proba(lr_frame(df, spec, cats))[:, 1]
        out.append((apply_calibrator(cal, raw), raw))
    return out


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    """t별·창별·모델별 시간순 평가와 창 쌍 비교, 같은 해 모델 대비 비교를 계산한다."""
    check_years(cfg["test_years"], cfg["forbidden_years"])
    feat_cfg = load_yaml(cfg["features_yaml"])
    specs = {
        m: drop_features(
            resolve_features(load_yaml(path), feat_cfg, cfg["dist"]), cfg["exclude_features"]
        )
        for m, path in cfg["models"].items()
    }
    columns = {TARGET, "date", "year"}
    for spec in specs.values():
        columns |= set(spec["numeric"]) | set(spec["categorical"])
    data = load_years(cfg, sorted(columns))
    before = len(data)
    data = filter_year_start(data, cfg["year_start"])
    log.info("year_start filter %s rows %d -> %d", cfg["year_start"], before, len(data))
    by_year = {y: data[data["year"] == y] for y in sorted(data["year"].unique())}
    rows, pair_rows, vs_rows = [], [], []
    for mname, spec in specs.items():
        c = fixed_c(cfg["stage_runs"], mname, cfg["dist"])
        log.info("model %s C=%.6g", mname, c)
        for t in cfg["test_years"]:
            t0 = time.time()
            test, cal_df = by_year[t], by_year[t - 1]
            yt, dt = test[TARGET].to_numpy(), test["date"].to_numpy()
            parts = split_year_frame(test, cfg["split_frac"], cfg["seed"])
            te10 = parts["test"]
            y10, d10 = te10[TARGET].to_numpy(), te10["date"].to_numpy()
            [(diag_p, _)] = fit_predict(
                spec, c, cfg["seed"], parts["train"], parts["valid"], [te10]
            )
            diag_m = all_metrics(y10, diag_p)
            preds: dict[str, np.ndarray] = {}
            yrs_of: dict[str, list[int]] = {}
            for w in cfg["windows"]:
                years = window_years(t, w, cfg["first_year"], cfg["roll_len"])
                if years is None:
                    log.info("skip %s t=%d %s (창 불가)", mname, t, w)
                    continue
                check_windows(t, years, cfg["forbidden_years"])
                train = pd.concat([by_year[y] for y in years], ignore_index=True)
                (p, raw), (p10, _) = fit_predict(spec, c, cfg["seed"], train, cal_df, [test, te10])
                preds[w], yrs_of[w] = p, years
                label = f"{years[0]}-{years[-1]}"
                rows.append(
                    {"t": t, "window": w, "train_years": label, "calib_year": t - 1,
                     "model": mname, **metric_row(yt, p, raw, dt, cfg)}
                )  # fmt: skip
                lo, hi = paired_brier_diff_ci(
                    y10, p10, diag_p, d10, cfg["n_boot"], cfg["ci_level"], cfg["seed"]
                )
                wm = all_metrics(y10, p10)
                vs_rows.append(
                    {"t": t, "window": w, "train_years": label, "model": mname,
                     "n": len(y10), "brier_window": wm["brier"], "brier_diag": diag_m["brier"],
                     "d_brier": wm["brier"] - diag_m["brier"], "d_brier_ci_lo": lo,
                     "d_brier_ci_hi": hi, "auc_window": wm["auc"], "auc_diag": diag_m["auc"],
                     "d_auc": wm["auc"] - diag_m["auc"]}
                )  # fmt: skip
                log.info(
                    "fit %s t=%d %s years=%s train=%d cal=%d test=%d",
                    mname, t, w, yrs_of[w], len(train), len(cal_df), len(test),
                )  # fmt: skip
            base = "expand"
            for w in cfg["windows"]:
                if w == base or w not in preds or yrs_of[w] == yrs_of[base]:
                    continue
                lo, hi = paired_brier_diff_ci(
                    yt, preds[base], preds[w], dt, cfg["n_boot"], cfg["ci_level"], cfg["seed"]
                )
                mb, mw = all_metrics(yt, preds[base]), all_metrics(yt, preds[w])
                pair_rows.append(
                    {"t": t, "model": mname, "a": base, "b": w, "n": len(yt),
                     "brier_a": mb["brier"], "brier_b": mw["brier"],
                     "d_brier": mb["brier"] - mw["brier"], "d_brier_ci_lo": lo,
                     "d_brier_ci_hi": hi, "d_log_loss": mb["log_loss"] - mw["log_loss"],
                     "d_auc": mb["auc"] - mw["auc"]}
                )  # fmt: skip
            log.info("done %s t=%d sec=%.1f", mname, t, time.time() - t0)
    metrics, pairs, vs = pd.DataFrame(rows), pd.DataFrame(pair_rows), pd.DataFrame(vs_rows)
    return {
        "metrics": metrics.assign(note=cfg["notes"]["metrics"]),
        "pairs": pairs.assign(note=cfg["notes"]["pairs"]),
        "vs_same_year": vs.assign(note=cfg["notes"]["vs_same"]),
    }


def diag_check(vs: pd.DataFrame, path: str) -> pd.DataFrame:
    """대각선 Brier가 year_transfer 결과의 diag 행과 같은지 비교한다."""
    ref = pd.read_csv(path)
    ref = ref[ref["mode"] == "diag"][["eval_year", "model", "brier"]]
    mine = vs.drop_duplicates(["t", "model"])[["t", "model", "brier_diag"]]
    out = mine.merge(ref, left_on=["t", "model"], right_on=["eval_year", "model"], how="left")
    out["abs_diff"] = (out["brier_diag"] - out["brier"]).abs()
    return out[["t", "model", "brier_diag", "brier", "abs_diff"]]


def main() -> None:
    """CLI 진입점."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    cfg = load_yaml(ap.parse_args().config)
    Path(cfg["log_file"]).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(cfg["log_file"], "w", "utf-8"), logging.StreamHandler()],
    )
    t0 = time.time()
    res = run(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, df in res.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    chk = diag_check(res["vs_same_year"], cfg["year_transfer_metrics"])
    chk.to_csv(out / "diag_check.csv", index=False, encoding="utf-8-sig")
    log.info("diag_check max_abs_diff=%s", chk["abs_diff"].max())
    log.info(
        "done metrics=%d pairs=%d vs_same_year=%d sec=%.1f",
        len(res["metrics"]), len(res["pairs"]), len(res["vs_same_year"]), time.time() - t0,
    )  # fmt: skip


if __name__ == "__main__":
    main()
