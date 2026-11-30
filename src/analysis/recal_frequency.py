import argparse
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.rolling_origin import fit_predict
from src.analysis.year_transfer import (
    check_years,
    drop_features,
    fixed_c,
    load_years,
    paired_brier_diff_ci,
)
from src.models.calibrate import apply_calibrator, fit_calibrators
from src.models.features import load_yaml
from src.models.metrics import all_metrics, calibration_in_the_large
from src.models.splits import load_split
from src.models.train import TARGET, Predictor, resolve_features

log = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/analysis/recal_frequency.yaml"


def month_key(dates: pd.Series) -> np.ndarray:
    """날짜를 'YYYY-MM' 문자열 배열로 바꾼다."""
    return pd.to_datetime(dates).dt.strftime("%Y-%m").to_numpy()


def window_months(available: list[str], target: str, k: int) -> list[str]:
    """대상 월 직전 k개 달(available에 있는 달만, 시간순)을 돌려준다. 부족하면 ValueError."""
    prev = sorted(m for m in set(available) if m < target)
    if len(prev) < k:
        raise ValueError(f"{target} 앞 달이 {k}개보다 적다: {prev}")
    return prev[-k:]


def check_eval_years(years: list[int], forbidden: list[int]) -> None:
    """시험 구간 연도가 섞이면 거부한다(규칙 3)."""
    check_years(years, forbidden)


def monthly_predictions(
    p_fit: np.ndarray,
    y_fit: np.ndarray,
    m_fit: np.ndarray,
    p_eval: np.ndarray,
    y_eval: np.ndarray,
    m_eval: np.ndarray,
    k: int,
) -> np.ndarray:
    """평가 달마다 그 달 직전 k개 달(fit 자료와 이전 평가 달)로 isotonic을 맞춰 그 달에만 적용한다."""
    pool_p = np.r_[p_fit, p_eval]
    pool_y = np.r_[y_fit, y_eval]
    pool_m = np.r_[m_fit, m_eval]
    available = sorted(set(pool_m))
    out = np.empty(len(p_eval))
    for target in sorted(set(m_eval)):
        use = np.isin(pool_m, window_months(available, target, k))
        cal = fit_calibrators(pool_p[use], pool_y[use])
        sel = m_eval == target
        out[sel] = apply_calibrator(cal, p_eval[sel])
    return out


def metric_row(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    """한 전략의 요약 지표."""
    m = all_metrics(y, p)
    return {
        "n": len(y),
        "base_rate": float(np.mean(y)),
        "mean_pred": float(np.mean(p)),
        "brier": m["brier"],
        "log_loss": m["log_loss"],
        "auc": m["auc"],
        "citl": m["citl"],
        "slope": m["slope"],
    }


def monthly_table(y: np.ndarray, p: np.ndarray, months: np.ndarray) -> pd.DataFrame:
    """월별 평균 예측, 실제 지연율, citl."""
    rows = []
    for m in sorted(set(months)):
        s = months == m
        rows.append(
            {
                "month": m,
                "n": int(s.sum()),
                "mean_pred": float(p[s].mean()),
                "actual": float(y[s].mean()),
                "citl": calibration_in_the_large(y[s], p[s]),
            }
        )
    return pd.DataFrame(rows)


def strategy_predictions(
    p_fit: np.ndarray,
    y_fit: np.ndarray,
    m_fit: np.ndarray,
    p_ev: np.ndarray,
    y: np.ndarray,
    m_ev: np.ndarray,
    strategies: dict,
) -> dict[str, np.ndarray]:
    """설정의 전략별 보정 후 확률(annual은 fit 전체, 숫자는 월별 창 개월 수)."""
    out = {}
    for strat, k in strategies.items():
        if k is None:
            out[strat] = apply_calibrator(fit_calibrators(p_fit, y_fit), p_ev)
        else:
            out[strat] = monthly_predictions(p_fit, y_fit, m_fit, p_ev, y, m_ev, int(k))
    return out


def pair_row(
    name: str,
    strat: str,
    y: np.ndarray,
    p: np.ndarray,
    base: np.ndarray,
    dates: np.ndarray,
    boot: dict,
) -> dict:
    """(a) annual 대비 Brier 차이와 같은 날짜 표본의 날짜 블록 구간."""
    lo, hi = paired_brier_diff_ci(y, p, base, dates, boot["n_boot"], boot["ci_level"], boot["seed"])
    return {
        "model": name,
        "strategy": strat,
        "vs": "annual",
        "n": len(y),
        "d_brier": float(np.mean((y - p) ** 2) - np.mean((y - base) ** 2)),
        "d_brier_ci_lo": lo,
        "d_brier_ci_hi": hi,
    }


def evaluate_model(
    name: str,
    fit_df: pd.DataFrame,
    ev: pd.DataFrame,
    p_fit: np.ndarray,
    p_ev: np.ndarray,
    p_ref: np.ndarray,
    cfg: dict,
) -> tuple[list[dict], list[pd.DataFrame], list[dict]]:
    """한 모델의 전략별 지표·월별 표·(a) 대비 쌍 비교. p_ref는 main run 보정기 적용값."""
    y_fit, y = fit_df[TARGET].to_numpy(), ev[TARGET].to_numpy()
    m_fit, m_ev = month_key(fit_df["date"]), month_key(ev["date"])
    preds = strategy_predictions(p_fit, y_fit, m_fit, p_ev, y, m_ev, cfg["strategies"])
    preds["in_sample_ref"] = p_ref
    metrics, monthly, pairs = [], [], []
    for strat, p in preds.items():
        note = cfg["notes"]["in_sample_ref" if strat == "in_sample_ref" else
                            "annual" if strat == "annual" else "monthly"]  # fmt: skip
        metrics.append({"model": name, "strategy": strat, **metric_row(y, p), "note": note})
        monthly.append(monthly_table(y, p, m_ev).assign(model=name, strategy=strat))
        if strat not in ("annual", "in_sample_ref"):
            pairs.append(
                pair_row(
                    name, strat, y, p, preds["annual"], ev["date"].to_numpy(), cfg["bootstrap"]
                )
            )
    return metrics, monthly, pairs


def check_pair(train_years: list[int], fit_year: int, eval_year: int, forbidden: list[int]) -> None:
    """학습 < 보정 < 평가 연도 순서이고 시험 구간 연도가 없는지 확인한다."""
    check_years([*train_years, fit_year, eval_year], forbidden)
    if not max(train_years) < fit_year < eval_year:
        raise ValueError(f"학습·보정·평가 연도가 겹친다: {train_years} {fit_year} {eval_year}")


def evaluate_ranges(
    name: str,
    fit_df: pd.DataFrame,
    ev: pd.DataFrame,
    p_fit: np.ndarray,
    p_ev: np.ndarray,
    cfg: dict,
) -> tuple[list[dict], list[pd.DataFrame], list[dict]]:
    """전략별 확률을 평가 연도 전체로 만든 뒤 평가 범위(eval_ranges)마다 지표·월별 표·쌍 비교를 낸다."""
    y_fit, y = fit_df[TARGET].to_numpy(), ev[TARGET].to_numpy()
    m_fit, m_ev = month_key(fit_df["date"]), month_key(ev["date"])
    preds = strategy_predictions(p_fit, y_fit, m_fit, p_ev, y, m_ev, cfg["strategies"])
    dates = pd.to_datetime(ev["date"])
    metrics, monthly, pairs = [], [], []
    for rng_name, start in cfg["eval_ranges"].items():
        sel = np.ones(len(ev), bool) if start is None else (dates >= pd.Timestamp(start)).to_numpy()
        for strat, p in preds.items():
            note = cfg["notes"]["annual" if strat == "annual" else "monthly"]
            tag = {"eval_range": rng_name, "model": name, "strategy": strat}
            metrics.append({"eval_range": rng_name, "model": name, "strategy": strat,
                            **metric_row(y[sel], p[sel]), "note": note})  # fmt: skip
            monthly.append(monthly_table(y[sel], p[sel], m_ev[sel]).assign(**tag))
            if strat != "annual":
                row = pair_row(
                    name, strat, y[sel], p[sel], preds["annual"][sel],
                    ev["date"].to_numpy()[sel], cfg["bootstrap"],
                )  # fmt: skip
                pairs.append({"eval_range": rng_name, **row})
    return metrics, monthly, pairs


def run_retrain(cfg: dict) -> dict[str, pd.DataFrame]:
    """학습 연도 앞쪽만으로 LR을 새로 학습해 보정 전 확률을 만들고 보정 주기 전략을 비교한다."""
    train_years = list(range(cfg["first_year"], cfg["train_last_year"] + 1))
    check_pair(train_years, cfg["fit_year"], cfg["eval_year"], cfg["forbidden_years"])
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
    train = data[data["year"].isin(train_years)].reset_index(drop=True)
    fit_df = data[data["year"] == cfg["fit_year"]].reset_index(drop=True)
    ev = data[data["year"] == cfg["eval_year"]].reset_index(drop=True)
    log.info("train=%d fit=%d eval=%d", len(train), len(fit_df), len(ev))
    metrics, monthly, pairs = [], [], []
    for name, spec in specs.items():
        t1 = time.time()
        c = fixed_c(cfg["stage_runs"], name, cfg["dist"])
        [(_, raw_fit), (_, raw_ev)] = fit_predict(spec, c, cfg["seed"], train, fit_df, [fit_df, ev])
        m, mo, pa = evaluate_ranges(name, fit_df, ev, raw_fit, raw_ev, cfg)
        metrics += m
        monthly += mo
        pairs += pa
        log.info("model %s C=%.6g in_rows=%d out_rows=%d sec=%.1f",
                 name, c, len(train) + len(fit_df) + len(ev), len(m), time.time() - t1)  # fmt: skip
    return {
        "metrics": pd.DataFrame(metrics),
        "monthly": pd.concat(monthly, ignore_index=True),
        "pairs": pd.DataFrame(pairs),
    }


def check_rolling_origin(metrics: pd.DataFrame, path: str, eval_year: int) -> pd.DataFrame:
    """annual 전체 범위의 Brier·citl을 rolling_origin 확장 창 행과 대조한다."""
    ref = pd.read_csv(path)
    ref = ref[(ref["t"] == eval_year) & (ref["window"] == "expand")]
    mine = metrics[(metrics["strategy"] == "annual") & (metrics["eval_range"] == "full_1-12")]
    out = mine.merge(ref[["model", "brier", "citl"]], on="model", suffixes=("", "_ref"))
    out["brier_abs_diff"] = (out["brier"] - out["brier_ref"]).abs()
    out["citl_abs_diff"] = (out["citl"] - out["citl_ref"]).abs()
    return out[
        ["model", "brier", "brier_ref", "brier_abs_diff", "citl", "citl_ref", "citl_abs_diff"]
    ]


def run(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """모델별 보정 전 확률을 만들고 보정 주기 전략을 비교한다."""
    if "test" in (cfg["fit_split"], cfg["eval_split"]):
        raise ValueError("test 분할은 읽을 수 없다")
    t0 = time.time()
    fit_df = load_split(cfg["fit_split"], cfg["splits_dir"])
    ev = load_split(cfg["eval_split"], cfg["splits_dir"])
    check_eval_years(
        sorted(set(fit_df["year"].unique().tolist()) | set(ev["year"].unique().tolist())),
        cfg["forbidden_years"],
    )
    log.info("load fit=%d eval=%d sec=%.1f", len(fit_df), len(ev), time.time() - t0)
    used = set(cfg.get("main_train_years", [])) & {int(y) for y in fit_df["year"].unique()}
    if used or set(cfg.get("main_train_years", [])) & {int(y) for y in ev["year"].unique()}:
        raise ValueError("main run 모델은 보정·평가 연도를 학습에 썼으므로 이 쌍에 쓸 수 없다")
    ev = ev[pd.to_datetime(ev["date"]) >= pd.Timestamp(cfg["eval_from"])].reset_index(drop=True)
    log.info("eval from %s rows=%d", cfg["eval_from"], len(ev))
    runs = json.loads(Path(cfg["stage_runs"]).read_text("utf-8"))["runs"]
    metrics, monthly, pairs = [], [], []
    for name in cfg["models"]:
        t1 = time.time()
        run_dir = Path(runs[name][cfg["dist"]])
        pred = Predictor(run_dir)
        p_fit, p_ev = pred.predict(fit_df), pred.predict(ev)
        cal = pickle.loads((run_dir / "calibrator.pkl").read_bytes())
        m, mo, pa = evaluate_model(name, fit_df, ev, p_fit, p_ev, apply_calibrator(cal, p_ev), cfg)
        metrics += m
        monthly += mo
        pairs += pa
        log.info(
            "model %s in_rows=%d out_rows=%d sec=%.1f",
            name,
            len(fit_df) + len(ev),
            len(m),
            time.time() - t1,
        )
    return pd.DataFrame(metrics), pd.concat(monthly, ignore_index=True), pd.DataFrame(pairs)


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
    if cfg.get("mode") == "retrain":
        res = run_retrain(cfg)
        out = Path(cfg["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        for name, df in res.items():
            df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        chk = check_rolling_origin(res["metrics"], cfg["rolling_origin_metrics"], cfg["eval_year"])
        chk.to_csv(out / "rolling_origin_check.csv", index=False, encoding="utf-8-sig")
        log.info("rolling_origin check max brier diff=%s", chk["brier_abs_diff"].max())
        log.info("done sec=%.1f", time.time() - t0)
        return
    metrics, monthly, pairs = run(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    monthly.to_csv(out / "monthly.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(out / "pairs.csv", index=False, encoding="utf-8-sig")
    log.info(
        "done metrics=%d monthly=%d pairs=%d sec=%.1f",
        len(metrics), len(monthly), len(pairs), time.time() - t0,
    )  # fmt: skip


if __name__ == "__main__":
    main()
