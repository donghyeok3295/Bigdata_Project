import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.calibrate import apply_calibrator, fit_calibrators
from src.models.features import load_yaml
from src.models.metrics import all_metrics, calibration_in_the_large
from src.models.splits import train_categories
from src.models.train import TARGET, build_lr, lr_frame, resolve_features

log = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/analysis/year_transfer.yaml"


def check_years(years: list[int], forbidden: list[int]) -> None:
    """시험 연도가 섞이면 거부한다(규칙 3)."""
    bad = sorted(set(years) & set(forbidden))
    if bad:
        raise ValueError(f"시험 구간 연도는 쓸 수 없다: {bad}")


def split_dates(dates: pd.Series, frac: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    """고유 날짜를 시드로 섞어 train/valid/test 날짜 집합으로 나눈다."""
    uniq = np.array(sorted(pd.unique(dates)))
    shuffled = uniq[np.random.default_rng(seed).permutation(len(uniq))]
    n_valid = round(frac["valid"] * len(uniq))
    n_test = round(frac["test"] * len(uniq))
    return {
        "test": shuffled[:n_test],
        "valid": shuffled[n_test : n_test + n_valid],
        "train": shuffled[n_test + n_valid :],
    }


def split_year_frame(
    df: pd.DataFrame, frac: dict[str, float], seed: int
) -> dict[str, pd.DataFrame]:
    """한 연도 표를 날짜 단위 8:1:1로 나눈다."""
    sets = split_dates(df["date"], frac, seed)
    return {k: df[df["date"].isin(v)] for k, v in sets.items()}


def level_adjust(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """기울기 1을 고정하고 logit 절편만 라벨에 맞춘 확률(오라클 진단)."""
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    shift = calibration_in_the_large(y, q)
    return 1 / (1 + np.exp(-(np.log(q / (1 - q)) + shift)))


def brier_ci(
    y: np.ndarray, p: np.ndarray, dates: np.ndarray, n_boot: int, level: float, seed: int
) -> tuple[float, float]:
    """날짜 블록 부트스트랩 Brier 구간. block_bootstrap과 같은 표본 추출을 날짜별 합으로 계산한다."""
    codes, uniques = pd.factorize(np.asarray(dates))
    sq = (np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) ** 2
    sums = np.bincount(codes, weights=sq, minlength=len(uniques))
    cnts = np.bincount(codes, minlength=len(uniques)).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniques), len(uniques))
        out[i] = sums[pick].sum() / cnts[pick].sum()
    a = (1 - level) / 2
    lo, hi = np.quantile(out, [a, 1 - a])
    return float(lo), float(hi)


def paired_brier_diff_ci(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    dates: np.ndarray,
    n_boot: int,
    level: float,
    seed: int,
) -> tuple[float, float]:
    """두 모델에 같은 날짜 표본을 쓰는 날짜 블록 부트스트랩으로 Brier(a)-Brier(b) 구간을 구한다."""
    codes, uniques = pd.factorize(np.asarray(dates))
    yy = np.asarray(y, dtype=float)
    d = (yy - np.asarray(p_a, dtype=float)) ** 2 - (yy - np.asarray(p_b, dtype=float)) ** 2
    sums = np.bincount(codes, weights=d, minlength=len(uniques))
    cnts = np.bincount(codes, minlength=len(uniques)).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniques), len(uniques))
        out[i] = sums[pick].sum() / cnts[pick].sum()
    a = (1 - level) / 2
    lo, hi = np.quantile(out, [a, 1 - a])
    return float(lo), float(hi)


def drop_features(spec: dict[str, list[str]], exclude: list[str]) -> dict[str, list[str]]:
    """피처 목록에서 제외할 열을 뺀다."""
    return {
        "numeric": [c for c in spec["numeric"] if c not in exclude],
        "categorical": [c for c in spec["categorical"] if c not in exclude],
    }


def filter_year_start(df: pd.DataFrame, starts: dict[int, str]) -> pd.DataFrame:
    """연도별 시작일 이전 행을 뺀다(예: 2024는 2월부터)."""
    keep = pd.Series(True, index=df.index)
    dts = pd.to_datetime(df["date"])
    for year, start in starts.items():
        keep &= ~((df["year"] == int(year)) & (dts < pd.Timestamp(start)))
    return df[keep]


def recalibrate_on(
    model, spec: dict, cats: dict, valid: pd.DataFrame, test: pd.DataFrame
) -> np.ndarray:
    """다른 연도 모델의 보정 전 확률에 적용 연도 valid로 isotonic을 맞춰 같은 연도 test에 적용한다."""
    raw_v = model.predict_proba(lr_frame(valid, spec, cats))[:, 1]
    cal = fit_calibrators(raw_v, valid[TARGET].to_numpy())
    return apply_calibrator(cal, model.predict_proba(lr_frame(test, spec, cats))[:, 1])


def share_reduced(d_brier: float, d_brier_raw: float) -> float:
    """재보정으로 줄어든 Brier 차이의 몫 = 1 - d_brier / d_brier_raw. d_brier_raw <= 0이면 결측."""
    if not d_brier_raw > 0:
        return float("nan")
    return 1.0 - d_brier / d_brier_raw


def recal_vs_diag_row(
    y: np.ndarray,
    p_recal: np.ndarray,
    p_diag: np.ndarray,
    dates: np.ndarray,
    cfg: dict,
    p_raw: np.ndarray,
) -> dict[str, float]:
    """재보정한 다른 연도 모델과 같은 연도 자기 모델(대각선)의 지표 차이와 Brier 차이 구간.

    p_raw는 Y 원래 보정기를 그대로 쓴 같은 test 10% 예측이며 재보정 몫 계산에 쓴다.
    """
    a, b = all_metrics(y, p_recal), all_metrics(y, p_diag)
    brier_raw = float(np.mean((np.asarray(y, dtype=float) - np.asarray(p_raw, dtype=float)) ** 2))
    d_raw = brier_raw - b["brier"]
    lo, hi = paired_brier_diff_ci(
        y, p_recal, p_diag, dates, cfg["n_boot"], cfg["ci_level"], cfg["seed"]
    )
    return {
        "n": len(y),
        "brier_recal": a["brier"],
        "brier_diag": b["brier"],
        "d_brier": a["brier"] - b["brier"],
        "d_brier_ci_lo": lo,
        "d_brier_ci_hi": hi,
        "d_log_loss": a["log_loss"] - b["log_loss"],
        "d_auc": a["auc"] - b["auc"],
        "citl_recal": a["citl"],
        "slope_recal": a["slope"],
        "citl_diag": b["citl"],
        "slope_diag": b["slope"],
        "brier_raw_same_test": brier_raw,
        "d_brier_raw": d_raw,
        "share_reduced": share_reduced(a["brier"] - b["brier"], d_raw),
    }


def eval_cell(y: np.ndarray, p: np.ndarray, dates: np.ndarray, cfg: dict) -> dict[str, float | int]:
    """한 칸의 지표, Brier 구간, 수준 보정 Brier를 계산한다."""
    m = all_metrics(y, p)
    lo, hi = brier_ci(y, p, dates, cfg["n_boot"], cfg["ci_level"], cfg["seed"])
    adj = level_adjust(y, p)
    return {
        "n": len(y),
        "base_rate": float(np.mean(y)),
        "brier": m["brier"],
        "brier_ci_lo": lo,
        "brier_ci_hi": hi,
        "log_loss": m["log_loss"],
        "auc": m["auc"],
        "citl": m["citl"],
        "slope": m["slope"],
        "brier_level_adj": float(np.mean((y - adj) ** 2)),
    }


def load_years(cfg: dict, columns: list[str]) -> pd.DataFrame:
    """train·valid·calib 분할의 필요한 열만 읽어 합친다. test는 열지 않는다."""
    t0 = time.time()
    frames = []
    for name in cfg["parts"]:
        if name == "test":
            raise ValueError("test 분할은 읽을 수 없다")
        df = pd.read_parquet(Path(cfg["splits_dir"]) / f"{name}.parquet", columns=columns)
        for col in ("center_id", "sgg"):
            if col in df:
                df[col] = df[col].astype("category")
        log.info("load %s rows=%d", name, len(df))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    check_years(sorted(out["year"].unique().tolist()), cfg["forbidden_years"])
    log.info("load total rows=%d sec=%.1f", len(out), time.time() - t0)
    return out


def fixed_c(stage_runs: str, model_name: str, dist: str) -> float:
    """main run의 params.json에서 C를 읽는다."""
    runs = json.loads(Path(stage_runs).read_text("utf-8"))["runs"]
    run_dir = Path(runs[model_name][dist])
    return float(json.loads((run_dir / "params.json").read_text("utf-8"))["C"])


def coef_table(model, year: int, name: str) -> pd.DataFrame:
    """보정 전 LR의 표준화된 수치 피처 계수 표."""
    cols = [c for c in model.named_steps["prep"].get_feature_names_out() if c.startswith("num__")]
    coefs = model.named_steps["lr"].coef_[0][: len(cols)]
    return pd.DataFrame(
        {
            "train_year": year,
            "model": name,
            "feature": [c.removeprefix("num__") for c in cols],
            "coef": coefs,
        }
    )


def run(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """연도별 모델을 학습·보정하고 diag / transfer_raw / transfer_recal로 평가한다."""
    check_years(cfg["years"], cfg["forbidden_years"])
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
    by_year = {y: data[data["year"] == y] for y in cfg["years"]}
    for y in cfg["years"]:
        log.info("year %d rows=%d", y, len(by_year[y]))
    parts = {y: split_year_frame(by_year[y], cfg["split_frac"], cfg["seed"]) for y in cfg["years"]}
    rows, cmp_rows, coefs = [], [], []
    for mname, spec in specs.items():
        c = fixed_c(cfg["stage_runs"], mname, cfg["dist"])
        log.info("model %s C=%.6g numeric=%s", mname, c, spec["numeric"])
        fitted = {}
        for y in cfg["years"]:
            t0 = time.time()
            tr = parts[y]["train"]
            cats = train_categories(tr, spec["categorical"])
            model = build_lr(spec, c, cfg["seed"]).fit(lr_frame(tr, spec, cats), tr[TARGET])
            raw_v = model.predict_proba(lr_frame(parts[y]["valid"], spec, cats))[:, 1]
            cal = fit_calibrators(raw_v, parts[y]["valid"][TARGET].to_numpy())
            fitted[y] = (model, cats, cal)
            coefs.append(coef_table(model, y, mname))
            log.info(
                "fit %s %d train=%d valid=%d test=%d sec=%.1f",
                mname, y, len(tr), len(parts[y]["valid"]), len(parts[y]["test"]),
                time.time() - t0,
            )  # fmt: skip
        diag_p = {}
        for y in cfg["years"]:
            model, cats, cal = fitted[y]
            te = parts[y]["test"]
            diag_p[y] = apply_calibrator(cal, model.predict_proba(lr_frame(te, spec, cats))[:, 1])
            res = eval_cell(te[TARGET].to_numpy(), diag_p[y], te["date"].to_numpy(), cfg)
            rows.append(
                {"train_year": y, "eval_year": y, "model": mname, "mode": "diag", **res,
                 "note": cfg["notes"]["diag"]}
            )  # fmt: skip
        for y in cfg["years"]:
            model, cats, cal = fitted[y]
            for z in cfg["years"]:
                if z == y:
                    continue
                t1 = time.time()
                full = by_year[z]
                p_raw = apply_calibrator(cal, model.predict_proba(lr_frame(full, spec, cats))[:, 1])
                res = eval_cell(full[TARGET].to_numpy(), p_raw, full["date"].to_numpy(), cfg)
                rows.append(
                    {"train_year": y, "eval_year": z, "model": mname, "mode": "transfer_raw",
                     **res, "note": cfg["notes"]["level_adj"]}
                )  # fmt: skip
                va, te = parts[z]["valid"], parts[z]["test"]
                p_rec = recalibrate_on(model, spec, cats, va, te)
                p_same = apply_calibrator(cal, model.predict_proba(lr_frame(te, spec, cats))[:, 1])
                yt, dt = te[TARGET].to_numpy(), te["date"].to_numpy()
                res = eval_cell(yt, p_rec, dt, cfg)
                rows.append(
                    {"train_year": y, "eval_year": z, "model": mname, "mode": "transfer_recal",
                     **res, "note": cfg["notes"]["recal"]}
                )  # fmt: skip
                cmp_rows.append(
                    {"train_year": y, "eval_year": z, "model": mname,
                     **recal_vs_diag_row(yt, p_rec, diag_p[z], dt, cfg, p_same),
                     "note": cfg["notes"]["cmp"]}
                )  # fmt: skip
                log.info(
                    "eval %s %d->%d raw_rows=%d recal_rows=%d sec=%.1f",
                    mname, y, z, len(full), len(te), time.time() - t1,
                )  # fmt: skip
    return (
        pd.DataFrame(rows),
        pd.DataFrame(cmp_rows),
        pd.concat(coefs, ignore_index=True).assign(note=cfg["notes"]["coefs"]),
    )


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
    metrics, cmp_df, coefs = run(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    cmp_df.to_csv(out / "recal_vs_diag.csv", index=False, encoding="utf-8-sig")
    coefs.to_csv(out / "coefs.csv", index=False, encoding="utf-8-sig")
    log.info(
        "done metrics=%d recal_vs_diag=%d coefs=%d sec=%.1f",
        len(metrics), len(cmp_df), len(coefs), time.time() - t0,
    )  # fmt: skip


if __name__ == "__main__":
    main()
