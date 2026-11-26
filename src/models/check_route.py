"""경로 피처 점검(라벨 미사용): 결측률, 거리별 분포, ①②③ 길이 비율, features_one 대 features_batch 대조.

산출: results/route/route_check.csv(요약), results/route/route_diag_{split}.csv(분할별 거리 표).
중단 기준(D-026 4번 등)에 걸리면 route_check.csv의 stop 행이 1이다.
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.models.features import load_yaml
from src.spatial.route_eta import (
    CFG_PATH,
    DATA_PATH,
    SPLITS,
    SYSTEM_PATH,
    RouteEta,
    read_route_inputs,
    route_keys,
    route_out_dir,
)

log = logging.getLogger(__name__)

OUT_DIR = Path("results/route")
MIN_ROWS_FOR_MONOTONE = 1000
MAX_DIST_FOR_MONOTONE = 8  # 이 거리까지 중앙값이 비감소여야 한다(그 너머는 행이 적다)
RATIO_RANGE = (
    0.5,
    2.0,
)  # 실제 시각 ETA / 평소 ETA 중앙값이 이 범위를 벗어나면 "크게 어긋남"으로 중단


def distance_table(df: pd.DataFrame) -> pd.DataFrame:
    """거리(dist_km)별 행 수·결측률·route_eta_min 분위·평소 ETA 대비·①②③ 평균 비율. df: dist_km 포함 route+diag 열."""
    rows = []
    for d, g in df.groupby("dist_km", dropna=False):
        ok = g[g["route_missing"] == 0]
        e = ok["route_eta_min"]
        rows.append(
            {
                "dist_km": d,
                "rows": len(g),
                "missing_rate": float((g["route_missing"] == 1).mean()),
                "eta_p25": float(e.quantile(0.25)) if len(e) else np.nan,
                "eta_median": float(e.median()) if len(e) else np.nan,
                "eta_p75": float(e.quantile(0.75)) if len(e) else np.nan,
                "eta_typ_median": float(ok["eta_typ_min"].median()) if len(e) else np.nan,
                "eta_over_typ_median": float((ok["route_eta_min"] / ok["eta_typ_min"]).median())
                if len(e)
                else np.nan,
                "spread_median": float(ok["route_eta_spread"].median()) if len(e) else np.nan,
                "share_live": float(ok["share_live"].mean()) if len(e) else np.nan,
                "share_norm": float(ok["share_norm"].mean()) if len(e) else np.nan,
                "share_base": float(ok["share_base"].mean()) if len(e) else np.nan,
                "n_cand_median": float(ok["n_cand"].median()) if len(e) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def monotone_violations(table: pd.DataFrame) -> list[int]:
    """행이 충분한 거리 구간에서 route_eta_min 중앙값이 앞 거리보다 줄어든 거리 목록(0..MAX_DIST_FOR_MONOTONE)."""
    t = table[
        table["dist_km"].between(0, MAX_DIST_FOR_MONOTONE)
        & (table["rows"] >= MIN_ROWS_FOR_MONOTONE)
    ].sort_values("dist_km")
    med = t["eta_median"].to_numpy()
    d = t["dist_km"].to_numpy()
    return [int(d[i]) for i in range(1, len(med)) if med[i] < med[i - 1]]


def ratio_violations(table: pd.DataFrame) -> list[int]:
    """행이 충분한 거리 구간에서 (실제 시각 ETA / 평소 ETA) 중앙값이 RATIO_RANGE 밖인 거리 목록."""
    t = table[table["rows"] >= MIN_ROWS_FOR_MONOTONE]
    lo, hi = RATIO_RANGE
    bad = ~t["eta_over_typ_median"].between(lo, hi)
    return [int(d) for d in t.loc[bad, "dist_km"]]


def one_vs_batch(
    eta: RouteEta, rows: pd.DataFrame, stored: pd.DataFrame | None, tol: float
) -> dict:
    """rows(1,000행)에서 features_one과 features_batch(와 저장된 전 행 결과)의 최대 차이(분)."""
    years = route_keys(rows["dclr_ts"], eta.holidays)["date_b"].dt.year.unique()
    src = eta.default_source(range(int(years.min()), int(years.max()) + 1))
    feat, _ = eta.features_batch(rows.drop(columns=["call_id"]), src)
    diffs, missing_mismatch = [], 0
    for i in range(len(rows)):
        r = rows.iloc[i]
        one = eta.features_one(
            r["center_id"], r["sgg"], r["dist_km"], r["out_of_jur"], pd.Timestamp(r["dclr_ts"]), src
        )
        if one["route_missing"] != int(feat["route_missing"].iat[i]):
            missing_mismatch += 1
            continue
        for c in ("route_eta_min", "route_eta_spread"):
            a, b = float(feat[c].iat[i]), one[c]
            if not (np.isnan(a) and np.isnan(b)):
                diffs.append(abs(a - b))
    out = {
        "rows": len(rows),
        "one_batch_max_abs_diff_min": float(max(diffs)) if diffs else 0.0,
        "one_batch_missing_mismatch": missing_mismatch,
        "tol": tol,
    }
    if stored is not None:
        m = rows[["call_id"]].reset_index(drop=True).assign(
            eta=feat["route_eta_min"].to_numpy(), spread=feat["route_eta_spread"].to_numpy(),
            miss=feat["route_missing"].to_numpy(),
        ).merge(stored, on="call_id", how="left")  # fmt: skip
        both = m["eta"].notna() & m["route_eta_min"].notna()
        out["stored_vs_batch_max_abs_diff_min"] = float(
            max((m.loc[both, "eta"] - m.loc[both, "route_eta_min"]).abs().max(), 0.0)
            if both.any()
            else 0.0
        )
        out["stored_vs_batch_missing_mismatch"] = int((m["miss"] != m["route_missing"]).sum())
    out["ok"] = int(
        out["one_batch_max_abs_diff_min"] <= tol
        and out["one_batch_missing_mismatch"] == 0
        and out.get("stored_vs_batch_max_abs_diff_min", 0.0) <= tol
        and out.get("stored_vs_batch_missing_mismatch", 0) == 0
    )
    return out


def run(cfg: dict | None = None, check_rows: int | None = None) -> pd.DataFrame:
    """저장된 경로 피처·진단 파일을 점검하고 CSV를 쓴다. 점검 요약표(section, key, value, note)를 돌려준다."""
    t0 = time.time()
    cfg = cfg or load_yaml(CFG_PATH)
    data = load_yaml(DATA_PATH)
    rc = cfg["route"]
    out_dir = route_out_dir(cfg)
    sd = Path(data["features_v3"]["splits_dir"]) / rc["variant"]
    rows = []

    def add(section, key, value, note=""):
        rows.append({"section": section, "key": key, "value": value, "note": note})

    stop = 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        feat = pd.read_parquet(out_dir / f"{s}.parquet")
        diag = pd.read_parquet(out_dir / f"diag_{s}.parquet").drop(columns=["call_id"])
        dist = pq.read_table(sd / f"{s}.parquet", columns=["dist_km"]).to_pandas()
        df = pd.concat([feat.reset_index(drop=True), diag.reset_index(drop=True), dist], axis=1)
        table = distance_table(df)
        table.to_csv(OUT_DIR / f"route_diag_{s}.csv", index=False, encoding="utf-8-sig")
        miss = float(df["route_missing"].mean())
        add("missing", f"{s}_rows", len(df))
        add("missing", f"{s}_route_missing_rate", miss)
        for code, name in ((1, "dist_missing"), (2, "no_center_coord"), (3, "empty_band")):
            add("missing", f"{s}_{name}_rate", float((df["miss_reason"] == code).mean()))
        add(
            "missing",
            f"{s}_jur_fallback_rate_of_ok",
            float(df.loc[df["miss_reason"] == 0, "jur_fallback"].mean()),
        )
        ok = df[df["route_missing"] == 0]
        for k in ("share_live", "share_norm", "share_base"):
            add("share_mean_rowwise", f"{s}_{k}", float(ok[k].mean()))
        add("eta", f"{s}_eta_median_min", float(ok["route_eta_min"].median()))
        add(
            "eta",
            f"{s}_eta_over_typ_median",
            float((ok["route_eta_min"] / ok["eta_typ_min"]).median()),
        )
        bad = monotone_violations(table)
        add("monotone", f"{s}_median_decreases_at_dist", ",".join(map(str, bad)),
            f"0~{MAX_DIST_FOR_MONOTONE}km, 행 {MIN_ROWS_FOR_MONOTONE} 이상 구간만")  # fmt: skip
        if s == "train" and miss > rc["max_missing_rate"]:
            stop = 1
            add("stop", "train_missing_over_limit", 1, f"기준 {rc['max_missing_rate']}")
        off = ratio_violations(table)
        add("ratio", f"{s}_eta_over_typ_out_of_range_at_dist", ",".join(map(str, off)),
            f"기준 {RATIO_RANGE}")  # fmt: skip
        if bad or off:
            stop = 1
    # features_one 대 features_batch (valid 표본)
    n = check_rows or int(rc["check_rows"])
    max_year = int(load_yaml(SYSTEM_PATH)["guard"]["max_year"])
    v = read_route_inputs(sd / "valid.parquet", rc["inputs"], max_year)
    v = v.sample(n=min(n, len(v)), random_state=int(data["seed"])).reset_index(drop=True)
    stored = pd.read_parquet(out_dir / "valid.parquet")
    eta = RouteEta.load(cfg)
    res = one_vs_batch(eta, v, stored, float(rc["one_batch_tol_min"]))
    for k, val in res.items():
        add("one_vs_batch", k, val)
    if not res["ok"]:
        stop = 1
    add("stop", "any", stop, "1이면 중단하고 보고")
    add("meta", "seconds", round(time.time() - t0, 1))
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "route_check.csv", index=False, encoding="utf-8-sig")
    log.info("route_check stop=%d -> %s", stop, OUT_DIR / "route_check.csv")
    return out


def main() -> None:
    """CLI: python -m src.models.check_route [--rows N]."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, help="features_one 대조 행 수(기본 설정값)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(check_rows=args.rows)


if __name__ == "__main__":
    main()
