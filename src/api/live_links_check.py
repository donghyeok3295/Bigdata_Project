"""D-030 근사 점검(분석 전용): 대표 링크 표본 정체 지수 vs 학습 정의(구 안 전체 링크) 정체 지수.

같은 과거 연도(기본 2023, 검증 구간)의 링크 속도로 두 지수를 시간마다 만들어 비교한다.
- 전체: speed_hist(구 전체 링크 단순 평균) / speed_norm(구 × 요일유형 × 시)  ← 학습 피처 정의
- 표본: 대표 링크 평균 속도 / 같은 링크 link_norm 평균, 링크가 min_links_per_gu 미만이면 결측 ← 실시간 정의
실행: py -3.12 -m src.api.live_links_check [--year 2023] → results/live_cong_sample_check.csv
"""

import argparse
import logging

import numpy as np
import pandas as pd

from src.api.live_links import load_config
from src.models.features import load_holidays, load_yaml
from src.traffic.congestion import day_types, links_long

log = logging.getLogger(__name__)


def compare(year: int) -> tuple[pd.DataFrame, dict]:
    """연도 하나의 구 × 날짜 × 시 두 지수와 구별 요약."""
    if year >= int(load_yaml("configs/data.yaml")["export"]["test_year"]):
        raise ValueError("시험 연도는 쓰지 않는다(규칙 3)")
    cfg = load_config()
    sys_cfg = load_yaml("configs/system.yaml")
    holidays = load_holidays(sys_cfg["paths"]["holidays"])
    links = pd.read_parquet(cfg["traffic"]["links_path"])
    links["link_id"] = links["link_id"].astype(str)
    min_links = int(cfg["traffic"]["min_links_per_gu"])

    # 전체 정의: 학습 피처와 같은 speed_hist(gu_hour_speed 결과) / speed_norm
    full = pd.read_parquet("data/ref/speed_hist.parquet")
    full["date"] = pd.to_datetime(full["date"]).dt.date
    full = full[pd.to_datetime(full["date"]).dt.year == year].reset_index(drop=True)
    full["day_type"] = day_types(full["date"], holidays)
    norm = pd.read_parquet("data/ref/speed_norm.parquet")
    full = full.merge(norm, on=["sgg", "day_type", "hour"], how="left")
    full["cong_full"] = full["speed_kmh"] / full["norm_kmh"]

    wide = pd.read_parquet(f"work/speed/speed_{year}.parquet")
    wide = wide[wide["링크아이디"].astype(str).isin(set(links["link_id"]))]
    long = links_long(wide)
    long["link_id"] = long["link_id"].astype(str)
    s = long[long["speed_kmh"].notna()]
    s = s.drop(columns="sgg").merge(links[["link_id", "sgg"]], on="link_id")
    s["day_type"] = day_types(s["date"], holidays)
    ln = pd.read_parquet("data/ref/link_norm.parquet")
    ln["link_id"] = ln["link_id"].astype(str)
    s = s.merge(ln, on=["link_id", "day_type", "hour"], how="inner")
    s = s[s["norm_kmh"] > 0]
    g = s.groupby(["sgg", "date", "hour"]).agg(
        live=("speed_kmh", "mean"), usual=("norm_kmh", "mean"), n=("link_id", "nunique")
    )
    g["cong_sample"] = np.where(g["n"] >= min_links, g["live"] / g["usual"], np.nan)
    both = full[["sgg", "date", "hour", "cong_full"]].merge(
        g[["cong_sample", "n"]].reset_index(), on=["sgg", "date", "hour"], how="left"
    )
    ok = both.dropna(subset=["cong_full", "cong_sample"])
    diff = ok["cong_sample"] - ok["cong_full"]
    summary = {
        "year": year,
        "gu_hours": len(both),
        "sample_missing_pct": round(both["cong_sample"].isna().mean() * 100, 2),
        "pearson_r": round(ok["cong_full"].corr(ok["cong_sample"]), 4),
        "mean_diff": round(diff.mean(), 4),
        "mae": round(diff.abs().mean(), 4),
        "abs_diff_p50": round(diff.abs().median(), 4),
        "abs_diff_p90": round(diff.abs().quantile(0.9), 4),
        "share_abs_gt_0_05_pct": round((diff.abs() > 0.05).mean() * 100, 2),
        "share_abs_gt_0_10_pct": round((diff.abs() > 0.10).mean() * 100, 2),
        "full_sd": round(ok["cong_full"].std(), 4),
    }
    per_gu = (
        ok.assign(d=diff, a=diff.abs())
        .groupby("sgg")
        .agg(
            r=("cong_full", lambda x: x.corr(ok.loc[x.index, "cong_sample"])),
            mean_diff=("d", "mean"),
            mae=("a", "mean"),
            n_hours=("a", "size"),
        )
        .round(4)
        .reset_index()
    )
    return per_gu, summary


def main() -> None:
    """CLI: 요약을 출력하고 구별 표와 요약을 results/에 쓴다."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", type=int, default=2023)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    per_gu, summary = compare(args.year)
    print(summary)
    print(per_gu.sort_values("mae", ascending=False).head(5).to_string(index=False))
    per_gu.assign(**{f"all_{k}": v for k, v in summary.items()}).to_csv(
        "results/live_cong_sample_check.csv", index=False
    )


if __name__ == "__main__":
    main()
