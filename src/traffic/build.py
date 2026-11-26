import argparse
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.models.features import load_holidays, load_yaml
from src.traffic.congestion import (
    HOUR_RE,
    ID_COLS,
    build_speed_norm,
    check_train_years,
    gu_hour_speed,
    hour_columns,
    links_long,
)
from src.traffic.links import combine_link_norm, link_norm_parts, write_link_norm_manifest

log = logging.getLogger(__name__)

STEPS = ("speed_hist", "speed_norm", "link_norm", "link_replay")


def load_cfgs() -> tuple[dict, dict]:
    """data.yaml과 system.yaml을 읽는다."""
    return load_yaml("configs/data.yaml"), load_yaml("configs/system.yaml")


def year_range(data_cfg: dict, sys_cfg: dict, first: int | None, last: int | None) -> list[int]:
    """처리할 연도 목록. guard.max_year를 넘는 연도는 읽지 않고 로그만 남긴다."""
    lo = first or data_cfg["traffic"]["first_year"]
    hi = last or sys_cfg["guard"]["max_year"]
    cap = sys_cfg["guard"]["max_year"]
    if hi > cap:
        log.info("guard: %d~%d 연도 속도 파일은 읽지 않는다 (max_year=%d)", cap + 1, hi, cap)
        hi = cap
    return list(range(lo, hi + 1))


def speed_path(data_cfg: dict, year: int) -> Path:
    """연도별 wide 속도 parquet 경로."""
    t = data_cfg["traffic"]
    return Path(t["speed_dir"]) / t["speed_file"].format(year=year)


def month_chunks(data_cfg: dict, year: int) -> Iterator[pd.DataFrame]:
    """연도 파일을 읽어 월별 wide 조각으로 나눈다(한 번에 한 해만 메모리에 올린다)."""
    path = speed_path(data_cfg, year)
    names = pq.ParquetFile(path).schema_arrow.names
    hours = [c for c in names if HOUR_RE.match(c)]
    wide = pd.read_parquet(path, columns=list(ID_COLS) + hours)
    hour_columns(wide)
    month = (wide["일자"] // 100) % 100
    for m in sorted(month.unique()):
        yield wide[month == m]


def write(df: pd.DataFrame, path: str) -> None:
    """parquet로 저장한다(폴더 생성 포함)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def step_speed_hist(data_cfg: dict, years: list[int]) -> pd.DataFrame:
    """구 × 날짜 × 시간 평균 속도(speed_hist)를 만든다."""
    parts = []
    for year in years:
        t0 = time.time()
        rows_in = rows_out = 0
        for chunk in month_chunks(data_cfg, year):
            hist = gu_hour_speed(links_long(chunk))
            rows_in += len(chunk)
            rows_out += len(hist)
            parts.append(hist)
        log.info("speed_hist %d wide_rows=%d gu_hour_rows=%d sec=%.1f", year, rows_in, rows_out,
                 time.time() - t0)  # fmt: skip
    out = pd.concat(parts, ignore_index=True)
    write(out, data_cfg["ref"]["speed_hist"])
    log.info("speed_hist total rows=%d -> %s", len(out), data_cfg["ref"]["speed_hist"])
    return out


def step_speed_norm(data_cfg: dict, holidays: set) -> pd.DataFrame:
    """학습 기간 speed_hist로 구 × 요일유형 × 시간 평소 속도(speed_norm)를 만든다."""
    t0 = time.time()
    hist = pd.read_parquet(data_cfg["ref"]["speed_hist"])
    lo, hi = data_cfg["split_years"]["train"]
    year = pd.to_datetime(hist["date"]).dt.year
    train = hist[year.between(lo, hi)]
    norm = build_speed_norm(train, (lo, hi), holidays)
    write(norm, data_cfg["ref"]["speed_norm"])
    log.info("speed_norm rows in=%d out=%d sec=%.1f", len(train), len(norm), time.time() - t0)
    return norm


def step_link_norm(data_cfg: dict, holidays: set, years: list[int]) -> pd.DataFrame:
    """학습 기간 링크 평소 속도(link_norm). 학습 기간 밖 연도가 요청되면 ValueError."""
    lo, hi = data_cfg["split_years"]["train"]
    check_train_years(pd.Series(years), (lo, hi))
    parts = []
    for year in years:
        t0 = time.time()
        rows = 0
        for chunk in month_chunks(data_cfg, year):
            rows += len(chunk)
            parts.append(link_norm_parts(links_long(chunk), holidays))
        log.info("link_norm %d wide_rows=%d sec=%.1f", year, rows, time.time() - t0)
    out = combine_link_norm(parts)
    write(out, data_cfg["ref"]["link_norm"])
    write_link_norm_manifest(data_cfg["ref"]["link_norm"], years, len(out), (lo, hi))
    log.info("link_norm rows out=%d -> %s", len(out), data_cfg["ref"]["link_norm"])
    return out


def step_link_replay(data_cfg: dict, sys_cfg: dict) -> pd.DataFrame:
    """재생 기간 링크 × 날짜 × 시간 속도를 wide(h01~h24)로 저장한다. guard 연도 밖은 읽지 않는다."""
    start, end = (pd.Timestamp(s) for s in sys_cfg["replay"]["window"])
    assert end.year <= sys_cfg["guard"]["max_year"], "재생 기간이 guard를 넘는다"
    parts = []
    for year in range(start.year, end.year + 1):
        t0 = time.time()
        rows_in = 0
        for chunk in month_chunks(data_cfg, year):
            date = pd.to_datetime(chunk["일자"].astype(str), format="%Y%m%d")
            sel = chunk[(date >= start) & (date <= end)]
            rows_in += len(chunk)
            if sel.empty:
                continue
            hours = hour_columns(sel)
            wide = pd.DataFrame(
                {
                    "link_id": sel["링크아이디"].to_numpy(),
                    "sgg": sel["권역구분"].to_numpy(),
                    "date": date[sel.index].dt.date.to_numpy(),
                }
            )
            for col, h in hours.items():
                wide[f"h{h:02d}"] = sel[col].to_numpy().astype("float32")
            parts.append(wide)
        log.info("link_replay %d wide_rows_read=%d sec=%.1f", year, rows_in, time.time() - t0)
    out = pd.concat(parts, ignore_index=True)
    write(out, data_cfg["ref"]["link_replay"])
    log.info("link_replay rows out=%d -> %s", len(out), data_cfg["ref"]["link_replay"])
    return out


def compare_legacy(data_cfg: dict, hist: pd.DataFrame) -> dict:
    """새 speed_hist와 노트북 산출물(speed_by_gu_hour)의 겹치는 구간을 요약 통계로 비교한다."""
    old = pd.read_parquet(data_cfg["ref"]["speed_hist_legacy"])
    old.columns = ["ymd", "dow", "sgg", "hour", "old_kmh"]
    old["date"] = pd.to_datetime(old["ymd"].astype(str), format="%Y%m%d").dt.date
    both = hist.merge(
        old[["sgg", "date", "hour", "old_kmh"]],
        on=["sgg", "date", "hour"],
        how="outer",
        indicator=True,
    )
    inter = both.dropna(subset=["speed_kmh", "old_kmh"])
    diff = (inter["speed_kmh"] - inter["old_kmh"]).abs()
    summary = {
        "new_rows": len(hist),
        "old_rows": len(old),
        "matched_rows": len(inter),
        "only_new": int((both["_merge"] == "left_only").sum()),
        "only_old": int((both["_merge"] == "right_only").sum()),
        "old_nan": int(old["old_kmh"].isna().sum()),
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
        "p99_abs_diff": float(diff.quantile(0.99)),
    }
    log.info("legacy compare %s", summary)
    return summary


def main() -> None:
    """CLI: python -m src.traffic.build --step speed_hist|speed_norm|link_norm|link_replay."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", required=True, choices=STEPS)
    parser.add_argument("--from", dest="first", type=int, help="시작 연도")
    parser.add_argument("--to", dest="last", type=int, help="끝 연도")
    parser.add_argument("--compare-legacy", action="store_true")
    args = parser.parse_args()
    data_cfg, sys_cfg = load_cfgs()
    holidays = load_holidays(data_cfg["holidays"])
    t0 = time.time()
    if args.step == "speed_hist":
        step_speed_hist(data_cfg, year_range(data_cfg, sys_cfg, args.first, args.last))
    elif args.step == "speed_norm":
        step_speed_norm(data_cfg, holidays)
    elif args.step == "link_norm":
        lo, hi = data_cfg["split_years"]["train"]
        step_link_norm(data_cfg, holidays, list(range(args.first or lo, (args.last or hi) + 1)))
    else:
        step_link_replay(data_cfg, sys_cfg)
    if args.compare_legacy:
        compare_legacy(data_cfg, pd.read_parquet(data_cfg["ref"]["speed_hist"]))
    log.info("step %s done sec=%.1f", args.step, time.time() - t0)


if __name__ == "__main__":
    main()
