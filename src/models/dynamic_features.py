import logging
import time
from datetime import date

import numpy as np
import pandas as pd
import pyarrow.dataset as pa_ds

from src.models.features import apply_center_rename, load_holidays
from src.stream.activity import LAYERS, OPEN_COL, ActivityIndex, gap_overlap
from src.traffic.congestion import attach_cong_idx
from src.weather.asos import attach_rain

log = logging.getLogger(__name__)

TS_FORMAT = "%Y-%m-%d %H:%M:%S"
NS_PER_MIN = 60 * 10**9
NEW_COLUMNS = ["rain_3h_mm", "rain_3h_missing", *LAYERS, "cong_idx", "cong_missing", OPEN_COL]
GU_OPEN_COL = "gu_open_ctr"  # v3 전용 마지막 열(D-027)


def _to_ns(ts: pd.Series) -> np.ndarray:
    """시각 열을 시간대 없는 int64(ns) 배열로 바꾼다."""
    t = pd.to_datetime(ts)
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    return t.to_numpy(dtype="datetime64[ns]").astype("int64")


def _count_window(arr: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """정렬 배열 arr에서 lo <= x < hi 개수(행별)."""
    return np.searchsorted(arr, hi, side="left") - np.searchsorted(arr, lo, side="left")


def _count_by_key(arrays: dict, keys: pd.Series, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """키별 정렬 배열로 행마다 창 안 개수를 센다. 키가 null이거나 배열이 없으면 0."""
    out = np.zeros(len(keys), dtype="float64")
    codes, uniques = pd.factorize(keys)
    rows_of = pd.Series(np.arange(len(keys))).groupby(codes).indices
    for code, key in enumerate(uniques):
        arr = arrays.get(key)
        rows = rows_of.get(code)
        if arr is None or len(arr) == 0 or rows is None:
            continue
        out[rows] = _count_window(arr, lo[rows], hi[rows])
    return out


def activity_for_rows(
    index: ActivityIndex,
    ts: pd.Series,
    sgg: pd.Series,
    center_id: pd.Series,
    window_min: int = 60,
) -> pd.DataFrame:
    """행마다 ActivityIndex.at과 같은 의미의 4개 활동량을 한 번에 센다. 누락일과 겹치는 창은 전부 NaN(float64)."""
    hi = _to_ns(ts)
    lo = hi - window_min * NS_PER_MIN
    cols = {
        "city_calls_60": _count_window(index.city, lo, hi).astype("float64"),
        "sgg_calls_60": _count_by_key(index.sgg_calls, sgg.reset_index(drop=True), lo, hi),
        "sgg_dspt_60": _count_by_key(index.sgg_dspt, sgg.reset_index(drop=True), lo, hi),
        "center_dspt_60": _count_by_key(
            index.center_dspt, center_id.reset_index(drop=True), lo, hi
        ),
    }
    gap = gap_overlap(lo, hi, index.gaps)
    out = pd.DataFrame(cols, index=ts.index)
    out.loc[gap, list(LAYERS)] = np.nan
    return out[list(LAYERS)]


def open_dspt_for_rows(index: ActivityIndex, ts: pd.Series, center_id: pd.Series) -> pd.Series:
    """행마다 ActivityIndex.at과 같은 의미의 open_dspt_at_t(float64). 센터 키 null은 0, 최근 12시간 창이 누락 구간과 겹치거나 복귀 시각이 없으면 NaN."""
    hi = _to_ns(ts)
    if index.open_start is None:
        log.warning("복귀 시각(cbk_ts)이 없는 events: %s 전부 NaN", OPEN_COL)
        return pd.Series(np.nan, index=ts.index, name=OPEN_COL)
    out = np.zeros(len(hi), dtype="float64")
    keys = center_id.reset_index(drop=True)
    codes, uniques = pd.factorize(keys)
    rows_of = pd.Series(np.arange(len(keys))).groupby(codes).indices
    for code, key in enumerate(uniques):
        starts = index.open_start.get(key)
        rows = rows_of.get(code)
        if starts is None or len(starts) == 0 or rows is None:
            continue
        out[rows] = np.searchsorted(starts, hi[rows], side="left") - np.searchsorted(
            index.open_end[key], hi[rows], side="right"
        )
    gap = gap_overlap(hi - index.open_window_ns, hi, index.gaps)
    out[gap] = np.nan
    return pd.Series(out, index=ts.index, name=OPEN_COL)


def gu_open_for_rows(
    index: ActivityIndex, ts: pd.Series, sgg: pd.Series, center_sgg: dict[str, str]
) -> pd.Series:
    """신고 구에 소재한 안전센터들의 dspt < t < cbk 유효 기록 수(D-027). 구 키를 모르면 0, 최근 12시간 창이 누락 구간과 겹치면 NaN."""
    hi = _to_ns(ts)
    if index.open_start is None:
        log.warning("복귀 시각(cbk_ts)이 없는 events: %s 전부 NaN", GU_OPEN_COL)
        return pd.Series(np.nan, index=ts.index, name=GU_OPEN_COL)
    starts: dict[str, list[np.ndarray]] = {}
    ends: dict[str, list[np.ndarray]] = {}
    for center, s in index.open_start.items():
        gu = center_sgg.get(center)
        if gu is None:
            continue
        starts.setdefault(gu, []).append(s)
        ends.setdefault(gu, []).append(index.open_end[center])
    out = np.zeros(len(hi), dtype="float64")
    keys = sgg.reset_index(drop=True)
    codes, uniques = pd.factorize(keys)
    rows_of = pd.Series(np.arange(len(keys))).groupby(codes).indices
    for code, gu in enumerate(uniques):
        rows = rows_of.get(code)
        if gu not in starts or rows is None:
            continue
        s = np.sort(np.concatenate(starts[gu]))
        e = np.sort(np.concatenate(ends[gu]))
        out[rows] = np.searchsorted(s, hi[rows], side="left") - np.searchsorted(
            e, hi[rows], side="right"
        )
    gap = gap_overlap(hi - index.open_window_ns, hi, index.gaps)
    out[gap] = np.nan
    return pd.Series(out, index=ts.index, name=GU_OPEN_COL)


def attach_rain_features(
    df: pd.DataFrame, weather: pd.DataFrame, weather_cfg: dict, ts_col: str = "dclr_ts"
) -> pd.DataFrame:
    """직전 완결 3시간 블록 강수를 붙인다. 블록을 못 찾으면 rain_3h_mm=NaN, rain_3h_missing=1."""
    calls = pd.DataFrame({ts_col: pd.to_datetime(df[ts_col])})
    merged = attach_rain(calls, weather, ts_col, weather_cfg)
    mm = merged["rain_3h_mm"].astype("float64")
    flag = merged["rain_3h_missing"].astype("float64")
    missing = flag.isna() | (flag == 1) | mm.isna()
    out = pd.DataFrame(
        {
            "rain_3h_mm": mm.where(~missing, np.nan).to_numpy(),
            "rain_3h_missing": missing.astype("int8").to_numpy(),
        },
        index=df.index,
    )
    return out


def attach_cong_features(
    df: pd.DataFrame,
    speed_hist: pd.DataFrame,
    speed_norm: pd.DataFrame,
    holidays: set[date],
    fill: float,
    ts_col: str = "dclr_ts",
) -> pd.DataFrame:
    """공용 attach_cong_idx로 cong_idx, cong_missing을 붙인다. 자료가 없으면 (fill, 1)."""
    calls = pd.DataFrame({ts_col: pd.to_datetime(df[ts_col]), "sgg": df["sgg"].to_numpy()})
    merged = attach_cong_idx(calls, speed_hist, speed_norm, holidays, ts_col, "sgg", fill)
    return pd.DataFrame(
        {
            "cong_idx": merged["cong_idx"].astype("float64").to_numpy(),
            "cong_missing": merged["cong_missing"].astype("int8").to_numpy(),
        },
        index=df.index,
    )


def add_dynamic_features(
    base: pd.DataFrame, sources: dict, data_cfg: dict, feat_cfg: dict, final_eval: bool = False
) -> pd.DataFrame:
    """기본 표에 강수·활동량·정체 피처를 붙인다. 행 수·call_id 순서는 그대로다. 시험 연도 행은 final_eval일 때만, 그때는 시험 연도 행만 받는다."""
    test_start = data_cfg["split_years"]["test"][0]
    if final_eval:
        if (base["year"] < test_start).any():
            raise ValueError("final_eval 입력에 시험 연도 이전 행이 섞여 있다")
    elif (base["year"] >= test_start).any():
        raise ValueError(f"입력에 시험 구간({test_start}년 이후)이 들어 있다. 동결 절차로만 만든다")
    t0 = time.time()
    index = sources.get("activity_index") or ActivityIndex.from_events(sources["events"])
    ts = pd.to_datetime(base["dclr_ts"], format=TS_FORMAT)
    keyed = base.assign(dclr_ts=ts)
    rain = attach_rain_features(keyed, sources["weather"], data_cfg["weather"])
    act = activity_for_rows(
        index, ts, base["sgg"], base["center_id"], int(feat_cfg["activity_window_min"])
    )
    cong = attach_cong_features(
        keyed,
        sources["speed_hist"],
        sources["speed_norm"],
        sources["holidays"],
        float(feat_cfg["cong_night_fill"]),
    )
    open_dspt = open_dspt_for_rows(index, ts, base["center_id"])
    parts = [base, rain, act, cong, open_dspt]
    if sources.get("center_sgg"):
        parts.append(gu_open_for_rows(index, ts, base["sgg"], sources["center_sgg"]))
    out = pd.concat(parts, axis=1)
    assert len(out) == len(base), "행 수가 바뀌었다"
    assert out["call_id"].equals(base["call_id"]), "call_id 순서가 바뀌었다"
    for col in [c for c in [*NEW_COLUMNS, GU_OPEN_COL] if c in out]:
        log.info(
            "dynamic %-16s null_rate=%.4f mean=%.4f",
            col,
            float(out[col].isna().mean()),
            float(out[col].mean()),
        )
    log.info("add_dynamic_features rows=%d sec=%.1f", len(out), time.time() - t0)
    return out


def load_dynamic_sources(data_cfg: dict, center_rename: dict[str, str] | None = None) -> dict:
    """이벤트·강수·속도·공휴일을 읽는다. 시험 연도 이후는 항상 읽지 않는다(규칙 3). 2025는 make_test가 별도 파일로 잇는다.

    center_rename이 있으면 이벤트의 center_id도 같은 매핑으로 바꿔 센터 층 활동량·복귀 전 출동기록이 이어지게 한다(D-026 2번).
    """
    v2 = data_cfg["features_v2"]
    cutoff = pd.Timestamp(year=data_cfg["split_years"]["test"][0], month=1, day=1)

    def read(path: str, col: str, bound: object, columns: list[str] | None = None) -> pd.DataFrame:
        filters = [(col, "<", bound)]
        return pd.read_parquet(path, columns=columns, filters=filters)

    wanted = ["call_ts", "dspt_ts", "sgg", "center_id", "cbk_ts"]
    present = set(pa_ds.dataset(v2["events"]).schema.names)
    events = read(
        v2["events"],
        "call_ts",
        cutoff.strftime(TS_FORMAT),
        [c for c in wanted if c in present],
    )
    if center_rename:
        events = apply_center_rename(events, center_rename)
    weather = read(data_cfg["weather"]["out"], "ts", cutoff)
    hist = read(data_cfg["ref"]["speed_hist"], "date", cutoff.date())
    norm = pd.read_parquet(data_cfg["ref"]["speed_norm"])
    log.info(
        "dynamic sources events=%d weather=%d speed_hist=%d speed_norm=%d",
        len(events),
        len(weather),
        len(hist),
        len(norm),
    )
    return {
        "events": events,
        "weather": weather,
        "speed_hist": hist,
        "speed_norm": norm,
        "holidays": load_holidays(data_cfg["holidays"]),
    }
