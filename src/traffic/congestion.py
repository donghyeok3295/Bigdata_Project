import logging
import re
from collections.abc import Mapping
from datetime import date, datetime, timedelta

import pandas as pd

log = logging.getLogger(__name__)

HOUR_RE = re.compile(r"^~?(\d{2})시$")
ID_COLS = {
    "일자": "date",
    "링크아이디": "link_id",
    "권역구분": "sgg",
    "거리": "dist_m",
    "도로명": "road_name",
}
LONG_COLUMNS = ["link_id", "sgg", "date", "hour", "speed_kmh", "dist_m", "road_name"]
WEEKDAY = "weekday"
OFFDAY = "offday"


def normalize_hour_label(col: str) -> int:
    """'01시'·'~01시' 형태의 시간 컬럼명을 1~24 정수로 바꾼다. 그 외 표기는 실패."""
    m = HOUR_RE.match(str(col).strip())
    assert m is not None, f"알 수 없는 시간 컬럼: {col!r}"
    hour = int(m.group(1))
    assert 1 <= hour <= 24, f"시간 범위 밖: {col!r}"
    return hour


def hour_columns(wide: pd.DataFrame) -> dict[str, int]:
    """wide 표에서 시간 컬럼명 → 1~24 매핑을 만든다(24개 전부 있어야 한다)."""
    mapping = {c: normalize_hour_label(c) for c in wide.columns if HOUR_RE.match(str(c).strip())}
    assert sorted(mapping.values()) == list(range(1, 25)), "시간 컬럼이 01~24시 전부가 아니다"
    return mapping


def links_long(wide: pd.DataFrame) -> pd.DataFrame:
    """링크 × 일자 wide 표를 [link_id, sgg, date, hour, speed_kmh, dist_m, road_name] 긴 표로 바꾼다."""
    hours = hour_columns(wide)
    ids = wide[list(ID_COLS)].rename(columns=ID_COLS)
    ids["date"] = pd.to_datetime(ids["date"].astype(str), format="%Y%m%d").dt.date
    long = pd.concat(
        [ids.assign(hour=h, speed_kmh=wide[c].to_numpy()) for c, h in hours.items()],
        ignore_index=True,
    )
    long["speed_kmh"] = long["speed_kmh"].astype("float32")
    long["hour"] = long["hour"].astype("int8")
    return long[LONG_COLUMNS]


def gu_hour_speed(link_long: pd.DataFrame) -> pd.DataFrame:
    """구 × 날짜 × 시간 링크 단순 평균 속도와 사용 링크 수. 과거·실시간 공용 유일 집계 함수."""
    valid = link_long[link_long["speed_kmh"].notna()]
    grp = valid.groupby(["sgg", "date", "hour"], sort=True)
    out = grp.agg(speed_kmh=("speed_kmh", "mean"), n_links=("link_id", "nunique"))
    return out.reset_index()


def day_type(d: date, holidays: set[date]) -> str:
    """주말·공휴일이면 'offday', 아니면 'weekday'."""
    return OFFDAY if d.weekday() >= 5 or d in holidays else WEEKDAY


def day_types(dates: pd.Series, holidays: set[date]) -> pd.Series:
    """날짜 열 전체의 요일 유형(day_type과 같은 규칙)."""
    d = pd.to_datetime(dates)
    off = (d.dt.weekday >= 5) | d.dt.date.isin(holidays)
    return pd.Series(off.map({True: OFFDAY, False: WEEKDAY}).to_numpy(), index=dates.index)


def check_train_years(years: pd.Series, train_years: tuple[int, int]) -> None:
    """평소 속도 입력에 학습 기간 밖 연도가 있으면 ValueError(잘라내지 않는다, 규칙 4)."""
    lo, hi = train_years
    bad = sorted({int(y) for y in years.unique() if not lo <= int(y) <= hi})
    if bad:
        raise ValueError(f"학습 기간 {lo}-{hi} 밖 연도가 평소 속도 입력에 있다: {bad}")


def build_speed_norm(
    gu_speed: pd.DataFrame, train_years: tuple[int, int], holidays: set[date]
) -> pd.DataFrame:
    """학습 기간만으로 구 × 요일유형 × 시간 평균 속도(speed_norm)를 만든다."""
    check_train_years(pd.to_datetime(gu_speed["date"]).dt.year, train_years)
    df = gu_speed.dropna(subset=["speed_kmh"]).copy()
    df["day_type"] = day_types(df["date"], holidays)
    out = df.groupby(["sgg", "day_type", "hour"], as_index=False)["speed_kmh"].mean()
    return out.rename(columns={"speed_kmh": "norm_kmh"})


def last_complete_hour(t: datetime | pd.Timestamp) -> tuple[date, int]:
    """t 이전에 끝난 가장 최근 시간 bin의 (날짜, 시간 1~24). 18:30 → 18시 bin([17,18)), 00:30 → 전날 24."""
    if t.hour == 0:
        return (t - timedelta(days=1)).date(), 24
    return t.date(), t.hour


def hist_key(speed_hist: pd.DataFrame) -> dict[tuple, float]:
    """speed_hist 표를 {(sgg, date, hour): speed} 조회 사전으로 바꾼다."""
    return {
        (s, d, int(h)): float(v)
        for s, d, h, v in zip(
            speed_hist["sgg"], speed_hist["date"], speed_hist["hour"], speed_hist["speed_kmh"]
        )
        if pd.notna(v)
    }


def norm_key(speed_norm: pd.DataFrame) -> dict[tuple, float]:
    """speed_norm 표를 {(sgg, day_type, hour): norm} 조회 사전으로 바꾼다."""
    return {
        (s, k, int(h)): float(v)
        for s, k, h, v in zip(
            speed_norm["sgg"], speed_norm["day_type"], speed_norm["hour"], speed_norm["norm_kmh"]
        )
        if pd.notna(v)
    }


def cong_idx_at(
    t: datetime | pd.Timestamp,
    sgg: str,
    speed_hist: Mapping,
    speed_norm: Mapping,
    holidays: set[date],
    fill: float = 1.0,
) -> tuple[float, int]:
    """t 직전 완결 시간의 구 정체 지수와 결측 표시. 자료가 없으면 (fill, 1).

    speed_hist·speed_norm은 hist_key·norm_key 사전이다(과거·실시간 공용).
    """
    d, h = last_complete_hour(t)
    hist = speed_hist.get((sgg, d, h))
    norm = speed_norm.get((sgg, day_type(d, holidays), h))
    if hist is None or norm is None or not norm > 0 or pd.isna(hist):
        return fill, 1
    return float(hist) / float(norm), 0


def attach_cong_idx(
    calls: pd.DataFrame,
    speed_hist: pd.DataFrame,
    speed_norm: pd.DataFrame,
    holidays: set[date],
    ts_col: str,
    sgg_col: str = "sgg",
    fill: float = 1.0,
) -> pd.DataFrame:
    """배치용: calls의 각 행에 cong_idx_at과 같은 키로 cong_idx, cong_missing을 붙인다."""
    out = calls.copy()
    ts = pd.to_datetime(out[ts_col])
    midnight = ts.dt.hour == 0
    out["_d"] = (ts - pd.to_timedelta(midnight.astype(int), unit="D")).dt.date
    out["_h"] = ts.dt.hour.where(~midnight, 24).astype("int64")
    out["_dt"] = day_types(pd.Series(out["_d"], index=out.index), holidays)
    hist = speed_hist.rename(columns={"sgg": sgg_col, "date": "_d", "hour": "_h"})
    hist = hist[[sgg_col, "_d", "_h", "speed_kmh"]]
    norm = speed_norm.rename(columns={"sgg": sgg_col, "day_type": "_dt", "hour": "_h"})
    norm = norm[[sgg_col, "_dt", "_h", "norm_kmh"]]
    merged = out.merge(hist, on=[sgg_col, "_d", "_h"], how="left", validate="many_to_one")
    merged = merged.merge(norm, on=[sgg_col, "_dt", "_h"], how="left", validate="many_to_one")
    ok = merged["speed_kmh"].notna() & (merged["norm_kmh"] > 0)
    ratio = merged["speed_kmh"] / merged["norm_kmh"]
    merged["cong_idx"] = ratio.where(ok, fill)
    merged["cong_missing"] = (~ok).astype("int8")
    return merged.drop(columns=["_d", "_h", "_dt", "speed_kmh", "norm_kmh"])
