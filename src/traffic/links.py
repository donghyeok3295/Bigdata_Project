import logging
from collections.abc import Mapping
from datetime import date, datetime

import pandas as pd

from src.traffic.congestion import check_train_years, day_types, last_complete_hour

log = logging.getLogger(__name__)

PART_COLUMNS = ["link_id", "day_type", "hour", "sum_kmh", "n"]


def link_norm_parts(link_long: pd.DataFrame, holidays: set[date]) -> pd.DataFrame:
    """링크 평소 속도의 부분합(합계·개수). 월별 조각을 따로 계산해 combine_link_norm으로 합친다."""
    df = link_long[link_long["speed_kmh"].notna()].copy()
    df["day_type"] = day_types(df["date"], holidays)
    grp = df.groupby(["link_id", "day_type", "hour"], as_index=False)["speed_kmh"]
    out = grp.agg(sum_kmh="sum", n="count")
    out["sum_kmh"] = out["sum_kmh"].astype("float64")
    return out[PART_COLUMNS]


def combine_link_norm(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """부분합 목록에서 링크 × 요일유형 × 시간 평소 속도 [link_id, day_type, hour, norm_kmh]."""
    allp = pd.concat(parts, ignore_index=True)
    tot = allp.groupby(["link_id", "day_type", "hour"], as_index=False)[["sum_kmh", "n"]].sum()
    tot["norm_kmh"] = (tot["sum_kmh"] / tot["n"]).astype("float32")
    return tot[["link_id", "day_type", "hour", "norm_kmh"]]


def build_link_norm(
    link_long: pd.DataFrame, train_years: tuple[int, int], holidays: set[date]
) -> pd.DataFrame:
    """학습 기간 링크 자료만으로 링크 평소 속도를 만든다. 기간 밖 연도가 있으면 ValueError."""
    check_train_years(pd.to_datetime(link_long["date"]).dt.year, train_years)
    return combine_link_norm([link_norm_parts(link_long, holidays)])


def link_speed_at(
    t: datetime | pd.Timestamp, link_speed_day: Mapping[date, pd.DataFrame]
) -> pd.Series:
    """t 직전 완결 시간의 링크 속도 Series(index=link_id). 날짜 자료가 없으면 빈 Series.

    link_speed_day: {날짜: index=link_id, columns=1..24 인 wide 표}
    """
    d, h = last_complete_hour(t)
    day = link_speed_day.get(d)
    if day is None or h not in day.columns:
        return pd.Series(dtype="float32")
    return day[h].dropna()
