import json
import logging
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.traffic.congestion import (
    check_train_years,
    day_types,
    hour_columns,
    last_complete_hour,
)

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


def link_speed_year(wide: pd.DataFrame) -> tuple[list[tuple[date, int]], np.ndarray, np.ndarray]:
    """한 해 wide 표를 (bins, link_ids, matrix)로 바꾼다. matrix[i, j]는 bins[i]=(날짜, 시 1~24)의 link_ids[j] 속도.

    bins는 날짜순·시간순이고 link_speed_at과 같은 값을 준다(없으면 NaN). 같은 (링크, 날짜) 중복은 ValueError.
    """
    hours = hour_columns(wide)
    ymd = pd.to_datetime(wide["일자"].astype(str), format="%Y%m%d")
    link = wide["링크아이디"].to_numpy()
    if pd.DataFrame({"l": link, "d": ymd}).duplicated().any():
        raise ValueError("같은 링크·날짜가 중복돼 있다")
    link_ids = np.unique(link)
    days = np.sort(ymd.unique())
    li = np.searchsorted(link_ids, link)
    di = np.searchsorted(days, ymd.to_numpy())
    cube = np.full((len(days), 24, len(link_ids)), np.nan, dtype="float32")
    for col, h in hours.items():
        cube[di, h - 1, li] = wide[col].to_numpy(dtype="float32")
    dates = [pd.Timestamp(d).date() for d in days]
    bins = [(d, h) for d in dates for h in range(1, 25)]
    return bins, link_ids, cube.reshape(len(days) * 24, len(link_ids))


def write_link_norm_manifest(
    path: str, years: list[int], rows: int, train_years: tuple[int, int]
) -> Path:
    """link_norm 파일 옆에 입력 연도 목록을 남긴다({path}.manifest.json). 학습 기간 밖이면 ValueError."""
    check_train_years(pd.Series(years), train_years)
    out = Path(str(path) + ".manifest.json")
    body = {
        "years": sorted(int(y) for y in years),
        "train_years": list(train_years),
        "rows": int(rows),
    }
    out.write_text(json.dumps(body, indent=1), "utf-8")
    return out


def read_link_norm_manifest(path: str, train_years: tuple[int, int]) -> dict:
    """link_norm 매니페스트를 읽고 연도가 학습 기간 안인지 확인한다. 없거나 밖이면 ValueError."""
    mpath = Path(str(path) + ".manifest.json")
    if not mpath.exists():
        raise ValueError(
            f"link_norm 매니페스트가 없다: {mpath} (python -m src.traffic.build --step link_norm)"
        )
    body = json.loads(mpath.read_text("utf-8"))
    check_train_years(pd.Series(body["years"]), train_years)
    return body
