from datetime import date

import pandas as pd
import pytest

from src.traffic.congestion import (
    attach_cong_idx,
    build_speed_norm,
    cong_idx_at,
    day_type,
    gu_hour_speed,
    hist_key,
    last_complete_hour,
    links_long,
    norm_key,
    normalize_hour_label,
)
from src.traffic.links import build_link_norm, link_speed_at

HOLIDAYS = {date(2021, 3, 1)}


def _wide(hour_names: list[str]) -> pd.DataFrame:
    rows = {
        "일자": [20210302, 20210302],
        "도로명": ["가로", "나로"],
        "링크아이디": [1, 2],
        "거리": [100, 200],
        "권역구분": ["가구", "가구"],
    }
    df = pd.DataFrame(rows)
    for i, name in enumerate(hour_names, start=1):
        df[name] = [10.0 * i, 20.0 * i]
    return df


def test_normalize_hour_label():
    assert normalize_hour_label("~01시") == 1
    assert normalize_hour_label("01시") == 1
    assert normalize_hour_label("24시") == 24
    with pytest.raises(AssertionError):
        normalize_hour_label("25시")
    with pytest.raises(AssertionError):
        normalize_hour_label("평균")


def test_links_long_mixed_labels_and_gu_mean():
    names = [f"~{h:02d}시" if h < 3 else f"{h:02d}시" for h in range(1, 25)]
    long = links_long(_wide(names))
    assert len(long) == 48
    assert sorted(long["hour"].unique()) == list(range(1, 25))
    gu = gu_hour_speed(long)
    h1 = gu[(gu["hour"] == 1)].iloc[0]
    assert h1["speed_kmh"] == pytest.approx(15.0)
    assert h1["n_links"] == 2


def test_last_complete_hour_boundaries():
    assert last_complete_hour(pd.Timestamp("2024-03-05 18:30")) == (date(2024, 3, 5), 18)
    assert last_complete_hour(pd.Timestamp("2024-03-05 18:00")) == (date(2024, 3, 5), 18)
    assert last_complete_hour(pd.Timestamp("2024-03-05 00:30")) == (date(2024, 3, 4), 24)
    assert last_complete_hour(pd.Timestamp("2024-03-01 00:00")) == (date(2024, 2, 29), 24)


def test_day_type_holiday_and_weekend():
    assert day_type(date(2021, 3, 1), HOLIDAYS) == "offday"
    assert day_type(date(2021, 3, 6), HOLIDAYS) == "offday"
    assert day_type(date(2021, 3, 2), HOLIDAYS) == "weekday"


def _gu(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["sgg", "date", "hour", "speed_kmh"])


def test_speed_norm_rejects_years_outside_train():
    gu = _gu([("가구", date(2021, 3, 2), 9, 20.0), ("가구", date(2023, 3, 2), 9, 30.0)])
    with pytest.raises(ValueError):
        build_speed_norm(gu, (2019, 2022), HOLIDAYS)
    link = pd.DataFrame(
        {"link_id": [1], "date": [date(2023, 1, 2)], "hour": [9], "speed_kmh": [10.0]}
    )
    with pytest.raises(ValueError):
        build_link_norm(link, (2019, 2022), HOLIDAYS)


def test_cong_idx_missing_and_future_independence():
    hist = _gu([("가구", date(2021, 3, 2), 18, 15.0), ("가구", date(2021, 3, 3), 18, 30.0)])
    norm = build_speed_norm(_gu([("가구", date(2021, 3, 2), 18, 30.0)]), (2019, 2022), HOLIDAYS)
    t = pd.Timestamp("2021-03-02 18:30")
    base = cong_idx_at(t, "가구", hist_key(hist), norm_key(norm), HOLIDAYS)
    assert base == (pytest.approx(0.5), 0)
    past = hist[hist["date"] <= date(2021, 3, 2)]
    assert cong_idx_at(t, "가구", hist_key(past), norm_key(norm), HOLIDAYS) == base
    assert cong_idx_at(t, "나구", hist_key(hist), norm_key(norm), HOLIDAYS) == (1.0, 1)
    t_none = pd.Timestamp("2021-03-02 10:10")
    assert cong_idx_at(t_none, "가구", hist_key(hist), norm_key(norm), HOLIDAYS) == (1.0, 1)


def test_attach_matches_scalar():
    hist = _gu([("가구", date(2021, 3, 1), 24, 12.0), ("가구", date(2021, 3, 2), 9, 18.0)])
    norm = pd.DataFrame(
        {
            "sgg": ["가구"] * 2,
            "day_type": ["offday", "weekday"],
            "hour": [24, 9],
            "norm_kmh": [24.0, 20.0],
        }
    )
    calls = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2021-03-02 00:30", "2021-03-02 09:15", "2021-03-02 12:00"]),
            "sgg": ["가구"] * 3,
        }
    )
    out = attach_cong_idx(calls, hist, norm, HOLIDAYS, "ts")
    for _, r in out.iterrows():
        exp = cong_idx_at(r["ts"], r["sgg"], hist_key(hist), norm_key(norm), HOLIDAYS)
        assert (r["cong_idx"], r["cong_missing"]) == (pytest.approx(exp[0]), exp[1])


def test_link_speed_at_uses_last_complete_hour():
    day = pd.DataFrame({h: [float(h), float(h) * 2] for h in range(1, 25)}, index=[7, 8])
    day.index.name = "link_id"
    s = link_speed_at(pd.Timestamp("2024-03-02 18:30"), {date(2024, 3, 2): day})
    assert s.loc[7] == 18.0
    assert link_speed_at(pd.Timestamp("2024-03-03 18:30"), {date(2024, 3, 2): day}).empty
