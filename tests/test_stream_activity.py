import pandas as pd

from src.stream.activity import ActivityIndex


def _events() -> pd.DataFrame:
    t = pd.Timestamp("2024-06-12 18:30")
    m = pd.Timedelta(minutes=1)
    rows = [
        (t - 60 * m, t - 58 * m, "가구", "A"),  # 경계 t-60 포함
        (t - 30 * m, t - 28 * m, "가구", "B"),
        (t - 61 * m, t - 59 * m, "가구", "A"),  # 신고는 창 밖, 출동은 창 안
        (t - 10 * m, None, "나구", "C"),  # 취소: 신고만
        (t, t + 2 * m, "가구", "A"),  # t 시각 자체는 제외
        (t + 5 * m, t + 6 * m, "가구", "A"),  # 미래
    ]
    return pd.DataFrame(rows, columns=["call_ts", "dspt_ts", "sgg", "center_id"])


def test_window_boundaries_and_layers():
    idx = ActivityIndex.from_events(_events())
    got = idx.at(pd.Timestamp("2024-06-12 18:30"), "가구", "A")
    assert got["city_calls_60"] == 3  # t-60, t-30, t-10 (취소 포함)
    assert got["sgg_calls_60"] == 2
    assert got["sgg_dspt_60"] == 3  # t-59, t-58, t-28 (출동 시각 기준)
    assert got["center_dspt_60"] == 2
    other = idx.at(pd.Timestamp("2024-06-12 18:30"), "나구", "C")
    assert other["sgg_calls_60"] == 1
    assert other["sgg_dspt_60"] == 0
    assert other["center_dspt_60"] == 0


def test_string_timestamps_with_invalid_year_are_dropped():
    ev = _events().astype({"call_ts": str})
    ev["dspt_ts"] = ev["dspt_ts"].map(lambda x: None if pd.isna(x) else str(x))
    ev.loc[1, "dspt_ts"] = "0202-06-12 18:02:00"
    got = ActivityIndex.from_events(ev).at(pd.Timestamp("2024-06-12 18:30"), "가구", "A")
    assert got["city_calls_60"] == 3
    assert got["sgg_dspt_60"] == 2


def test_timezone_aware_query_and_empty():
    idx = ActivityIndex.from_events(_events())
    aware = pd.Timestamp("2024-06-12 18:30", tz="Asia/Seoul")
    assert idx.at(aware, "가구", "A")["city_calls_60"] == 3
    assert idx.at(pd.Timestamp("2024-01-01"), "가구", "A")["city_calls_60"] == 0
    assert idx.at(aware, "없는구", "Z")["sgg_calls_60"] == 0
