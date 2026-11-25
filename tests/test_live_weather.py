import httpx
import numpy as np
import pandas as pd
import pytest

from src.weather import asos
from src.weather.live import (
    TTLCache,
    base_date_time,
    block_hours,
    fetch_rn1,
    live_rain_3h,
    load_config,
    parse_rn1,
)

CFG = load_config()
DATA_CFG = asos.load_config(CFG["weather"]["data_config"])


def make_client(values: dict, calls: list | None = None, fail: set | None = None):
    """base_time(HH00) -> RN1 문자열을 돌려주는 모의 서버."""

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        if calls is not None:
            calls.append((q["base_date"], q["base_time"]))
        hour = pd.Timestamp(q["base_date"] + q["base_time"])
        if fail and hour in fail:
            raise httpx.ReadTimeout("timeout")
        item = [
            {"category": "RN1", "obsrValue": values[hour]},
            {"category": "T1H", "obsrValue": "20"},
        ]
        body = {"response": {"header": {"resultCode": "00"}, "body": {"items": {"item": item}}}}
        return httpx.Response(200, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("강수없음", 0.0),
        ("1mm 미만", 0.5),
        ("0", 0.0),
        ("2.5", 2.5),
        ("1.0mm", 1.0),
        ("30.0~50.0mm", 40.0),
        ("50.0mm 이상", 50.0),
        ("이상한값", None),
        (None, None),
    ],
)
def test_parse_rn1(text, expected):
    assert parse_rn1(text) == expected


def test_base_date_time_floors_to_hour():
    assert base_date_time(pd.Timestamp("2026-11-24 13:40")) == ("20261124", "1300")


def test_block_hours_use_same_block_end_as_asos():
    t = pd.Timestamp("2024-07-01 14:30")
    hours = block_hours(t, DATA_CFG)
    assert hours[-1] == asos.latest_block_end(t, DATA_CFG) == pd.Timestamp("2024-07-01 12:00")
    assert hours == list(pd.date_range("2024-07-01 10:00", periods=3, freq="h"))
    # 공개 지연 60분: 14:59 신고는 12:00 블록, 16:00 신고는 15:00 블록
    assert block_hours(pd.Timestamp("2024-07-01 14:59"), DATA_CFG)[-1] == pd.Timestamp(
        "2024-07-01 12:00"
    )
    assert block_hours(pd.Timestamp("2024-07-01 16:00"), DATA_CFG)[-1] == pd.Timestamp(
        "2024-07-01 15:00"
    )


def test_live_rain_sums_three_hours():
    vals = {
        pd.Timestamp("2024-07-01 10:00"): "1mm 미만",
        pd.Timestamp("2024-07-01 11:00"): "2.0",
        pd.Timestamp("2024-07-01 12:00"): "강수없음",
    }
    calls: list = []
    rain, missing, warns = live_rain_3h(
        pd.Timestamp("2024-07-01 14:30"), "K", make_client(vals, calls), TTLCache(600), CFG
    )
    assert (rain, missing, warns) == (2.5, 0, [])
    assert [c[1] for c in calls] == ["1000", "1100", "1200"]


def test_one_failure_gives_nan_and_missing():
    vals = {pd.Timestamp(f"2024-07-01 {h}:00"): "0" for h in (10, 11, 12)}
    client = make_client(vals, fail={pd.Timestamp("2024-07-01 11:00")})
    rain, missing, warns = live_rain_3h(
        pd.Timestamp("2024-07-01 14:30"), "K", client, TTLCache(600), CFG
    )
    assert np.isnan(rain) and missing == 1
    assert len(warns) == 1 and "11시" in warns[0]


def test_no_key_does_not_call():
    calls: list = []
    rain, missing, warns = live_rain_3h(
        pd.Timestamp("2024-07-01 14:30"), None, make_client({}, calls), TTLCache(600), CFG
    )
    assert np.isnan(rain) and missing == 1 and calls == []
    assert "DATA_GO_KR_KEY" in warns[0]


def test_timeout_retries_once_then_none():
    calls: list = []
    h = pd.Timestamp("2024-07-01 10:00")
    assert fetch_rn1(h, "K", make_client({}, calls, fail={h}), CFG) is None
    assert len(calls) == 1 + CFG["weather"]["retries"]


def test_cache_prevents_second_fetch_and_expires():
    now = [0.0]
    cache = TTLCache(600, clock=lambda: now[0])
    vals = {pd.Timestamp(f"2024-07-01 {h}:00"): "1" for h in (10, 11, 12)}
    calls: list = []
    client = make_client(vals, calls)
    t = pd.Timestamp("2024-07-01 14:30")
    first = live_rain_3h(t, "K", client, cache, CFG)
    second = live_rain_3h(t + pd.Timedelta(minutes=5), "K", client, cache, CFG)
    assert first == second and len(calls) == 3
    now[0] = 601.0
    live_rain_3h(t, "K", client, cache, CFG)
    assert len(calls) == 6
