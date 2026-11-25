from datetime import date

import httpx
import pandas as pd
import pytest

from src.traffic.congestion import attach_cong_idx, gu_hour_speed, norm_key
from src.traffic.live import (
    LiveFetchError,
    LiveTraffic,
    SampleBuffer,
    bin_range,
    fetch_link_speeds,
    link_to_gu_table,
    live_cong_idx,
    live_gu_speed,
)
from src.weather.live import load_config

CFG = load_config()
LINK_GU = pd.DataFrame({"link_id": ["1", "2", "3"], "sgg": ["종로구", "종로구", "강남구"]})
NORM = pd.DataFrame(
    {
        "sgg": ["종로구", "강남구"],
        "day_type": ["weekday", "weekday"],
        "hour": [15, 15],
        "norm_kmh": [20.0, 30.0],
    }
)
T = pd.Timestamp("2026-11-24 15:30")  # 직전 완결 시간 = 15시 bin = [14:00, 15:00)


def samples(rows):
    df = pd.DataFrame(rows, columns=["link_id", "speed_kmh", "obs_ts"])
    df["speed_kmh"] = df["speed_kmh"].astype("float32")
    df["obs_ts"] = pd.to_datetime(df["obs_ts"])
    return df


def test_bin_range_matches_last_complete_hour():
    assert bin_range(T) == (pd.Timestamp("2026-11-24 14:00"), pd.Timestamp("2026-11-24 15:00"))
    assert bin_range(pd.Timestamp("2026-11-24 00:30")) == (
        pd.Timestamp("2026-11-23 23:00"),
        pd.Timestamp("2026-11-24 00:00"),
    )


def test_live_gu_speed_filters_bin_and_matches_history_aggregation():
    s = samples(
        [
            ("1", 10.0, "2026-11-24 14:05"),
            ("1", 20.0, "2026-11-24 14:35"),  # 링크 1 평균 15
            ("2", 25.0, "2026-11-24 14:10"),
            ("3", 30.0, "2026-11-24 14:50"),
            ("1", 99.0, "2026-11-24 15:05"),  # bin 밖
            ("2", 99.0, "2026-11-24 13:55"),  # bin 밖
        ]
    )
    live = live_gu_speed(s, LINK_GU, T)
    history_input = pd.DataFrame(
        {
            "link_id": ["1", "2", "3"],
            "sgg": ["종로구", "종로구", "강남구"],
            "date": date(2026, 11, 24),
            "hour": 15,
            "speed_kmh": [15.0, 25.0, 30.0],
        }
    )
    pd.testing.assert_frame_equal(live, gu_hour_speed(history_input), check_dtype=False)
    assert live.set_index("sgg").loc["종로구", "speed_kmh"] == 20.0


def test_live_cong_idx_equals_batch_attach():
    s = samples([("1", 10.0, "2026-11-24 14:10"), ("2", 20.0, "2026-11-24 14:20")])
    gu = live_gu_speed(s, LINK_GU, T)
    idx, missing = live_cong_idx(T, "종로구", gu, norm_key(NORM), set())
    calls = pd.DataFrame({"ts": [T], "sgg": ["종로구"]})
    batch = attach_cong_idx(calls, gu, NORM, set(), "ts")
    assert (idx, missing) == (batch["cong_idx"].iloc[0], batch["cong_missing"].iloc[0])
    assert idx == pytest.approx(15.0 / 20.0) and missing == 0
    assert live_cong_idx(T, "마포구", gu, norm_key(NORM), set()) == (1.0, 1)


def test_link_to_gu_table_uses_unique_pairs(tmp_path):
    p = tmp_path / "speed.parquet"
    pd.DataFrame(
        {"링크아이디": [1, 1, 2], "권역구분": ["종로구", "종로구", "강남구"], "x": [1, 2, 3]}
    ).to_parquet(p)
    out = link_to_gu_table(str(p))
    assert out.to_dict("list") == {"link_id": ["1", "2"], "sgg": ["종로구", "강남구"]}


def api_client(pages=None, calls=None, error=None):
    """pages를 호출 순서대로 돌려주는 모의 서버. error가 있으면 매 호출 예외."""
    log = calls if calls is not None else []

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(str(request.url.path))
        if error:
            raise error
        return httpx.Response(200, json=pages[min(len(log) - 1, len(pages) - 1)])

    return httpx.Client(transport=httpx.MockTransport(handler))


def page(rows, total):
    return {"TrafficInfo": {"list_total_count": total, "RESULT": {"CODE": "INFO-000"}, "row": rows}}


def test_fetch_link_speeds_paginates():
    cfg = {**CFG, "traffic": {**CFG["traffic"], "page_size": 2}}
    p1 = page([{"link_id": 1, "prcs_spd": 10.0}, {"link_id": 2, "prcs_spd": 20.0}], 3)
    p2 = page([{"link_id": 3, "prcs_spd": 30.0}], 3)
    calls: list = []
    out = fetch_link_speeds("K", api_client([p1, p2], calls), cfg, now=T)
    assert out["link_id"].tolist() == ["1", "2", "3"] and len(calls) == 2
    assert (out["obs_ts"] == T).all()


def test_fetch_error_code_and_timeout_raise():
    bad = {"TrafficInfo": {"RESULT": {"CODE": "ERROR-337"}}}
    with pytest.raises(LiveFetchError):
        fetch_link_speeds("K", api_client([bad]), CFG)
    calls: list = []
    with pytest.raises(LiveFetchError):
        fetch_link_speeds("K", api_client(calls=calls, error=httpx.ReadTimeout("t")), CFG)
    assert len(calls) == 1 + CFG["traffic"]["retries"]


def make_service(client, key="K", buf=None):
    return LiveTraffic(
        LINK_GU, norm_key(NORM), set(), client, CFG, key=key, buffer=buf or SampleBuffer(2)
    )


def test_no_key_returns_default_without_call():
    calls: list = []
    svc = make_service(api_client(calls=calls, error=RuntimeError("no call")), key="")
    idx, missing, warns = svc.cong_idx(T, "종로구")
    assert (idx, missing) == (1.0, 1) and calls == [] and "SEOUL_OPENAPI_KEY" in warns[0]


def test_timeout_returns_default_with_warning():
    svc = make_service(api_client(error=httpx.ReadTimeout("t")))
    idx, missing, warns = svc.cong_idx(T, "종로구")
    assert (idx, missing) == (1.0, 1) and warns


def test_buffer_shortage_falls_back_to_latest_with_warning():
    # 직전 완결 시간(14~15시) 관측이 없고 15:20 관측만 있다 -> 최신 관측으로 대체
    buf = SampleBuffer(2)
    buf.add(samples([("1", 10.0, "2026-11-24 15:20"), ("2", 20.0, "2026-11-24 15:20")]))
    svc = make_service(api_client(error=httpx.ReadTimeout("t")), buf=buf)
    svc.cache.put("fetched", True)
    idx, missing, warns = svc.cong_idx(T, "종로구")
    assert idx == pytest.approx(0.75) and missing == 0
    assert any("직전 완결 시간 평균 아님" in w for w in warns)


def test_cache_limits_fetches():
    row = [{"link_id": 1, "prcs_spd": 10.0}, {"link_id": 2, "prcs_spd": 20.0}]
    calls: list = []
    svc = make_service(api_client([page(row, 2)], calls))
    svc.cong_idx(T, "종로구")
    svc.cong_idx(T, "종로구")
    assert len(calls) == 1
