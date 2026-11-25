import time
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import CENTERS, _context, run_dir  # noqa: F401

import src.api.routes_api as routes
from src.api.activity_source import TypicalActivity, build_typical_activity
from src.api.conditions import LiveConditionStore
from src.api.live_runtime import LiveCollector, resolve_mode
from src.api.main import create_app
from src.traffic.live import LiveTraffic, SampleBuffer
from src.weather.live import load_config

CFG = load_config()
RN1_OK = {
    "response": {
        "header": {"resultCode": "00"},
        "body": {"items": {"item": [{"category": "RN1", "obsrValue": "1.0"}]}},
    }
}
TYPICAL = pd.DataFrame(
    [
        {"level": "pooled", "key": "", "day_type": d, "hour": h, "layer": layer, "value": v}
        for d in ("weekday", "offday")
        for h in range(24)
        for layer, v in (("city_calls_60", 50.0), ("sgg_calls_60", 2.0),
                         ("sgg_dspt_60", 2.0), ("center_dspt_60", 3.0))
    ]
)  # fmt: skip


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    monkeypatch.delenv(CFG["keys"]["seoul_openapi_env"], raising=False)
    monkeypatch.delenv(CFG["keys"]["data_go_kr_env"], raising=False)


def _live_ctx(tmp_path, run_dir, handler=None):  # noqa: F811
    ctx = _context(tmp_path, run_dir)
    client = httpx.Client(transport=httpx.MockTransport(handler or (lambda r: httpx.Response(500))))
    link_gu = pd.DataFrame({"link_id": ["1"], "sgg": ["가구"]})
    traffic = LiveTraffic(link_gu, {}, set(), client, CFG, buffer=SampleBuffer(2, None))
    ctx.mode = "live"
    ctx.conditions = LiveConditionStore(traffic, client, CFG)
    ctx.activity = TypicalActivity(TYPICAL, set())
    return ctx


def _capture_rows(monkeypatch) -> list:
    seen: list = []
    orig = routes.build_rows

    def spy(*a, **k):
        rows = orig(*a, **k)
        seen.append(rows)
        return rows

    monkeypatch.setattr(routes, "build_rows", spy)
    return seen


def test_live_allows_now_and_ignores_request_time(tmp_path, run_dir):  # noqa: F811
    client = TestClient(create_app(_live_ctx(tmp_path, run_dir)))
    body = {
        "center_id": CENTERS[0],
        "sgg": "가구",
        "dist_km": 2,
        "timestamp": "2025-03-01T10:00:00+09:00",
    }
    res = client.post("/risk", json=body)
    assert res.status_code == 200
    assert pd.Timestamp(res.json()["timestamp"]).year >= 2026
    assert res.json()["inputs_used"]["activity_source"] == "typical"


def test_replay_guard_still_applies(tmp_path, run_dir):  # noqa: F811
    client = TestClient(create_app(_context(tmp_path, run_dir)))
    body = {"center_id": CENTERS[0], "sgg": "가구", "timestamp": "2025-03-01T10:00:00+09:00"}
    assert client.post("/risk", json=body).status_code == 400
    assert client.get("/health").json()["mode"] == "replay"


def test_live_no_keys_fallback_200(tmp_path, run_dir, monkeypatch):  # noqa: F811
    seen = _capture_rows(monkeypatch)
    client = TestClient(create_app(_live_ctx(tmp_path, run_dir)))
    res = client.post("/compare", json={"lat": 37.5, "lon": 127.0})
    assert res.status_code == 200
    j = res.json()
    assert j["live"]["mode"] == "live" and j["live"]["source"] == "fallback"
    assert j["live"]["activity_source"] == "typical"
    assert j["live"]["cong_idx"] == 1.0 and j["live"]["rain_3h_mm"] == 0.0  # 화면은 0
    assert any("SEOUL_OPENAPI_KEY" in w for w in j["warnings"])
    assert any("DATA_GO_KR_KEY" in w for w in j["warnings"])
    rows = seen[0]
    assert rows["rain_3h_mm"].isna().all() and (rows["rain_3h_missing"] == 1).all()  # 모델은 NaN
    assert (rows["cong_missing"] == 1).all()
    assert all(c["center_dspt_60"] == 3.0 for c in j["candidates"])
    assert len(j["candidates"]) == 6


def test_center_activity_enters_model_rows(tmp_path, run_dir, monkeypatch):  # noqa: F811
    seen = _capture_rows(monkeypatch)
    client = TestClient(create_app(_live_ctx(tmp_path, run_dir)))
    res = client.post(
        "/compare", json={"lat": 37.5, "lon": 127.0, "center_activity": {CENTERS[1]: 7}}
    )
    by = {c["center_id"]: c for c in res.json()["candidates"]}
    assert by[CENTERS[1]]["center_dspt_60"] == 7 and by[CENTERS[1]]["activity_source"] == "request"
    assert by[CENTERS[0]]["activity_source"] == "typical"
    rows = seen[0].set_index("center_id")
    assert rows.loc[CENTERS[1], "center_dspt_60"] == 7
    assert rows.loc[CENTERS[0], "center_dspt_60"] == 3.0
    assert res.json()["live"]["activity_source"] == "request"


def test_live_rain_from_mock_api(tmp_path, run_dir, monkeypatch):  # noqa: F811
    monkeypatch.setenv(CFG["keys"]["data_go_kr_env"], "dummy")
    ctx = _live_ctx(tmp_path, run_dir, lambda r: httpx.Response(200, json=RN1_OK))
    j = TestClient(create_app(ctx)).post("/compare", json={"lat": 37.5, "lon": 127.0}).json()
    assert j["live"]["rain_3h_mm"] == 3.0  # RN1 1.0 x 3시간
    assert not any("DATA_GO_KR_KEY" in w or "RN1" in w for w in j["warnings"])


def test_typical_activity_median_and_day_type(tmp_path):
    days = pd.to_datetime(["2022-03-07", "2022-03-07", "2022-03-07", "2022-03-12"])  # 월 x3, 토
    df = pd.DataFrame(
        {
            "date": days.date,
            "hour": [9, 9, 9, 9],
            "sgg": ["가구", "가구", "나구", "가구"],
            "center_id": ["A", "A", "B", "A"],
            "city_calls_60": [10.0, 20.0, 90.0, 5.0],
            "sgg_calls_60": [1.0, 2.0, 3.0, 4.0],
            "sgg_dspt_60": [1.0, 1.0, 1.0, 1.0],
            "center_dspt_60": [0.0, 1.0, 5.0, 2.0],
        }
    )
    src = tmp_path / "train.parquet"
    df.to_parquet(src)
    out = tmp_path / "ref" / "typical.parquet"
    tbl = build_typical_activity(str(src), set(), str(out))
    assert out.exists()
    assert set(tbl["level"]) == {"pooled", "city", "sgg", "center"}
    typ = TypicalActivity.from_file(str(out), set())
    mon, sat = pd.Timestamp("2026-11-23 09:10"), pd.Timestamp("2026-11-28 09:10")
    got, _ = typ.at(mon, "가구", "A")
    assert got["city_calls_60"] == 20.0  # 월 09시 도시 중앙값 (10, 20, 90)
    assert got["sgg_calls_60"] == 1.5  # 가구 월 09시 (1, 2)
    assert got["center_dspt_60"] == 0.5  # A 월 09시 (0, 1)
    assert typ.at(mon, "나구", "B")[0]["sgg_calls_60"] == 3.0
    other, _ = typ.at(mon, "없는구", "Z")  # 구·센터 자료 없으면 전체 중앙값
    assert other["sgg_calls_60"] == 2.0 and other["center_dspt_60"] == 1.0
    assert typ.at(sat, "가구", "A")[0]["city_calls_60"] == 5.0
    got, warn = typ.at(pd.Timestamp("2026-11-23 03:00"), "가구", "A")
    assert got["city_calls_60"] is None and warn


def test_resolve_mode_env_overrides_yaml(monkeypatch):
    monkeypatch.delenv("EMS_MODE", raising=False)
    assert resolve_mode({"mode": "replay"}) == "replay"
    monkeypatch.setenv("EMS_MODE", "live")
    assert resolve_mode({"mode": "replay"}) == "live"
    monkeypatch.setenv("EMS_MODE", "bad")
    with pytest.raises(ValueError):
        resolve_mode({})


def _stub_traffic(key):
    calls: list = []
    traffic = SimpleNamespace(
        key=key, cfg=CFG, refresh=lambda force=False: calls.append(force) or []
    )
    return traffic, calls


def test_collector_not_started_without_key():
    traffic, calls = _stub_traffic(None)
    col = LiveCollector(traffic, 0.01)
    assert col.start() is False and not col.running and calls == []
    col.stop()


def test_collector_starts_and_stops_with_key():
    traffic, calls = _stub_traffic("k")
    col = LiveCollector(traffic, 0.01)
    assert col.start() is True and col.running
    time.sleep(0.1)
    col.stop()
    assert not col.running and len(calls) >= 1 and all(calls)


def test_lifespan_starts_and_stops_collector(tmp_path, run_dir):  # noqa: F811
    ctx = _live_ctx(tmp_path, run_dir)
    traffic, calls = _stub_traffic("k")
    ctx.collector = LiveCollector(traffic, 0.01)
    with TestClient(create_app(ctx)) as client:
        assert ctx.collector.running
        h = client.get("/health").json()
        assert h["mode"] == "live" and h["live_traffic"] == "no_key"
    assert not ctx.collector.running and calls
