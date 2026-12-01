import json
import pickle
from datetime import date
from pathlib import Path
from typing import ClassVar

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.activity_source import ActivitySource
from src.api.conditions import ConditionStore
from src.api.context import Context, load_context
from src.api.main import create_app
from src.api.make_baseline import compute_baseline
from src.api.model_service import ModelService
from src.models.calibrate import fit_calibrators
from src.models.splits import fix_categories
from src.stream.activity import ActivityIndex
from src.stream.clock import ReplayClock

NUMERIC = ["hour", "dow", "month", "is_holiday", "out_of_jur", "dist_km"]
CATEGORICAL = ["center_id", "sgg"]
CENTERS = [f"가{i}소방서 나{i}119안전센터" for i in range(8)]
T_NOW = "2024-06-12T18:30:00+09:00"


class StubGeocoder:
    """네트워크 없이 고정 응답을 돌려주는 지오코더."""

    has_key = True
    warnings: ClassVar[list[str]] = []

    def search(self, q: str) -> list[dict]:
        if q == "없는주소":
            return []
        return [{"label": q, "lat": 37.5, "lon": 127.0, "precise": True}]

    def region(self, lat: float, lon: float) -> dict:
        if lat > 38.5:
            return {"sgg": None, "hdong": None, "bdong": None, "address": None}
        return {"sgg": "가구", "hdong": "가1동", "bdong": "가동", "address": "합성 주소"}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> str:
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame(
        {
            "hour": rng.integers(0, 24, n),
            "dow": rng.integers(0, 7, n),
            "month": rng.integers(1, 13, n),
            "is_holiday": rng.integers(0, 2, n),
            "out_of_jur": rng.integers(0, 2, n).astype(float),
            "dist_km": rng.integers(0, 9, n).astype(float),
            "center_id": rng.choice(CENTERS[:7], n),
            "sgg": rng.choice(["가구", "나구"], n),
        }
    )
    z = -1.0 + 0.3 * df["dist_km"] + 0.5 * df["out_of_jur"]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    cats = {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL}
    frame = fix_categories(df, cats)[NUMERIC + CATEGORICAL]
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "min_data_in_leaf": 20, "seed": 42},
        lgb.Dataset(frame, label=y),
        num_boost_round=30,
    )
    out = tmp_path_factory.mktemp("run")
    booster.save_model(str(out / "model.txt"))
    feats = {"kind": "lgb", "dist": "plus", "numeric": NUMERIC, "categorical": CATEGORICAL,
             "categories": cats}  # fmt: skip
    (out / "features.json").write_text(json.dumps(feats, ensure_ascii=False), "utf-8")
    cal = fit_calibrators(booster.predict(frame), y)
    (out / "calibrator.pkl").write_bytes(pickle.dumps(cal))
    (out / "baseline.json").write_text(
        json.dumps(compute_baseline(df, NUMERIC, CATEGORICAL), ensure_ascii=False), "utf-8"
    )
    return str(out)


def _sys_cfg(tmp_path) -> dict:
    return {
        "replay": {
            "window": ["2024-03-01", "2024-12-31"],
            "default_ts": T_NOW,
            "timezone": "Asia/Seoul",
            "clock_file": str(tmp_path / "clock.json"),
            "events": str(tmp_path / "events.parquet"),
        },
        "guard": {"max_year": 2024},
        "candidates": {"n_nearest": 5},
        "risk_level": {"cuts": [0.7, 0.5], "names": ["양호", "주의", "위험"]},
        "top_factors_k": 5,
        "dist_approx_factor": 1.3,
        "disclaimer": "연구용 위험 비교이며 실제 출동 지령에 사용하지 않습니다.",
        "cors_origins": ["http://localhost:8000"],
        "static_dir": str(tmp_path / "no_static"),
        "stream": {"expected_mode": "replay"},
    }


DATA_CFG = {
    "dist_error_max_km": 100,
    "dist_out_of_range_km": 6,
    "weather": {"publish_delay_min": 60, "winter_interval_h": 3},
}


def _conditions(with_data: bool) -> ConditionStore:
    d = date(2024, 6, 12)
    hist = pd.DataFrame(
        {"sgg": ["가구", "나구"] * 1, "date": [d, d], "hour": [18, 18], "speed_kmh": [20.0, 25.0]}
    )
    norm = pd.DataFrame(
        {"sgg": ["가구", "나구"], "day_type": ["weekday"] * 2, "hour": [18, 18],
         "norm_kmh": [25.0, 25.0]}
    )  # fmt: skip
    ts = pd.date_range("2024-06-12 00:00", periods=8, freq="3h")
    weather = pd.DataFrame(
        {
            "ts": ts,
            "rain_3h_mm": np.arange(8, dtype=float),
            "rain_3h_missing": pd.array([0] * 8, dtype="Int8"),
        }
    )
    if not with_data:
        hist, weather = hist.iloc[0:0], weather.iloc[0:0]
    return ConditionStore(hist, norm, weather, set(), DATA_CFG["weather"])


def _context(tmp_path, run_dir, with_data=True, events=False) -> Context:
    sys_cfg = _sys_cfg(tmp_path)
    gus = [{"name": "가구", "polygons": [[[[126.0, 36.0], [128.0, 36.0], [128.0, 39.0],
                                           [126.0, 39.0], [126.0, 36.0]]]]}]  # fmt: skip
    rows = []
    for i, c in enumerate(CENTERS):
        lat = 37.50 + 0.005 * i if i < 7 else 37.7  # 마지막 센터는 멀리(약 22km)
        rows.append((c, "가구", lat, 127.0, "test", True))
    centers = pd.DataFrame(
        rows, columns=["center_id", "center_sgg", "lat", "lon", "source", "in_sgg"]
    )
    ref = centers[["center_id", "center_sgg"]]
    jur = [
        {
            "center_id": CENTERS[7],
            "sgg": "가구",
            "dong": "가1동",
            "parent": "가동",
            "partial": False,
        }
    ]
    activity = ActivitySource(None)
    if events:
        t = pd.Timestamp("2024-06-12 18:00")
        ev = pd.DataFrame(
            {"call_ts": [t], "dspt_ts": [t], "sgg": ["가구"], "center_id": [CENTERS[0]]}
        )
        activity = ActivitySource(ActivityIndex.from_events(ev))
    return Context(
        sys_cfg=sys_cfg,
        data_cfg=DATA_CFG,
        clock=ReplayClock(sys_cfg),
        geocoder=StubGeocoder(),
        gus=gus,
        holidays=set(),
        model=ModelService(run_dir, "TEST/dplus"),
        ref=ref,
        centers=centers,
        jur_table=jur,
        conditions=_conditions(with_data),
        activity=activity,
    )


@pytest.fixture
def client(tmp_path, run_dir) -> TestClient:
    return TestClient(create_app(_context(tmp_path, run_dir)))


def _compare(client, **kw):
    body = {"lat": 37.5, "lon": 127.0, "timestamp": None, **kw}
    return client.post("/compare", json=body)


def test_risk_fields_and_range(client):
    res = client.post("/risk", json={"center_id": CENTERS[0], "sgg": "가구", "dist_km": 2})
    assert res.status_code == 200
    j = res.json()
    assert 0.0 <= j["p_ontime"] <= 1.0
    assert j["risk_level"] in ("양호", "주의", "위험")
    assert {"rain_3h_mm", "cong_idx", "source"} <= set(j["inputs_used"])
    assert j["model"] == "TEST/dplus" and j["disclaimer"]
    assert j["inputs_used"]["cong_idx"] == pytest.approx(0.8)
    assert j["inputs_used"]["rain_3h_mm"] == 5.0  # 17:30 - 60분 이전에 끝난 15시 블록
    assert all(f["feature"] in NUMERIC + CATEGORICAL for f in j["top_factors"])


def test_risk_rejects_unknown_center_and_2025(client):
    assert client.post("/risk", json={"center_id": "없음", "sgg": "가구"}).status_code == 400
    bad = {"center_id": CENTERS[0], "sgg": "가구", "timestamp": "2025-03-01T10:00:00+09:00"}
    assert client.post("/risk", json=bad).status_code == 400


def test_compare_candidates_rules(client):
    res = _compare(client)
    assert res.status_code == 200
    j = res.json()
    cands = j["candidates"]
    assert len(cands) == 6  # 가까운 5곳 + 5곳 밖 관할 센터
    ranked, undecided = cands[:5], cands[5:]
    ps = [c["p_ontime"] for c in ranked]
    assert ps == sorted(ps, reverse=True)
    assert [c["rank"] for c in ranked] == list(range(1, 6))
    assert [c["center_id"] for c in undecided] == [CENTERS[7]]  # 학습 범주 밖 센터는 끝에
    assert undecided[0]["p_ontime"] is None and undecided[0]["rank"] is None
    assert undecided[0]["risk_level"] == "판정 불가" and undecided[0]["top_factors"] == []
    jur = [c for c in cands if c["is_jurisdiction"]]
    assert [c["center_id"] for c in jur] == [CENTERS[7]]
    assert j["jurisdiction"]["status"] == "single"
    assert jur[0]["out_of_range"] is True and jur[0]["dist_km"] > 6
    assert all(not c["out_of_range"] for c in cands if not c["is_jurisdiction"])
    assert all(c["route"] is None and c["route_eta_min"] is None for c in cands)
    assert all(c["out_of_jur"] == 0 for c in cands)  # 합성: 신고 구 = 센터 구
    for c in cands:
        assert all(f["feature"] in NUMERIC + CATEGORICAL for f in c["top_factors"])
        assert len(c["top_factors"]) <= 5
    assert j["model_features"] == NUMERIC + CATEGORICAL
    assert any("도로망 없음" in w for w in j["warnings"])
    assert j["live"]["speed_hour"] == "17시–18시" and j["timestamp"]


def test_compare_400_cases(client):
    assert _compare(client, lat=39.0, lon=127.0).status_code == 400  # 서울 밖
    assert client.post("/compare", json={"address": "없는주소"}).status_code == 400
    assert client.post("/compare", json={}).status_code == 400
    res = _compare(client, timestamp="2025-01-02T10:00:00+09:00")
    assert res.status_code == 400


def test_compare_address_and_activity_override(tmp_path, run_dir):
    app = create_app(_context(tmp_path, run_dir, events=True))
    client = TestClient(app)
    res = client.post("/compare", json={"address": "합성주소", "center_activity": {CENTERS[1]: 4}})
    assert res.status_code == 200
    by = {c["center_id"]: c for c in res.json()["candidates"]}
    assert by[CENTERS[1]]["center_dspt_60"] == 4
    assert by[CENTERS[0]]["center_dspt_60"] == 1


def test_fallback_values_with_warnings(tmp_path, run_dir):
    client = TestClient(create_app(_context(tmp_path, run_dir, with_data=False)))
    res = _compare(client)
    assert res.status_code == 200
    j = res.json()
    assert j["live"]["cong_idx"] == 1.0 and j["live"]["rain_3h_mm"] == 0.0
    assert j["live"]["source"] == "fallback"
    assert any("교통 자료 없음" in w for w in j["warnings"])
    assert any("강수 자료 없음" in w for w in j["warnings"])


def test_unseen_center_warning(client):
    res = _compare(client)
    assert any("학습에 없던 센터" in w for w in res.json()["warnings"])


def test_health_centers_stream_status(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["calibrator_loaded"] is True
    assert {"model", "road_graph_loaded", "live_traffic", "live_weather", "last_traffic_at"} <= set(
        h
    )
    assert h["model_features"] == NUMERIC + CATEGORICAL
    cs = client.get("/centers").json()
    assert len(cs) == 8 and set(cs[0]) == {"center_id", "sgg", "lat", "lon"}
    s = client.get("/stream/status").json()
    assert s["streaming"] == "stopped"
    assert {"mode", "throughput_eps", "throughput_history", "latency_p95_s", "backlog_batches",
            "batch_stream_mismatch", "replayer", "gu_calls_60", "gu_cong_idx",
            "updated_at"} <= set(s)  # fmt: skip
    assert s["gu_cong_idx"]["가구"] == pytest.approx(0.8)
    assert client.get("/geocode", params={"q": "x"}).json()[0]["precise"] is True


def test_server_stream_result(tmp_path):
    from src.api.routes_api import server_stream_result

    assert server_stream_result(None) is None
    assert server_stream_result(str(tmp_path)) is None
    pd.DataFrame(
        [[2, 10, 6, 4, 1.0, 10.0, 0.5, 1.2, 1]],
        columns=["n_batches", "total_rows", "total_events", "total_queries", "wall_sec",
                 "rows_per_sec", "latency_p50_sec", "latency_p95_sec", "max_backlog_files"],
    ).to_csv(tmp_path / "stream_summary.csv", index=False)  # fmt: skip
    pd.DataFrame({"item": ["n_matched", "total_mismatch"], "value": [4, 0]}).to_csv(
        tmp_path / "replay_compare.csv", index=False
    )
    pd.DataFrame(
        {
            "chunk_start": ["2024-06-10 00:00:00", "2024-06-10 00:30:00"],
            "chunk_end": ["2024-06-10 00:30:00", "2024-06-10 01:00:00"],
            "n_rows": [4, 6],
        }
    ).to_csv(tmp_path / "stream_metrics.csv", index=False)
    r = server_stream_result(str(tmp_path))
    assert r["batch_stream_mismatch"] == 0 and r["backlog_batches"] == 1
    assert r["throughput_history"] == [4.0, 6.0] and r["history_labels"] == [
        "06-10 00:00",
        "06-10 00:30",
    ]
    assert "2배치" in r["source"] and "신고 4건" in r["source"]


def test_health_degraded_when_model_missing(tmp_path):
    sys_cfg = _sys_cfg(tmp_path)
    sys_cfg["model"] = {"run_dir": str(tmp_path / "nope"), "label": "x"}
    sys_cfg["paths"] = {
        "gu_geojson_js": "기업튜터링/mockup/seoul_gu.js",
        "holidays": "configs/holidays_kr.yaml",
        "center_to_sgg": str(tmp_path / "a.parquet"),
        "center_coords": str(tmp_path / "b.csv"),
        "center_jurisdiction": str(tmp_path / "c.csv"),
        "speed_hist": str(tmp_path / "d.parquet"),
        "speed_norm": str(tmp_path / "e.parquet"),
        "weather": str(tmp_path / "f.parquet"),
    }
    sys_cfg["geocode"] = {
        "kakao_key_env": "NO_SUCH_KEY_ENV", "timeout_s": 1, "retries": 0, "fallback": "none",
        "nominatim_url": "http://localhost:1", "user_agent": "t", "kakao_url": "http://localhost:1",
    }  # fmt: skip
    sys_cfg["cache"] = {"geocode_size": 4}
    cfg = {**DATA_CFG, "ref": {"speed_hist_legacy": str(tmp_path / "g.parquet")}}
    client = TestClient(create_app(load_context(sys_cfg, cfg)))
    h = client.get("/health").json()
    assert h["status"] == "degraded" and not h["calibrator_loaded"]
    assert client.post("/risk", json={"center_id": "a", "sgg": "b"}).status_code == 503


def test_clock_file_2025_falls_back_to_default(tmp_path, run_dir):
    (tmp_path / "clock.json").write_text(json.dumps({"ts": "2025-03-01T10:00:00+09:00"}))
    client = TestClient(create_app(_context(tmp_path, run_dir)))
    risk = client.post("/risk", json={"center_id": CENTERS[0], "sgg": "가구", "dist_km": 2}).json()
    assert risk["timestamp"].startswith("2024-06-12T18:30")
    assert _compare(client).json()["timestamp"].startswith("2024-06-12T18:30")
    assert client.get("/stream/status").json()["updated_at"].startswith("2024-06-12T18:30")
    assert client.get("/health").json()["last_traffic_at"] == "2024-06-12T18:00"


def test_risk_rounds_requested_distance_half_up(client):
    def p_at(d):
        body = {"center_id": CENTERS[0], "sgg": "가구", "dist_km": d}
        return client.post("/risk", json=body).json()["p_ontime"]

    assert p_at(2.5) == p_at(3)
    assert p_at(1.4) == p_at(1)


def test_risk_unseen_center_and_bad_sgg(client):
    res = client.post("/risk", json={"center_id": CENTERS[7], "sgg": "가구", "dist_km": 2})
    assert res.status_code == 200
    j = res.json()
    assert j["p_ontime"] is None and j["risk_level"] == "판정 불가" and j["top_factors"] == []
    assert any("판정 불가" in w for w in j["warnings"])
    assert (
        client.post("/risk", json={"center_id": CENTERS[0], "sgg": "서울밖구"}).status_code == 400
    )


def test_compare_ranks_are_continuous_with_several_unseen(tmp_path, run_dir):
    ctx = _context(tmp_path, run_dir)
    ctx.model.categories["center_id"] = CENTERS[:3]  # 후보 6곳 중 3곳이 범주 밖
    j = _compare(TestClient(create_app(ctx))).json()
    cands = j["candidates"]
    known = [c for c in cands if c["p_ontime"] is not None]
    assert len(known) == 3 and len(cands) - len(known) == 3
    assert [c["rank"] for c in known] == [1, 2, 3]
    assert [c["p_ontime"] for c in known] == sorted((c["p_ontime"] for c in known), reverse=True)
    assert all(c["rank"] is None and c["risk_level"] == "판정 불가" for c in cands[3:])
    assert any("학습에 없던 센터 3곳" in w for w in j["warnings"])


def test_rain_missing_model_input_nan_display_zero(tmp_path, run_dir, monkeypatch):
    import src.api.routes_api as routes

    seen = []
    real = routes.build_rows

    def spy(*a, **k):
        seen.append(real(*a, **k))
        return seen[-1]

    monkeypatch.setattr(routes, "build_rows", spy)
    client = TestClient(create_app(_context(tmp_path, run_dir, with_data=False)))
    j = _compare(client).json()
    assert j["live"]["rain_3h_mm"] == 0.0
    assert seen[-1]["rain_3h_mm"].isna().all() and (seen[-1]["rain_3h_missing"] == 1).all()
    body = {"center_id": CENTERS[0], "sgg": "가구", "dist_km": 2}
    r = client.post("/risk", json=body).json()
    assert r["inputs_used"]["rain_3h_mm"] == 0.0
    assert any("강수 자료 없음" in w for w in r["warnings"])
    assert seen[-1]["rain_3h_mm"].isna().all() and (seen[-1]["rain_3h_missing"] == 1).all()


def test_rain_block_respects_publish_delay():
    store = _conditions(True)

    def at(hhmm):
        return store.at(pd.Timestamp(f"2024-06-12 {hhmm}"), "가구")

    assert at("19:00")["rain_3h_mm"] == 6.0  # 18시 블록은 정확히 60분 뒤부터 사용
    assert at("18:59")["rain_3h_mm"] == 5.0  # 아직 18시 블록 미사용(15시 블록)
    assert at("19:00")["rain_3h_missing"] == 0


def test_compare_center_open_dspt_override_and_default(tmp_path, run_dir):
    client = TestClient(create_app(_context(tmp_path, run_dir, events=True)))
    body = {"address": "합성주소", "center_open_dspt": {CENTERS[1]: 3}}
    res = client.post("/compare", json=body)
    assert res.status_code == 200
    by = {c["center_id"]: c for c in res.json()["candidates"]}
    assert by[CENTERS[1]]["open_dspt_at_t"] == 3
    assert by[CENTERS[0]]["open_dspt_at_t"] is None  # 복귀 시각 없는 이벤트: null + 경고
    assert any("복귀" in w for w in res.json()["warnings"])
    assert res.json()["live"]["activity_source"] == "request"
    risk = client.post(
        "/risk", json={"center_id": CENTERS[0], "sgg": "가구", "dist_km": 2, "open_dspt_at_t": 2}
    )
    assert risk.status_code == 200


def _synthetic_rows(model: ModelService, n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = pd.DataFrame(
        {
            "hour": rng.integers(0, 24, n),
            "dow": rng.integers(0, 7, n),
            "month": rng.integers(1, 13, n),
            "is_holiday": rng.integers(0, 2, n),
            "out_of_jur": rng.integers(0, 2, n).astype(float),
            "dist_km": rng.integers(0, 9, n).astype(float),
            "center_id": rng.choice(CENTERS[:7], n),
            "sgg": rng.choice(["가구", "나구"], n),
        }
    )
    return fix_categories(rows, model.categories)


def test_predict_scores_matches_p_ontime(run_dir):
    model = ModelService(run_dir)
    rows = _synthetic_rows(model)
    raw, p = model.predict_scores(rows)
    assert np.allclose(p, model.predict_p_ontime(rows))
    assert ((raw >= 0) & (raw <= 1)).all() and ((p >= 0) & (p <= 1)).all()
    with pytest.raises(KeyError):
        model.predict_scores(rows.drop(columns=["dist_km"]))


def test_compare_raw_score_fields(client, run_dir):
    from src.models.calibrate import apply_calibrator

    cal = pickle.loads((Path(run_dir) / "calibrator.pkl").read_bytes())
    cands = _compare(client).json()["candidates"]
    known = [c for c in cands if c["p_ontime"] is not None]
    assert known
    for c in known:
        assert 0.0 <= c["p_ontime_raw"] <= 1.0
        expect = 1.0 - float(apply_calibrator(cal, np.array([1.0 - c["p_ontime_raw"]]))[0])
        assert c["p_ontime"] == pytest.approx(expect)
    assert all(c["p_ontime_raw"] is None for c in cands if c["p_ontime"] is None)
    ps = [c["p_ontime"] for c in known]
    assert ps == sorted(ps, reverse=True)


def test_isotonic_preserves_order(run_dir):
    model = ModelService(run_dir)
    raw, p = model.predict_scores(_synthetic_rows(model, 80))
    order = np.argsort(raw)
    assert (np.diff(p[order]) >= -1e-12).all()


def test_top_factors_have_baseline(client, run_dir):
    model = ModelService(run_dir)
    for c in _compare(client).json()["candidates"]:
        for f in c["top_factors"]:
            assert f["feature"] in model.required
            assert f["baseline"] == model.baseline[f["feature"]]
