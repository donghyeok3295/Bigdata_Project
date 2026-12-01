"""서비스 경로 피처 연결(RouteService)·지연 분해 테스트. 합성 도로망과 합성 표만 쓴다."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import run_dir  # noqa: F401
from test_road_route import _compare, road_ctx  # noqa: F401
from test_route_eta import D1, HOL, DictSource, make_re, ts

from src.api.features_service import (
    ROUTE_COLS,
    SERVICE_COLUMNS,
    assert_features_available,
    build_rows,
)
from src.api.main import create_app
from src.api.route_service import RouteService
from src.api.turnout_source import TurnoutTypical, build_turnout_table
from src.models.features import load_yaml
from src.models.train import lr_frame
from src.spatial.route import slowest_segment
from src.spatial.route_eta import LiveSpeedSource

DATA = {
    "dist_error_max_km": 100,
    "dist_out_of_range_km": 6,
    "holidays": "configs/holidays_kr.yaml",
}
REF = pd.DataFrame({"center_id": ["C"], "center_sgg": ["A"]})
G6_NUMERIC = [
    "is_holiday", "out_of_jur", "dist_km", "rain_3h_mm", "city_calls_60", "sgg_calls_60",
    "sgg_dspt_60", "center_dspt_60", "cong_idx", "cong_missing", "open_dspt_at_t", "gu_open_ctr",
    "route_eta_min", "route_eta_spread", "route_missing",
]  # fmt: skip
G6_CATEGORICAL = ["center_id", "sgg", "hour", "dow", "month"]
REAL_RUN = Path("models/lr_g6/dplus/20261126_213831/features.json")


def _service(mode: str, link: dict | None = None) -> RouteService:
    src = DictSource(link=link) if mode == "replay" else None
    return RouteService(make_re(), mode, src)


def _rows(svc: RouteService, t: pd.Timestamp, d: int = 2) -> pd.DataFrame:
    items = [{"center_id": "C", "sgg": "A", "dist_km": d}]
    return build_rows(items, t, HOL, REF, DATA, svc, svc.source_for(lambda _g: 1.0))


# (a) 서비스 피처 열 = lr_g6 features.json 순서·이름 -------------------------------
def test_service_columns_cover_g6_features():
    assert set(ROUTE_COLS) <= set(SERVICE_COLUMNS)
    assert_features_available(G6_NUMERIC + G6_CATEGORICAL)


@pytest.mark.skipif(not REAL_RUN.exists(), reason="학습 실행 결과 없음(CI)")
def test_real_g6_run_feature_order_matches_service_rows():
    feats = json.loads(REAL_RUN.read_text("utf-8"))
    assert feats["numeric"] == G6_NUMERIC and feats["categorical"] == G6_CATEGORICAL
    assert_features_available(feats["numeric"] + feats["categorical"])
    rows = _rows(_service("replay"), ts(D1, 8))
    frame = lr_frame(rows, feats, feats["categories"])
    assert list(frame.columns)[: len(G6_NUMERIC)] == feats["numeric"]
    assert list(frame.columns)[-len(G6_CATEGORICAL) :] == G6_CATEGORICAL


def test_rows_route_columns_come_from_training_function():
    svc = _service("replay")
    t = ts(D1, 8)
    rows = _rows(svc, t)
    want = svc.route.features_one("C", "A", 2, 0, t, svc.replay_src)
    assert rows["route_eta_min"].iloc[0] == want["route_eta_min"]
    assert rows["route_eta_spread"].iloc[0] == want["route_eta_spread"]
    assert rows["route_missing"].iloc[0] == 0
    assert rows.attrs["route_diag"][0]["miss_reason"] == 0
    # 거리 결측이면 route_missing=1 (값은 NaN)
    miss = build_rows(
        [{"center_id": "C", "sgg": "A", "dist_km": None}], t, HOL, REF, DATA, svc,
        svc.source_for(None),
    )  # fmt: skip
    assert miss["route_missing"].iloc[0] == 1 and np.isnan(miss["route_eta_min"].iloc[0])


def test_tz_aware_time_matches_naive_seoul_time():
    svc = _service("replay")
    naive = _rows(svc, ts(D1, 8))
    aware = _rows(svc, ts(D1, 8).tz_localize("Asia/Seoul"))
    assert aware["route_eta_min"].iloc[0] == naive["route_eta_min"].iloc[0]


# (b) 실시간 모드는 ① 링크 속도를 쓰지 않는다 -------------------------------------
def test_live_source_ignores_link_speed_and_marks_not_applied():
    live = _service("live")
    assert live.link_applied is False
    src = live.source_for(lambda g: 0.8)
    assert isinstance(src, LiveSpeedSource) and src.cong_by_gu == dict.fromkeys(live.gu_names, 0.8)
    src.bind(live.route.ctx)
    assert np.isnan(src.link_speed([D1], 8)).all()
    f = live.features_one("C", "A", 2, 0, ts(D1, 8), src)
    assert f["link_applied"] == 0 and f["share_live"] == 0.0


def test_replay_uses_link_speed_but_live_ignores_same_data():
    t = ts(D1, 8)
    link = {(D1, 8): [20.0, 20.0, 20.0]}
    replay = _service("replay", link)
    with_link = replay.features_one("C", "A", 2, 0, t, replay.replay_src)
    assert with_link["link_applied"] == 1 and with_link["share_live"] > 0
    live = _service("live")
    no_link = live.features_one("C", "A", 2, 0, t, live.source_for(lambda _g: 1.0))
    plain_svc = _service("replay")
    plain = plain_svc.features_one("C", "A", 2, 0, t, plain_svc.replay_src)
    assert no_link["route_eta_min"] == pytest.approx(plain["route_eta_min"])
    assert no_link["route_eta_min"] != pytest.approx(with_link["route_eta_min"])


# (c) 지연 분해는 p_ontime·순위를 바꾸지 않는다 ------------------------------------
def _turnout(minutes: float) -> TurnoutTypical:
    table = pd.DataFrame(
        {"center_id": [""] * 24, "hour": range(24), "median_min": minutes, "n": 100}
    )
    return TurnoutTypical(table, min_n=30)


def test_delay_breakdown_does_not_change_probability_or_rank(road_ctx):  # noqa: F811
    outs = []
    for minutes in (1.0, 9.0):
        road_ctx.turnout = _turnout(minutes)
        outs.append(_compare(TestClient(create_app(road_ctx))).json()["candidates"])

    def key(cs: list[dict]) -> list[tuple]:
        return [(c["center_id"], c["rank"], c["p_ontime"]) for c in cs]

    assert key(outs[0]) == key(outs[1])
    assert outs[0][0]["delay_breakdown"]["pre_dispatch_min"] == 1.0
    assert outs[1][0]["delay_breakdown"]["pre_dispatch_min"] == 9.0
    for c in outs[0]:
        d, rt = c["delay_breakdown"], c["route"]
        assert d["explain_only"] is True
        assert d["travel_min"] == pytest.approx(rt["eta_min"] - rt["turnout_min"], abs=0.01)
        assert d["slowest_segment"] is None or d["slowest_segment"]["kmh"] > 0
    assert not set(outs[0][0]["delay_breakdown"]) & set(SERVICE_COLUMNS)


def test_slowest_segment_picks_min_speed_and_skips_access_and_short():
    segs = [
        {"road": "진입 구간", "km": 0.2, "kmh": None, "access": True},
        {"road": "가로", "km": 0.5, "kmh": 30.0, "access": False},
        {"road": "나로", "km": 0.02, "kmh": 5.0, "access": False},  # 너무 짧음
        {"road": "다로", "km": 1.2, "kmh": 18.5, "access": False},
    ]
    assert slowest_segment(segs, 0.1) == {"road": "다로", "km": 1.2, "kmh": 18.5}
    assert slowest_segment(segs[:1], 0.1) is None


def test_turnout_table_uses_train_years_and_falls_back():
    def ev(call: str, lag_min: float, cid: str) -> dict:
        c = pd.Timestamp(call)
        end = c + pd.Timedelta(minutes=lag_min)
        return {"call_ts": str(c), "dspt_ts": str(end), "center_id": cid}

    rows = [ev("2020-03-01 09:10:00", m, "가") for m in (2, 4, 6)]
    rows += [ev("2020-03-01 10:10:00", 3, "가"), ev("2024-03-01 09:10:00", 50, "가")]  # 2024 제외
    rows += [
        ev("2021-03-01 09:10:00", 200, "가"),
        ev("2021-03-01 09:10:00", 2, "나"),
    ]  # 180분 초과 제외
    tbl = build_turnout_table(pd.DataFrame(rows), (2019, 2022), 180)
    typ = TurnoutTypical(tbl, min_n=3)
    assert typ.at("가", 9) == {"median_min": 4.0, "n": 3, "basis": "center_hour"}
    assert typ.at("가", 10)["basis"] == "center"  # (가, 10시) 표본 1건 < 3 -> 센터 전체
    assert typ.at("나", 9)["basis"] == "pooled"  # 센터 표본 부족 -> 전체 센터 × 시
    assert TurnoutTypical(None, 3).at("가", 9)["median_min"] is None
    # 센터 전체 표본(4건)이 center_min_n보다 적으면 센터 값 대신 전체 센터 × 시
    assert TurnoutTypical(tbl, min_n=3, center_min_n=10).at("가", 10)["basis"] == "pooled"


def test_system_config_points_to_lgb_g5g():
    cfg = load_yaml("configs/system.yaml")
    assert cfg["turnout_typical"]["min_n"] > 0
    assert (
        cfg["model"]["label"] == "LGB-G5g/dplus" and "models/g5g/dplus" in cfg["model"]["run_dir"]
    )
    # 동결 당시 기록(D-038 6번)은 그대로 둔다
    assert load_yaml("configs/models/stages.yaml")["service_model"]["model"] == "lr_g6"
