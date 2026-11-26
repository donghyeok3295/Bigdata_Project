import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import CENTERS, _context, run_dir  # noqa: F401
from test_api_live import TYPICAL, _live_ctx

import src.api.routes_api as routes
from src.api.activity_source import ActivitySource, TypicalActivity, build_typical_activity
from src.api.features_service import SERVICE_COLUMNS, assert_features_available, build_rows
from src.api.main import create_app
from src.models.dynamic_features import GU_OPEN_COL, gu_open_for_rows
from src.models.features import load_yaml
from src.models.train import lr_frame
from src.stream.activity import ActivityIndex

T = pd.Timestamp("2024-06-12 18:30:00")
M = pd.Timedelta(minutes=1)
# 가구 소재: CENTERS[0], [1] / 나구 소재: CENTERS[2]
CENTER_SGG = {CENTERS[0]: "가구", CENTERS[1]: "가구", CENTERS[2]: "나구"}
OLD = "가0소방서 현장대응단"


def _events(old_name: bool = False) -> pd.DataFrame:
    """가구 센터 둘(출동 중 2건 + 이미 복귀 1건)과 나구 센터 1건. 시각은 서버 파일처럼 문자열."""
    first = OLD if old_name else CENTERS[0]
    rows = [
        (T - 30 * M, T - 25 * M, T + 10 * M, first, "가구"),
        (T - 20 * M, T - 15 * M, T + 5 * M, CENTERS[1], "가구"),
        (T - 90 * M, T - 85 * M, T - 40 * M, CENTERS[1], "가구"),
        (T - 20 * M, T - 15 * M, T + 5 * M, CENTERS[2], "나구"),
    ]
    return pd.DataFrame(
        {
            "call_ts": [str(r[0]) for r in rows],
            "dspt_ts": [str(r[1]) for r in rows],
            "cbk_ts": [str(r[2]) for r in rows],
            "center_id": [r[3] for r in rows],
            "sgg": [r[4] for r in rows],
        }
    )


def test_replay_gu_open_equals_training_function():
    idx = ActivityIndex.from_events(_events())
    src = ActivitySource(idx, CENTER_SGG)
    for sgg in ("가구", "나구"):
        got, warns = src.gu_open_at(T, sgg)
        want = gu_open_for_rows(idx, pd.Series([T]), pd.Series([sgg]), CENTER_SGG).iloc[0]
        assert got == want and not warns
    assert src.gu_open_at(T, "가구")[0] == 2.0
    assert src.gu_open_at(T, "나구")[0] == 1.0
    assert src.gu_open_at(T.tz_localize("Asia/Seoul"), "가구")[0] == 2.0


def test_replay_applies_center_rename_from_file(tmp_path):
    path = tmp_path / "events.parquet"
    _events(old_name=True).to_parquet(path)
    plain = ActivitySource.from_file(str(path), 2024, None, CENTER_SGG)
    renamed = ActivitySource.from_file(str(path), 2024, {OLD: CENTERS[0]}, CENTER_SGG)
    assert plain.gu_open_at(T, "가구")[0] == 1.0  # 옛 이름은 소재 구를 몰라 세지 않는다
    assert renamed.gu_open_at(T, "가구")[0] == 2.0


def test_replay_missing_sources_give_none_with_warning():
    assert ActivitySource(None).gu_open_at(T, "가구")[0] is None
    idx = ActivityIndex.from_events(_events())
    value, warns = ActivitySource(idx, None).gu_open_at(T, "가구")
    assert value is None and warns


def _typical_with_gu() -> TypicalActivity:
    rows = [
        {"level": lv, "key": key, "day_type": d, "hour": h, "layer": GU_OPEN_COL, "value": v}
        for lv, key, v in (("sgg", "가구", 4.5), ("pooled", "", 2.0))
        for d in ("weekday", "offday")
        for h in range(24)
    ]
    return TypicalActivity(pd.concat([TYPICAL, pd.DataFrame(rows)], ignore_index=True), set())


def test_typical_gu_open_by_gu_then_pooled_then_none():
    typ = _typical_with_gu()
    assert typ.gu_open_at(T, "가구") == (4.5, [])
    assert typ.gu_open_at(T, "나구") == (2.0, [])  # 구 값 없으면 전체 중앙값
    assert TypicalActivity(TYPICAL, set()).gu_open_at(T, "가구")[0] is None


def test_build_typical_adds_gu_open_layer(tmp_path):
    days = pd.to_datetime(["2022-03-07"] * 3)
    train = pd.DataFrame(
        {
            "date": days,
            "hour": [9] * 3,
            "sgg": ["가구"] * 3,
            "center_id": CENTERS[0],
            "city_calls_60": [1.0] * 3,
            "sgg_calls_60": [1.0] * 3,
            "sgg_dspt_60": [1.0] * 3,
            "center_dspt_60": [1.0] * 3,
            "open_dspt_at_t": [0.0] * 3,
            GU_OPEN_COL: [1.0, 3.0, 9.0],
        }
    )
    path = tmp_path / "train.parquet"
    train.to_parquet(path)
    tbl = build_typical_activity(str(path), set())
    gu = tbl[(tbl["layer"] == GU_OPEN_COL) & (tbl["level"] == "sgg")].iloc[0]
    assert gu["key"] == "가구" and gu["value"] == 3.0
    pooled = tbl[(tbl["layer"] == GU_OPEN_COL) & (tbl["level"] == "pooled")]
    assert (pooled["value"] == 3.0).all()


def _model_input_spy(monkeypatch) -> list:
    seen: list = []
    orig = routes.build_rows

    def spy(*a, **k):
        rows = orig(*a, **k)
        seen.append(rows)
        return rows

    monkeypatch.setattr(routes, "build_rows", spy)
    return seen


def test_live_risk_request_value_wins_then_typical(tmp_path, run_dir, monkeypatch):  # noqa: F811
    ctx = _live_ctx(tmp_path, run_dir)
    ctx.activity = _typical_with_gu()
    seen = _model_input_spy(monkeypatch)
    client = TestClient(create_app(ctx))
    body = {"center_id": CENTERS[0], "sgg": "가구", "dist_km": 2}
    used = client.post("/risk", json=body).json()["inputs_used"]
    assert used["gu_open_ctr"] == 4.5 and used["gu_open_source"] == "typical"
    assert seen[-1][GU_OPEN_COL].iloc[0] == 4.5
    used = client.post("/risk", json={**body, "gu_open_ctr": 7}).json()["inputs_used"]
    assert used["gu_open_ctr"] == 7 and used["gu_open_source"] == "request"
    assert seen[-1][GU_OPEN_COL].iloc[0] == 7
    assert client.post("/risk", json={**body, "gu_open_ctr": -1}).status_code == 422


def test_live_compare_gu_open_input_and_default(tmp_path, run_dir, monkeypatch):  # noqa: F811
    ctx = _live_ctx(tmp_path, run_dir)
    ctx.activity = _typical_with_gu()
    seen = _model_input_spy(monkeypatch)
    client = TestClient(create_app(ctx))
    body = {"lat": 37.5, "lon": 127.0}
    live = client.post("/compare", json=body).json()["live"]
    assert live["gu_open_ctr"] == 4.5 and live["gu_open_source"] == "typical"
    live = client.post("/compare", json={**body, "gu_open_ctr": 0}).json()["live"]
    assert live["gu_open_ctr"] == 0 and live["gu_open_source"] == "request"
    assert (seen[-1][GU_OPEN_COL] == 0).all()


def test_replay_risk_uses_replay_gu_open(tmp_path, run_dir):  # noqa: F811
    ctx = _context(tmp_path, run_dir, events=False)
    ctx.activity = ActivitySource(ActivityIndex.from_events(_events()), CENTER_SGG)
    body = {
        "center_id": CENTERS[0],
        "sgg": "가구",
        "dist_km": 2,
        "timestamp": T.tz_localize("Asia/Seoul").isoformat(),
    }
    used = TestClient(create_app(ctx)).post("/risk", json=body).json()["inputs_used"]
    assert used["gu_open_ctr"] == 2.0 and used["gu_open_source"] == "replay"


V3_NUMERIC = [
    "is_holiday", "out_of_jur", "dist_km", "rain_3h_mm", "city_calls_60", "sgg_calls_60",
    "sgg_dspt_60", "center_dspt_60", "cong_idx", "cong_missing", "open_dspt_at_t", "gu_open_ctr",
]  # fmt: skip


def test_service_columns_cover_v3_features():
    assert_features_available(V3_NUMERIC + ["center_id", "sgg", "hour", "dow", "month"])
    assert GU_OPEN_COL in SERVICE_COLUMNS


REAL_RUN = Path("models/lr_g5g/dplus/20261125_195615/features.json")


@pytest.mark.skipif(not REAL_RUN.exists(), reason="학습 실행 결과 없음(CI)")
def test_real_run_feature_order_matches_service_rows(tmp_path, run_dir):  # noqa: F811
    feats = json.loads(REAL_RUN.read_text("utf-8"))
    assert feats["numeric"] == V3_NUMERIC
    assert_features_available(feats["numeric"] + feats["categorical"])
    ctx = _context(tmp_path, run_dir)
    items = [{"center_id": CENTERS[0], "sgg": "가구", "dist_km": 2, GU_OPEN_COL: 3.0}]
    rows = build_rows(items, T, set(), ctx.ref, load_yaml("configs/data.yaml"))
    frame = lr_frame(rows, feats, feats["categories"])
    assert list(frame.columns)[: len(V3_NUMERIC)] == feats["numeric"]
    assert list(frame.columns)[-len(feats["categorical"]) :] == feats["categorical"]
    assert rows[GU_OPEN_COL].iloc[0] == 3.0
