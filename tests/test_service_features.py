import numpy as np
import pandas as pd
import pytest

from src.api.conditions import ConditionStore
from src.api.features_service import (
    SERVICE_COLUMNS,
    assert_features_available,
    build_rows,
    round_half_up_km,
)
from src.api.routes_api import rain_inputs
from src.models.features import build_base_table, load_holidays, load_yaml
from src.traffic.congestion import attach_cong_idx
from src.weather.asos import attach_rain

DATA_CFG = {
    "holidays": "configs/holidays_kr.yaml",
    "late_threshold_min": 8,
    "dist_error_max_km": 100,
    "dist_out_of_range_km": 6,
}


def test_build_rows_matches_batch(tmp_path):
    ref = pd.DataFrame(
        {
            "center_id": ["가소방서 가119안전센터", "나소방서 나119안전센터"],
            "center_sgg": ["가구", "나구"],
        }
    )
    ref_path = tmp_path / "ref.parquet"
    ref.to_parquet(ref_path)
    cfg = {**DATA_CFG, "ref_center_sgg": str(ref_path)}
    feat_cfg = load_yaml("configs/features.yaml")
    cases = [
        ("2024-05-06 18:30:00", "가소방서 가119안전센터", "가구", 2),
        ("2024-03-01 00:10:00", "나소방서 나119안전센터", "가구", 9),  # 공휴일, 6km 초과
        ("2024-06-12 09:00:00", "가소방서 가119안전센터", "나구", -1),  # 음수 거리 -> NaN
    ]
    raw = pd.DataFrame(
        {
            "call_id": [str(i) for i in range(3)],
            "dclr_str": [c[0] for c in cases],
            "center_id": [c[1] for c in cases],
            "cntr_nm": [c[1].split()[1] for c in cases],
            "sgg": [c[2] for c in cases],
            "dist_raw": [c[3] for c in cases],
            "resp_min": [5.0, 9.0, 7.0],
        }
    )
    batch = build_base_table(raw, cfg, feat_cfg)
    holidays = load_holidays(DATA_CFG["holidays"])
    for i, (ts, cid, sgg, dist) in enumerate(cases):
        item = {"center_id": cid, "sgg": sgg, "dist_km": dist}
        rows = build_rows([item], pd.Timestamp(ts, tz="Asia/Seoul"), holidays, ref, cfg)
        for col in ("out_of_jur", "hour", "dow", "month", "is_holiday", "dist_km", "out_of_range"):
            a, b = rows.iloc[0][col], batch.iloc[i][col]
            assert (pd.isna(a) and pd.isna(b)) or a == b, (col, ts)


def test_service_columns_superset_and_null_defaults():
    rows = build_rows(
        [{"center_id": "x", "sgg": "가구", "dist_km": 1}],
        pd.Timestamp("2024-06-12 18:30", tz="Asia/Seoul"),
        set(),
        pd.DataFrame({"center_id": ["x"], "center_sgg": ["가구"]}),
        DATA_CFG,
    )
    assert list(rows.columns) == SERVICE_COLUMNS
    assert rows.iloc[0][["route_eta_min", "city_calls_60", "cong_idx"]].isna().all()


def test_missing_required_feature_fails_startup():
    assert_features_available(["hour", "dist_km", "center_id"])
    with pytest.raises(ValueError):
        assert_features_available(["hour", "some_unknown_feature"])


def test_round_half_up_km_boundaries():
    assert [round_half_up_km(x) for x in (0.5, 1.5, 2.5, 6.5, 1.49)] == [1, 2, 3, 7, 1]
    assert np.isnan(round_half_up_km(float("nan"))) and round_half_up_km(None) is None
    assert round_half_up_km(-0.3) == -0.3


def test_rounded_6_5_is_out_of_range():
    rows = build_rows(
        [{"center_id": "x", "sgg": "가구", "dist_km": round_half_up_km(6.5)}],
        pd.Timestamp("2024-06-12 18:30", tz="Asia/Seoul"),
        set(),
        pd.DataFrame({"center_id": ["x"], "center_sgg": ["가구"]}),
        DATA_CFG,
    )
    assert rows.iloc[0]["dist_km"] == 7 and rows.iloc[0]["out_of_range"] == 1


def test_t14_service_conditions_match_batch():
    d = pd.Timestamp("2024-06-12").date()
    hist = pd.DataFrame(
        {"sgg": ["가구"] * 3, "date": [d] * 3, "hour": [9, 18, 19], "speed_kmh": [30.0, 20.0, 22.0]}
    )
    norm = pd.DataFrame(
        {"sgg": ["가구"] * 3, "day_type": ["weekday"] * 3, "hour": [9, 18, 19],
         "norm_kmh": [25.0, 25.0, 25.0]}
    )  # fmt: skip
    ts = pd.date_range("2024-06-12 00:00", periods=8, freq="3h")
    weather = pd.DataFrame(
        {
            "ts": ts,
            "rain_3h_mm": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, np.nan, 7.0],
            "rain_3h_missing": pd.array([0, 0, 0, 0, 0, 0, 1, 0], dtype="Int8"),
        }
    )
    wcfg = {"publish_delay_min": 60, "winter_interval_h": 3}
    store = ConditionStore(hist, norm, weather, set(), wcfg)
    times = ["2024-06-12 09:10", "2024-06-12 18:30", "2024-06-12 19:30", "2024-06-12 12:30"]
    calls = pd.DataFrame({"ts": pd.to_datetime(times), "sgg": "가구"})
    batch = attach_rain(attach_cong_idx(calls, hist, norm, set(), "ts"), weather, "ts", wcfg)
    for i, t in enumerate(times):
        cond = store.at(pd.Timestamp(t, tz="Asia/Seoul"), "가구")
        assert cond["cong_idx"] == pytest.approx(batch.loc[i, "cong_idx"])
        assert cond["cong_missing"] == batch.loc[i, "cong_missing"]
        model_rain, missing, _ = rain_inputs(cond, None)
        b_rain = batch.loc[i, "rain_3h_mm"]
        assert (np.isnan(model_rain) and np.isnan(b_rain)) or model_rain == b_rain
        assert missing == batch.loc[i, "rain_3h_missing"]


def test_read_parquet_upto_excludes_2025(tmp_path):
    from datetime import date

    from src.api.conditions import read_parquet_upto

    by_date = pd.DataFrame({"date": [date(2024, 12, 31), date(2025, 1, 1)], "v": [1, 2]})
    by_ts = pd.DataFrame(
        {"ts": pd.to_datetime(["2024-12-31 23:00", "2025-01-01 00:00"]), "v": [1, 2]}
    )
    by_date.to_parquet(tmp_path / "a.parquet")
    by_ts.to_parquet(tmp_path / "b.parquet")
    assert read_parquet_upto(tmp_path / "a.parquet", "date", 2024, "t")["v"].tolist() == [1]
    assert read_parquet_upto(tmp_path / "b.parquet", "ts", 2024, "t")["v"].tolist() == [1]
    by_str = pd.DataFrame({"call_ts": ["2024-12-31 23:59:59", "2025-01-01 00:00:00"], "v": [1, 2]})
    by_str.to_parquet(tmp_path / "c.parquet")
    assert read_parquet_upto(tmp_path / "c.parquet", "call_ts", 2024, "t")["v"].tolist() == [1]
