import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.api.conditions import ConditionStore
from src.models.check_features_v2 import check_v1_v2
from src.models.dynamic_features import (
    NEW_COLUMNS,
    add_dynamic_features,
    attach_cong_features,
    attach_rain_features,
)
from src.models.features import load_yaml
from src.models.make_splits import make_splits
from src.traffic.congestion import cong_idx_at, hist_key, norm_key

WEATHER_CFG = {"publish_delay_min": 60, "winter_interval_h": 3}
DATA_CFG = {"split_years": {"test": [2025, 2025]}, "weather": WEATHER_CFG}
FEAT_CFG = {"activity_window_min": 60, "cong_night_fill": 1.0}


def _weather() -> pd.DataFrame:
    """2024-07-01 하루의 3시간 블록 값(0, 3, 6 ... 시에 끝남). 12시 블록은 결측."""
    ts = pd.date_range("2024-07-01 00:00", "2024-07-01 21:00", freq="3h")
    return pd.DataFrame(
        {
            "ts": ts,
            "rain_3h_mm": [float(i) for i in range(len(ts))],
            "rain_3h_missing": pd.array([0, 0, 0, 0, 1, 0, 0, 0], dtype="Int8"),
        }
    ).assign(rain_3h_mm=lambda d: d["rain_3h_mm"].where(d["rain_3h_missing"] == 0))


def _speed() -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = pd.DataFrame(
        {
            "sgg": ["가구"] * 3,
            "date": [date(2024, 6, 30), date(2024, 7, 1), date(2024, 7, 1)],
            "hour": [24, 18, 12],
            "speed_kmh": [20.0, 15.0, 25.0],
        }
    )
    norm = pd.DataFrame(
        {
            "sgg": ["가구"] * 3,
            "day_type": ["offday", "weekday", "weekday"],
            "hour": [24, 18, 12],
            "norm_kmh": [25.0, 30.0, 25.0],
        }
    )
    return hist, norm


def _base() -> pd.DataFrame:
    ts = [
        "2024-07-01 00:30:00",
        "2024-07-01 04:00:00",
        "2024-07-01 13:00:00",
        "2024-07-01 18:00:00",
        "2024-07-01 18:30:00",
        "2024-07-01 02:59:59",
        "2024-07-01 04:00:01",
    ]
    return pd.DataFrame(
        {
            "call_id": [f"c{i}" for i in range(len(ts))],
            "dclr_ts": ts,
            "year": 2024,
            "sgg": ["가구", "가구", "가구", "가구", "나구", "가구", "가구"],
            "center_id": ["A"] * len(ts),
        }
    )


def _sources() -> dict:
    hist, norm = _speed()
    events = pd.DataFrame(
        {
            "call_ts": ["2024-07-01 17:40:00", "2024-07-01 12:30:00"],
            "dspt_ts": ["2024-07-01 17:42:00", None],
            "sgg": ["가구", "가구"],
            "center_id": ["A", "A"],
        }
    )
    return {
        "events": events,
        "weather": _weather(),
        "speed_hist": hist,
        "speed_norm": norm,
        "holidays": set(),
    }


def test_add_dynamic_features_keeps_rows_and_order():
    base = _base().sample(frac=1, random_state=0).reset_index(drop=True)
    out = add_dynamic_features(base, _sources(), DATA_CFG, FEAT_CFG)
    assert len(out) == len(base) and out["call_id"].tolist() == base["call_id"].tolist()
    assert list(out.columns) == list(base.columns) + NEW_COLUMNS
    assert out["rain_3h_missing"].dtype == "int8" and out["cong_missing"].dtype == "int8"
    assert (
        out[["city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60"]].dtypes == "float64"
    ).all()


def test_missing_weather_and_speed_fall_back():
    base = _base().assign(dclr_ts="2024-08-15 09:00:00")
    out = add_dynamic_features(base, _sources(), DATA_CFG, FEAT_CFG)
    assert out["rain_3h_mm"].isna().all() and (out["rain_3h_missing"] == 1).all()
    assert (out["cong_idx"] == 1.0).all() and (out["cong_missing"] == 1).all()


def test_rejects_test_year_rows():
    base = _base()
    base.loc[0, "year"] = 2025
    with pytest.raises(ValueError, match="시험 구간"):
        add_dynamic_features(base, _sources(), DATA_CFG, FEAT_CFG)


def test_rain_matches_system_condition_store_at_block_edges():
    hist, norm = _speed()
    store = ConditionStore(hist, norm, _weather(), set(), WEATHER_CFG)
    times = []
    for end in pd.date_range("2024-07-01 03:00", "2024-07-01 18:00", freq="3h"):
        edge = end + pd.Timedelta(minutes=60)
        times += [edge - pd.Timedelta(seconds=1), edge, edge + pd.Timedelta(seconds=1)]
    times += [pd.Timestamp("2024-06-30 23:00"), pd.Timestamp("2024-09-01 12:00")]
    df = pd.DataFrame({"dclr_ts": [t.strftime("%Y-%m-%d %H:%M:%S") for t in times]})
    got = attach_rain_features(df, _weather(), WEATHER_CFG)
    for t, (_, row) in zip(times, got.iterrows(), strict=True):
        rec = store.at(t, "가구")
        assert int(row["rain_3h_missing"]) == rec["rain_3h_missing"], t
        if not rec["rain_3h_missing"]:
            assert row["rain_3h_mm"] == rec["rain_3h_mm"], t
        else:
            assert np.isnan(row["rain_3h_mm"])


def test_cong_matches_system_cong_idx_at():
    hist, norm = _speed()
    times = [
        "2024-07-01 00:30:00",
        "2024-07-01 18:00:00",
        "2024-07-01 18:30:00",
        "2024-07-01 13:00:00",
    ]
    df = pd.DataFrame({"dclr_ts": times, "sgg": "가구"})
    got = attach_cong_features(df, hist, norm, set(), 1.0)
    for t, (_, row) in zip(times, got.iterrows(), strict=True):
        want, miss = cong_idx_at(
            pd.Timestamp(t), "가구", hist_key(hist), norm_key(norm), set(), 1.0
        )
        assert row["cong_idx"] == pytest.approx(want) and int(row["cong_missing"]) == miss, t


def _e2e_cfg(tmp_path) -> dict:
    """v1·v2 분할을 같은 합성 입력으로 만들 수 있는 설정(입력 파일을 tmp_path에 쓴다)."""
    rng = np.random.default_rng(0)
    n = 60
    days = pd.date_range("2022-03-01", "2024-09-01", freq="D")
    ts = pd.Series(days[rng.integers(0, len(days), n)]) + pd.to_timedelta(
        rng.integers(0, 86400, n), unit="s"
    )
    raw = pd.DataFrame(
        {
            "call_id": [f"c{i}" for i in range(n)],
            "dclr_str": ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
            "center_id": "A 119안전센터",
            "cntr_nm": "119안전센터",
            "sgg": "가구",
            "dist_raw": rng.integers(0, 5, n).astype(float),
            "resp_min": rng.integers(3, 15, n).astype(float),
            "year": ts.dt.year.to_numpy(),
        }
    )
    raw.to_parquet(tmp_path / "base.parquet")
    pd.DataFrame({"center_id": ["A 119안전센터"], "center_sgg": ["가구"]}).to_parquet(
        tmp_path / "ref.parquet"
    )
    (tmp_path / "h.yaml").write_text('holidays:\n  2024:\n    - "2024-10-01"\n', encoding="utf-8")
    ev = pd.DataFrame(
        {
            "call_ts": ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
            "dspt_ts": (ts + pd.Timedelta(minutes=2)).dt.strftime("%Y-%m-%d %H:%M:%S"),
            "sgg": "가구",
            "center_id": "A 119안전센터",
        }
    )
    ev.to_parquet(tmp_path / "events.parquet")
    weather = pd.date_range("2022-01-01", "2024-12-31 21:00", freq="3h")
    pd.DataFrame(
        {
            "ts": weather,
            "rain_3h_mm": 0.0,
            "rain_3h_missing": pd.array([0] * len(weather), dtype="Int8"),
        }
    ).to_parquet(tmp_path / "w.parquet")
    hist, norm = _speed()
    hist.to_parquet(tmp_path / "hist.parquet")
    norm.to_parquet(tmp_path / "norm.parquet")
    cfg = {
        **load_yaml("configs/data.yaml"),
        "base_dir": str(tmp_path / "base.parquet"),
        "holidays": str(tmp_path / "h.yaml"),
        "ref_center_sgg": str(tmp_path / "ref.parquet"),
        "paths": {"results": str(tmp_path / "results")},
        "weather": {
            **load_yaml("configs/data.yaml")["weather"],
            "out": str(tmp_path / "w.parquet"),
        },
        "ref": {
            "speed_hist": str(tmp_path / "hist.parquet"),
            "speed_norm": str(tmp_path / "norm.parquet"),
        },
        "splits_dir": str(tmp_path / "splits_v1"),
        "features_v2": {
            "splits_dir": str(tmp_path / "splits_v2"),
            "events": str(tmp_path / "events.parquet"),
        },
    }
    return cfg


def test_make_splits_v2_end_to_end(tmp_path):
    cfg = _e2e_cfg(tmp_path)
    out = make_splits(cfg, load_yaml("configs/features.yaml"), (2019, 2022), (1, 12), "v2")
    assert json.loads((out / "variant.json").read_text("utf-8"))["feature_set"] == "v2"
    train = pd.read_parquet(out / "train.parquet")
    assert set(NEW_COLUMNS) <= set(train.columns) and "dclr_ts" in train.columns
    assert train["city_calls_60"].notna().mean() > 0.9


def test_v1_and_v2_from_same_input_pass_check_v1_v2(tmp_path):
    cfg = _e2e_cfg(tmp_path)
    feat = load_yaml("configs/features.yaml")
    v1 = make_splits(cfg, feat, (2019, 2022), (1, 12), "v1")
    v2 = make_splits(cfg, feat, (2019, 2022), (1, 12), "v2")
    check = check_v1_v2(v1, v2)
    assert check["split"].tolist() == ["train", "valid", "calib"]
    assert (check["n_v1"] > 0).all() and (check["n_v1"] == check["n_v2"]).all()
    assert check["call_id_same_order"].all() and check["base_cols_equal"].all()
    assert (check["v1_only_cols"] == "").all()
    assert set(check["v2_only_cols"].iloc[0].split(";")) == set(NEW_COLUMNS)


def test_cong_matches_system_with_holidays_and_day_type_switch():
    holidays = {date(2024, 7, 1)}  # 월요일이지만 공휴일 -> offday 평소 속도
    hist = pd.DataFrame(
        {
            "sgg": ["가구"] * 3,
            "date": [date(2024, 7, 1), date(2024, 7, 1), date(2024, 7, 2)],
            "hour": [13, 24, 1],
            "speed_kmh": [20.0, 18.0, 22.0],
        }
    )
    norm = pd.DataFrame(
        {
            "sgg": ["가구"] * 5,
            "day_type": ["offday", "offday", "weekday", "weekday", "weekday"],
            "hour": [13, 24, 13, 24, 1],
            "norm_kmh": [25.0, 30.0, 40.0, 36.0, 20.0],
        }
    )
    times = [
        "2024-07-01 13:30:00",  # 공휴일 -> offday 25
        "2024-07-02 00:30:00",  # 직전 완결 시간은 전날(공휴일) 24시 -> offday 30
        "2024-07-02 01:30:00",  # 평일 20
        "2024-07-02 13:30:00",  # 자료 없음
    ]
    df = pd.DataFrame({"dclr_ts": times, "sgg": "가구"})
    got = attach_cong_features(df, hist, norm, holidays, 1.0)
    assert holidays
    assert got["cong_idx"].tolist() == pytest.approx([20 / 25, 18 / 30, 22 / 20, 1.0])
    assert got["cong_missing"].tolist() == [0, 0, 0, 1]
    without = attach_cong_features(df, hist, norm, set(), 1.0)
    assert without["cong_idx"].iloc[0] == pytest.approx(20 / 40)  # 공휴일을 몰랐다면 달라진다
    for t, (_, row) in zip(times, got.iterrows(), strict=True):
        want, miss = cong_idx_at(
            pd.Timestamp(t), "가구", hist_key(hist), norm_key(norm), holidays, 1.0
        )
        assert row["cong_idx"] == pytest.approx(want) and int(row["cong_missing"]) == miss, t
