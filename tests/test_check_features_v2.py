import numpy as np
import pandas as pd

from src.models.check_features_v2 import (
    check_v1_v2,
    compare_layers,
    event_anomalies,
    gap_impact,
    spark_vs_local,
    system_vs_local,
)
from src.models.dynamic_features import activity_for_rows
from src.stream.activity import LAYERS, ActivityIndex, parse_gap_days

TS_FORMAT = "%Y-%m-%d %H:%M:%S"


def test_event_anomalies_counts_by_year():
    ev = pd.DataFrame(
        {
            "call_ts": ["2023-01-01 10:00:00", "2023-01-01 10:00:00", "2024-01-01 10:00:00"]
            + ["2024-01-01 10:00:00"] * 3,
            "dspt_ts": [
                "2023-01-01 10:05:00",
                None,
                "2024-01-01 09:00:00",
                "2024-01-01 14:00:01",
                "0202-01-01 10:00:00",
                "2024-01-01 10:00:00",
            ],
        }
    )
    out = event_anomalies(ev, 180).set_index("year")
    assert out.loc[2023, ["ok", "missing", "n_events"]].tolist() == [1, 1, 2]
    assert out.loc[2024, ["before_call", "over_lag", "unparsable", "ok"]].tolist() == [1, 1, 1, 1]


def test_compare_layers_treats_nan_as_equal_and_counts_mismatch():
    base = pd.DataFrame({"call_id": ["a", "b", "c"], **{k: [1.0, np.nan, 3.0] for k in LAYERS}})
    other = base.copy()
    other.loc[2, "sgg_calls_60"] = 5.0
    rows = {r["layer"]: r for r in compare_layers(base, other, "t")}
    assert rows["city_calls_60"]["n_mismatch"] == 0
    assert rows["sgg_calls_60"]["n_mismatch"] == 1 and rows["sgg_calls_60"]["max_abs_diff"] == 2.0
    assert rows["sgg_calls_60"]["n_joined"] == 3


def test_check_v1_v2_detects_changes(tmp_path):
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    v1.mkdir()
    v2.mkdir()
    for name in ("train", "valid", "calib"):
        df = pd.DataFrame({"call_id": ["1", "2"], "dist_km": [1.0, 2.0]})
        df.to_parquet(v1 / f"{name}.parquet")
        df.assign(dclr_ts="x").to_parquet(v2 / f"{name}.parquet")
    pd.DataFrame({"call_id": ["2", "1"], "dist_km": [2.0, 1.0], "dclr_ts": "x"}).to_parquet(
        v2 / "valid.parquet"
    )
    out = check_v1_v2(v1, v2).set_index("split")
    assert out.loc["train", ["call_id_same_order", "base_cols_equal"]].tolist() == [True, True]
    assert not out.loc["valid", "call_id_same_order"]
    assert out.loc["train", "v2_only_cols"] == "dclr_ts"


def _events_and_splits() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """2022-02~2024-07의 합성 이벤트와 train/valid/calib 질의(누락일 안·경계 포함)."""
    rng = np.random.default_rng(5)
    days = pd.date_range("2022-02-10", "2024-07-30", freq="D")
    n = 900
    call = pd.Series(days[rng.integers(0, len(days), n)]) + pd.to_timedelta(
        rng.integers(0, 86400, n), unit="s"
    )
    ev = pd.DataFrame(
        {
            "call_ts": call.dt.strftime(TS_FORMAT),
            "dspt_ts": (call + pd.to_timedelta(rng.integers(60, 900, n), unit="s")).dt.strftime(
                TS_FORMAT
            ),
            "sgg": rng.choice(["가구", "나구"], n),
            "center_id": rng.choice(["A", "B"], n),
        }
    )
    times = {
        "train": ["2022-02-15 12:00:00", "2022-03-01 00:30:00", "2022-03-01 01:00:00"]
        + ["2022-03-05 10:00:00", "2022-05-01 08:00:00"],
        "valid": ["2023-02-18 09:00:00", "2023-02-19 00:20:00", "2023-06-10 18:00:00"],
        "calib": ["2024-01-01 00:30:00", "2024-01-01 01:00:00", "2024-03-05 12:00:00"]
        + ["2024-07-01 23:59:59"],
    }
    splits = {}
    for name, ts in times.items():
        k = len(ts)
        splits[name] = pd.DataFrame(
            {
                "call_id": [f"{name}{i}" for i in range(k)],
                "dclr_ts": ts,
                "sgg": [["가구", "나구"][i % 2] for i in range(k)],
                "center_id": [["A", "B"][i % 2] for i in range(k)],
            }
        )
    return ev, splits


def _labelled(idx: ActivityIndex, split: pd.DataFrame) -> pd.DataFrame:
    vals = activity_for_rows(
        idx, pd.to_datetime(split["dclr_ts"]), split["sgg"], split["center_id"]
    )
    return pd.concat([split, vals], axis=1)


def test_spark_vs_local_masks_raw_counts_and_covers_all_splits(tmp_path):
    ev, raw_splits = _events_and_splits()
    gaps = parse_gap_days(["2018-12-31", {"start": "2022-02-01", "end": "2022-02-28"}]) + (
        parse_gap_days(["2022-05-01", "2023-02-18"])
    )
    masked_idx = ActivityIndex.from_events(
        ev,
        gap_days=[
            "2018-12-31",
            {"start": "2022-02-01", "end": "2022-02-28"},
            "2022-05-01",
            "2023-02-18",
        ],
    )
    raw_idx = ActivityIndex.from_events(ev, gap_days=[])
    local = {k: _labelled(masked_idx, v) for k, v in raw_splits.items()}
    assert any(df[list(LAYERS)].isna().any(axis=None) for df in local.values())
    spark = pd.concat([_labelled(raw_idx, v) for v in raw_splits.values()], ignore_index=True)
    assert not spark[list(LAYERS)].isna().any(axis=None)
    spark[["call_id", *LAYERS]].to_parquet(tmp_path / "spark.parquet")
    rows = spark_vs_local(local, tmp_path / "spark.parquet", gaps, 60)
    assert {r["comparison"] for r in rows} == {
        f"spark_vs_local:{k}" for k in ("train", "valid", "calib")
    }
    assert len(rows) == 12
    assert all(r["n_mismatch"] == 0 and r["n_joined"] == r["n_local"] for r in rows)
    spark.loc[spark["call_id"] == "calib2", "sgg_calls_60"] += 1
    spark[["call_id", *LAYERS]].to_parquet(tmp_path / "spark.parquet")
    bad = [
        r for r in spark_vs_local(local, tmp_path / "spark.parquet", gaps, 60) if r["n_mismatch"]
    ]
    assert [(r["comparison"], r["layer"]) for r in bad] == [
        ("spark_vs_local:calib", "sgg_calls_60")
    ]


def test_system_vs_local_covers_whole_calib_after_start(tmp_path):
    ev, raw_splits = _events_and_splits()
    ev.to_parquet(tmp_path / "events.parquet")
    local = _labelled(ActivityIndex.from_events(ev), raw_splits["calib"])
    rows = system_vs_local(local, str(tmp_path / "events.parquet"), 60)
    assert len(rows) == 4 and all(r["n_mismatch"] == 0 for r in rows)
    assert all(r["n_local"] == 3 for r in rows)  # 2024-01-01 00:30 행은 시작 전이라 빠진다
    assert "2024-01-01 01:00" in rows[0]["comparison"]


def test_gap_impact_counts_rows_after_gap_and_data_start():
    gaps = parse_gap_days(["2018-12-31", "2022-05-01"])
    ts = [
        "2019-01-01 00:30:00",
        "2019-01-01 00:59:59",
        "2019-01-01 01:00:00",
        "2019-01-01 02:59:59",
        "2019-01-01 03:00:00",
        "2019-01-01 04:00:00",
        "2022-05-02 00:30:00",
        "2022-05-02 03:30:00",
    ]
    out = gap_impact({"train": pd.DataFrame({"dclr_ts": ts})}, gaps, 180, 60).set_index("gap_start")
    start = out.loc["2018-12-31"]
    assert start[
        ["n_nan_rows", "n_within_lag", "n_within_lag_plus_window", "n_at_risk_not_nan"]
    ].tolist() == [2, 4, 5, 3]
    day = out.loc["2022-05-01"]
    assert day[
        ["n_nan_rows", "n_within_lag", "n_within_lag_plus_window", "n_at_risk_not_nan"]
    ].tolist() == [1, 1, 2, 1]
    assert start["gap_end_exclusive"] == "2019-01-01"
