import os
import sys

import numpy as np
import pandas as pd
import pytest

from src.benchmark.pandas_vs_spark import check, run_activity_pandas, run_engine
from src.models.dynamic_features import activity_for_rows
from src.stream.activity import LAYERS, ActivityIndex


def _inputs(tmp_path) -> dict:
    rng = np.random.default_rng(3)
    n = 200
    t0 = pd.Timestamp("2024-06-12")
    call = t0 + pd.to_timedelta(rng.integers(0, 2 * 86400, n), unit="s")
    lag = pd.to_timedelta(rng.integers(-600, 12000, n), unit="s")
    fmt = "%Y-%m-%d %H:%M:%S"
    dspt = pd.Series((call + lag).strftime(fmt))
    dspt[rng.random(n) < 0.1] = None
    ev = pd.DataFrame(
        {
            "call_ts": call.strftime(fmt),
            "dspt_ts": dspt,
            "sgg": rng.choice(["가구", "나구"], n),
            "center_id": rng.choice(["A", "B", "C"], n),
        }
    )
    ev.to_parquet(tmp_path / "events.parquet")
    q = ev.sample(80, random_state=1).reset_index(drop=True)
    q = pd.DataFrame(
        {
            "call_id": [f"q{i}" for i in range(len(q))],
            "dclr_str": q["call_ts"],
            "sgg": q["sgg"],
            "center_id": q["center_id"],
        }
    )
    q.to_parquet(tmp_path / "queries.parquet")
    speed = pd.DataFrame(
        {
            "sgg": rng.choice(["가구", "나구"], 300),
            "date": pd.to_datetime("2024-06-01")
            + pd.to_timedelta(rng.integers(0, 3, 300), unit="D"),
            "hour": rng.integers(1, 25, 300),
            "speed_kmh": rng.uniform(10, 40, 300),
        }
    )
    speed["date"] = speed["date"].dt.date
    speed.loc[rng.random(300) < 0.1, "speed_kmh"] = np.nan
    speed.to_parquet(tmp_path / "speed.parquet")
    return {
        "activity": {
            "events_path": str(tmp_path / "events.parquet"),
            "queries_path": str(tmp_path / "queries.parquet"),
            "spark_script": "src/pipeline/activity_spark.py",
        },
        "speed_hist": {
            "input_path": str(tmp_path / "speed.parquet"),
            "columns": {"sgg": "sgg", "date": "date", "hour": "hour", "speed_kmh": "speed_kmh"},
        },
        "window_min": 60,
        "dspt_max_lag_min": 180,
        "test_year": 2025,
        "repeats": 2,
        "results_csv": str(tmp_path / "out" / "benchmark.csv"),
        "out_dir": str(tmp_path / "out"),
        "cores": 1,
        "mem_gb": 1,
        "spark_conf": "local[1]",
        "notes": {},
    }


def test_pandas_and_spark_outputs_match(tmp_path):
    pytest.importorskip("pyspark")
    if sys.platform == "win32":
        pytest.skip("Windows에서는 winutils 없이 Spark 쓰기를 못 한다")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    cfg = {"benchmark": _inputs(tmp_path)}
    for engine in ("pandas", "spark"):
        run_engine(cfg, engine, ["activity", "speed_hist"])
    check(cfg)
    df = pd.read_csv(cfg["benchmark"]["results_csv"], dtype=str)
    assert len(df) == 4
    assert (df["outputs_equal"] == "True").all()
    act = df[df["task"] == "activity"]
    assert (act["rows_in"] == "80").all() and (act["rows_out"] == "80").all()


def test_pandas_benchmark_is_raw_counts_without_gap_mask(tmp_path):
    b = _inputs(tmp_path)
    out = tmp_path / "act.parquet"
    assert run_activity_pandas(b, str(out)) == (80, 80)
    got = pd.read_parquet(out)
    ev = pd.read_parquet(b["activity"]["events_path"])
    q = pd.read_parquet(b["activity"]["queries_path"])
    want = activity_for_rows(
        ActivityIndex.from_events(ev, gap_days=[]),
        pd.to_datetime(q["dclr_str"]),
        q["sgg"],
        q["center_id"],
    )
    assert not got[list(LAYERS)].isna().any(axis=None)
    np.testing.assert_array_equal(got[list(LAYERS)].to_numpy(), want.to_numpy())


def test_benchmark_rejects_test_year_input(tmp_path):
    b = _inputs(tmp_path)
    ev = pd.read_parquet(b["activity"]["events_path"])
    late = ev.iloc[[0]].assign(call_ts="2025-01-02 10:00:00")
    pd.concat([ev, late], ignore_index=True).to_parquet(b["activity"]["events_path"])
    with pytest.raises(ValueError, match="시험 연도"):
        run_activity_pandas(b, str(tmp_path / "act.parquet"))
