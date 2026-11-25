import os
import sys

import numpy as np
import pandas as pd
import pytest

from src.models.dynamic_features import activity_for_rows, open_dspt_for_rows
from src.stream.activity import LAYERS, ActivityIndex, dspt_status, gap_overlap, parse_gap_days

MIN = pd.Timedelta(minutes=1)
T0 = pd.Timestamp("2024-06-12 00:00:00")


def _random_events(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """무작위 합성 이벤트: 취소, 출동 역전, 180분 초과, 변환 불가, null 키를 섞는다."""
    rng = np.random.default_rng(seed)
    call = T0 + pd.to_timedelta(rng.integers(0, 3 * 24 * 3600, n), unit="s")
    lag = pd.to_timedelta(rng.integers(-1800, 14000, n), unit="s")
    dspt = pd.Series(call + lag).astype(str)
    dspt[rng.random(n) < 0.1] = None
    dspt[rng.random(n) < 0.02] = "0202-06-12 18:02:00"
    sgg = pd.Series(rng.choice(["가구", "나구", "다구"], n), dtype=object)
    center = pd.Series(rng.choice(["A", "B", "C", "D"], n), dtype=object)
    sgg[rng.random(n) < 0.03] = None
    center[rng.random(n) < 0.03] = None
    return pd.DataFrame(
        {"call_ts": pd.Series(call).astype(str), "dspt_ts": dspt, "sgg": sgg, "center_id": center}
    )


def _random_queries(events: pd.DataFrame, n: int = 300, seed: int = 1) -> pd.DataFrame:
    """이벤트 시각과 겹치는 시각을 일부 포함한 질의."""
    rng = np.random.default_rng(seed)
    pick = pd.to_datetime(events["call_ts"]).sample(n // 2, random_state=seed)
    rand = T0 + pd.to_timedelta(rng.integers(0, 3 * 24 * 3600, n - n // 2), unit="s")
    ts = pd.concat([pick, pd.Series(rand)], ignore_index=True)
    sgg = pd.Series(rng.choice(["가구", "나구", "다구", "없는구", None], n), dtype=object)
    center = pd.Series(rng.choice(["A", "B", "C", "D", "Z", None], n), dtype=object)
    return pd.DataFrame({"ts": ts, "sgg": sgg, "center_id": center})


def _naive_counts(events: pd.DataFrame, t: pd.Timestamp, sgg, center, lag_max: int = 180) -> list:
    """O(n)으로 규칙을 그대로 옮긴 기준 구현(D-020)."""
    call = pd.to_datetime(events["call_ts"], errors="coerce")
    dspt = pd.to_datetime(events["dspt_ts"], errors="coerce")
    lo = t - 60 * MIN
    in_call = (call >= lo) & (call < t)
    ok = dspt.notna() & ((dspt - call) >= pd.Timedelta(0)) & ((dspt - call) <= lag_max * MIN)
    in_dspt = ok & (dspt >= lo) & (dspt < t)
    sgg_hit = events["sgg"] == sgg if sgg is not None else pd.Series(False, index=events.index)
    cen_hit = (
        events["center_id"] == center
        if center is not None
        else pd.Series(False, index=events.index)
    )
    return [
        int(in_call.sum()),
        int((in_call & sgg_hit).sum()),
        int((in_dspt & sgg_hit).sum()),
        int((in_dspt & cen_hit).sum()),
    ]


def test_matches_index_at_and_naive_reference():
    ev = _random_events()
    qs = _random_queries(ev)
    idx = ActivityIndex.from_events(ev, gap_days=[])
    got = activity_for_rows(idx, qs["ts"], qs["sgg"], qs["center_id"])
    assert list(got.columns) == list(LAYERS)
    assert (got.dtypes == "float64").all()
    for i, row in qs.iterrows():
        sgg = row["sgg"] if row["sgg"] is not None else None
        center = row["center_id"] if row["center_id"] is not None else None
        one = idx.at(row["ts"], sgg, center)
        assert got.loc[i].tolist() == [one[k] for k in LAYERS]
        assert got.loc[i].tolist() == _naive_counts(ev, row["ts"], sgg, center)


def test_boundaries_same_second_future_and_cancel():
    t = pd.Timestamp("2024-06-12 18:30:00")
    rows = [
        (t - 60 * MIN, t - 58 * MIN, "가구", "A"),  # 경계 t-60 포함
        (t - 60 * MIN - pd.Timedelta(seconds=1), None, "가구", "A"),  # 창 밖 1초
        (t, t + 2 * MIN, "가구", "A"),  # 같은 초의 다른 신고는 제외
        (t + 5 * MIN, t + 6 * MIN, "가구", "A"),  # 미래
        (t - 10 * MIN, None, "가구", "B"),  # 취소: 신고 층에만
    ]
    ev = pd.DataFrame(rows, columns=["call_ts", "dspt_ts", "sgg", "center_id"])
    idx = ActivityIndex.from_events(ev, gap_days=[])
    got = activity_for_rows(idx, pd.Series([t]), pd.Series(["가구"]), pd.Series(["A"]))
    assert got.iloc[0].tolist() == [2, 2, 1, 1]


def test_no_future_leak():
    t = pd.Timestamp("2024-06-12 18:30:00")
    base = pd.DataFrame(
        [(t - 5 * MIN, t - 3 * MIN, "가구", "A")],
        columns=["call_ts", "dspt_ts", "sgg", "center_id"],
    )
    later = pd.DataFrame(
        [
            (t + MIN, t + 3 * MIN, "가구", "A"),
            (t + 5 * MIN, t - 10 * MIN, "가구", "A"),  # 출동이 신고보다 앞섬: 미래 신고의 정보
            (t + 9 * MIN, t + 10 * MIN, "나구", "B"),
        ],
        columns=base.columns,
    )
    args = (pd.Series([t]), pd.Series(["가구"]), pd.Series(["A"]))
    a = activity_for_rows(ActivityIndex.from_events(base, gap_days=[]), *args)
    b = activity_for_rows(
        ActivityIndex.from_events(pd.concat([base, later], ignore_index=True), gap_days=[]), *args
    )
    assert a.equals(b)


def test_dspt_rule_d020_lag_window_and_unparsable():
    t = pd.Timestamp("2024-06-12 18:30:00")
    c = t - 20 * MIN
    rows = [
        (c, c, "가구", "A"),  # 0분 포함
        (c, c + 180 * MIN, "가구", "A"),  # 180분 포함이지만 창 밖(c+180 > t)
        (c, c - MIN, "가구", "A"),  # 신고보다 앞섬 제외
        (c, c + 181 * MIN, "가구", "A"),  # 180분 초과 제외
        (c, "0202-06-12 18:02:00", "가구", "A"),  # 변환 불가 제외
    ]
    ev = pd.DataFrame(rows, columns=["call_ts", "dspt_ts", "sgg", "center_id"]).astype(
        {"call_ts": str}
    )
    ev["dspt_ts"] = ev["dspt_ts"].astype(str)
    status = dspt_status(ev["call_ts"], ev["dspt_ts"], 180).tolist()
    assert status == ["ok", "ok", "before_call", "over_lag", "unparsable"]
    idx = ActivityIndex.from_events(ev, gap_days=[])
    got = idx.at(t, "가구", "A")
    assert got["sgg_dspt_60"] == 1 and got["center_dspt_60"] == 1
    assert got["city_calls_60"] == 5  # 신고 층은 취소·이상 출동과 무관하게 그대로
    loose = ActivityIndex.from_events(ev, dspt_max_lag_min=10_000, gap_days=[])
    assert loose.at(t, "가구", "A")["sgg_dspt_60"] == 1  # c+180은 t 이후라 여전히 창 밖


def test_null_keys_count_zero():
    t = pd.Timestamp("2024-06-12 18:30:00")
    ev = pd.DataFrame(
        [
            (t - 10 * MIN, t - 9 * MIN, None, None),
            (t - 8 * MIN, t - 7 * MIN, "가구", "A"),
        ],
        columns=["call_ts", "dspt_ts", "sgg", "center_id"],
    )
    idx = ActivityIndex.from_events(ev, gap_days=[])
    got = activity_for_rows(
        idx, pd.Series([t]), pd.Series([None], dtype=object), pd.Series([None], dtype=object)
    )
    assert got.iloc[0].tolist() == [2, 0, 0, 0]


def test_gap_days_make_all_layers_nan():
    gaps = [{"start": "2022-02-01", "end": "2022-02-28"}, "2022-05-01"]
    ranges = parse_gap_days(gaps)
    assert len(ranges) == 2
    ev = pd.DataFrame(
        [(pd.Timestamp("2022-03-01 00:10"), None, "가구", "A")],
        columns=["call_ts", "dspt_ts", "sgg", "center_id"],
    )
    idx = ActivityIndex.from_events(ev, gap_days=gaps)
    ts = pd.Series(
        pd.to_datetime(
            [
                "2022-02-15 12:00:00",  # 누락일 안
                "2022-03-01 00:30:00",  # 창 [전날 23:30, 00:30)이 누락일 끝과 겹침
                "2022-03-01 01:00:00",  # 창 [00:00, 01:00) 겹치지 않음
                "2022-02-01 00:00:00",  # 창 [전날 23:00, 00:00)이 시작과 맞닿기만 함
                "2022-02-01 00:00:01",
                "2022-05-01 23:59:59",
            ]
        )
    )
    key = pd.Series(["가구"] * len(ts))
    got = activity_for_rows(idx, ts, key, pd.Series(["A"] * len(ts)))
    assert got.isna().all(axis=1).tolist() == [True, True, False, False, True, True]
    assert got.iloc[2]["city_calls_60"] == 1
    assert np.isnan(idx.at(ts[0], "가구", "A")["city_calls_60"])
    assert not np.isnan(idx.at(ts[2], "가구", "A")["city_calls_60"])
    assert gap_overlap(np.array([0]), np.array([1]), []).tolist() == [False]


def test_default_rules_follow_configs():
    from src.stream.activity import load_rules

    lag, gaps = load_rules()
    assert lag == 180
    assert len(gaps) == 5
    assert gaps[0] == parse_gap_days(["2018-12-31"])[0]


def test_partial_gap_hour_range_is_end_exclusive():
    gaps = parse_gap_days([{"start": "2021-08-10 17:00:00", "end": "2021-08-10 21:00:00"}])
    hour = 60 * 60 * 10**9
    ts = pd.to_datetime(
        ["2021-08-10 17:00:00", "2021-08-10 21:59:59", "2021-08-10 22:00:00", "2021-08-10 17:00:01"]
    )
    hi = ts.to_numpy(dtype="datetime64[ns]").astype("int64")
    hit = gap_overlap(hi - hour, hi, gaps)
    # t=17:00 창 [16:00,17:00)은 구간 시작과 맞닿기만 함, 21:59:59 창은 20:59:59부터라 겹침, 22:00은 안 겹침
    assert hit.tolist() == [False, True, False, True]


def test_data_start_boundary_uses_default_config():
    ev = pd.DataFrame(
        [(pd.Timestamp("2019-01-01 00:10"), None, "가구", "A")],
        columns=["call_ts", "dspt_ts", "sgg", "center_id"],
    )
    idx = ActivityIndex.from_events(ev)  # configs/data.yaml의 gap_days에 2018-12-31 포함
    ts = pd.Series(
        pd.to_datetime(["2019-01-01 00:30:00", "2019-01-01 00:59:59", "2019-01-01 01:00:00"])
    )
    got = activity_for_rows(idx, ts, pd.Series(["가구"] * 3), pd.Series(["A"] * 3))
    assert got.isna().all(axis=1).tolist() == [True, True, False]
    assert got.iloc[2]["city_calls_60"] == 1
    assert np.isnan(idx.at(ts[0], "가구", "A")["city_calls_60"])
    assert idx.at(ts[2], "가구", "A")["city_calls_60"] == 1


@pytest.mark.parametrize(
    ("ts", "is_nan"),
    [
        ("2022-01-31 23:59:59", False),  # 창이 시작 전에 끝남
        ("2022-02-01 00:00:00", False),  # 창 끝이 시작과 맞닿기만 함
        ("2022-02-01 00:00:01", True),
        ("2022-02-14 03:00:00", True),  # 다일 누락 한가운데
        ("2022-02-28 23:59:59", True),
        ("2022-03-01 00:00:00", True),  # 정확히 누락 종료 시각: 창 [전날 23:00, 00:00)
        ("2022-03-01 00:59:59", True),  # 창 [전날 23:59:59, 00:59:59)
        ("2022-03-01 01:00:00", False),  # 창 [00:00, 01:00)은 겹치지 않음
        ("2022-04-30 23:59:59", False),
        ("2022-05-01 00:00:00", False),  # 하루짜리 누락의 시작 경계
        ("2022-05-01 12:00:00", True),
        ("2022-05-02 00:59:59", True),
        ("2022-05-02 01:00:00", False),
    ],
)
def test_gap_boundaries_multi_day_and_exact_midnight(ts, is_nan):
    gaps = [{"start": "2022-02-01", "end": "2022-02-28"}, "2022-05-01"]
    ev = pd.DataFrame(
        [(pd.Timestamp("2022-03-01 00:10"), None, "가구", "A")],
        columns=["call_ts", "dspt_ts", "sgg", "center_id"],
    )
    idx = ActivityIndex.from_events(ev, gap_days=gaps)
    t = pd.Timestamp(ts)
    got = activity_for_rows(idx, pd.Series([t]), pd.Series(["가구"]), pd.Series(["A"]))
    assert bool(got.isna().all(axis=1).iloc[0]) is is_nan
    assert bool(np.isnan(idx.at(t, "가구", "A")["city_calls_60"])) is is_nan


def test_end_exclusive_guards_use_date_comparison():
    from src.benchmark.pandas_vs_spark import guard_max_year
    from src.pipeline.activity_spark import check_end_exclusive
    from src.stream.export_events import check_end_exclusive as export_guard

    for guard in (check_end_exclusive, export_guard):
        guard("2025-01-01", 2025)
        guard("2024-12-31", 2025)
        for bad in ("2025-06-30", "2025-01-02"):
            with pytest.raises(ValueError):
                guard(bad, 2025)
    guard_max_year(2024, 2025, "x")
    guard_max_year(None, 2025, "x")
    with pytest.raises(ValueError):
        guard_max_year(2025, 2025, "x")


def test_python_reference_matches_local_index_on_synthetic_self_check_data():
    from src.pipeline.activity_spark import fmt, reference_counts, restore_cbk_py, synthetic_data

    events, queries = synthetic_data()
    cfg = {"window_min": 60, "dspt_max_lag_min": 180, "cbk_max_hours": 12}
    want = reference_counts(events, queries, cfg)
    assert len(want) == len(queries)
    cbk = [restore_cbk_py(e["dspt_ts"], e["cbk_ymd"], e["cbk_tm"], 12.0) for e in events]
    df = pd.DataFrame(
        {
            "call_ts": [fmt(e["call_ts"]) for e in events],
            "dspt_ts": [fmt(e["dspt_ts"]) for e in events],
            "cbk_ts": [fmt(c) for c in cbk],
            "sgg": pd.Series([e["sgg"] for e in events], dtype=object),
            "center_id": pd.Series([e["center_id"] for e in events], dtype=object),
        }
    )
    idx = ActivityIndex.from_events(df, gap_days=[])
    qs = pd.DataFrame(queries)
    got = activity_for_rows(
        idx,
        qs["t"],
        pd.Series(qs["sgg"], dtype=object),
        pd.Series(qs["center_id"], dtype=object),
    )
    opened = open_dspt_for_rows(idx, qs["t"], pd.Series(qs["center_id"], dtype=object))
    for cid, row, n_open in zip(qs["call_id"], got.itertuples(index=False), opened, strict=True):
        assert (*row, n_open) == tuple(float(v) for v in want[cid])
    assert want["qnull"][1:] == (0, 0, 0, 0)
    qmid = [q for q in queries if q["call_id"] == "qmid"]
    hand = [e for e in events if e["call_id"].startswith("h")]
    assert reference_counts(hand, qmid, cfg)["qmid"][:4] == (4, 4, 3, 3)  # 손으로 만든 경계 사례
    assert want["qopen"][4] == want["self1"][4] == 4  # 센터 O: 진행 중 4건, 자기 기록 제외


def test_spark_matches_batch():
    pytest.importorskip("pyspark")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    from src.pipeline.activity_spark import compute_activity

    ev = _random_events(300)
    qs = _random_queries(ev, 120)
    spark = (
        SparkSession.builder.master("local[1]")
        .config("spark.sql.session.timeZone", "Asia/Seoul")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    events = (
        spark.createDataFrame(ev)
        .withColumn("call_ts", F.to_timestamp("call_ts"))
        .withColumn("dspt_ts", F.to_timestamp("dspt_ts"))
    )
    queries = pd.DataFrame(
        {
            "call_id": [str(i) for i in range(len(qs))],
            "dclr_str": qs["ts"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "t_sec": qs["ts"].map(lambda x: int(x.tz_localize("Asia/Seoul").timestamp())),
            "sgg": qs["sgg"],
            "center_id": qs["center_id"],
        }
    )
    cfg = {"window_min": 60, "dspt_max_lag_min": 180}
    out = compute_activity(events, spark.createDataFrame(queries), cfg).toPandas()
    assert len(out) == len(qs)
    out = out.set_index(out["call_id"].astype(int)).sort_index()
    raw = activity_for_rows(
        ActivityIndex.from_events(ev, gap_days=[]), qs["ts"], qs["sgg"], qs["center_id"]
    )
    np.testing.assert_array_equal(out[list(LAYERS)].to_numpy(), raw.to_numpy())
    gap = {"start": "2024-06-13", "end": "2024-06-13"}
    masked = activity_for_rows(
        ActivityIndex.from_events(ev, gap_days=[gap]), qs["ts"], qs["sgg"], qs["center_id"]
    )
    hi = qs["ts"].to_numpy(dtype="datetime64[ns]").astype("int64")
    hit = gap_overlap(hi - 60 * 60 * 10**9, hi, parse_gap_days([gap]))
    assert hit.any() and masked.isna().any(axis=None)
    spark_masked = out[list(LAYERS)].copy()
    spark_masked.loc[hit, list(LAYERS)] = np.nan
    np.testing.assert_array_equal(spark_masked.to_numpy(), masked.to_numpy())


def test_spark_self_check_passes_on_local_spark():
    pytest.importorskip("pyspark")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession

    from src.pipeline.activity_spark import self_check

    spark = (
        SparkSession.builder.master("local[1]").config("spark.ui.enabled", "false").getOrCreate()
    )
    cfg = {
        "activity_spark": {
            "session_timezone": "Asia/Seoul",
            "window_min": 60,
            "dspt_max_lag_min": 180,
            "cbk_max_hours": 12,
            "source_path": "/nonexistent/a",
            "cohort_path": "/nonexistent/b",
            "source_cols": {},
        }
    }
    assert self_check(spark, cfg) is True
