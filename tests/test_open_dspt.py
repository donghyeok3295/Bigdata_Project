import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.api.activity_source import ActivitySource, TypicalActivity, build_typical_activity
from src.models.dynamic_features import (
    GU_OPEN_COL,
    NEW_COLUMNS,
    add_dynamic_features,
    gu_open_for_rows,
    open_dspt_for_rows,
)
from src.pipeline import activity_spark as spark_mod
from src.stream import export_events as export_mod
from src.stream.activity import OPEN_COL, ActivityIndex

M = pd.Timedelta(minutes=1)
S = pd.Timedelta(seconds=1)
H = pd.Timedelta(hours=1)
T = pd.Timestamp("2024-06-12 18:30:00")


def _ev(rows: list[tuple]) -> pd.DataFrame:
    """(call, dspt, cbk, center) 목록을 이벤트 표로. 문자열 시각(서버 파일 형식)."""

    def s(x):
        return None if x is None else str(pd.Timestamp(x))

    return pd.DataFrame(
        {
            "call_ts": [s(r[0]) for r in rows],
            "dspt_ts": [s(r[1]) for r in rows],
            "cbk_ts": [s(r[2]) for r in rows],
            "sgg": "가구",
            "center_id": [r[3] for r in rows],
        }
    )


def _open(rows: list[tuple], t: pd.Timestamp = T, center: str = "A", gaps=()) -> float:
    idx = ActivityIndex.from_events(_ev(rows), gap_days=list(gaps))
    return idx.at(t, "가구", center)[OPEN_COL]


# ---------- 복원 규칙 ----------
RESTORE_CASES = [
    # (dspt, cbk_ymd, cbk_tm, 기대)
    (datetime(2024, 6, 12, 10, 0, 0), "20240612", "103000", datetime(2024, 6, 12, 10, 30, 0)),
    (datetime(2024, 6, 12, 10, 0, 0), None, "103000", datetime(2024, 6, 12, 10, 30, 0)),
    (
        datetime(2024, 6, 12, 10, 0, 0),
        None,
        "1030",
        None,
    ),  # "001030"은 다음 날 00:10:30, 12시간 초과
    (datetime(2024, 6, 12, 23, 30, 0), None, "1500", datetime(2024, 6, 13, 0, 15, 0)),  # 자정 넘김
    (datetime(2024, 6, 12, 23, 30, 0), "20240613", "1500", datetime(2024, 6, 13, 0, 15, 0)),
    (datetime(2024, 6, 12, 10, 0, 0), "20240612", "220001", None),  # 12시간 + 1초
    (datetime(2024, 6, 12, 10, 0, 0), "20240612", "220000", datetime(2024, 6, 12, 22, 0, 0)),
    (datetime(2024, 6, 12, 10, 0, 0), "20240612", "215959", datetime(2024, 6, 12, 21, 59, 59)),
    (datetime(2024, 6, 12, 10, 0, 0), "20240612", "100000", None),  # 같은 시각
    (datetime(2024, 6, 12, 10, 0, 0), "20240612", "095959", None),  # 앞섬
    (datetime(2024, 6, 12, 10, 0, 0), None, None, None),
    (None, "20240612", "103000", None),
    (datetime(2024, 6, 12, 10, 0, 0), "99999999", "103000", None),  # 변환 불가
]


@pytest.mark.parametrize("fn", [export_mod.restore_cbk_py, spark_mod.restore_cbk_py])
@pytest.mark.parametrize(("dspt", "ymd", "tm", "want"), RESTORE_CASES)
def test_restore_cbk_rules(fn, dspt, ymd, tm, want):
    assert fn(dspt, ymd, tm, 12.0) == want


def test_restore_cbk_two_scripts_agree_on_random_inputs():
    rng = np.random.default_rng(3)
    base = datetime(2022, 3, 1, 12, 0, 0)
    for _ in range(500):
        dspt = base + timedelta(seconds=int(rng.integers(0, 10 * 86400)))
        cbk = dspt + timedelta(seconds=int(rng.integers(-3600, 16 * 3600)))
        ymd = cbk.strftime("%Y%m%d") if rng.random() < 0.5 else None
        tm = str(int(cbk.strftime("%H%M%S")))
        a = export_mod.restore_cbk_py(dspt, ymd, tm, 12.0)
        assert a == spark_mod.restore_cbk_py(dspt, ymd, tm, 12.0)
        if a is not None:
            assert 0 < (a - dspt).total_seconds() <= 12 * 3600


def test_restore_matches_return_check_rule_in_text():
    """return_check.py의 복원식(없으면 출동일 + cbk_tm, 앞서면 다음 날)과 같은 규칙을 쓴다는 것을 소스로 확인."""
    src = Path("src/pipeline/return_check.py").read_text(encoding="utf-8")
    assert 'raw < dspt), raw + F.expr("INTERVAL 1 DAY")' in src
    for mod in (export_mod, spark_mod):
        text = Path(mod.__file__).read_text(encoding="utf-8")
        assert 'raw < dspt), raw + F.expr("INTERVAL 1 DAY")' in text
        assert 'F.lpad(tm.cast("string"), 6, "0")' in text


# ---------- 파티션 가지치기 ----------
@pytest.mark.parametrize("mod", [export_mod, spark_mod])
def test_last_partition_year_never_reaches_test_year_unless_asked(mod):
    assert mod.last_partition_year("2025-01-01") == 2024  # 시험 연도 파티션은 읽지 않는다
    assert mod.last_partition_year("2024-12-31") == 2024
    assert mod.last_partition_year("2026-01-01") == 2025  # 동결 후 별도 설정으로만
    assert mod.last_partition_year("2025-01-02") == 2025


def test_server_configs_prune_before_test_year_and_carry_cbk_columns():
    for name in ("events_full", "activity_spark"):
        cfg = yaml.safe_load(Path(f"configs/server/{name}.yaml").read_text(encoding="utf-8"))
        sec = cfg.get("export_events") or cfg["activity_spark"]
        assert {"cbk_ymd", "cbk_tm", "call_id"} <= set(sec["source_cols"])
        assert sec["cbk_max_hours"] == 12
        assert export_mod.last_partition_year(sec["end_exclusive"]) < sec["test_year"]


# ---------- open_dspt 경계 ----------
def test_boundaries_in_progress_equal_and_inside():
    rows = [
        (T - 20 * M, T - 10 * M, T + 10 * M, "A"),  # 진행 중: 포함
        (T - 5 * M, T, T + 5 * M, "A"),  # dspt = t: 제외
        (T - 40 * M, T - 30 * M, T, "A"),  # cbk = t: 제외
        (T - 3 * M, T - S, T + S, "A"),  # 1초 차이로 포함
        (T - 90 * M, T - 80 * M, T - 70 * M, "A"),  # 이미 복귀
        (T - 20 * M, T - 10 * M, T + 10 * M, "B"),  # 다른 센터
    ]
    assert _open(rows) == 2
    assert _open(rows, center="B") == 1
    assert _open(rows, center="Z") == 0
    assert _open(rows, t=T - 10 * M) == 1  # 시각을 바꾸면 값이 바뀐다


def test_self_record_never_counts_itself():
    own = (T, T + 3 * M, T + 20 * M, "A")  # 신고 t, 출동은 그 뒤
    other = (T - 30 * M, T - 20 * M, T + 30 * M, "A")
    assert _open([own, other]) == 1
    assert _open([own]) == 0
    # 출동이 신고와 같은 초여도 dspt < t가 아니라 자기 자신은 빠진다
    same = (T, T, T + 20 * M, "A")
    assert _open([same]) == 0
    # 자기 기록이 신고보다 앞서는 이상 기록이면 유효하지 않아 세지 않는다
    bad = (T, T - 10 * M, T + 20 * M, "A")
    assert _open([bad]) == 0


def test_invalid_records_are_not_counted():
    rows = [
        (T - 40 * M, T - 30 * M, None, "A"),  # 복원 실패(cbk null)
        (T - 10 * M, T - 20 * M, T + 20 * M, "A"),  # 출동이 신고보다 앞섬
        (T - 4 * H, T - 3 * H + S * 0, T + 1 * H, "A"),  # 출동 180분 경계 포함, 유효
        (T - 4 * H - S, T - 30 * M, T + 1 * H, "A"),  # 출동 180분 초과(신고 대비)
        (T - 12 * H, T - 11 * H, T + 2 * H, "A"),  # 복귀-출동 13시간: 로컬 방어 검사로 제외
        (T - 40 * M, T - 30 * M, T - 31 * M, "A"),  # 복귀가 출동보다 앞섬
        (T - 40 * M, T - 30 * M, T + 10 * M, None),  # 센터 키 null
    ]
    assert _open(rows) == 1
    assert _open(rows, center=None) == 0  # 키 null 질의는 0


def test_exactly_twelve_hours_allowed_one_second_more_is_not():
    ok = (T - 11 * H - 5 * M, T - 11 * H, T + 1 * H, "A")
    too_long = (T - 11 * H - 5 * M, T - 11 * H, T + 1 * H + S, "A")
    assert _open([ok]) == 1
    assert _open([too_long]) == 0


# ---------- 누락 구간 ----------
def test_gap_window_is_twelve_hours_before_t():
    rows = [(T - 20 * M, T - 10 * M, T + 10 * M, "A")]
    day = "2024-06-12"
    idx = ActivityIndex.from_events(
        _ev(rows), gap_days=[{"start": f"{day} 05:00:00", "end": f"{day} 06:00:00"}]
    )
    inside = idx.at(pd.Timestamp(f"{day} 16:59:59"), "가구", "A")  # 창 [04:59:59, 16:59:59)와 겹침
    edge = idx.at(
        pd.Timestamp(f"{day} 18:00:00"), "가구", "A"
    )  # 창 [06:00, 18:00): 끝(제외)과 맞닿음
    assert np.isnan(inside[OPEN_COL]) and not np.isnan(
        inside["city_calls_60"]
    )  # 4층은 60분 창만 본다
    assert not np.isnan(edge[OPEN_COL])
    lo = idx.at(pd.Timestamp(f"{day} 17:59:59"), "가구", "A")
    assert np.isnan(lo[OPEN_COL])


def test_default_gap_marks_start_boundary_rows_nan():
    rows = [
        (
            pd.Timestamp("2019-01-01 01:00"),
            pd.Timestamp("2019-01-01 01:05"),
            pd.Timestamp("2019-01-01 01:30"),
            "A",
        )
    ]
    idx = ActivityIndex.from_events(_ev(rows))  # configs의 gap_days(2018-12-31 포함)
    assert np.isnan(idx.at(pd.Timestamp("2019-01-01 11:59:59"), "가구", "A")[OPEN_COL])
    assert idx.at(pd.Timestamp("2019-01-01 12:00:00"), "가구", "A")[OPEN_COL] == 0
    assert np.isnan(idx.at(pd.Timestamp("2019-01-01 01:10:00"), "가구", "A")[OPEN_COL])


# ---------- 구현 간 일치(at, 배치, 단순 O(n^2)) ----------
def _random_events(n: int = 300, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2024-06-12")
    call = t0 + pd.to_timedelta(rng.integers(0, 3 * 86400, n), unit="s")
    dspt = call + pd.to_timedelta(rng.integers(-1200, 14000, n), unit="s")
    cbk = dspt + pd.to_timedelta(rng.integers(-600, 15 * 3600, n), unit="s")
    df = pd.DataFrame(
        {
            "call_ts": call.astype(str),
            "dspt_ts": dspt.astype(str),
            "cbk_ts": cbk.astype(str),
            "sgg": rng.choice(["가구", "나구"], n),
            "center_id": pd.Series(rng.choice(["A", "B", "C", None], n), dtype=object),
        }
    )
    df.loc[rng.random(n) < 0.1, "cbk_ts"] = None
    df.loc[rng.random(n) < 0.1, "dspt_ts"] = None
    return df


def _naive_open(ev: pd.DataFrame, t: pd.Timestamp, center) -> int:
    n = 0
    if center is None:
        return 0
    for r in ev.itertuples():
        if r.center_id != center or r.dspt_ts is None or r.cbk_ts is None:
            continue
        call, d, c = pd.Timestamp(r.call_ts), pd.Timestamp(r.dspt_ts), pd.Timestamp(r.cbk_ts)
        valid = pd.Timedelta(0) <= d - call <= 180 * M and pd.Timedelta(0) < (c - d) <= 12 * H
        n += bool(valid and d < t < c)
    return n


def test_at_batch_and_naive_agree_on_random_data():
    ev = _random_events()
    idx = ActivityIndex.from_events(ev, gap_days=[])
    rng = np.random.default_rng(9)
    base = pd.Timestamp("2024-06-12")
    ts = pd.Series(base + pd.to_timedelta(rng.integers(0, 3 * 86400, 400), unit="s"))
    ts = pd.concat(
        [ts, pd.to_datetime(ev["call_ts"]).sample(100, random_state=1)], ignore_index=True
    )
    centers = pd.Series(rng.choice(["A", "B", "C", "Z", None], len(ts)), dtype=object)
    batch = open_dspt_for_rows(idx, ts, centers)
    for t, c, b in zip(ts, centers, batch, strict=True):
        want = _naive_open(ev, t, c)
        assert b == want
        assert idx.at(t, "가구", c)[OPEN_COL] == want


def test_batch_gap_mask_matches_at():
    ev = _random_events()
    gaps = [{"start": "2024-06-13 06:00:00", "end": "2024-06-13 07:00:00"}]
    idx = ActivityIndex.from_events(ev, gap_days=gaps)
    ts = pd.Series(pd.date_range("2024-06-13 00:00", "2024-06-14 12:00", freq="37min"))
    centers = pd.Series(["A"] * len(ts), dtype=object)
    batch = open_dspt_for_rows(idx, ts, centers)
    assert batch.isna().any() and batch.notna().any()
    for t, b in zip(ts, batch, strict=True):
        got = idx.at(t, "가구", "A")[OPEN_COL]
        assert (np.isnan(got) and np.isnan(b)) or got == b


def test_future_events_do_not_change_past_values():
    ev = _random_events()
    ts = pd.Series(pd.date_range("2024-06-12 06:00", "2024-06-14 12:00", freq="53min"))
    centers = pd.Series(["A", "B", "C"] * (len(ts) // 3 + 1), dtype=object)[: len(ts)]
    before = open_dspt_for_rows(ActivityIndex.from_events(ev, gap_days=[]), ts, centers)
    cutoff = ts.max()
    future = pd.DataFrame(
        {
            "call_ts": [str(cutoff + 1 * M)] * 3,
            "dspt_ts": [str(cutoff + 2 * M)] * 3,
            "cbk_ts": [str(cutoff + 30 * M)] * 3,
            "sgg": "가구",
            "center_id": ["A", "B", "C"],
        }
    )
    after = open_dspt_for_rows(
        ActivityIndex.from_events(pd.concat([ev, future], ignore_index=True), gap_days=[]),
        ts,
        centers,
    )
    pd.testing.assert_series_equal(before, after)


def test_null_center_key_is_zero_and_no_cbk_is_nan_with_warning(caplog):
    ev = _random_events()
    idx = ActivityIndex.from_events(ev, gap_days=[])
    assert open_dspt_for_rows(idx, pd.Series([T]), pd.Series([None], dtype=object)).iloc[0] == 0
    with caplog.at_level(logging.WARNING):
        old = ActivityIndex.from_events(ev.drop(columns="cbk_ts"), gap_days=[])
    assert any("cbk_ts 없음" in r.message for r in caplog.records)
    got = old.at(T, "가구", "A")
    assert np.isnan(got[OPEN_COL]) and got["city_calls_60"] >= 0
    assert open_dspt_for_rows(old, pd.Series([T]), pd.Series(["A"], dtype=object)).isna().all()


def test_add_dynamic_features_appends_open_column_last():
    from tests.test_dynamic_features import DATA_CFG, FEAT_CFG, _base, _sources

    base = _base()
    src = _sources()
    src["events"] = src["events"].assign(cbk_ts=["2024-07-01 17:50:00", None])
    out = add_dynamic_features(base, src, DATA_CFG, FEAT_CFG)
    assert list(out.columns) == list(base.columns) + NEW_COLUMNS
    assert NEW_COLUMNS[-1] == OPEN_COL
    assert out[OPEN_COL].dtype == "float64"
    ts = pd.to_datetime(base["dclr_ts"])
    ref = [
        1.0 if pd.Timestamp("2024-07-01 17:42") < t < pd.Timestamp("2024-07-01 17:50") else 0.0
        for t in ts
    ]
    got = out[OPEN_COL].fillna(-1).tolist()
    for g, r, t in zip(got, ref, ts, strict=True):
        if g != -1:  # 2024-07-01 근처에는 누락 구간이 없다
            assert g == r, t


# ---------- self-check 합성 사례(순수 파이썬 기준) ----------
def test_spark_self_check_reference_hand_cases():
    events, queries = spark_mod.synthetic_data()
    cfg = {"window_min": 60, "dspt_max_lag_min": 180, "cbk_max_hours": 12}
    want = spark_mod.reference_counts(events, queries, cfg)
    assert want["qopen"][4] == 4 and want["self1"][4] == 4
    ids = {e["call_id"] for e in events if e["center_id"] == "O"}
    assert {"o_in", "o_dspt_eq_t", "o_cbk_eq_t", "o_1s", "o_fail_12h", "o_ok_12h"} <= ids
    # 자기 기록을 call_id로 빼지 않으면 달라지는 경우가 없다: 구조적으로 이미 빠진다
    no_self = [q if q["call_id"] != "self1" else {**q, "call_id": "other"} for q in queries]
    assert spark_mod.reference_counts(events, no_self, cfg)["other"][4] == 4


# ---------- 시스템: 재생 / 평소값 / 요청 입력 ----------
def test_activity_source_returns_open_value_and_warns_without_cbk(tmp_path):
    ev = _ev([(T - 20 * M, T - 10 * M, T + 10 * M, "A")])
    src = ActivitySource(ActivityIndex.from_events(ev, gap_days=[]))
    got, warn = src.at(T, "가구", "A")
    assert got[OPEN_COL] == 1 and not warn
    old = ActivitySource(ActivityIndex.from_events(ev.drop(columns="cbk_ts"), gap_days=[]))
    got, warn = old.at(T, "가구", "A")
    assert (
        got[OPEN_COL] is None
        and got["city_calls_60"] == 1
        and any("복귀 시각 없음" in w for w in warn)
    )
    none, warn = ActivitySource(None).at(T, "가구", "A")
    assert none[OPEN_COL] is None and warn


def test_typical_activity_includes_open_layer(tmp_path):
    days = pd.to_datetime(["2022-03-07"] * 4).date
    df = pd.DataFrame(
        {
            "date": days,
            "hour": [9] * 4,
            "sgg": ["가구"] * 4,
            "center_id": ["A", "A", "B", "B"],
            "city_calls_60": [1.0] * 4,
            "sgg_calls_60": [1.0] * 4,
            "sgg_dspt_60": [1.0] * 4,
            "center_dspt_60": [0.0] * 4,
            OPEN_COL: [0.0, 2.0, 1.0, 1.0],
        }
    )
    src = tmp_path / "train.parquet"
    df.to_parquet(src)
    out = tmp_path / "typical.parquet"
    build_typical_activity(str(src), set(), str(out))
    typ = TypicalActivity.from_file(str(out), set())
    mon = pd.Timestamp("2026-11-23 09:10")
    assert typ.at(mon, "가구", "A")[0][OPEN_COL] == 1.0  # A (0, 2) 중앙값
    assert typ.at(mon, "가구", "B")[0][OPEN_COL] == 1.0
    assert typ.at(mon, "가구", "Z")[0][OPEN_COL] == 1.0  # 전체 중앙값(0, 2, 1, 1)
    # 열이 없는 옛 학습 분할이면 open 값은 None이고 나머지는 그대로
    df.drop(columns=OPEN_COL).to_parquet(src)
    build_typical_activity(str(src), set(), str(out))
    got, _ = TypicalActivity.from_file(str(out), set()).at(mon, "가구", "A")
    assert got[OPEN_COL] is None and got["city_calls_60"] == 1.0


def test_gu_open_counts_all_centers_in_report_gu():
    rows = [
        (T - 30 * M, T - 28 * M, T + 10 * M, "A"),  # 가구 A, 진행 중
        (T - 50 * M, T - 45 * M, T + 1 * M, "B"),  # 가구 B, 진행 중
        (T - 90 * M, T - 88 * M, T - 5 * M, "B"),  # 이미 복귀
        (T - 20 * M, T - 18 * M, T + 30 * M, "C"),  # 나구 C
        (T - 20 * M, T - 18 * M, T + 30 * M, "Z"),  # 소재 구 모름 -> 세지 않음
        (T, T + 1 * M, T + 40 * M, "A"),  # t 이후 출동 -> 세지 않음(자기 기록 포함)
    ]
    idx = ActivityIndex.from_events(_ev(rows), gap_days=[])
    center_sgg = {"A": "가구", "B": "가구", "C": "나구"}
    ts = pd.Series([T, T, T, T + 2 * M])
    sgg = pd.Series(["가구", "나구", "다구", "가구"])
    got = gu_open_for_rows(idx, ts, sgg, center_sgg)
    assert got.tolist() == [2.0, 1.0, 0.0, 2.0]
    one = open_dspt_for_rows(idx, ts.iloc[:1], pd.Series(["A"]))
    assert one.iloc[0] == 1.0  # 센터 층은 A만


def test_gu_open_excludes_dspt_or_cbk_equal_t():
    rows = [
        (T - 10 * M, T, T + 30 * M, "A"),  # dspt == t -> 세지 않음
        (T - 40 * M, T - 35 * M, T, "A"),  # cbk == t -> 세지 않음
        (T - 40 * M, T - 35 * M, T + 1 * M, "A"),  # dspt < t < cbk
    ]
    idx = ActivityIndex.from_events(_ev(rows), gap_days=[])
    got = gu_open_for_rows(idx, pd.Series([T]), pd.Series(["가구"]), {"A": "가구"})
    assert got.tolist() == [1.0]


def test_gu_open_nan_on_gap_and_v3_column_last():
    rows = [(T - 30 * M, T - 28 * M, T + 10 * M, "A")]
    gap = (T - 3 * H, T - 2 * H)
    idx = ActivityIndex.from_events(
        _ev(rows), gap_days=[{"start": str(gap[0]), "end": str(gap[1])}]
    )
    got = gu_open_for_rows(
        idx, pd.Series([T, T + 13 * H]), pd.Series(["가구", "가구"]), {"A": "가구"}
    )
    assert np.isnan(got.iloc[0]) and got.iloc[1] == 0.0
    from tests.test_dynamic_features import DATA_CFG, FEAT_CFG, _base, _sources

    base = _base()
    src = _sources()
    src["events"] = src["events"].assign(cbk_ts=["2024-07-01 17:50:00", None])
    assert (
        list(add_dynamic_features(base, src, DATA_CFG, FEAT_CFG).columns)
        == list(base.columns) + NEW_COLUMNS
    )
    src["center_sgg"] = {"A": "가구"}
    out = add_dynamic_features(base, src, DATA_CFG, FEAT_CFG)
    assert list(out.columns) == list(base.columns) + NEW_COLUMNS + [GU_OPEN_COL]
