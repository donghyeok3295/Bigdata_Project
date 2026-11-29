from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from src.pipeline import activity_spark as spark_mod
from src.stream import replay_stream as rs

ROOT = Path(__file__).resolve().parents[1]
M, S, H = timedelta(minutes=1), timedelta(seconds=1), timedelta(hours=1)
START = datetime(2024, 6, 10, 0, 0, 0)
T = datetime(2024, 6, 10, 12, 0, 0)


def make_cfg(chunk_min: float = 30, cbk_hours: float = 12) -> dict:
    return {
        "start": "2024-06-10 00:00:00",
        "end_exclusive": "2024-06-11 00:00:00",
        "session_timezone": "Asia/Seoul",
        "window_min": 60,
        "dspt_max_lag_min": 180,
        "cbk_max_hours": cbk_hours,
        "chunk_minutes": chunk_min,
    }


def ev(cid, call, dspt=None, cbk=None, sgg="가구", center="A") -> dict:
    return {
        "call_id": cid,
        "call_ts": call,
        "dspt_ts": dspt,
        "cbk_ts": cbk,
        "sgg": sgg,
        "center_id": center,
    }


def q(cid, t, sgg="가구", center="A") -> dict:
    return {"call_id": cid, "call_ts": t, "sgg": sgg, "center_id": center}


def run_sim(events, queries, cfg, trim=True):
    rows, _ = rs.build_stream_rows(events, queries, cfg)
    return rs.simulate(rs.split_chunks(rows), cfg, trim=trim)


# ---------- 1. activity_spark 기준과 일치 ----------
@pytest.mark.parametrize("chunk_min", [1, 7, 60])
def test_simulate_matches_activity_spark_reference(chunk_min):
    events, queries = spark_mod.synthetic_data()
    cfg = {
        **make_cfg(chunk_min),
        "start": "2022-02-28 00:00:00",
        "end_exclusive": "2022-03-06 00:00:00",
    }
    norm = [
        {
            **e,
            "cbk_ts": spark_mod.restore_cbk_py(e["dspt_ts"], e["cbk_ymd"], e["cbk_tm"], 12.0),
        }
        for e in events
    ]
    norm_q = [{**x, "call_ts": x["t"]} for x in queries]
    want = spark_mod.reference_counts(events, queries, cfg)
    got = run_sim(norm, norm_q, cfg)
    assert set(got) == set(want)
    assert [got[k] for k in want] == [tuple(want[k]) for k in want]


def test_synthetic_events_stream_matches_reference_for_all_chunk_sizes():
    for chunk_min in (1, 7, 60):
        cfg = {**make_cfg(chunk_min), "start": rs.SYNTH_START, "end_exclusive": rs.SYNTH_END}
        events, queries = rs.synthetic_events(42, rs.chunk_sec(cfg))
        got = run_sim(events, queries, cfg)
        want = rs.reference_counts(events, [x for x in queries if x["call_id"] in got], cfg)
        assert got == want
        assert got["qopen"][4] == 3 and got["self1"][4] == 3
        assert len(got) > 150


# ---------- 2. 손 사례 ----------
def test_hand_cases_boundaries():
    events = [
        ev("a_start", T - 60 * M),  # 창 시작 포함
        ev("a_out", T - 60 * M - S),  # 60분+1초 제외
        ev("a_same", T),  # 같은 초 제외
        ev("a_in", T - S),
        ev("d_zero", T - 5 * M, T - 5 * M),  # 출동 0분 포함
        ev("d_180", T - 190 * M, T - 10 * M),  # 출동 180분 포함
        ev("d_181", T - 191 * M, T - 10 * M),  # 181분 제외
        ev("d_before", T - 10 * M, T - 11 * M),  # 출동이 신고보다 앞서 제외
        ev("d_eq_t", T - 5 * M, T),  # dspt = t 제외
        ev("o_cbk_eq_t", T - 40 * M, T - 30 * M, T),  # cbk = t는 복귀: 열린 기록 아님
        ev("o_in", T - 40 * M, T - 30 * M, T + S),  # 진행 중
        ev("null_keys", T - 5 * M, T - 4 * M, T + M, sgg=None, center=None),
    ]
    queries = [q("q", T), q("q_null", T, sgg=None, center=None)]
    cfg = make_cfg()
    got = run_sim(events, queries, cfg)
    assert got == rs.reference_counts(events, queries, cfg)
    want_city = sum(1 for e in events if T - 60 * M <= e["call_ts"] < T)
    assert got["q"][0] == want_city
    assert got["q"][2] == 4  # d_zero, d_180, o_cbk_eq_t, o_in (d_181·d_before·d_eq_t·null 키 제외)
    assert got["q"][4] == 1  # o_in 하나
    assert got["q_null"][1:] == (0, 0, 0, 0)
    assert got["q_null"][0] == want_city  # 도시 층은 키가 없다


def test_self_record_and_chunk_boundary():
    csec = 1800
    edge = rs.EPOCH0 + timedelta(seconds=(rs.epoch(T) // csec + 1) * csec + 32400)
    events = [ev(f"e{k}", edge + k * S, edge + k * S + 60 * S, edge + 20 * M) for k in (-1, 0, 1)]
    queries = [q(f"q{k}", edge + k * S) for k in (-1, 0, 1)] + [q("e0", edge)]
    cfg = make_cfg(30)
    got = run_sim(events, queries, cfg)
    assert got == rs.reference_counts(events, queries, cfg)
    assert got["q0"][0] == 1  # 경계 직전 신고만
    assert got["q1"][0] == 2  # 같은 초(edge)는 청크가 달라도 t 이전이면 센다
    assert got["e0"] == got["q0"]  # 자기 기록은 빠진다


# ---------- 3. warmup ----------
def test_warmup_one_hour_short_causes_mismatch():
    cfg15 = {**make_cfg(), "start": rs.SYNTH_START, "end_exclusive": rs.SYNTH_END}
    assert rs.warmup_seconds(cfg15) == 15 * 3600
    events, queries = rs.synthetic_events(42, rs.chunk_sec(cfg15))
    want = rs.reference_counts(events, queries, cfg15)
    assert run_sim(events, queries, cfg15) == want
    cfg14 = {**cfg15, "cbk_max_hours": 11}
    assert rs.warmup_seconds(cfg14) == 14 * 3600
    got = run_sim(events, queries, cfg14)
    assert got != want
    assert got["qstart"][4] == 0 and want["qstart"][4] == 1


# ---------- 4. 버퍼 축소 ----------
def test_keep_row_boundaries():
    assert rs.keep_row("city", 100, None, 460, 360)  # ts+창 == max_seen 유지
    assert not rs.keep_row("city", 99, None, 460, 360)
    assert not rs.keep_row("open", 0, 460, 460, 360)  # ts_end == max_seen 삭제
    assert rs.keep_row("open", 0, 461, 460, 360)
    assert not rs.keep_row("open", 0, None, 460, 360)


def test_trim_does_not_change_results():
    cfg = {**make_cfg(7), "start": rs.SYNTH_START, "end_exclusive": rs.SYNTH_END}
    events, queries = rs.synthetic_events(42, rs.chunk_sec(cfg))
    assert run_sim(events, queries, cfg, trim=True) == run_sim(events, queries, cfg, trim=False)


# ---------- 5. 청크 순서 ----------
def test_check_chunk_order():
    assert rs.check_chunk_order([5, 5], None) == 5
    assert rs.check_chunk_order([9], 5) == 9  # 건너뛴 증가
    with pytest.raises(ValueError):
        rs.check_chunk_order([4], 5)  # 역순
    with pytest.raises(ValueError):
        rs.check_chunk_order([5], 5)  # 중복
    with pytest.raises(ValueError):
        rs.check_chunk_order([6, 7], 5)  # 한 배치 2청크
    with pytest.raises(ValueError):
        rs.check_chunk_order([], 5)


# ---------- 6. 스트림 행 만들기 ----------
def test_build_stream_rows_filters_and_orders():
    cfg = make_cfg()
    s0 = START
    events = [
        ev("ok", s0 + H, s0 + H + 10 * M, s0 + 2 * H),
        ev("bad_dspt", s0 + H, s0 + H - M),  # 출동이 신고보다 앞섬
        ev("late_dspt", s0 + H, s0 + H + 181 * M),  # 181분
        ev("no_dspt", s0 + H),
        ev("old", s0 - 15 * H - S),  # warmup 밖
        ev("future", s0 + 24 * H),  # end 이후
        ev("no_ts", None),
        ev("dspt_after_end", s0 + 23 * H + 50 * M, s0 + 24 * H + 5 * M),
    ]
    queries = [
        q("ok", s0 + H),
        q("early", s0 - S),
        q("end", s0 + 24 * H),
        q(None, s0 + H),
        q("nots", None),
        q("ok", s0 + 2 * H),  # 중복 call_id
    ]
    rows, st = rs.build_stream_rows(events, queries, cfg)
    kinds = [(r["kind"], r["call_id"]) for r in rows]
    assert ("dspt", "ok") in kinds
    assert not any(
        k == "dspt" and c in ("bad_dspt", "late_dspt", "dspt_after_end") for k, c in kinds
    )
    assert [r["call_id"] for r in rows if r["kind"] == "query"] == ["ok"]
    assert st["dspt_invalid"] == 2 and st["dspt_null"] == 1
    assert (
        st["event_before_warmup"] == 1
        and st["event_after_end"] == 1
        and st["event_null_call_ts"] == 1
    )
    assert st["dspt_after_end"] == 1
    assert st["query_out_of_range"] == 2 and st["query_null_call_id"] == 1
    assert st["query_null_call_ts"] == 1 and st["query_dup_call_id"] == 1
    keys = [(r["emit_ts"], rs.KIND_RANK[r["kind"]], r["call_id"] or "") for r in rows]
    assert keys == sorted(keys)
    assert all(r["chunk_id"] == r["emit_ts"] // 1800 for r in rows)
    assert rows == rs.build_stream_rows(events[::-1], queries, cfg)[0]


def test_stable_order_same_second_call_before_dspt_before_query():
    cfg = make_cfg()
    events = [ev("x", START + H, START + H), ev("y", START + H)]
    rows, _ = rs.build_stream_rows(events, [q("x", START + H)], cfg)
    same = [r["kind"] for r in rows if r["emit_ts"] == rs.epoch(START + H)]
    assert same == ["call", "call", "dspt", "query"]


def test_buffer_rows_and_query_keys():
    call = {"kind": "call", "ts": 10, "ts_end": None, "sgg": "가구", "center_id": "A"}
    assert rs.buffer_rows(call) == [("city", "*", 10, None), ("sgg_call", "가구", 10, None)]
    dsp = {"kind": "dspt", "ts": 20, "ts_end": 90, "sgg": "가구", "center_id": "A"}
    assert [b[0] for b in rs.buffer_rows(dsp)] == ["sgg_dspt", "center_dspt", "open"]
    assert rs.buffer_rows({**dsp, "ts_end": None, "sgg": None})[0][0] == "center_dspt"
    assert rs.buffer_rows({**dsp, "center_id": None}) == [("sgg_dspt", "가구", 20, None)]
    assert rs.buffer_rows({**dsp, "kind": "query"}) == []
    assert rs.query_keys(None, "A") == [
        ("city", "*"),
        ("sgg_call", None),
        ("sgg_dspt", None),
        ("center_dspt", "A"),
        ("open", "A"),
    ]


def test_epoch_roundtrip_and_old_dates():
    assert rs.epoch("2024-06-10 09:00:00") == rs.epoch("2024-06-10 00:00:00") + 9 * 3600
    assert rs.epoch("1970-01-01 09:00:00") == 0
    assert rs.epoch(datetime(202, 6, 10)) < 0  # 1970 이전도 오류 없이
    assert rs.fmt_epoch(rs.epoch("2024-06-10 12:34:56")) == "2024-06-10 12:34:56"
    assert rs.epoch(None) is None and rs.epoch("garbage") is None
    assert rs.chunk_of(3599, 1800) == 1 and rs.chunk_of(-1, 1800) == -1


# ---------- 7. 지표 요약 ----------
def test_summarize_metrics_nearest_rank_and_empty():
    ms = [
        {
            "n_rows": 10, "n_events": 8, "n_queries": 2, "backlog_files": i,
            "dropped_at": 100.0, "batch_start": 100.0, "batch_end": 100.0 + i, "latency_sec": float(i),
        }
        for i in range(1, 21)
    ]  # fmt: skip
    s = rs.summarize_metrics(ms, wall_sec=40.0)
    assert s["latency_p50_sec"] == 10.0 and s["latency_p95_sec"] == 19.0
    assert s["total_rows"] == 200 and s["rows_per_sec"] == 5.0 and s["max_backlog_files"] == 20
    assert rs.summarize_metrics(ms)["wall_sec"] == 20.0
    empty = rs.summarize_metrics([])
    assert empty["total_rows"] == 0 and empty["latency_p95_sec"] is None
    assert rs.nearest_rank([1.0], 95) == 1.0 and rs.nearest_rank([], 50) is None


def test_compare_counts_reports_each_kind():
    def row(cid, *vals, d="x"):
        return {"call_id": cid, "dclr_str": d, **dict(zip(rs.COUNT_COLS, vals, strict=True))}

    batch = [
        row("a", 1.0, 2.0, 3.0, 4.0, 5.0),
        row("b", 0.0, 0.0, 0.0, 0.0, 0.0),
        row("c", 1.0, 1.0, 1.0, 1.0, 1.0),
    ]
    stream = [
        row("a", 1, 2, 3, 4, 5),
        row("b", 0, 0, 0, 0, 1),
        row("d", 0, 0, 0, 0, 0),
        row("a", 1, 2, 3, 4, 5),
    ]
    rep, sample = rs.compare_counts(batch, stream)
    assert rep["n_batch"] == 3 and rep["n_stream"] == 4 and rep["n_matched"] == 2
    assert (
        rep["n_missing_in_stream"] == 1
        and rep["n_extra_in_stream"] == 1
        and rep["n_dup_stream"] == 1
    )
    assert rep["mismatch_open_dspt_at_t"] == 1 and rep["mismatch_city_calls_60"] == 0
    assert rep["total_mismatch"] == 4
    assert {s["kind"] for s in sample} == {"missing_in_stream", "extra_in_stream", "value_mismatch"}
    ok, _ = rs.compare_counts(batch[:1], stream[:1])
    assert ok["total_mismatch"] == 0


# ---------- 8. 설정 점검 ----------
def test_config_is_inside_training_years_and_donghyeok_paths():
    cfg = yaml.safe_load((ROOT / "configs/server/replay_stream.yaml").read_text(encoding="utf-8"))[
        "replay_stream"
    ]
    start, end = rs.parse_ts(cfg["start"]), rs.parse_ts(cfg["end_exclusive"])
    assert start.year == 2024 and end <= datetime(2025, 1, 1) and start < end
    assert end.year == 2024 or end == datetime(2025, 1, 1)
    for key in ("events_path", "batch_activity_path", "base_dir"):
        assert "donghyeok" in cfg[key], key
    rs.check_end_exclusive(cfg["end_exclusive"], cfg["test_year"])
    assert cfg["self_check"]["chunk_minutes"] == 7 and cfg["self_check"]["speedup"] == 0
    assert rs.warmup_seconds(cfg) == 15 * 3600
    for key in ("event_cols", "cohort_cols"):
        assert {"call_id", "call_ts", "sgg", "center_id"} <= set(cfg[key])


def test_check_end_exclusive_blocks_test_year():
    rs.check_end_exclusive("2025-01-01", 2025)
    rs.check_end_exclusive("2025-01-01 00:00:00", 2025)
    rs.check_end_exclusive("2024-06-17 00:00:00", 2025)
    for bad in ("2025-01-01 00:00:01", "2025-01-02", "2026-01-01"):
        with pytest.raises(ValueError):
            rs.check_end_exclusive(bad, 2025)


def test_fresh_reset_refuses_foreign_folder(tmp_path):
    with pytest.raises(ValueError):
        rs.fresh_reset(str(tmp_path))
    base = tmp_path / "replay_stream"
    for sub in ("in", "out", "state", "checkpoint", "staging"):
        (base / sub).mkdir(parents=True)
    rs.fresh_reset(str(base))
    assert (base / "staging").exists() and not (base / "in").exists()


def test_write_chunks_and_replayer_move_files(tmp_path):
    import threading

    cfg = make_cfg()
    rows, _ = rs.build_stream_rows(
        [ev("a", START + H, START + H + M, START + 2 * H)], [q("a", START + H)], cfg
    )
    n = rs.write_chunks(rows, str(tmp_path / "staging"))
    assert n == len({r["chunk_id"] for r in rows})
    (tmp_path / "in").mkdir()
    dropped: dict = {}
    rs.replay_files(
        str(tmp_path / "staging"), str(tmp_path / "in"), 0.0, dropped, threading.Event()
    )
    names = sorted(p.name for p in (tmp_path / "in").iterdir())
    assert [rs.parse_chunk_id(x) for x in names] == sorted(dropped)
    assert not list((tmp_path / "staging").iterdir())


# ---------- 9. 최상단 import ----------
def test_no_pyspark_or_pandas_at_module_top():
    text = (ROOT / "src/stream/replay_stream.py").read_text(encoding="utf-8")
    top = [ln for ln in text.splitlines() if ln.startswith(("import ", "from "))]
    assert top, "최상단 import가 있어야 한다"
    assert not any("pyspark" in ln or "pandas" in ln for ln in top)
    assert "from pyspark" in text  # 함수 안에서만 import
