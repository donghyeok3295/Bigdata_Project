"""서버 단독 실행용 Spark Structured Streaming 재생 스트림 최소판(D-029). 프로젝트 코드 import 없음.

과거 출동 이벤트(신고·출동)를 이벤트 시각 순 청크 파일로 잘라(--prepare) 서버 로컬 폴더에 하나씩 떨어뜨리면(--run),
file source(maxFilesPerTrigger=1)를 foreachBatch로 받아 신고 시점 활동량 5개(도시·구 신고·구 출동·센터 출동·복귀 전 출동)를
직접 관리하는 이벤트 버퍼에 범위 조인해 센다. 결과는 서버 배치 activity_spark 출력과 call_id 단위로 대조한다(--compare).
상태는 Spark 내장 상태 저장소가 아니라 foreachBatch 버퍼(배치마다 parquet 스냅숏)로 관리한다.
복귀 시각은 출동 이벤트에 미리 실어 보낸다(배치 정의 D-024와 같다. 실제 실시간이라면 출동 시점에는 모른다).
  spark-submit --master local[4] replay_stream.py --config replay_stream.yaml --self-check
  spark-submit --master local[4] replay_stream.py --config replay_stream.yaml --prepare
  spark-submit --master local[4] replay_stream.py --config replay_stream.yaml --run --fresh
  spark-submit --master local[4] replay_stream.py --config replay_stream.yaml --compare
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import threading
import time
from datetime import date, datetime, timedelta

import yaml

log = logging.getLogger(__name__)

TS_FORMAT = "yyyy-MM-dd HH:mm:ss"
EPOCH0 = datetime(1970, 1, 1)
UTC_OFFSET_SEC = {"Asia/Seoul": 32400, "UTC": 0}
LAYERS = ("city", "sgg_call", "sgg_dspt", "center_dspt", "open")
OUT_COLS = {
    "city": "city_calls_60",
    "sgg_call": "sgg_calls_60",
    "sgg_dspt": "sgg_dspt_60",
    "center_dspt": "center_dspt_60",
    "open": "open_dspt_at_t",
}
COUNT_COLS = tuple(OUT_COLS[k] for k in LAYERS)
KIND_RANK = {"call": 0, "dspt": 1, "query": 2}
STREAM_COLS = (
    "chunk_id",
    "emit_ts",
    "kind",
    "call_id",
    "dclr_str",
    "ts",
    "ts_end",
    "sgg",
    "center_id",
)
STREAM_LONGS = ("chunk_id", "emit_ts", "ts", "ts_end")
METRIC_COLS = (
    "batch_id",
    "chunk_id",
    "chunk_start",
    "chunk_end",
    "n_rows",
    "n_events",
    "n_queries",
    "n_buffer",
    "dropped_at",
    "batch_start",
    "batch_end",
    "proc_sec",
    "latency_sec",
    "backlog_files",
)
SUMMARY_COLS = (
    "n_batches",
    "total_rows",
    "total_events",
    "total_queries",
    "wall_sec",
    "rows_per_sec",
    "latency_p50_sec",
    "latency_p95_sec",
    "max_backlog_files",
)
SYNTH_START = "2024-06-10 00:00:00"
SYNTH_END = "2024-06-10 06:00:00"
CHUNK_FILE = re.compile(r"^chunk_(\d+)\.json$")


# ---------- 순수 함수: 시각·설정 ----------
def parse_ts(value: object) -> datetime | None:
    """'YYYY-MM-DD HH:MM:SS' 앞 19자를 datetime으로(연도 0202도 가능). 형식이 틀리거나 None이면 None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    s = str(value)
    try:
        return datetime(
            int(s[0:4]),
            int(s[5:7]),
            int(s[8:10]),
            int(s[11:13] or 0),
            int(s[14:16] or 0),
            int(s[17:19] or 0),
        )
    except ValueError:
        return None


def epoch(value: object, tz: str = "Asia/Seoul") -> int | None:
    """지역 시각(datetime 또는 문자열)을 epoch 초로. 1970 이전도 .timestamp() 없이 계산한다. 못 읽으면 None."""
    dt = parse_ts(value)
    if dt is None:
        return None
    if tz not in UTC_OFFSET_SEC:
        raise ValueError(f"지원하지 않는 시간대 {tz}: {sorted(UTC_OFFSET_SEC)}")
    delta = dt - EPOCH0
    return delta.days * 86400 + delta.seconds - UTC_OFFSET_SEC[tz]


def fmt_epoch(sec: int, tz: str = "Asia/Seoul") -> str:
    """epoch 초를 지역 시각 문자열 'YYYY-MM-DD HH:MM:SS'로."""
    dt = EPOCH0 + timedelta(seconds=int(sec) + UTC_OFFSET_SEC[tz])
    return f"{dt.year:04d}" + dt.strftime("-%m-%d %H:%M:%S")


def check_end_exclusive(end_exclusive: object, test_year: int) -> None:
    """끝(제외)이 시험 연도 1월 1일 0시보다 뒤면 ValueError. 이 스크립트는 시험 구간을 열지 않는다(규칙 3)."""
    text = str(end_exclusive)
    end = parse_ts(text if len(text) > 10 else text + " 00:00:00")
    if end is None:
        raise ValueError(f"끝(제외)을 읽을 수 없다: {end_exclusive}")
    if end > datetime(int(test_year), 1, 1):
        raise ValueError(f"끝({end_exclusive})이 시험 연도 {test_year}를 넘는다")


def last_partition_year(end_exclusive: object) -> int:
    """끝(제외) 직전 날짜의 연도. 이 연도를 넘는 year 파티션 파일은 읽지 않는다(규칙 3)."""
    end = date.fromisoformat(str(end_exclusive)[:10])
    return (end - timedelta(days=1)).year


def window_sec(cfg: dict) -> int:
    """활동량 창 길이(초)."""
    return int(cfg["window_min"]) * 60


def chunk_sec(cfg: dict) -> int:
    """청크 길이(초)."""
    return round(float(cfg["chunk_minutes"]) * 60)


def warmup_seconds(cfg: dict) -> int:
    """재생 시작 전에 미리 보내야 하는 이벤트 구간(초): 출동 지연 상한 + 복귀 복원 상한(=15시간)."""
    return int(cfg["dspt_max_lag_min"]) * 60 + round(float(cfg["cbk_max_hours"]) * 3600)


def chunk_of(emit_ts: int, csec: int) -> int:
    """이벤트 시각(epoch 초)이 속한 청크 번호 floor(emit_ts / csec)."""
    return int(emit_ts) // int(csec)


# ---------- 순수 함수: 이벤트 → 스트림 행 ----------
def build_stream_rows(
    events: list[dict], queries: list[dict], cfg: dict
) -> tuple[list[dict], dict]:
    """이벤트·질의를 이벤트 시각 순 스트림 행과 제외 집계로 바꾼다.

    events: call_id, call_ts, dspt_ts, cbk_ts, sgg, center_id (시각은 datetime 또는 문자열).
    queries: call_id, call_ts, sgg, center_id. 질의는 신고 시각 [start, end)만 남긴다.
    call 행(신고 시각 emit)은 취소 포함 전부, dspt 행(출동 시각 emit)은 0 <= 출동-신고 <= 180분일 때만 만든다.
    신고가 start-warmup보다 앞선 이벤트는 모두 뺀다.
    """
    tz = cfg.get("session_timezone", "Asia/Seoul")
    start, end = epoch(cfg["start"], tz), epoch(cfg["end_exclusive"], tz)
    first = start - warmup_seconds(cfg)
    lag = int(cfg["dspt_max_lag_min"]) * 60
    csec = chunk_sec(cfg)
    stats = dict.fromkeys(
        (
            "events_in",
            "event_null_call_ts",
            "event_before_warmup",
            "event_after_end",
            "call_rows",
            "dspt_rows",
            "dspt_null",
            "dspt_invalid",
            "dspt_after_end",
            "dspt_cbk_null",
            "queries_in",
            "query_null_call_id",
            "query_null_call_ts",
            "query_out_of_range",
            "query_dup_call_id",
            "query_rows",
        ),
        0,
    )
    rows: list[dict] = []

    def row(kind: str, emit: int, **kw: object) -> dict:
        base = dict.fromkeys(STREAM_COLS)
        base.update(chunk_id=chunk_of(emit, csec), emit_ts=emit, kind=kind, **kw)
        return base

    for e in events:
        stats["events_in"] += 1
        c = epoch(e.get("call_ts"), tz)
        if c is None:
            stats["event_null_call_ts"] += 1
            continue
        if c < first:
            stats["event_before_warmup"] += 1
            continue
        if c >= end:
            stats["event_after_end"] += 1
            continue
        cid = None if e.get("call_id") is None else str(e["call_id"])
        sgg, center = e.get("sgg"), e.get("center_id")
        rows.append(row("call", c, call_id=cid, ts=c, sgg=sgg, center_id=center))
        stats["call_rows"] += 1
        d = epoch(e.get("dspt_ts"), tz)
        if d is None:
            stats["dspt_null"] += 1
        elif not 0 <= d - c <= lag:
            stats["dspt_invalid"] += 1
        elif d >= end:
            stats["dspt_after_end"] += 1
        else:
            cbk = epoch(e.get("cbk_ts"), tz)
            stats["dspt_cbk_null"] += cbk is None
            rows.append(row("dspt", d, call_id=cid, ts=d, ts_end=cbk, sgg=sgg, center_id=center))
            stats["dspt_rows"] += 1

    seen: set[str] = set()
    for q in queries:
        stats["queries_in"] += 1
        if q.get("call_id") is None:
            stats["query_null_call_id"] += 1
            continue
        c = epoch(q.get("call_ts"), tz)
        if c is None:
            stats["query_null_call_ts"] += 1
            continue
        if not start <= c < end:
            stats["query_out_of_range"] += 1
            continue
        cid = str(q["call_id"])
        if cid in seen:
            stats["query_dup_call_id"] += 1
            continue
        seen.add(cid)
        rows.append(
            row(
                "query",
                c,
                call_id=cid,
                dclr_str=fmt_epoch(c, tz),
                ts=c,
                sgg=q.get("sgg"),
                center_id=q.get("center_id"),
            )
        )
        stats["query_rows"] += 1
    rows.sort(key=lambda r: (r["emit_ts"], KIND_RANK[r["kind"]], r["call_id"] or ""))
    return rows, stats


def split_chunks(rows: list[dict]) -> list[tuple[int, list[dict]]]:
    """스트림 행을 청크 번호 오름차순 [(chunk_id, 행 목록)]으로 묶는다(빈 청크는 만들지 않는다)."""
    grouped: dict[int, list[dict]] = {}
    for r in rows:
        grouped.setdefault(r["chunk_id"], []).append(r)
    return sorted(grouped.items())


def buffer_rows(row: dict) -> list[tuple[str, str, int, int | None]]:
    """스트림 행 하나가 버퍼에 남기는 (layer, key, ts, ts_end) 행들. 질의 행은 버퍼에 넣지 않는다."""
    kind, ts, sgg, center = row["kind"], row["ts"], row["sgg"], row["center_id"]
    out: list[tuple[str, str, int, int | None]] = []
    if kind == "call":
        out.append(("city", "*", ts, None))
        if sgg is not None:
            out.append(("sgg_call", sgg, ts, None))
    elif kind == "dspt":
        if sgg is not None:
            out.append(("sgg_dspt", sgg, ts, None))
        if center is not None:
            out.append(("center_dspt", center, ts, None))
            if row["ts_end"] is not None:
                out.append(("open", center, ts, row["ts_end"]))
    return out


def query_keys(sgg: str | None, center_id: str | None) -> list[tuple[str, str | None]]:
    """질의 하나의 층별 조회 키 5개. 키가 None이면 그 층은 0건이다(조인에서 뺀다)."""
    return [
        ("city", "*"),
        ("sgg_call", sgg),
        ("sgg_dspt", sgg),
        ("center_dspt", center_id),
        ("open", center_id),
    ]


def keep_row(layer: str, ts: int, ts_end: int | None, max_seen: int, window: int) -> bool:
    """버퍼 행을 이후 질의(t >= max_seen)에 쓸 수 있으면 True. 창 층 ts+창 >= max_seen, open은 ts_end > max_seen."""
    if layer == "open":
        return ts_end is not None and ts_end > max_seen
    return ts + window >= max_seen


def check_chunk_order(chunk_ids: object, last_chunk: int | None) -> int:
    """한 배치에는 청크가 정확히 하나이고 직전보다 커야 한다. 아니면 ValueError, 맞으면 그 청크 번호."""
    ids = sorted(set(chunk_ids))
    if len(ids) != 1:
        raise ValueError(f"한 배치에 청크가 {len(ids)}개 들어왔다: {ids[:5]}")
    if last_chunk is not None and ids[0] <= last_chunk:
        raise ValueError(f"청크 순서 위반: 직전 {last_chunk}, 이번 {ids[0]}")
    return int(ids[0])


def _count_one(buf: list[tuple], layer: str, key: str, t: int, window: int) -> int:
    """버퍼에서 질의(t)의 한 층 건수: 같은 층·키이고 ts < t, 창 층은 ts >= t-창, open은 ts_end > t."""
    n = 0
    for bl, bk, bts, bend in buf:
        if bl != layer or bk != key or not bts < t:
            continue
        n += (bend is not None and bend > t) if layer == "open" else (bts >= t - window)
    return n


def simulate(
    chunks: list[tuple[int, list[dict]]], cfg: dict, trim: bool = True
) -> dict[str, tuple[int, ...]]:
    """foreachBatch와 같은 알고리즘의 순수 파이썬판. call_id별 5개 건수(LAYERS 순). trim=False면 버퍼를 줄이지 않는다."""
    window = window_sec(cfg)
    buf: list[tuple] = []
    last: int | None = None
    max_seen: int | None = None
    out: dict[str, tuple[int, ...]] = {}
    for cid, rows in chunks:
        ids = {r["chunk_id"] for r in rows}
        check_chunk_order(ids | {cid}, last)
        last = cid
        for r in rows:
            buf.extend(buffer_rows(r))
        for r in rows:
            if r["kind"] != "query":
                continue
            counts = [
                0 if key is None else _count_one(buf, layer, key, r["ts"], window)
                for layer, key in query_keys(r["sgg"], r["center_id"])
            ]
            out[r["call_id"]] = tuple(counts)
        top = max(r["emit_ts"] for r in rows)
        max_seen = top if max_seen is None else max(max_seen, top)
        if trim:
            buf = [b for b in buf if keep_row(b[0], b[2], b[3], max_seen, window)]
    return out


def reference_counts(
    events: list[dict], queries: list[dict], cfg: dict
) -> dict[str, tuple[int, ...]]:
    """전역 O(n*m) 정의(D-020, D-024와 같은 규칙, 복귀 시각은 복원된 cbk_ts 사용). call_id별 5개 건수(LAYERS 순)."""
    tz = cfg.get("session_timezone", "Asia/Seoul")
    window = window_sec(cfg)
    lag = int(cfg["dspt_max_lag_min"]) * 60
    evs = []
    for e in events:
        c = epoch(e.get("call_ts"), tz)
        if c is None:
            continue
        d = epoch(e.get("dspt_ts"), tz)
        ok = d is not None and 0 <= d - c <= lag
        evs.append((c, d if ok else None, epoch(e.get("cbk_ts"), tz) if ok else None, e))
    out: dict[str, tuple[int, ...]] = {}
    for q in queries:
        t = epoch(q["call_ts"], tz)
        n = dict.fromkeys(LAYERS, 0)
        for c, d, cbk, e in evs:
            same_sgg = q["sgg"] is not None and e.get("sgg") == q["sgg"]
            same_cen = q["center_id"] is not None and e.get("center_id") == q["center_id"]
            if t - window <= c < t:
                n["city"] += 1
                n["sgg_call"] += same_sgg
            if d is not None and t - window <= d < t:
                n["sgg_dspt"] += same_sgg
                n["center_dspt"] += same_cen
            if d is not None and cbk is not None and same_cen and d < t < cbk:
                n["open"] += 1
        out[str(q["call_id"])] = tuple(n[k] for k in LAYERS)
    return out


def compare_counts(
    batch_rows: list[dict], stream_rows: list[dict], sample_limit: int = 20
) -> tuple[dict, list[dict]]:
    """배치·스트림 결과를 call_id로 대조한다. 행은 call_id, dclr_str, COUNT_COLS 키의 dict(값은 double/long 모두 float로 비교).

    total_mismatch = 스트림에 없음 + 스트림에만 있음 + 중복 행 + 값·dclr_str이 다른 일치 행.
    반환: (보고 dict, 불일치 표본 목록).
    """
    batch = {r["call_id"]: r for r in batch_rows}
    stream: dict[str, dict] = {}
    for r in stream_rows:
        stream.setdefault(r["call_id"], r)
    report: dict[str, int] = {
        "n_batch": len(batch_rows),
        "n_stream": len(stream_rows),
        "n_matched": 0,
        "n_missing_in_stream": 0,
        "n_extra_in_stream": 0,
        "n_dup_stream": len(stream_rows) - len(stream),
    }
    for c in COUNT_COLS:
        report[f"mismatch_{c}"] = 0
    report["mismatch_dclr_str"] = 0
    n_diff = 0
    sample: list[dict] = []

    def add(kind: str, cid: str, b: dict | None, s: dict | None) -> None:
        if len(sample) < sample_limit:
            row = {"call_id": cid, "kind": kind}
            for name, src in (("batch", b), ("stream", s)):
                row[f"{name}_dclr_str"] = None if src is None else src.get("dclr_str")
                for c in COUNT_COLS:
                    row[f"{name}_{c}"] = None if src is None else src.get(c)
            sample.append(row)

    for cid in sorted(batch):
        s = stream.get(cid)
        if s is None:
            report["n_missing_in_stream"] += 1
            add("missing_in_stream", cid, batch[cid], None)
            continue
        report["n_matched"] += 1
        b = batch[cid]
        bad = False
        for c in COUNT_COLS:
            bv, sv = b.get(c), s.get(c)
            if bv is None or sv is None or float(bv) != float(sv):
                report[f"mismatch_{c}"] += 1
                bad = True
        if b.get("dclr_str") != s.get("dclr_str"):
            report["mismatch_dclr_str"] += 1
            bad = True
        if bad:
            n_diff += 1
            add("value_mismatch", cid, b, s)
    for cid in sorted(set(stream) - set(batch)):
        report["n_extra_in_stream"] += 1
        add("extra_in_stream", cid, None, stream[cid])
    report["total_mismatch"] = (
        report["n_missing_in_stream"]
        + report["n_extra_in_stream"]
        + report["n_dup_stream"]
        + n_diff
    )
    return report, sample


def nearest_rank(values: list[float], pct: float) -> float | None:
    """nearest-rank 백분위수(올림 순위). 빈 입력은 None."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(pct / 100 * len(ordered)), 1) - 1]


def summarize_metrics(metrics: list[dict], wall_sec: float | None = None) -> dict:
    """배치 지표를 요약한다: 총 행·벽시계·처리량·latency p50/p95(nearest-rank)·최대 backlog. 벽시계가 없으면 첫 투입~마지막 종료."""
    if not metrics:
        return dict.fromkeys(SUMMARY_COLS, 0) | {"latency_p50_sec": None, "latency_p95_sec": None}
    total = sum(int(m["n_rows"]) for m in metrics)
    if wall_sec is None:
        first = min(
            m["dropped_at"] if m.get("dropped_at") is not None else m["batch_start"]
            for m in metrics
        )
        wall_sec = max(m["batch_end"] for m in metrics) - first
    lat = [float(m["latency_sec"]) for m in metrics if m.get("latency_sec") is not None]
    return {
        "n_batches": len(metrics),
        "total_rows": total,
        "total_events": sum(int(m["n_events"]) for m in metrics),
        "total_queries": sum(int(m["n_queries"]) for m in metrics),
        "wall_sec": round(float(wall_sec), 3),
        "rows_per_sec": round(total / wall_sec, 3) if wall_sec > 0 else None,
        "latency_p50_sec": nearest_rank(lat, 50),
        "latency_p95_sec": nearest_rank(lat, 95),
        "max_backlog_files": max(int(m["backlog_files"]) for m in metrics),
    }


def synthetic_events(seed: int = 42, chunk_sec: int = 420) -> tuple[list[dict], list[dict]]:
    """자가 점검용 합성 이벤트·질의(SYNTH_START~SYNTH_END). 창·같은 초·출동 180분·복귀 경계·warmup 경계·청크 경계·null 키·자기 기록을 포함한다."""
    rng = random.Random(seed)
    start, end = parse_ts(SYNTH_START), parse_ts(SYNTH_END)
    lo = start - timedelta(seconds=15 * 3600)
    span = int((end - lo).total_seconds())
    sggs, centers = ["가구", "나구", "다구", None], ["A", "B", "C", None]
    events: list[dict] = []

    def add(cid, call, dspt, cbk, sgg="가구", center="A") -> None:
        events.append(
            {
                "call_id": cid,
                "call_ts": call,
                "dspt_ts": dspt,
                "cbk_ts": cbk,
                "sgg": sgg,
                "center_id": center,
            }
        )

    for i in range(300):
        call = lo + timedelta(seconds=rng.randrange(span))
        kind = rng.random()
        if kind < 0.15:
            dspt = None
        elif kind < 0.2:
            dspt = datetime(202, call.month, call.day, call.hour, call.minute, call.second)
        else:
            dspt = call + timedelta(seconds=rng.randrange(-1800, 14000))
        cbk = None
        if dspt is not None and dspt.year > 1000 and rng.random() > 0.1:
            cand = dspt + timedelta(seconds=rng.randrange(-900, 15 * 3600))
            cbk = cand if timedelta(0) < cand - dspt <= timedelta(hours=12) else None
        add(f"e{i}", call, dspt, cbk, rng.choice(sggs), rng.choice(centers))
    t = start + timedelta(hours=3)
    m, s, h = timedelta(minutes=1), timedelta(seconds=1), timedelta(hours=1)
    hand = [
        (t - 60 * m, t - 55 * m),  # 창 시작 경계는 포함
        (t - 60 * m - s, None),  # 창 밖 1초, 취소
        (t, t + 2 * m),  # 같은 초는 제외
        (t - s, t - s),  # 출동 0분은 포함
        (t - 200 * m, t - 20 * m),  # 출동 180분은 포함
        (t - 230 * m, t - 49 * m),  # 출동 181분은 제외
        (t - 10 * m, t - 11 * m),  # 출동이 신고보다 앞서면 제외
        (t - 10 * m, datetime(202, 6, 10, 2, 50, 0)),  # 연도 0202
        (t + 5 * m, None),  # 미래
    ]
    for j, (call, dspt) in enumerate(hand):
        add(f"h{j}", call, dspt, None)
    open_cases = [
        ("o_in", t - 20 * m, t - 10 * m, t + 10 * m),  # 진행 중: 포함
        ("o_dspt_eq_t", t - 5 * m, t, t + 5 * m),  # dspt = t: 제외
        ("o_cbk_eq_t", t - 40 * m, t - 30 * m, t),  # cbk = t: 제외
        ("o_1s", t - 3 * m, t - s, t + s),  # 1초 차이로 포함
        ("o_no_cbk", t - 40 * m, t - 30 * m, None),  # 복귀 시각 복원 실패
        ("o_ok_12h", t - 11 * h - 5 * m, t - 11 * h, t + 1 * h),  # 복귀까지 12시간 정확히
        ("o_before_call", t - 10 * m, t - 20 * m, t + 20 * m),  # 이상 출동
        ("o_over_lag", t - 7 * h - s, t - 4 * h, t + 1 * h),  # 출동 180분 초과
    ]
    for cid, call, dspt, cbk in open_cases:
        add(cid, call, dspt, cbk, "가구", "O")
    add("self1", t, t + 3 * m, t + 20 * m, "가구", "O")  # 질의 self1의 자기 기록
    # warmup 경계: 출동 12시간 복귀가 start+60초에 끝나고 신고는 start-15시간+60초. warmup을 줄이면 빠진다
    add("w_edge", start - 15 * h + 60 * s, start - 12 * h + 60 * s, start + 60 * s, "가구", "W")
    # 청크 경계 직전·직후
    first_edge = (epoch(t) // chunk_sec + 1) * chunk_sec
    edge = EPOCH0 + timedelta(seconds=first_edge + UTC_OFFSET_SEC["Asia/Seoul"])
    for k, off in enumerate((-1, 0, 1)):
        c = edge + timedelta(seconds=off)
        add(f"b{k}", c, c + 60 * s, c + 20 * m, "가구", "A")

    queries: list[dict] = []
    for i in range(0, 300, 3):  # 이벤트 자신의 신고 질의(자기 제외 점검)
        e = events[i]
        if start <= e["call_ts"] < end:
            queries.append(
                {
                    "call_id": e["call_id"],
                    "call_ts": e["call_ts"],
                    "sgg": e["sgg"],
                    "center_id": e["center_id"],
                }
            )
    for i in range(120):
        ts = start + timedelta(seconds=rng.randrange(int((end - start).total_seconds())))
        queries.append(
            {
                "call_id": f"q{i}",
                "call_ts": ts,
                "sgg": rng.choice(sggs),
                "center_id": rng.choice(centers),
            }
        )
    fixed = [
        ("qmid", t, "가구", "A"),
        ("qnull", t, None, None),
        ("qopen", t, "가구", "O"),
        ("self1", t, "가구", "O"),
        ("qstart", start, "가구", "W"),
    ]
    for k, off in enumerate((-1, 0, 1)):
        fixed.append((f"qb{k}", edge + timedelta(seconds=off), "가구", "A"))
    for cid, ts, sgg, center in fixed:
        queries.append({"call_id": cid, "call_ts": ts, "sgg": sgg, "center_id": center})
    return events, queries


# ---------- 파일·경로 ----------
def run_paths(cfg: dict) -> dict[str, str]:
    """base_dir 아래 작업 폴더 경로(staging, in, out, state, checkpoint, results)."""
    return {
        k: os.path.join(cfg["base_dir"], k)
        for k in ("staging", "in", "out", "state", "checkpoint", "results")
    }


def uri(path: str) -> str:
    """Spark에 넘기는 서버 로컬 경로. 이미 스킴이 있으면 그대로(HDFS 기본 파일시스템으로 풀리지 않게 file://)."""
    return path if "://" in path else "file://" + os.path.abspath(path).replace("\\", "/")


def chunk_filename(chunk_id: int) -> str:
    """청크 파일 이름(사전순 = 청크 순)."""
    return f"chunk_{int(chunk_id):010d}.json"


def parse_chunk_id(name: str) -> int | None:
    """청크 파일 이름에서 번호를 읽는다. 청크 파일이 아니면 None."""
    m = CHUNK_FILE.match(name)
    return int(m.group(1)) if m else None


def write_csv(path: str, header: list[str], rows: list) -> None:
    """작은 결과를 CSV로 쓴다(서버에 pandas 없음)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_chunks(rows: list[dict], staging: str) -> int:
    """스트림 행을 청크별 JSON lines 파일로 staging에 쓴다(기존 청크 파일은 지운다). 파일 수를 돌려준다."""
    os.makedirs(staging, exist_ok=True)
    for name in os.listdir(staging):
        if parse_chunk_id(name) is not None:
            os.remove(os.path.join(staging, name))
    chunks = split_chunks(rows)
    for cid, part in chunks:
        with open(os.path.join(staging, chunk_filename(cid)), "w", encoding="utf-8") as f:
            f.writelines(
                json.dumps({k: r[k] for k in STREAM_COLS}, ensure_ascii=False) + "\n" for r in part
            )
    return len(chunks)


def fresh_reset(base_dir: str) -> None:
    """in/out/state/checkpoint를 지운다. 경로에 replay_stream이 없으면 거부한다(엉뚱한 폴더 삭제 방지)."""
    if "replay_stream" not in os.path.abspath(base_dir).replace("\\", "/"):
        raise ValueError(f"--fresh는 경로에 replay_stream이 있을 때만 쓴다: {base_dir}")
    for sub in ("in", "out", "state", "checkpoint"):
        shutil.rmtree(os.path.join(base_dir, sub), ignore_errors=True)


def replay_files(
    staging: str, in_dir: str, interval_sec: float, dropped: dict, stop: threading.Event
) -> None:
    """백그라운드 재생기: staging의 청크 파일을 번호 순으로 in/에 os.replace 하고 mtime을 지금으로 맞춘다. 건너뛴 청크 번호만큼 간격을 늘린다."""
    names = sorted(n for n in os.listdir(staging) if parse_chunk_id(n) is not None)
    prev: int | None = None
    last_mtime = 0.0
    for name in names:
        cid = parse_chunk_id(name)
        if prev is not None and interval_sec > 0 and stop.wait((cid - prev) * interval_sec):
            return
        if stop.is_set():
            return
        dst = os.path.join(in_dir, name)
        os.replace(os.path.join(staging, name), dst)
        last_mtime = max(
            time.time(), last_mtime + 0.002
        )  # 같은 순간에 옮겨도 mtime 순서가 청크 순서와 같게
        os.utime(dst, (last_mtime, last_mtime))
        dropped[cid] = time.time()
        prev = cid


# ---------- Spark ----------
def schemas() -> dict:
    """스트림 입력·버퍼·질의 조회·질의 정보 스키마."""
    from pyspark.sql.types import LongType, StringType, StructField, StructType

    def make(*cols: tuple[str, object]) -> object:
        return StructType([StructField(n, t(), True) for n, t in cols])

    stream = make(*[(c, LongType if c in STREAM_LONGS else StringType) for c in STREAM_COLS])
    return {
        "stream": stream,
        "buffer": make(
            ("layer", StringType), ("key", StringType), ("ts", LongType), ("ts_end", LongType)
        ),
        "qkey": make(
            ("call_id", StringType), ("t", LongType), ("layer", StringType), ("key", StringType)
        ),
        "qinfo": make(("call_id", StringType), ("dclr_str", StringType), ("chunk_id", LongType)),
    }


def snapshot_ids(state_dir: str) -> list[int]:
    """state/buffer 아래 스냅숏 배치 번호(오름차순)."""
    root = os.path.join(state_dir, "buffer")
    if not os.path.isdir(root):
        return []
    return sorted(int(n.split("=")[1]) for n in os.listdir(root) if n.startswith("batch_id="))


def load_state(spark: object, cfg: dict, state: dict, batch_id: int) -> None:
    """버퍼가 비어 있으면 batch_id보다 작은 최신 스냅숏과 메타(직전 청크·max_seen)를 읽는다. 없으면 빈 버퍼."""
    sch = schemas()["buffer"]
    sd = run_paths(cfg)["state"]
    older = [i for i in snapshot_ids(sd) if i < batch_id]
    if not older:
        state["buffer"] = spark.createDataFrame([], sch)
        return
    n = older[-1]
    state["buffer"] = spark.read.schema(sch).parquet(
        uri(os.path.join(sd, "buffer", f"batch_id={n}"))
    )
    with open(os.path.join(sd, "meta", f"batch_id={n}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    state["last_chunk"], state["max_seen"] = meta["last_chunk"], meta["max_seen"]
    log.info(
        "replay_stream state restored from snapshot batch=%d last_chunk=%s", n, meta["last_chunk"]
    )


def make_handler(spark: object, cfg: dict, dropped: dict, state: dict, metrics_path: str) -> object:
    """foreachBatch 콜백을 만든다: 순서 확인 → 버퍼 합침 → 질의 계산 → max_seen·버퍼 축소 → 스냅숏."""
    from pyspark.sql import functions as F

    sch = schemas()
    window = window_sec(cfg)
    tz = cfg.get("session_timezone", "Asia/Seoul")
    csec = chunk_sec(cfg)
    paths = run_paths(cfg)

    def process(batch_df: object, batch_id: int) -> None:
        t0 = time.time()
        rows = [r.asDict() for r in batch_df.collect()]
        chunk_id = check_chunk_order({r["chunk_id"] for r in rows}, state["last_chunk"])
        if state["buffer"] is None:
            load_state(spark, cfg, state, batch_id)
        new_buf = [b for r in rows for b in buffer_rows(r)]
        buf_all = state["buffer"].unionByName(spark.createDataFrame(new_buf, sch["buffer"]))
        qrows = [r for r in rows if r["kind"] == "query"]
        if qrows:
            qkeys = [
                (r["call_id"], r["ts"], layer, key)
                for r in qrows
                for layer, key in query_keys(r["sgg"], r["center_id"])
                if key is not None
            ]
            qdf = spark.createDataFrame(qkeys, sch["qkey"])
            b = buf_all.select(
                F.col("layer").alias("bl"),
                F.col("key").alias("bk"),
                F.col("ts").alias("bts"),
                F.col("ts_end").alias("bend"),
            )
            is_open = F.col("bl") == "open"
            cond = (
                (F.col("layer") == F.col("bl"))
                & (F.col("key") == F.col("bk"))
                & (F.col("bts") < F.col("t"))
                & (
                    (~is_open & (F.col("bts") >= F.col("t") - window))
                    | (is_open & (F.col("bend") > F.col("t")))
                )
            )
            counts = (
                qdf.join(b, cond)
                .groupBy("call_id", "layer")
                .count()
                .groupBy("call_id")
                .pivot("layer", list(LAYERS))
                .agg(F.first("count"))
            )
            qinfo = spark.createDataFrame(
                [(r["call_id"], r["dclr_str"], r["chunk_id"]) for r in qrows], sch["qinfo"]
            )
            out = qinfo.join(counts, "call_id", "left").select(
                "call_id",
                "dclr_str",
                *[F.coalesce(F.col(k), F.lit(0)).cast("long").alias(OUT_COLS[k]) for k in LAYERS],
                "chunk_id",
                F.lit(batch_id).cast("long").alias("batch_id"),
            )
            out.write.mode("overwrite").parquet(
                uri(os.path.join(paths["out"], f"batch_id={batch_id}"))
            )
        top = max(r["emit_ts"] for r in rows)
        state["max_seen"] = top if state["max_seen"] is None else max(state["max_seen"], top)
        ms = state["max_seen"]
        is_open = F.col("layer") == "open"
        kept = buf_all.where(
            (~is_open & (F.col("ts") + window >= ms)) | (is_open & (F.col("ts_end") > ms))
        )
        snap = os.path.join(paths["state"], "buffer", f"batch_id={batch_id}")
        kept.write.mode("overwrite").parquet(uri(snap))
        state["buffer"] = spark.read.schema(sch["buffer"]).parquet(uri(snap))
        n_buffer = state["buffer"].count()
        os.makedirs(os.path.join(paths["state"], "meta"), exist_ok=True)
        with open(
            os.path.join(paths["state"], "meta", f"batch_id={batch_id}.json"), "w", encoding="utf-8"
        ) as f:
            json.dump({"last_chunk": chunk_id, "max_seen": ms}, f)
        for old in snapshot_ids(paths["state"]):
            if old <= batch_id - 2:
                shutil.rmtree(
                    os.path.join(paths["state"], "buffer", f"batch_id={old}"), ignore_errors=True
                )
                try:
                    os.remove(os.path.join(paths["state"], "meta", f"batch_id={old}.json"))
                except OSError:
                    pass
        state["last_chunk"] = chunk_id
        end = time.time()
        d_at = dropped.get(chunk_id)
        m = {
            "batch_id": batch_id,
            "chunk_id": chunk_id,
            "chunk_start": fmt_epoch(chunk_id * csec, tz),
            "chunk_end": fmt_epoch((chunk_id + 1) * csec, tz),
            "n_rows": len(rows),
            "n_events": len(rows) - len(qrows),
            "n_queries": len(qrows),
            "n_buffer": n_buffer,
            "dropped_at": None if d_at is None else round(d_at, 3),
            "batch_start": round(t0, 3),
            "batch_end": round(end, 3),
            "proc_sec": round(end - t0, 3),
            "latency_sec": None if d_at is None else round(end - d_at, 3),
            "backlog_files": sum(1 for c in list(dropped) if c > chunk_id),
        }
        state["metrics"].append(m)
        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["" if m[c] is None else m[c] for c in METRIC_COLS])
        log.info(
            "replay_stream batch=%d chunk=%d [%s, %s) rows=%d events=%d queries=%d buffer=%d "
            "proc_sec=%.2f latency_sec=%s backlog=%d",
            batch_id, chunk_id, m["chunk_start"], m["chunk_end"], m["n_rows"], m["n_events"],
            m["n_queries"], n_buffer, m["proc_sec"], m["latency_sec"], m["backlog_files"],
        )  # fmt: skip

    def handle(batch_df: object, batch_id: int) -> None:
        try:
            process(batch_df, int(batch_id))
            state["done"] += 1
        except Exception:
            state["error"] = True
            log.exception("replay_stream batch=%s ERROR", batch_id)
            raise

    return handle


def run_stream(spark: object, cfg: dict) -> dict:
    """staging의 청크를 재생하며 스트림을 돌린다. 모든 청크를 처리하거나 max_wait_sec가 지나면 멈추고 지표를 쓴다."""
    check_end_exclusive(cfg["end_exclusive"], cfg["test_year"])
    spark.conf.set("spark.sql.session.timeZone", cfg["session_timezone"])
    paths = run_paths(cfg)
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    n_total = sum(parse_chunk_id(n) is not None for n in os.listdir(paths["staging"]))
    if n_total == 0:
        raise ValueError(f"staging에 청크 파일이 없다: {paths['staging']} (--prepare 먼저)")
    metrics_path = os.path.join(paths["results"], "stream_metrics.csv")
    write_csv(metrics_path, list(METRIC_COLS), [])
    speedup = float(cfg["speedup"])
    interval = chunk_sec(cfg) / speedup if speedup > 0 else 0.0
    dropped: dict[int, float] = {}
    stop = threading.Event()
    state = {
        "buffer": None,
        "last_chunk": None,
        "max_seen": None,
        "metrics": [],
        "done": 0,
        "error": False,
    }
    handler = make_handler(spark, cfg, dropped, state, metrics_path)
    reader = (
        spark.readStream.schema(schemas()["stream"])
        .option("maxFilesPerTrigger", 1)
        .option("latestFirst", "false")
        .json(uri(paths["in"]))
    )
    log.info(
        "replay_stream start chunks=%d interval_sec=%.3f speedup=%s max_wait_sec=%s",
        n_total, interval, speedup, cfg["max_wait_sec"],
    )  # fmt: skip
    t_run = time.time()
    query = (
        reader.writeStream.foreachBatch(handler)
        .option("checkpointLocation", uri(paths["checkpoint"]))
        .start()
    )
    thread = threading.Thread(
        target=replay_files,
        args=(paths["staging"], paths["in"], interval, dropped, stop),
        daemon=True,
    )
    thread.start()
    progress: dict[int, dict] = {}
    timed_out = False
    while True:
        last = query.lastProgress
        if last and "batchId" in last:
            progress[last["batchId"]] = last
        if state["error"] or query.exception() is not None:
            break
        if state["done"] >= n_total:
            break
        if time.time() - t_run > float(cfg["max_wait_sec"]):
            timed_out = True
            log.warning("replay_stream max_wait_sec 도달: done=%d/%d", state["done"], n_total)
            break
        time.sleep(0.5)
    wall = time.time() - t_run
    stop.set()
    query.stop()
    for p in query.recentProgress:
        if isinstance(p, dict) and "batchId" in p:
            progress[p["batchId"]] = p
    with open(os.path.join(paths["results"], "stream_progress.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(
            json.dumps(progress[bid], ensure_ascii=False, default=str) + "\n"
            for bid in sorted(progress)
        )
    summary = summarize_metrics(state["metrics"], wall)
    write_csv(
        os.path.join(paths["results"], "stream_summary.csv"),
        list(SUMMARY_COLS),
        [[summary[c] for c in SUMMARY_COLS]],
    )
    log.info("replay_stream summary %s timed_out=%s", summary, timed_out)
    if state["error"]:
        raise RuntimeError("foreachBatch 처리 중 오류로 중단했다(위 로그 참조)")
    return {"summary": summary, "timed_out": timed_out, "done": state["done"], "n_total": n_total}


def prepare(spark: object, cfg: dict) -> None:
    """서버 이벤트 파일과 코호트에서 재생 구간(+warmup)을 읽어 청크 파일을 staging에 만든다."""
    from pyspark.sql import functions as F

    check_end_exclusive(cfg["end_exclusive"], cfg["test_year"])
    spark.conf.set("spark.sql.session.timeZone", cfg["session_timezone"])
    tz = cfg["session_timezone"]
    t0 = time.time()
    first = fmt_epoch(epoch(cfg["start"], tz) - warmup_seconds(cfg), tz)

    def read(path: str, cols: dict, ts_keys: tuple[str, ...]) -> object:
        raw = spark.read.parquet(path)
        if "year" in raw.columns:  # 시험 연도 파일은 디스크에서 읽지 않는다
            raw = raw.where(F.col("year") <= last_partition_year(cfg["end_exclusive"]))
        missing = [c for c in cols.values() if c not in raw.columns]
        if missing:
            raise ValueError(f"원천 열 없음: {missing} ({path}). 실제 열: {raw.columns}")
        return raw.select(
            *[
                (
                    F.date_format(F.col(src).cast("timestamp"), TS_FORMAT)
                    if key in ts_keys
                    else F.col(src).cast("string")
                ).alias(key)
                for key, src in cols.items()
            ],
            F.col(cols["call_ts"]).cast("timestamp").alias("_call"),
        )

    ev_df = read(cfg["events_path"], cfg["event_cols"], ("call_ts", "dspt_ts", "cbk_ts"))
    ev_df = ev_df.where((F.col("_call") >= first) & (F.col("_call") < cfg["end_exclusive"])).drop(
        "_call"
    )
    events = [r.asDict() for r in ev_df.collect()]
    q_df = read(cfg["cohort_path"], cfg["cohort_cols"], ("call_ts",))
    q_df = q_df.where((F.col("_call") >= cfg["start"]) & (F.col("_call") < cfg["end_exclusive"]))
    queries = [r.asDict() for r in q_df.drop("_call").collect()]
    log.info(
        "replay_prepare read events=%d queries=%d first=%s start=%s end=%s sec=%.1f",
        len(events), len(queries), first, cfg["start"], cfg["end_exclusive"], time.time() - t0,
    )  # fmt: skip
    rows, stats = build_stream_rows(events, queries, cfg)
    paths = run_paths(cfg)
    n_files = write_chunks(rows, paths["staging"])
    result = {
        **stats,
        "stream_rows": len(rows),
        "chunk_files": n_files,
        "chunk_sec": chunk_sec(cfg),
    }
    write_csv(
        os.path.join(paths["results"], "replay_prepare.csv"),
        ["item", "value"],
        [[k, v] for k, v in result.items()],
    )
    log.info("replay_prepare %s sec=%.1f -> %s", result, time.time() - t0, paths["staging"])


def read_out(spark: object, cfg: dict) -> list[dict]:
    """out/batch_id=N/ 전부를 읽어 행 dict 목록으로(파티션 열 충돌을 피하려고 폴더를 하나씩 나열해 읽는다)."""
    out = run_paths(cfg)["out"]
    dirs = (
        sorted(
            (os.path.join(out, n) for n in os.listdir(out) if n.startswith("batch_id=")),
            key=lambda p: int(p.rsplit("=", 1)[1]),
        )
        if os.path.isdir(out)
        else []
    )
    if not dirs:
        return []
    df = spark.read.parquet(*[uri(d) for d in dirs]).select("call_id", "dclr_str", *COUNT_COLS)
    return [r.asDict() for r in df.collect()]


def compare(spark: object, cfg: dict) -> dict:
    """스트림 out/ 전체와 서버 배치 활동량(dclr_str ∈ [start, end))을 call_id 단위로 대조해 CSV로 쓴다."""
    from pyspark.sql import functions as F

    check_end_exclusive(cfg["end_exclusive"], cfg["test_year"])
    t0 = time.time()
    stream = read_out(spark, cfg)
    batch_df = (
        spark.read.parquet(cfg["batch_activity_path"])
        .where((F.col("dclr_str") >= cfg["start"]) & (F.col("dclr_str") < cfg["end_exclusive"]))
        .select("call_id", "dclr_str", *COUNT_COLS)
    )
    batch = [r.asDict() for r in batch_df.collect()]
    report, sample = compare_counts(batch, stream)
    write_compare(run_paths(cfg)["results"], report, sample)
    log.info("replay_compare %s sec=%.1f", report, time.time() - t0)
    return report


def write_compare(results_dir: str, report: dict, sample: list[dict]) -> None:
    """대조 보고와 불일치 표본을 CSV로 쓴다."""
    write_csv(
        os.path.join(results_dir, "replay_compare.csv"),
        ["item", "value"],
        [[k, v] for k, v in report.items()],
    )
    header = ["call_id", "kind"] + [
        f"{n}_{c}" for n in ("batch", "stream") for c in ("dclr_str", *COUNT_COLS)
    ]
    write_csv(
        os.path.join(results_dir, "replay_mismatch_sample.csv"),
        header,
        [[s.get(h) for h in header] for s in sample],
    )


def self_check(spark: object, cfg: dict) -> bool:
    """합성 이벤트를 base_dir/selfcheck에 청크 7분으로 써 실제 run 경로로 돌리고 simulate·reference와 대조한다."""
    sc = cfg["self_check"]
    sub = {
        **cfg,
        "base_dir": os.path.join(cfg["base_dir"], "selfcheck"),
        "chunk_minutes": sc["chunk_minutes"],
        "speedup": sc["speedup"],
        "start": SYNTH_START,
        "end_exclusive": SYNTH_END,
        "max_wait_sec": min(float(cfg["max_wait_sec"]), 600),
    }
    shutil.rmtree(sub["base_dir"], ignore_errors=True)
    events, queries = synthetic_events(42, chunk_sec(sub))
    rows, stats = build_stream_rows(events, queries, sub)
    paths = run_paths(sub)
    n_files = write_chunks(rows, paths["staging"])
    log.info("replay_prepare selfcheck rows=%d chunk_files=%d %s", len(rows), n_files, stats)
    ok = True
    sim = simulate(split_chunks(rows), sub)
    ref = reference_counts(events, [q for q in queries if q["call_id"] in sim], sub)
    ok &= sim == ref
    log.info(
        "replay_compare selfcheck simulate_vs_reference queries=%d equal=%s", len(sim), sim == ref
    )
    result = run_stream(spark, sub)
    got = {r["call_id"]: tuple(int(r[c]) for c in COUNT_COLS) for r in read_out(spark, sub)}
    bad = [k for k in ref if got.get(k) != ref[k]]
    extra = sorted(set(got) - set(ref))
    log.info(
        "replay_compare selfcheck stream_vs_reference queries=%d stream=%d mismatches=%d extra=%d done=%d/%d",
        len(ref), len(got), len(bad), len(extra), result["done"], result["n_total"],
    )  # fmt: skip
    for k in bad[:5]:
        log.info("replay_compare mismatch %s stream=%s ref=%s", k, got.get(k), ref[k])
    ok &= not bad and not extra and not result["timed_out"] and len(got) == len(ref)
    fixed = {k: ref[k][4] for k in ("qopen", "self1")}
    open_ok = all(v == 3 for v in fixed.values())
    log.info("replay_compare selfcheck open hand check %s %s", fixed, "PASS" if open_ok else "FAIL")
    ok &= open_ok
    print("SELF-CHECK", "PASS" if ok else "FAIL")
    return bool(ok)


def main() -> None:
    """CLI: SparkSession을 열어 자가 점검·청크 준비·스트림 재생·배치 대조 중 하나를 실행한다."""
    from pyspark.sql import SparkSession

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/server/replay_stream.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-check", action="store_true", help="합성 이벤트로 전체 경로 점검")
    mode.add_argument("--prepare", action="store_true", help="청크 파일을 staging에 만든다")
    mode.add_argument("--run", action="store_true", help="staging 청크를 재생하며 스트림을 돌린다")
    mode.add_argument("--compare", action="store_true", help="스트림 결과와 서버 배치 결과 대조")
    parser.add_argument(
        "--fresh", action="store_true", help="--run: in/out/state/checkpoint 삭제 후 시작"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["replay_stream"]
    spark = (
        SparkSession.builder.appName("replay_stream")
        .config("spark.sql.session.timeZone", cfg["session_timezone"])
        .config("spark.sql.shuffle.partitions", int(cfg["shuffle_partitions"]))
        .getOrCreate()
    )
    if args.self_check:
        sys.exit(0 if self_check(spark, cfg) else 1)
    if args.prepare:
        prepare(spark, cfg)
    elif args.run:
        if args.fresh:
            fresh_reset(cfg["base_dir"])
        run_stream(spark, cfg)
    else:
        sys.exit(0 if compare(spark, cfg)["total_mismatch"] == 0 else 1)


if __name__ == "__main__":
    main()
