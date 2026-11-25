"""서버 단독 실행용 Spark 활동량 계산(프로젝트 코드 import 없음: pyspark, yaml, 표준 라이브러리만 쓴다. 서버에 pandas 없음).

ems_seoul_all(정제 전, 취소 포함)에서 3층 활동량 4개와 복귀 전 출동기록 수(open_dspt_at_t, D-024)를
코호트 전 행에 대해 **원래 건수**로 계산한다. 누락일 NaN 마스크는 로컬에서 공용 함수(gap_overlap)로
씌운다(D-020 6번). 일별·시간별 건수와 이상 출동 연도별 집계를 함께 만든다. 정의는 명세 3.4·3.5절.
year 파티션이 있으면 시험 연도 파일은 읽지 않는다(규칙 3).
  spark-submit --master local[4] --driver-memory 12g activity_spark.py --config activity_spark.yaml
  spark-submit --master local[4] --driver-memory 12g activity_spark.py --config activity_spark.yaml --self-check
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import random
import sys
import time
from datetime import date, datetime, timedelta

import yaml

log = logging.getLogger(__name__)

TS_FORMAT = "yyyy-MM-dd HH:mm:ss"
PY_TS_FORMAT = "%Y-%m-%d %H:%M:%S"
SEC_PER_DAY = 86400
LAYERS = ("city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60")
OPEN_COL = "open_dspt_at_t"
CBK_KEYS = ("cbk_ymd", "cbk_tm")


def check_end_exclusive(
    end_exclusive: object, test_year: int, confirm_freeze: bool = False
) -> None:
    """끝(제외)이 시험 연도 1월 1일보다 뒤면 ValueError(동결 확인 플래그가 있으면 통과). 날짜로 비교한다."""
    end = date.fromisoformat(str(end_exclusive)[:10])
    if end > date(int(test_year), 1, 1) and not confirm_freeze:
        raise ValueError(f"끝({end_exclusive})이 시험 연도 {test_year}를 넘는다")


def last_partition_year(end_exclusive: object) -> int:
    """끝(제외) 직전 날짜의 연도. 이 연도를 넘는 year 파티션 파일은 읽지 않는다(규칙 3)."""
    end = date.fromisoformat(str(end_exclusive)[:10])
    return (end - timedelta(days=1)).year


def restore_cbk_py(
    dspt: datetime | None, ymd: str | None, tm: str | None, max_hours: float = 12.0
) -> datetime | None:
    """복귀 시각 복원의 순수 파이썬 기준(명세 3.5). 실패는 None. export_events.py와 같은 규칙."""
    if dspt is None or tm is None:
        return None
    t = str(tm).zfill(6)
    day = str(ymd) if ymd is not None else f"{dspt.year:04d}{dspt.month:02d}{dspt.day:02d}"
    try:
        raw = datetime.strptime(day + t, "%Y%m%d%H%M%S")
    except ValueError:
        return None
    cbk = raw + timedelta(days=1) if ymd is None and raw < dspt else raw
    lag = (cbk - dspt).total_seconds()
    return cbk if 0 < lag <= max_hours * 3600 else None


def cbk_column(dspt: object, ymd: object, tm: object, max_hours: float) -> object:
    """복귀 시각 복원 Spark 식. cbk_ymd 없으면 출동일+cbk_tm(출동 시각보다 앞서면 다음 날). 0 < 복귀-출동 <= max_hours가 아니면 null."""
    from pyspark.sql import functions as F

    ymd_s = ymd.cast("string")
    day = F.coalesce(ymd_s, F.date_format(dspt, "yyyyMMdd"))
    raw = F.to_timestamp(F.concat(day, F.lpad(tm.cast("string"), 6, "0")), "yyyyMMddHHmmss")
    cbk = F.when(ymd_s.isNull() & (raw < dspt), raw + F.expr("INTERVAL 1 DAY")).otherwise(raw)
    lag = cbk.cast("long") - dspt.cast("long")
    return F.when((lag > 0) & (lag <= max_hours * 3600), cbk)


def as_timestamp(column: object, type_name: str) -> object:
    """timestamp가 아닌 열(TIMESTAMP_NTZ·문자열·날짜)을 timestamp로 맞춰 long 변환이 되게 한다."""
    return column if type_name == "timestamp" else column.cast("timestamp")


def read_source(
    spark: object,
    path: str,
    cols: dict,
    cfg: dict,
    need_dspt: bool = True,
    apply_range: bool = True,
) -> object:
    """parquet를 읽자마자 신고 시각 범위로 거른다(시험 연도 미포함, 첫 action 전)."""
    from pyspark.sql import functions as F

    raw = spark.read.parquet(path)
    if "year" in raw.columns:  # 파티션 가지치기: 시험 연도 파일은 디스크에서 읽지 않는다
        raw = raw.where(F.col("year") <= last_partition_year(cfg["end_exclusive"]))
    wanted = [v for k, v in cols.items() if need_dspt or k not in ("dspt_ts", *CBK_KEYS)]
    missing = [c for c in wanted if c not in raw.columns]
    if missing:
        raise ValueError(f"원천 열 없음: {missing} ({path}). 실제 열: {raw.columns}")
    types = {c: raw.schema[c].dataType.simpleString() for c in wanted}
    log.info("schema %s %s", path, types)
    dspt = (
        as_timestamp(F.col(cols["dspt_ts"]), types[cols["dspt_ts"]])
        if need_dspt
        else F.lit(None).cast("timestamp")
    )
    if need_dspt and all(k in cols for k in CBK_KEYS):
        cbk = cbk_column(
            dspt, F.col(cols["cbk_ymd"]), F.col(cols["cbk_tm"]), float(cfg["cbk_max_hours"])
        )
    else:
        cbk = F.lit(None).cast("timestamp")
    df = raw.select(
        F.col(cols["call_id"]).cast("string").alias("call_id"),
        as_timestamp(F.col(cols["call_ts"]), types[cols["call_ts"]]).alias("call_ts"),
        dspt.alias("dspt_ts"),
        cbk.alias("cbk_ts"),
        F.col(cols["sgg"]).alias("sgg"),
        F.col(cols["center_id"]).alias("center_id"),
    )
    if not apply_range:
        return df
    return df.where(
        F.col("call_ts").isNotNull()
        & (F.col("call_ts") >= cfg["start"])
        & (F.col("call_ts") < cfg["end_exclusive"])
    )


def window_count(union: object, part_cols: list[str], window_sec: int, name: str) -> object:
    """이벤트(is_ev=1)와 질의(is_ev=0)를 합친 표에서 질의 행마다 [t-창, t) 이벤트 수를 센다."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    w = Window.partitionBy(*part_cols).orderBy("ts_sec").rangeBetween(-window_sec, -1)
    counted = union.withColumn(name, F.coalesce(F.sum("is_ev").over(w), F.lit(0)))
    return counted.where(F.col("is_ev") == 0).select("call_id", name)


def layer_inputs(events: object, queries: object, ev_col: str, key: str | None) -> object:
    """층 하나의 이벤트·질의. 키 층은 키가 null인 이벤트를 빼므로 null 키 질의는 0건이 된다."""
    from pyspark.sql import functions as F

    keep = F.col(ev_col).isNotNull()
    if key:
        keep = keep & F.col(key).isNotNull()
    ev = events.where(keep).select(
        F.lit(None).cast("string").alias("call_id"),
        F.col(ev_col).cast("long").alias("ts_sec"),
        F.lit(1).alias("is_ev"),
        *([F.col(key)] if key else []),
    )
    q = queries.select(
        "call_id",
        F.col("t_sec").alias("ts_sec"),
        F.lit(0).alias("is_ev"),
        *([F.col(key)] if key else []),
    )
    return ev, q


def with_day_part(ev: object, q: object, window_sec: int) -> object:
    """도시 층: 날짜 파티션을 붙이고 하루 끝 window_sec 이벤트를 다음 날 파티션에 복제해 합친다."""
    from pyspark.sql import functions as F

    day = F.floor(F.col("ts_sec") / SEC_PER_DAY)
    main = ev.withColumn("part", day)
    copy = ev.where(F.col("ts_sec") % SEC_PER_DAY >= SEC_PER_DAY - window_sec).withColumn(
        "part", day + 1
    )
    return main.unionByName(copy).unionByName(q.withColumn("part", day))


def open_dspt_count(events: object, queries: object) -> object:
    """질의마다 같은 센터에서 dspt < t < cbk인 유효 기록 수(call_id, open_dspt_at_t).

    유효 기록은 dspt_ok(0~180분 규칙)이면서 cbk_ts가 있는 것. 센터별로 시작(+1)·종료(-1)·질의를 한 시간축에 놓고
    count(dspt < t) - count(cbk <= t)를 센다. 자기 기록은 dspt >= call_ts = t라 시작(< t)에 들어가지 않고
    cbk > dspt >= t라 종료(<= t)에도 들어가지 않아 저절로 빠진다. 센터 키가 null인 질의는 결과에 없다.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    ev = events.where(F.col("center_id").isNotNull() & F.col("cbk_ok").isNotNull())

    def part(ts: object, is_start: int, is_end: int) -> object:
        return ev.select(
            F.lit(None).cast("string").alias("call_id"),
            ts.cast("long").alias("ts_sec"),
            F.lit(is_start).alias("is_start"),
            F.lit(is_end).alias("is_end"),
            F.lit(0).alias("is_q"),
            "center_id",
        )

    q = queries.where(F.col("center_id").isNotNull()).select(
        "call_id",
        F.col("t_sec").alias("ts_sec"),
        F.lit(0).alias("is_start"),
        F.lit(0).alias("is_end"),
        F.lit(1).alias("is_q"),
        "center_id",
    )
    union = part(F.col("dspt_ok"), 1, 0).unionByName(part(F.col("cbk_ok"), 0, 1)).unionByName(q)
    base = Window.partitionBy("center_id").orderBy("ts_sec")
    counted = union.withColumn(
        "n_start", F.sum("is_start").over(base.rangeBetween(Window.unboundedPreceding, -1))
    ).withColumn("n_end", F.sum("is_end").over(base.rangeBetween(Window.unboundedPreceding, 0)))
    n_open = F.coalesce(F.col("n_start"), F.lit(0)) - F.coalesce(F.col("n_end"), F.lit(0))
    return counted.where(F.col("is_q") == 1).select("call_id", n_open.alias(OPEN_COL))


def compute_activity(events: object, queries: object, cfg: dict) -> object:
    """질의(call_id, dclr_str, t_sec, sgg, center_id)마다 활동량 4개와 복귀 전 출동기록 수의 원래 건수를 센다. 키가 null이면 0."""
    from pyspark.sql import functions as F

    window = int(cfg["window_min"]) * 60
    max_lag = int(cfg["dspt_max_lag_min"]) * 60
    lag = F.col("dspt_ts").cast("long") - F.col("call_ts").cast("long")
    ev = events.select(
        "call_ts",
        "sgg",
        "center_id",
        F.when(lag.between(0, max_lag), F.col("dspt_ts")).alias("dspt_ok"),
        F.when(lag.between(0, max_lag), F.col("cbk_ts")).alias("cbk_ok"),
    )

    def build(ev_col: str, key: str | None, name: str) -> object:
        e, q = layer_inputs(ev, queries, ev_col, key)
        if key is None:
            return window_count(with_day_part(e, q, window), ["part"], window, name)
        return window_count(e.unionByName(q), [key], window, name)

    out = queries.select("call_id", "dclr_str")
    for ev_col, key, name in (
        ("call_ts", None, "city_calls_60"),
        ("call_ts", "sgg", "sgg_calls_60"),
        ("dspt_ok", "sgg", "sgg_dspt_60"),
        ("dspt_ok", "center_id", "center_dspt_60"),
    ):
        out = out.join(build(ev_col, key, name), "call_id", "left")
    out = out.join(open_dspt_count(ev, queries), "call_id", "left")
    out = out.withColumn(OPEN_COL, F.coalesce(F.col(OPEN_COL), F.lit(0)))
    return out.select(
        "call_id", "dclr_str", *[F.col(c).cast("double").alias(c) for c in (*LAYERS, OPEN_COL)]
    )


def write_csv(path: str, header: list[str], rows: list) -> None:
    """작은 집계 결과를 CSV로 쓴다(서버에 pandas가 없어 표준 라이브러리만 사용)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def daily_counts(events: object, cfg: dict) -> list[tuple[str, int]]:
    """ems_seoul_all의 신고 일별 건수 [(YYYY-mm-dd, n)]. 0건인 날도 채운다."""
    from pyspark.sql import functions as F

    key = F.date_format(F.col("call_ts"), "yyyy-MM-dd").alias("date")
    got = {r["date"]: r["count"] for r in events.groupBy(key).count().collect()}
    day, end = date.fromisoformat(cfg["start"][:10]), date.fromisoformat(cfg["end_exclusive"][:10])
    out = []
    while day < end:
        s = day.isoformat()
        out.append((s, int(got.get(s, 0))))
        day += timedelta(days=1)
    return out


def hourly_counts(events: object, cfg: dict) -> list[tuple[str, int]]:
    """ems_seoul_all의 신고 시간별 건수 [(YYYY-mm-dd HH:00:00, n)]. 0건인 시간도 채운다."""
    from pyspark.sql import functions as F

    key = F.date_format(F.date_trunc("hour", F.col("call_ts")), TS_FORMAT).alias("hour")
    got = {r["hour"]: r["count"] for r in events.groupBy(key).count().collect()}
    t = datetime.fromisoformat(cfg["start"][:10])
    end = datetime.fromisoformat(cfg["end_exclusive"][:10])
    out = []
    while t < end:
        s = t.strftime(PY_TS_FORMAT)
        out.append((s, int(got.get(s, 0))))
        t += timedelta(hours=1)
    return out


def run_counts_only_final(spark: object, cfg: dict, confirm_freeze: bool) -> None:
    """동결 후 2025 신고 일별·시간별 건수만 CSV로 쓴다(D-023 3번). 활동량·라벨은 만들지 않는다."""
    a = cfg["activity_spark"]
    if not confirm_freeze:
        raise ValueError(
            "--counts-only --final은 동결(freeze-v1) 후에만 쓴다: --confirm-freeze 필요"
        )
    final = {**a, "start": a["final_start"], "end_exclusive": a["final_end_exclusive"]}
    check_end_exclusive(final["end_exclusive"], a["test_year"], confirm_freeze=True)
    if not str(final["start"]).startswith(str(a["test_year"])):
        raise ValueError(f"final_start {final['start']}가 시험 연도 {a['test_year']}가 아니다")
    spark.conf.set("spark.sql.session.timeZone", a["session_timezone"])
    os.makedirs(a["results_dir"], exist_ok=True)
    t0 = time.time()
    events = read_source(spark, a["source_path"], a["source_cols"], final, need_dspt=False).cache()
    log.info("final counts events rows=%d sec=%.1f", events.count(), time.time() - t0)
    daily = daily_counts(events, final)
    hourly = hourly_counts(events, final)
    year = a["test_year"]
    write_csv(
        os.path.join(a["results_dir"], f"ems_seoul_all_daily_counts_{year}.csv"),
        ["date", "n_rows"],
        daily,
    )
    write_csv(
        os.path.join(a["results_dir"], f"ems_seoul_all_hourly_counts_{year}.csv"),
        ["hour", "n_rows"],
        hourly,
    )
    log.info(
        "final counts days=%d zero_days=%d hours=%d zero_hours=%d",
        len(daily),
        sum(n == 0 for _, n in daily),
        len(hourly),
        sum(n == 0 for _, n in hourly),
    )


def boundary_rows(spark: object, cfg: dict) -> dict:
    """데이터 시작 경계: 원본 전체에서 start 이전·경계 구간 행 수와 최소 신고 시각."""
    from pyspark.sql import functions as F

    cols = cfg["source_cols"]
    raw = spark.read.parquet(cfg["source_path"])
    if "year" in raw.columns:
        raw = raw.where(F.col("year") <= last_partition_year(cfg["end_exclusive"]))
    ts = as_timestamp(F.col(cols["call_ts"]), raw.schema[cols["call_ts"]].dataType.simpleString())
    lo, start = cfg["boundary_check_start"], cfg["start"]
    row = raw.agg(
        F.count("*").alias("n_raw"),
        F.sum(ts.isNull().cast("int")).alias("n_call_null"),
        F.sum((ts >= lo).cast("int")).alias("n_since_boundary_start"),
        F.sum(((ts >= lo) & (ts < start)).cast("int")).alias("n_boundary_window"),
        F.sum((ts < start).cast("int")).alias("n_before_start"),
        F.date_format(F.min(ts), TS_FORMAT).alias("min_call_ts"),
    ).collect()[0]
    return row.asDict()


def anomaly_counts(events: object, cfg: dict) -> list[dict]:
    """신고 연도별 이상 출동 집계(행 dict 목록)."""
    from pyspark.sql import functions as F

    max_lag = int(cfg["dspt_max_lag_min"]) * 60
    lag = F.col("dspt_ts").cast("long") - F.col("call_ts").cast("long")
    has = F.col("dspt_ts").isNotNull()
    out = events.groupBy(F.year("call_ts").alias("year")).agg(
        F.count("*").alias("n_events"),
        F.sum((~has).cast("int")).alias("n_dspt_null"),
        F.sum((has & (lag < 0)).cast("int")).alias("n_before_call"),
        F.sum((has & (lag > max_lag)).cast("int")).alias("n_over_lag"),
        F.sum((has & (F.year("dspt_ts") != F.year("call_ts"))).cast("int")).alias(
            "n_year_mismatch"
        ),
        F.sum((has & ((F.year("dspt_ts") < 1678) | (F.year("dspt_ts") > 2261))).cast("int")).alias(
            "n_unparsable_in_pandas"
        ),
        F.sum((has & lag.between(0, max_lag)).cast("int")).alias("n_dspt_included"),
    )
    return [r.asDict() for r in out.orderBy("year").collect()]


def run(spark: object, cfg: dict) -> None:
    """활동량(원래 건수)·일별·시간별 건수·이상 출동 집계를 계산해 저장한다."""
    from pyspark.sql import functions as F

    a = cfg["activity_spark"]
    check_end_exclusive(a["end_exclusive"], a["test_year"])
    spark.conf.set("spark.sql.session.timeZone", a["session_timezone"])
    os.makedirs(a["results_dir"], exist_ok=True)

    t0 = time.time()
    log.info("boundary %s sec=%.1f", boundary_rows(spark, a), time.time() - t0)

    t0 = time.time()
    events = read_source(spark, a["source_path"], a["source_cols"], a).cache()
    n_events = events.count()
    log.info("events rows=%d sec=%.1f", n_events, time.time() - t0)
    has_dspt = F.col("dspt_ts").isNotNull()
    cbk_row = events.agg(
        F.sum(has_dspt.cast("int")).alias("n_dspt"),
        F.sum((has_dspt & F.col("cbk_ts").isNotNull()).cast("int")).alias("n_cbk_restored"),
    ).collect()[0]
    log.info(
        "cbk restored n_dspt=%d n_restored=%d rate=%.4f",
        cbk_row["n_dspt"],
        cbk_row["n_cbk_restored"],
        cbk_row["n_cbk_restored"] / max(cbk_row["n_dspt"], 1),
    )

    t0 = time.time()
    daily = daily_counts(events, a)
    write_csv(
        os.path.join(a["results_dir"], "ems_seoul_all_daily_counts.csv"), ["date", "n_rows"], daily
    )
    zero = [d for d, n in daily if n == 0]
    log.info("daily_counts days=%d zero_days=%d sec=%.1f", len(daily), len(zero), time.time() - t0)
    log.info("zero_days_sample=%s", zero[:40])

    t0 = time.time()
    hourly = hourly_counts(events, a)
    write_csv(
        os.path.join(a["results_dir"], "ems_seoul_all_hourly_counts.csv"),
        ["hour", "n_rows"],
        hourly,
    )
    zero_hours = [(h,) for h, n in hourly if n == 0]
    write_csv(os.path.join(a["results_dir"], "ems_seoul_all_zero_hours.csv"), ["hour"], zero_hours)
    log.info(
        "hourly_counts hours=%d zero_hours=%d sec=%.1f",
        len(hourly),
        len(zero_hours),
        time.time() - t0,
    )

    t0 = time.time()
    anomalies = anomaly_counts(events, a)
    header = list(anomalies[0]) if anomalies else ["year"]
    write_csv(
        os.path.join(a["results_dir"], "activity_event_anomalies.csv"),
        header,
        [[r[k] for k in header] for r in anomalies],
    )
    log.info("anomalies years=%d sec=%.1f", len(anomalies), time.time() - t0)

    t0 = time.time()
    cohort = read_source(spark, a["cohort_path"], a["source_cols"], a, need_dspt=False).select(
        "call_id",
        F.date_format("call_ts", TS_FORMAT).alias("dclr_str"),
        F.col("call_ts").cast("long").alias("t_sec"),
        "sgg",
        "center_id",
    )
    n_total = cohort.count()
    n_null_id = cohort.where(F.col("call_id").isNull()).count()
    queries = cohort.where(F.col("call_id").isNotNull()).cache()
    n_q = n_total - n_null_id
    n_dup = n_q - queries.select("call_id").distinct().count()
    if n_dup:
        raise ValueError(f"코호트 call_id 중복 {n_dup}건: call_id로 결과를 붙일 수 없다")
    n_null = queries.where(F.col("sgg").isNull() | F.col("center_id").isNull()).count()
    log.info(
        "queries total=%d null_call_id_excluded=%d rows=%d null_key_rows=%d sec=%.1f",
        n_total,
        n_null_id,
        n_q,
        n_null,
        time.time() - t0,
    )

    t0 = time.time()
    result = compute_activity(events, queries, a)
    result.write.mode("overwrite").parquet(a["out_path"])
    saved = spark.read.parquet(a["out_path"])
    n_out = saved.count()
    log.info(
        "activity rows in=%d out=%d sec=%.1f -> %s", n_q, n_out, time.time() - t0, a["out_path"]
    )
    assert n_out == n_q, f"질의 행 수가 바뀌었다: in={n_q} out={n_out}"
    cols = (*LAYERS, OPEN_COL)
    nan_rates = saved.agg(*[F.avg(F.col(c).isNull().cast("int")).alias(c) for c in cols])
    log.info("null_rate %s", nan_rates.collect()[0].asDict())
    open_stats = saved.agg(
        F.avg(OPEN_COL).alias("mean"),
        F.max(OPEN_COL).alias("max"),
        F.avg((F.col(OPEN_COL) > 0).cast("int")).alias("share_positive"),
        F.sum((F.col(OPEN_COL) < 0).cast("int")).alias("n_negative"),
    )
    log.info("open_dspt_at_t %s", open_stats.collect()[0].asDict())


def reference_counts(events: list[dict], queries: list[dict], cfg: dict) -> dict[str, tuple]:
    """순수 파이썬 정의(D-020, D-024): 활동량은 [t-창, t) 반열린 구간·출동 0~lag분만, 마지막 값은 복귀 전 출동기록 수. call_id별 5개 튜플."""
    window = timedelta(minutes=int(cfg["window_min"]))
    limit = timedelta(minutes=int(cfg["dspt_max_lag_min"]))
    max_hours = float(cfg["cbk_max_hours"])
    out = {}
    for q in queries:
        t = q["t"]
        n_city = n_sgg = n_sgg_d = n_cen_d = n_open = 0
        for e in events:
            d = e["dspt_ts"]
            cbk = restore_cbk_py(d, e.get("cbk_ymd"), e.get("cbk_tm"), max_hours)
            valid = d is not None and timedelta(0) <= d - e["call_ts"] <= limit and cbk is not None
            same_center = q["center_id"] is not None and e["center_id"] == q["center_id"]
            if valid and same_center and e["call_id"] != q["call_id"] and d < t < cbk:
                n_open += 1
            if t - window <= e["call_ts"] < t:
                n_city += 1
                n_sgg += q["sgg"] is not None and e["sgg"] == q["sgg"]
            if d is not None and timedelta(0) <= d - e["call_ts"] <= limit and t - window <= d < t:
                n_sgg_d += q["sgg"] is not None and e["sgg"] == q["sgg"]
                n_cen_d += q["center_id"] is not None and e["center_id"] == q["center_id"]
        out[q["call_id"]] = (n_city, n_sgg, n_sgg_d, n_cen_d, n_open)
    return out


def fmt(x: datetime | None) -> str | None:
    """datetime을 'YYYY-MM-DD HH:MM:SS'로(연도는 항상 4자리). None은 None."""
    return None if x is None else f"{x.year:04d}" + x.strftime("-%m-%d %H:%M:%S")


def raw_cbk(cbk: datetime | None, rng: random.Random, with_ymd: bool = True) -> tuple:
    """복귀 시각을 원본 형태(cbk_ymd 문자열 또는 None, 앞 0이 빠질 수 있는 cbk_tm 문자열)로 바꾼다."""
    if cbk is None:
        return None, None
    ymd = f"{cbk.year:04d}{cbk.month:02d}{cbk.day:02d}" if with_ymd else None
    tm = cbk.strftime("%H%M%S")
    return ymd, (str(int(tm)) if rng.random() < 0.5 else tm)


def synthetic_data(seed: int = 42, n_events: int = 400, n_queries: int = 150) -> tuple[list, list]:
    """자가 점검용 합성 이벤트·질의. 경계·같은 초·취소·null 키·연도 0202·180분 경계·복귀 시각 경우를 포함한다."""
    rng = random.Random(seed)
    base = datetime(2022, 2, 28, 22, 0, 0)
    span = 3 * SEC_PER_DAY
    sggs, centers = ["가구", "나구", "다구", None], ["A", "B", "C", None]
    events = []
    for i in range(n_events):
        call = base + timedelta(seconds=rng.randrange(span))
        kind = rng.random()
        if kind < 0.15:
            dspt = None
        elif kind < 0.2:
            dspt = datetime(202, call.month, call.day, call.hour, call.minute, call.second)
        else:
            dspt = call + timedelta(seconds=rng.randrange(-1800, 14000))
        cbk = None
        if dspt is not None and rng.random() > 0.1:
            cbk = dspt + timedelta(seconds=rng.randrange(-900, 15 * 3600))
        ymd, tm = raw_cbk(cbk, rng, with_ymd=rng.random() < 0.6)
        events.append(
            {
                "call_id": f"e{i}",
                "call_ts": call,
                "dspt_ts": dspt,
                "cbk_ymd": ymd,
                "cbk_tm": tm,
                "sgg": rng.choice(sggs),
                "center_id": rng.choice(centers),
            }
        )
    t = datetime(
        2022, 3, 1, 0, 0, 0
    )  # 질의 시각. 자정 경계, 창 경계, 같은 초, 180분 경계를 직접 만든다
    m = timedelta(minutes=1)
    s = timedelta(seconds=1)
    h = timedelta(hours=1)
    hand = [
        (t - 60 * m, t - 55 * m),  # 창 시작 경계는 포함
        (t - 60 * m - s, None),  # 창 밖 1초, 취소
        (t, t + 2 * m),  # 같은 초는 제외
        (t - s, t - s),  # 출동 0분은 포함
        (t - 200 * m, t - 20 * m),  # 출동 180분은 포함
        (t - 230 * m, t - 49 * m),  # 출동 181분은 제외
        (t - 10 * m, t - 11 * m),  # 출동이 신고보다 앞서면 제외
        (t - 10 * m, datetime(202, 2, 28, 23, 50, 0)),  # 연도 0202
        (t + 5 * m, None),  # 미래
    ]
    for j, (call, dspt) in enumerate(hand):
        events.append(
            {
                "call_id": f"h{j}",
                "call_ts": call,
                "dspt_ts": dspt,
                "cbk_ymd": None,
                "cbk_tm": None,
                "sgg": "가구",
                "center_id": "A",
            }
        )
    # 복귀 전 출동기록 수 경계 사례(센터 O). 기대값은 질의 qopen(t)에서 포함 여부로 정해진다
    day = {"with_ymd": True, "no_ymd": False}
    open_cases = [
        ("o_in", t - 20 * m, t - 10 * m, t + 10 * m, day["with_ymd"]),  # 진행 중: 포함
        ("o_dspt_eq_t", t - 5 * m, t, t + 5 * m, day["with_ymd"]),  # dspt = t: 제외
        ("o_cbk_eq_t", t - 40 * m, t - 30 * m, t, day["with_ymd"]),  # cbk = t: 제외
        ("o_1s", t - 3 * m, t - s, t + s, day["with_ymd"]),  # 1초 차이로 포함
        ("o_fail_12h", t - 40 * m, t - 30 * m, t - 30 * m + 13 * h, day["with_ymd"]),  # 12시간 초과
        ("o_ok_12h", t - 11 * h - 5 * m, t - 11 * h, t + 1 * h, day["with_ymd"]),  # 12시간 정확히
        ("o_over_12h_1s", t - 11 * h - 5 * m, t - 11 * h, t + 1 * h + s, day["with_ymd"]),
        ("o_before_call", t - 10 * m, t - 20 * m, t + 20 * m, day["with_ymd"]),  # 이상 출동
        ("o_over_lag", t - 7 * h - s, t - 4 * h, t + 1 * h, day["with_ymd"]),  # 출동 180분 초과
        ("o_midnight", t - 40 * m, t - 30 * m, t + 15 * m, day["no_ymd"]),  # 복귀일 없음, 자정 넘김
        ("o_reverse", t - 40 * m, t - 30 * m, t - 31 * m, day["with_ymd"]),  # 복귀가 출동보다 앞섬
    ]
    for cid, call, dspt, cbk, with_ymd in open_cases:
        ymd, tm = raw_cbk(cbk, rng, with_ymd)
        events.append(
            {
                "call_id": cid,
                "call_ts": call,
                "dspt_ts": dspt,
                "cbk_ymd": ymd,
                "cbk_tm": tm,
                "sgg": "가구",
                "center_id": "O",
            }
        )
    own = {  # t 시점 질의의 자기 기록: dspt > call = t. 센터 O에서 자기 제외가 필요한 경우
        "call_id": "self1",
        "call_ts": t,
        "dspt_ts": t + 3 * m,
        "cbk_ymd": f"{t.year:04d}{t.month:02d}{t.day:02d}",
        "cbk_tm": "2000",
        "sgg": "가구",
        "center_id": "O",
    }
    events.append(own)
    queries = []
    for i in range(n_queries):
        if i % 3 == 0:  # 이벤트 자신의 신고 질의: 같은 call_id, 같은 센터(자기 제외 점검)
            e = events[i // 3]
            queries.append(
                {
                    "call_id": e["call_id"],
                    "t": e["call_ts"],
                    "sgg": e["sgg"],
                    "center_id": e["center_id"],
                }
            )
            continue
        ts = base + timedelta(seconds=rng.randrange(span))
        queries.append(
            {"call_id": f"q{i}", "t": ts, "sgg": rng.choice(sggs), "center_id": rng.choice(centers)}
        )
    queries.append({"call_id": "qmid", "t": t, "sgg": "가구", "center_id": "A"})
    queries.append({"call_id": "qnull", "t": t, "sgg": None, "center_id": None})
    queries.append({"call_id": "qopen", "t": t, "sgg": "가구", "center_id": "O"})
    queries.append({"call_id": "self1", "t": t, "sgg": "가구", "center_id": "O"})  # 자기 기록
    return events, queries


def self_check(spark: object, cfg: dict) -> bool:
    """서버 스키마 점검과 합성 데이터 동치 검사. 모두 통과하면 True."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType

    a = cfg["activity_spark"]
    spark.conf.set("spark.sql.session.timeZone", a["session_timezone"])
    ok = True
    log.info("pyspark/spark version=%s timezone=%s", spark.version, a["session_timezone"])

    for label, path, need in (
        ("source", a["source_path"], True),
        ("cohort", a["cohort_path"], False),
    ):
        try:
            raw = spark.read.parquet(path)
            raw.printSchema()
            wanted = [
                v for k, v in a["source_cols"].items() if need or k not in ("dspt_ts", *CBK_KEYS)
            ]
            for c in wanted:
                if c not in raw.columns:
                    log.error("FAIL %s 열 없음: %s", label, c)
                    ok = False
                    continue
                kind = raw.schema[c].dataType.simpleString()
                is_time = c in (a["source_cols"]["call_ts"], a["source_cols"]["dspt_ts"])
                if not is_time:
                    action = "키(문자열로 사용)"
                else:
                    action = "그대로" if kind == "timestamp" else "cast(timestamp) 변환"
                log.info("schema %s %s=%s -> %s", label, c, kind, action)
        except Exception as exc:  # noqa: BLE001
            log.warning("WARN %s 읽기 실패(%s): %s", label, path, exc)

    try:
        ntz = spark.sql("SELECT TIMESTAMP_NTZ'2022-03-01 00:00:00' AS ts")
        kind = ntz.schema["ts"].dataType.simpleString()
        got = ntz.select(as_timestamp(F.col("ts"), kind).cast("long").alias("s")).collect()[0]["s"]
        want = spark.sql("SELECT unix_timestamp('2022-03-01 00:00:00') AS s").collect()[0]["s"]
        same = got == want
        log.info("%s TIMESTAMP_NTZ long 변환 got=%s want=%s", "PASS" if same else "FAIL", got, want)
        ok &= same
    except Exception as exc:  # noqa: BLE001
        log.info("SKIP TIMESTAMP_NTZ 점검(이 Spark는 지원하지 않음): %s", type(exc).__name__)

    events, queries = synthetic_data()
    ev_names = ("call_id", "call_ts", "dspt_ts", "cbk_ymd", "cbk_tm", "sgg", "center_id")
    ev_schema = StructType([StructField(n, StringType()) for n in ev_names])
    ev_rows = [
        (e["call_id"], fmt(e["call_ts"]), fmt(e["dspt_ts"]), e["cbk_ymd"], e["cbk_tm"], e["sgg"])
        + (e["center_id"],)
        for e in events
    ]
    raw_ev = spark.createDataFrame(ev_rows, ev_schema).select(
        "call_id",
        F.to_timestamp("call_ts").alias("call_ts"),
        F.to_timestamp("dspt_ts").alias("dspt_ts"),
        "cbk_ymd",
        "cbk_tm",
        "sgg",
        "center_id",
    )
    max_hours = float(a["cbk_max_hours"])
    ev = raw_ev.withColumn(
        "cbk_ts",
        cbk_column(F.col("dspt_ts"), F.col("cbk_ymd"), F.col("cbk_tm"), max_hours),
    )
    cbk_rows = ev.select("call_id", F.date_format("cbk_ts", TS_FORMAT).alias("cbk")).collect()
    spark_cbk = {r["call_id"]: r["cbk"] for r in cbk_rows}
    want_cbk = {
        e["call_id"]: fmt(restore_cbk_py(e["dspt_ts"], e["cbk_ymd"], e["cbk_tm"], max_hours))
        for e in events
        if e["dspt_ts"] is None or e["dspt_ts"].year >= 1000
    }
    bad_cbk = [k for k, v in want_cbk.items() if spark_cbk.get(k) != v]
    log.info("cbk restore events=%d mismatches=%d", len(want_cbk), len(bad_cbk))
    for k in bad_cbk[:5]:
        log.info("cbk mismatch %s spark=%s ref=%s", k, spark_cbk.get(k), want_cbk[k])
    ok &= not bad_cbk
    q_schema = StructType(
        [StructField(n, StringType()) for n in ("call_id", "dclr_str", "sgg", "center_id")]
    )
    q_rows = [(q["call_id"], fmt(q["t"]), q["sgg"], q["center_id"]) for q in queries]
    qdf = spark.createDataFrame(q_rows, q_schema).select(
        "call_id",
        "dclr_str",
        F.to_timestamp("dclr_str").cast("long").alias("t_sec"),
        "sgg",
        "center_id",
    )
    cols = (*LAYERS, OPEN_COL)
    got = {r["call_id"]: tuple(r[c] for c in cols) for r in compute_activity(ev, qdf, a).collect()}
    want = reference_counts(events, queries, a)
    bad = [k for k in want if got.get(k) != tuple(float(v) for v in want[k])]
    rows_ok = len(got) == len(queries) and set(got) == set(want)
    log.info(
        "queries=%d events=%d mismatches=%d rows_preserved=%s",
        len(queries),
        len(events),
        len(bad),
        rows_ok,
    )
    for k in bad[:5]:
        log.info("mismatch %s spark=%s ref=%s", k, got.get(k), want[k])
    ok &= not bad and rows_ok
    # 손으로 센 기대값: 센터 O에서 o_in, o_1s, o_ok_12h, o_midnight 4건만 t에 복귀 전이다. self1은 자기 제외
    fixed = {k: got.get(k, (None,) * 5)[4] for k in ("qopen", "self1")}
    open_ok = all(v == 4.0 for v in fixed.values())
    log.info(
        "open_dspt hand check %s positive_rows=%d max=%s %s",
        fixed,
        sum(1 for v in got.values() if v[4] > 0),
        max(v[4] for v in got.values()),
        "PASS" if open_ok else "FAIL",
    )
    ok &= open_ok
    print("SELF-CHECK", "PASS" if ok else "FAIL")
    return bool(ok)


def main() -> None:
    """CLI: SparkSession을 열어 활동량 계산 또는 자가 점검을 실행한다."""
    from pyspark.sql import SparkSession

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--self-check", action="store_true", help="스키마·합성 데이터 점검 후 종료")
    parser.add_argument(
        "--counts-only", action="store_true", help="--final과 함께: 2025 건수만 계산"
    )
    parser.add_argument("--final", action="store_true", help="2025 구간(동결 후 전용)")
    parser.add_argument("--confirm-freeze", action="store_true", help="freeze-v1 이후임을 확인")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spark = (
        SparkSession.builder.appName("activity_spark")
        .config("spark.sql.session.timeZone", cfg["activity_spark"]["session_timezone"])
        .getOrCreate()
    )
    if args.self_check:
        sys.exit(0 if self_check(spark, cfg) else 1)
    if args.counts_only or args.final:
        if not (args.counts_only and args.final):
            parser.error("--counts-only와 --final은 함께 쓴다")
        run_counts_only_final(spark, cfg, args.confirm_freeze)
        return
    run(spark, cfg)


if __name__ == "__main__":
    main()
