from __future__ import annotations

import argparse
import logging
import time
from datetime import date, datetime, timedelta

import yaml

log = logging.getLogger(__name__)

TS_FORMAT = "yyyy-MM-dd HH:mm:ss"


def check_end_exclusive(
    end_exclusive: object, test_year: int, confirm_freeze: bool = False
) -> None:
    """끝(제외)이 시험 연도 1월 1일보다 뒤면 --confirm-freeze가 없을 때 ValueError. 날짜로 비교한다."""
    end = date.fromisoformat(str(end_exclusive)[:10])
    if end > date(int(test_year), 1, 1) and not confirm_freeze:
        raise ValueError(f"재생 기간 끝({end_exclusive})이 시험 연도 {test_year}를 넘는다")


def last_partition_year(end_exclusive: object) -> int:
    """재생 기간 끝(제외) 직전 날짜의 연도. 이 연도를 넘는 year 파티션 파일은 읽지 않는다(규칙 3)."""
    end = date.fromisoformat(str(end_exclusive)[:10])
    return (end - timedelta(days=1)).year


def restore_cbk_py(
    dspt: datetime | None, ymd: str | None, tm: str | None, max_hours: float = 12.0
) -> datetime | None:
    """복귀 시각 복원의 순수 파이썬 기준(명세 3.5, return_check.py와 같은 규칙). 실패는 None."""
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


def export_events(spark: object, cfg: dict, confirm_freeze: bool = False) -> None:
    """서울 전체 기록(정제 전, 취소 포함)에서 재생 이벤트 열만 골라 내보낸다. 시험 연도는 넣지 않는다."""
    from pyspark.sql import functions as F

    exp = cfg["export_events"]
    src = exp["source_cols"]
    check_end_exclusive(exp["end_exclusive"], exp["test_year"], confirm_freeze)
    t0 = time.time()
    spark.conf.set("spark.sql.session.timeZone", exp["session_timezone"])
    df = spark.read.parquet(exp["source_path"])
    missing = [c for c in src.values() if c not in df.columns]
    if missing:
        raise ValueError(f"원천 열 없음: {missing}. 실제 열: {df.columns}")
    if "year" in df.columns:  # 파티션 가지치기: 시험 연도 파일은 디스크에서 읽지 않는다
        df = df.where(F.col("year") <= last_partition_year(exp["end_exclusive"]))
    n_in = df.count()
    dspt = F.col(src["dspt_ts"]).cast("timestamp")
    cbk = cbk_column(dspt, F.col(src["cbk_ymd"]), F.col(src["cbk_tm"]), exp["cbk_max_hours"])
    out = df.select(
        F.col(src["call_id"]).cast("string").alias("call_id"),
        F.date_format(F.col(src["call_ts"]).cast("timestamp"), TS_FORMAT).alias("call_ts"),
        F.date_format(dspt, TS_FORMAT).alias("dspt_ts"),
        F.date_format(cbk, TS_FORMAT).alias("cbk_ts"),
        F.col(src["sgg"]).alias("sgg"),
        F.col(src["center_id"]).alias("center_id"),
    ).where((F.col("call_ts") >= exp["start"]) & (F.col("call_ts") < exp["end_exclusive"]))
    out.coalesce(1).write.mode("overwrite").parquet(exp["out_path"])
    n_out = spark.read.parquet(exp["out_path"]).count()
    n_cbk = spark.read.parquet(exp["out_path"]).where(F.col("cbk_ts").isNotNull()).count()
    log.info(
        "export_events in=%d out=%d cbk_restored=%d rate=%.4f sec=%.1f",
        n_in, n_out, n_cbk, n_cbk / max(n_out, 1), time.time() - t0,
    )  # fmt: skip


def main() -> None:
    """CLI: SparkSession을 열어 재생 이벤트를 내보낸다. 서버에서 프로젝트 코드 없이 단독 실행 가능."""
    from pyspark.sql import SparkSession

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument(
        "--confirm-freeze", action="store_true", help="freeze-v1 이후 2025 추출 확인"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spark = (
        SparkSession.builder.appName("export_events")
        .config("spark.sql.session.timeZone", cfg["export_events"]["session_timezone"])
        .getOrCreate()
    )
    export_events(spark, cfg, args.confirm_freeze)


if __name__ == "__main__":
    main()
