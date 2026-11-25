"""서버 단독 실행: 복귀 일시 복원 가능률 점검(D-004, D-024). pyspark·yaml·표준 라이브러리만 쓴다.

ems_seoul_all의 열 목록에서 복귀 관련 열(cbk*)을 찾아 타입을 출력하고,
연도별로 출동 기록 중 dspt < cbk <= dspt + 12시간인 비율을 계산한다.
cbk가 timestamp가 아니고 cbk_ymd·cbk_tm 문자열이면 명세 3.5 규칙으로 복원한다.
2025는 읽지 않는다(규칙 3).
"""

import argparse
import logging

log = logging.getLogger(__name__)


def main() -> None:
    """CLI: 복귀 열 스키마와 연도별 복원 가능률을 로그로 남긴다."""
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/clean/ems_seoul_all")
    ap.add_argument("--max-lag-hours", type=float, default=12.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    spark = SparkSession.builder.appName("return_check").getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "Asia/Seoul")
    df = spark.read.parquet(args.source)
    cols = {f.name: f.dataType.simpleString() for f in df.schema.fields}
    cand = {c: t for c, t in cols.items() if "cbk" in c.lower() or "rtn" in c.lower()}
    log.info("columns=%d return_candidates=%s", len(cols), cand)
    log.info("dspt type=%s dclr type=%s", cols.get("dspt"), cols.get("dclr"))

    if "year" in cols:
        df = df.where(F.col("year") < 2025)  # 파티션 가지치기: 2025 파일 자체를 읽지 않음
    df = df.where(F.year("dclr") < 2025)
    dspt = F.col("dspt").cast("timestamp")
    if "cbk" in cols and cols["cbk"].startswith("timestamp"):
        cbk = F.col("cbk").cast("timestamp")
        how = "cbk(timestamp)"
    elif "cbk_tm" in cols:
        tm = F.lpad(F.col("cbk_tm").cast("string"), 6, "0")
        if "cbk_ymd" in cols:
            ymd = F.coalesce(F.col("cbk_ymd").cast("string"), F.date_format(dspt, "yyyyMMdd"))
        else:
            ymd = F.date_format(dspt, "yyyyMMdd")
        raw = F.to_timestamp(F.concat(ymd, tm), "yyyyMMddHHmmss")
        no_ymd = F.col("cbk_ymd").isNull() if "cbk_ymd" in cols else F.lit(True)
        cbk = F.when(no_ymd & (raw < dspt), raw + F.expr("INTERVAL 1 DAY")).otherwise(raw)
        how = "cbk_ymd/cbk_tm 복원(명세 3.5)"
    else:
        log.error("복귀 열을 찾지 못함. return_candidates를 보고 열 이름을 알려 달라")
        spark.stop()
        return

    lag_h = (cbk.cast("long") - dspt.cast("long")) / 3600.0
    ok = dspt.isNotNull() & cbk.isNotNull() & (lag_h > 0) & (lag_h <= args.max_lag_hours)
    out = (
        df.where(dspt.isNotNull())
        .groupBy(F.year("dclr").alias("year"))
        .agg(
            F.count("*").alias("n_dspt"),
            F.sum(cbk.isNotNull().cast("int")).alias("n_cbk_present"),
            F.sum(ok.cast("int")).alias("n_restored"),
        )
        .orderBy("year")
        .collect()
    )
    log.info("method=%s max_lag_hours=%.1f", how, args.max_lag_hours)
    for r in out:
        rate = r["n_restored"] / r["n_dspt"] if r["n_dspt"] else 0.0
        log.info(
            "year=%d n_dspt=%d n_cbk_present=%d n_restored=%d restore_rate=%.4f %s",
            r["year"], r["n_dspt"], r["n_cbk_present"], r["n_restored"], rate,
            "OK(>=0.90)" if rate >= 0.90 else "BELOW_0.90",
        )  # fmt: skip
    spark.stop()


if __name__ == "__main__":
    main()
