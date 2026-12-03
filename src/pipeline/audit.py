"""Audit source calendar coverage using aggregates only."""

from __future__ import annotations

import calendar
import datetime as dt
import json
from pathlib import Path
from typing import Any

from pyspark.sql import SparkSession, functions as F

from src.pipeline.ems import load_config


def audit_sources(root: Path, spark: SparkSession) -> list[dict[str, Any]]:
    """Distinguish missing source dates from losses during timestamp parsing."""
    config = load_config(root)
    spark.conf.set("spark.sql.session.timeZone", config["timezone"])
    spark.conf.set("spark.sql.legacy.timeParserPolicy", "CORRECTED")
    reports = []
    for year in config["years"]:
        all_rows = spark.read.parquet(config["ems_hdfs_all"].format(year=year)).select(
            "dclr_ymd", "dclr_ts", "ctpv_nm"
        )
        frame = all_rows.withColumn(
            "source_date", F.to_date(F.try_to_timestamp("dclr_ymd", F.lit("yyyyMMdd")))
        )
        same_year = F.year("source_date") == year
        seoul = F.col("ctpv_nm") == config["seoul_name"]
        aggregate = (
            frame.agg(
                F.count("*").alias("national_rows"),
                F.sum(F.when(seoul, 1).otherwise(0)).alias("seoul_rows"),
                F.sum(
                    F.when(F.col("ctpv_nm").startswith("서울") & ~seoul, 1).otherwise(0)
                ).alias("other_seoul_prefix_records"),
                F.sum(F.when(F.col("dclr_ts").isNull(), 1).otherwise(0)).alias(
                    "invalid_call_timestamp_rows"
                ),
                F.sum(
                    F.when(
                        F.col("dclr_ts").isNotNull() & (F.year("dclr_ts") != year), 1
                    ).otherwise(0)
                ).alias("call_date_outside_file_year"),
                F.collect_set(F.when(same_year, F.col("source_date"))).alias(
                    "national_dates"
                ),
                F.collect_set(F.when(seoul & same_year, F.col("source_date"))).alias(
                    "seoul_dates"
                ),
                F.countDistinct(
                    F.when(seoul & (F.year("dclr_ts") == year), F.to_date("dclr_ts"))
                ).alias("seoul_parsed_days"),
            )
            .first()
            .asDict()
        )
        expected = {
            dt.date(year, 1, 1) + dt.timedelta(days=day)
            for day in range(366 if calendar.isleap(year) else 365)
        }
        national_dates = set(aggregate.pop("national_dates"))
        seoul_dates = set(aggregate.pop("seoul_dates"))
        report = {
            "year": year,
            **aggregate,
            "national_source_days": len(national_dates),
            "seoul_source_days": len(seoul_dates),
            "national_missing_source_dates": sorted(
                day.isoformat() for day in expected - national_dates
            ),
            "seoul_missing_source_dates": sorted(
                day.isoformat() for day in expected - seoul_dates
            ),
        }
        reports.append(report)
        print("SOURCE_AUDIT " + json.dumps(report), flush=True)
    (root / config["report_directory"] / "source_coverage.json").write_text(
        json.dumps(reports, indent=2) + "\n"
    )
    return reports
