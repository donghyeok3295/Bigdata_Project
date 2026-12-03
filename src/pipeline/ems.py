"""Extend notebook 01 preprocessing across all source years on the server."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import yaml
from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession, functions as F, types as T


def load_config(root: Path) -> dict[str, Any]:
    """Read the shared server preprocessing configuration."""
    return yaml.safe_load((root / "configs/preprocessing.yaml").read_text())


def normalize_strings(frame: DataFrame) -> DataFrame:
    """Lowercase headers and preserve rows while normalizing null markers."""
    names = [name.strip().lower() for name in frame.columns]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate normalized source columns")
    frame = frame.toDF(*names)
    columns = []
    for name in names:
        value = F.regexp_replace(F.col(name), r"^\s+|\s+$", "")
        columns.append(
            F.when(value.isin("", r"\N", r"\\N"), None).otherwise(value).alias(name)
        )
    return frame.select(*columns)


def parse_timestamp(date: Column, clock: Column) -> Column:
    """Parse padded source clock values, returning null for invalid dates."""
    valid = date.rlike(r"^\d{8}$") & clock.rlike(r"^\d{1,6}$")
    return F.when(
        valid,
        F.try_to_timestamp(
            F.concat(date, F.lpad(clock, 6, "0")), F.lit("yyyyMMddHHmmss")
        ),
    )


def event_timestamp(
    frame: DataFrame, date_name: str, clock_name: str, previous: str
) -> Column:
    """Respect explicit dates; reconstruct only an absent date and midnight rollover."""
    date = (
        F.col(date_name) if date_name in frame.columns else F.lit(None).cast("string")
    )
    fallback = F.date_format(F.col(previous), "yyyyMMdd")
    value = parse_timestamp(F.coalesce(date, fallback), F.col(clock_name))
    return F.when(
        date.isNull() & (value < F.col(previous)), value + F.expr("INTERVAL 1 DAY")
    ).otherwise(value)


def enrich(frame: DataFrame, config: dict[str, Any]) -> DataFrame:
    """Apply the existing cohort rules and documented distance/return cleanup."""
    frame = normalize_strings(frame)
    frame = frame.withColumn(
        "dclr_ts", parse_timestamp(F.col("dclr_ymd"), F.col("dclr_tm"))
    )
    frame = frame.withColumn(
        "dspt_ts", event_timestamp(frame, "dspt_ymd", "dspt_tm", "dclr_ts")
    )
    frame = frame.withColumn(
        "arvl_ts", event_timestamp(frame, "grnds_arvl_ymd", "grnds_arvl_tm", "dspt_ts")
    )
    # An absent dispatch timestamp must not prevent an otherwise known arrival date.
    frame = frame.withColumn(
        "arvl_ts",
        F.coalesce(
            F.col("arvl_ts"),
            event_timestamp(frame, "grnds_arvl_ymd", "grnds_arvl_tm", "dclr_ts"),
        ),
    )
    frame = frame.withColumn(
        "cbk_ts", event_timestamp(frame, "cbk_ymd", "cbk_tm", "dspt_ts")
    )
    duration = (F.col("cbk_ts").cast("long") - F.col("dspt_ts").cast("long")) / 3600
    frame = frame.withColumn(
        "cbk_ts",
        F.when(duration.between(0, config["return_cap_hours"]), F.col("cbk_ts")),
    )
    frame = frame.withColumn(
        "resp_min", (F.col("arvl_ts").cast("long") - F.col("dclr_ts").cast("long")) / 60
    )
    distance = F.col("grnds_dstnc").cast("double")
    frame = frame.withColumn(
        "distance_invalid",
        (distance < 0) | (distance > config["distance_cap_km"]) | F.isnan(distance),
    )
    frame = frame.withColumn(
        "dist_km",
        F.when(
            distance.between(0, config["distance_cap_km"]) & ~F.isnan(distance),
            distance,
        ),
    )
    fire = F.regexp_replace(F.col("frstn_nm"), r"\s+", " ")
    center = F.regexp_replace(F.col("cntr_nm"), r"\s+", " ")
    frame = frame.withColumn(
        "center_id",
        F.when(
            fire.isNotNull() & center.isNotNull(), F.concat(fire, F.lit(" "), center)
        ),
    )
    frame = frame.withColumn(
        "unit_type",
        F.when(center.contains("구조"), "rescue")
        .when(center.contains("현장대응단"), "field_unit")
        .otherwise("center"),
    )
    reason = (
        F.when(
            F.coalesce(F.col("trmn_se_nm").contains("취소"), F.lit(False)), "cancelled"
        )
        .when(
            F.col("dclr_ts").isNull() | F.col("arvl_ts").isNull(), "missing_timestamp"
        )
        .when(F.col("resp_min") <= 0, "nonpositive_response")
        .when(F.col("resp_min") > config["response_cap_minutes"], "over_cap")
        .otherwise("keep")
    )
    frame = frame.withColumn("exclusion_reason", reason)
    frame = frame.withColumn("call_id", F.col("rlf_rptp_no")).withColumn(
        "sgg", F.col("sgg_nm")
    )
    frame = frame.withColumn("hour", F.hour("dclr_ts")).withColumn(
        "month", F.month("dclr_ts")
    )
    frame = frame.withColumn(
        "out_of_range", F.col("dist_km") > config["distance_out_of_range_km"]
    )
    frame = frame.withColumn(
        "y_late", (F.col("resp_min") > config["label_cutoff_minutes"]).cast("int")
    )
    # Keep aliases required by the original EDA notebooks.
    for original, canonical in [
        ("dclr", "dclr_ts"),
        ("dspt", "dspt_ts"),
        ("arvl", "arvl_ts"),
    ]:
        frame = frame.withColumn(original, F.col(canonical))
    return frame.withColumn("late", F.col("y_late").cast("boolean"))


def hdfs_exists(spark: SparkSession, path: str) -> bool:
    """Check the private HDFS without changing an existing path."""
    jpath = spark._jvm.org.apache.hadoop.fs.Path(path)
    return jpath.getFileSystem(spark._jsc.hadoopConfiguration()).exists(jpath)


def export_legacy(frame: DataFrame, root: Path, stem: str) -> None:
    """Write compatible local Parquet and one CSV without replacing prior data."""
    work = root / "work"
    work.mkdir(exist_ok=True)
    parquet = work / (stem + ".parquet")
    target = work / (stem + ".csv")
    if parquet.exists() or target.exists():
        raise FileExistsError("Refusing to replace an existing legacy export")
    local_columns = [
        F.col(f.name).cast("timestamp_ntz").alias(f.name)
        if isinstance(f.dataType, T.TimestampType)
        else F.col(f.name)
        for f in frame.schema.fields
    ]
    frame.select(*local_columns).write.mode("errorifexists").parquet(parquet.as_uri())
    temporary = work / ("_export_" + stem)
    columns = [
        F.when(F.col(f.name).isNull(), None)
        .when(F.col(f.name), "True")
        .otherwise("False")
        .alias(f.name)
        if isinstance(f.dataType, T.BooleanType)
        else F.col(f.name)
        for f in frame.schema.fields
    ]
    frame.select(*columns).coalesce(1).write.mode("errorifexists").option(
        "header", True
    ).option("escape", '"').csv(temporary.as_uri())
    parts = list(temporary.glob("part-*.csv"))
    if len(parts) != 1:
        raise ValueError("CSV export did not produce exactly one part")
    # Only this newly generated temporary export directory is moved.
    parts[0].rename(target)
    for marker in temporary.iterdir():
        if marker.is_file():
            marker.unlink()
    temporary.rmdir()


def run_ems(root: Path, spark: SparkSession) -> list[dict[str, Any]]:
    """Convert every national source and retain separate Seoul all/cohort tables."""
    config = load_config(root)
    spark.conf.set("spark.sql.session.timeZone", config["timezone"])
    spark.conf.set("spark.sql.ansi.enabled", "false")
    spark.conf.set("spark.sql.legacy.timeParserPolicy", "CORRECTED")
    reports = root / config["report_directory"]
    reports.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(
        Path(__file__).read_bytes() + json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    output = []
    for year in config["years"]:
        report_path = reports / f"ems_{year}.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report["code_signature"] != signature:
                raise ValueError("Existing outputs use another preprocessing version")
            output.append(report)
            print("EMS_COMPLETED " + json.dumps(report), flush=True)
            continue
        started = time.monotonic()
        source = root / config["ems_source"].format(year=year)
        with source.open(encoding="utf-8-sig") as stream:
            header = next(csv.reader(stream))
        schema = T.StructType(
            [T.StructField(name, T.StringType(), True) for name in header]
        )
        raw = (
            spark.read.schema(schema)
            .option("header", True)
            .option("encoding", "UTF-8")
            .option("escape", '"')
            .option("mode", "FAILFAST")
            .csv(config["ems_hdfs_source"].format(year=year))
        )
        input_rows = raw.count()
        normalized = (
            enrich(raw, config)
            .withColumn("source_year", F.lit(year))
            .withColumn(
                "record_id",
                F.concat(
                    F.lit(str(year) + ":"),
                    F.monotonically_increasing_id().cast("string"),
                ),
            )
            .persist(StorageLevel.DISK_ONLY)
        )
        all_rows = normalized.count()
        if all_rows != input_rows:
            raise ValueError("National conversion changed the row count")
        seoul = normalized.where(F.col("ctpv_nm") == config["seoul_name"])
        reasons = {
            row["exclusion_reason"]: row["count"]
            for row in seoul.groupBy("exclusion_reason").count().collect()
        }
        seoul_rows = sum(reasons.values())
        cohort = seoul.where(F.col("exclusion_reason") == "keep")
        cohort_rows = reasons.get("keep", 0)
        for frame, key, expected in [
            (normalized, "ems_hdfs_all", all_rows),
            (seoul, "ems_hdfs_seoul", seoul_rows),
            (cohort, "ems_hdfs_cohort", cohort_rows),
        ]:
            destination = config[key].format(year=year)
            if hdfs_exists(spark, destination):
                raise FileExistsError(
                    "Existing HDFS output requires review before replacement"
                )
            frame.write.mode("errorifexists").parquet(destination)
            if spark.read.parquet(destination).count() != expected:
                raise ValueError("Saved Parquet row count mismatch")
        export_legacy(seoul, root, f"seoul_{year}_raw")
        export_legacy(cohort, root, f"seoul_{year}_clean")
        report = {
            "year": year,
            "input_rows": input_rows,
            "national_rows": all_rows,
            "seoul_all_rows": seoul_rows,
            "cohort_rows": cohort_rows,
            "exclusions": {k: v for k, v in reasons.items() if k != "keep"},
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "code_signature": signature,
            "test_archive_only": year == 2025,
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        output.append(report)
        normalized.unpersist()
        print("EMS_COMPLETED " + json.dumps(report), flush=True)
    (reports / "ems_summary.json").write_text(json.dumps(output, indent=2) + "\n")
    return output
