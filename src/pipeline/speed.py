"""Extend notebooks 02 and 03 across every monthly traffic source."""

from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import holidays
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession, functions as F

from src.pipeline.ems import load_config


def normalize_headers(names: list[Any]) -> list[str]:
    """Normalize both existing hour header forms without merging columns."""
    names = list(names)
    while names and (names[-1] is None or str(names[-1]).strip() == ""):
        names.pop()
    out = []
    for value in names:
        name = str(value).strip()
        match = re.fullmatch(r"~?(\d{1,2})시", name)
        out.append(f"{int(match.group(1)):02d}시" if match else name)
    if len(set(out)) != len(out):
        raise ValueError("Duplicate traffic columns after normalization")
    return out


def numeric(value: Any) -> float | None:
    """Convert finite numeric observations without imputing missing values."""
    if value is None or str(value).strip() in ["", r"\N", r"\\N", "-"]:
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def convert_month(
    task: tuple[str, str, int, int, dict[str, Any], str],
) -> dict[str, Any]:
    """Stream one XLSX into Parquet and verify its saved record count."""
    root_name, source_name, year, month, config, signature = task
    root, source = Path(root_name), Path(source_name)
    directory = root / config["work_directory"] / "speed/monthly" / str(year)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{year}{month:02d}.parquet"
    report_path = (
        root / config["report_directory"] / f"speed_month_{year}{month:02d}.json"
    )
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if report_path.exists() and target.exists():
        report = json.loads(report_path.read_text())
        if (
            report["code_signature"] != signature
            or report["source_sha256"] != source_hash
        ):
            raise ValueError(
                "Existing traffic conversion uses another source or version"
            )
        if pq.ParquetFile(target).metadata.num_rows != report["rows"]:
            raise ValueError("Cached monthly Parquet count mismatch")
        return report
    if target.exists():
        raise FileExistsError("Refusing to replace an unverified monthly Parquet")
    columns = config["speed_metadata_columns"] + [
        f"{hour:02d}시" for hour in range(1, 25)
    ]
    schema = pa.schema(
        [
            (
                name,
                pa.int64()
                if name == "일자"
                else pa.float64()
                if name in ["거리", "차선수"] or name.endswith("시")
                else pa.string(),
            )
            for name in columns
        ]
    )
    temporary = target.with_suffix(".temporary.parquet")
    started = time.monotonic()
    book = openpyxl.load_workbook(source, read_only=True, data_only=True)
    row_count, missing_speed, invalid_speed = 0, 0, 0
    days: set[int] = set()
    buffer: list[list[Any]] = []
    try:
        rows = book.worksheets[0].iter_rows(values_only=True)
        if normalize_headers(list(next(rows))) != columns:
            raise ValueError("Traffic source header differs from the notebook contract")
        with pq.ParquetWriter(temporary, schema, compression="snappy") as writer:

            def flush() -> None:
                if buffer:
                    arrays = [
                        pa.array([row[i] for row in buffer], type=field.type)
                        for i, field in enumerate(schema)
                    ]
                    writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
                    buffer.clear()

            for row in rows:
                if all(value is None for value in row):
                    continue
                if len(row) > len(columns) and all(
                    v is None for v in row[len(columns) :]
                ):
                    row = row[: len(columns)]
                if len(row) != len(columns):
                    raise ValueError("Traffic source row width differs from header")
                date_value = row[0]
                if isinstance(date_value, (dt.datetime, dt.date)):
                    date_int = int(date_value.strftime("%Y%m%d"))
                else:
                    date_int = int(float(date_value))
                date = dt.datetime.strptime(str(date_int), "%Y%m%d").date()
                if date.year != year or date.month != month:
                    raise ValueError("Traffic date outside its monthly source")
                days.add(date.day)
                output: list[Any] = [date_int]
                for i, name in enumerate(columns[1:], 1):
                    value = row[i]
                    if i >= len(config["speed_metadata_columns"]):
                        parsed = numeric(value)
                        if parsed is None:
                            missing_speed += 1
                        elif parsed < 0:
                            parsed = None
                            invalid_speed += 1
                        output.append(parsed)
                    elif name in ["거리", "차선수"]:
                        output.append(numeric(value))
                    elif value is None:
                        output.append(None)
                    else:
                        output.append(str(value).strip())
                buffer.append(output)
                row_count += 1
                if len(buffer) >= config["speed_chunk_rows"]:
                    flush()
            flush()
        if pq.ParquetFile(temporary).metadata.num_rows != row_count:
            raise ValueError("Monthly Parquet changed the row count")
        if target.exists():
            raise FileExistsError("Monthly output appeared while converting")
        temporary.rename(target)
    finally:
        book.close()
    report = {
        "year": year,
        "month": month,
        "rows": row_count,
        "missing_speed_cells": missing_speed,
        "negative_speed_cells": invalid_speed,
        "missing_calendar_days": calendar.monthrange(year, month)[1] - len(days),
        "source": str(source.relative_to(root)),
        "source_sha256": source_hash,
        "parquet": str(target.relative_to(root)),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "code_signature": signature,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def run_speed_merge(root: Path) -> list[dict[str, Any]]:
    """Process all 84 sources and reproduce the seven yearly notebook outputs."""
    config = load_config(root)
    reports_dir = root / config["report_directory"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(
        Path(__file__).read_bytes() + json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    tasks = []
    for year in config["years"]:
        files = list((root / "raw/speed" / str(year)).glob("*.xlsx"))
        months = [int(re.search(r"(\d{1,2})월", file.name).group(1)) for file in files]
        if len(files) != 12 or set(months) != set(range(1, 13)):
            raise ValueError("Expected exactly twelve distinct monthly traffic sources")
        tasks.extend(
            (str(root), str(file), year, month, config, signature)
            for file, month in zip(files, months)
        )
    monthly = []
    with ProcessPoolExecutor(
        max_workers=config["speed_workers"], mp_context=mp.get_context("spawn")
    ) as executor:
        futures = {
            executor.submit(convert_month, task): (task[2], task[3]) for task in tasks
        }
        for future in as_completed(futures):
            try:
                report = future.result()
            except Exception as error:
                raise RuntimeError(
                    f"Monthly conversion failed: {type(error).__name__}"
                ) from None
            monthly.append(report)
            print(
                "SPEED_MONTH_COMPLETED "
                + json.dumps(
                    {
                        k: report[k]
                        for k in ["year", "month", "rows", "missing_calendar_days"]
                    }
                ),
                flush=True,
            )
    years = []
    for year in config["years"]:
        records = sorted(
            [r for r in monthly if r["year"] == year], key=lambda r: r["month"]
        )
        target = root / config["work_directory"] / "speed" / f"speed_{year}.parquet"
        count = sum(r["rows"] for r in records)
        if not target.exists():
            temporary = target.with_suffix(".temporary.parquet")
            schema = pq.ParquetFile(root / records[0]["parquet"]).schema_arrow
            with pq.ParquetWriter(temporary, schema, compression="snappy") as writer:
                for report in records:
                    for batch in pq.ParquetFile(
                        root / report["parquet"]
                    ).iter_batches():
                        writer.write_batch(batch)
            if pq.ParquetFile(temporary).metadata.num_rows != count:
                raise ValueError(
                    "Yearly Parquet count differs from its monthly sources"
                )
            temporary.rename(target)
        elif pq.ParquetFile(target).metadata.num_rows != count:
            raise ValueError("Existing yearly Parquet count mismatch")
        report = {
            "year": year,
            "rows": count,
            "files": 12,
            "parquet": str(target.relative_to(root)),
            "missing_calendar_days": sum(r["missing_calendar_days"] for r in records),
            "code_signature": signature,
        }
        (reports_dir / f"speed_{year}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        years.append(report)
    (reports_dir / "speed_summary.json").write_text(json.dumps(years, indent=2) + "\n")
    return years


def aggregate_year(frame: DataFrame, hours: list[str]) -> DataFrame:
    """Match pandas groupby: exclude undefined keys and ignore missing speeds."""
    wide = (
        frame.dropna(subset=["일자", "요일", "권역구분"])
        .groupBy("일자", "요일", "권역구분")
        .agg(*[F.avg(F.col(hour)).alias(hour) for hour in hours])
    )
    pairs = F.array(
        *[
            F.struct(F.lit(h).alias("hour"), F.col(name).alias("avg_speed_kmh"))
            for h, name in enumerate(hours, 1)
        ]
    )
    return wide.select(
        "일자",
        "요일",
        F.col("권역구분").alias("sgg_nm"),
        F.explode(pairs).alias("pair"),
    ).select("일자", "요일", "sgg_nm", "pair.*")


def run_speed_hist(root: Path, spark: SparkSession) -> dict[str, Any]:
    """Reproduce the existing arithmetic means and build a train-only baseline."""
    config = load_config(root)
    hours = [f"{h:02d}시" for h in range(1, 25)]
    frames = []
    counts = {}
    for year in config["years"]:
        frame = spark.read.parquet(
            (
                root / config["work_directory"] / "speed" / f"speed_{year}.parquet"
            ).as_uri()
        )
        long = aggregate_year(frame, hours)
        counts[str(year)] = long.count()
        frames.append(long)
    all_hist = frames[0]
    for frame in frames[1:]:
        all_hist = all_hist.unionByName(frame)
    districts = all_hist.select("sgg_nm").distinct().count()
    if districts != 25:
        raise ValueError("Traffic aggregation must contain all 25 Seoul districts")
    target = root / config["work_directory"] / "speed/speed_by_gu_hour.parquet"
    if target.exists():
        raise FileExistsError("Refusing to replace speed history")
    # The aggregated table is small enough for the original pandas notebook format.
    hist = all_hist.toPandas()
    hist = hist[["일자", "요일", "sgg_nm", "hour", "avg_speed_kmh"]]
    hist.to_parquet(target, index=False)
    train = hist[hist["일자"].floordiv(10000).isin(config["train_years"])].copy()
    dates = pd.to_datetime(train["일자"].astype(str), format="%Y%m%d")
    holiday_dates = set(holidays.KR(years=config["train_years"]))
    train["day_type"] = [
        "weekend_or_holiday"
        if date.dayofweek >= 5 or date.date() in holiday_dates
        else "weekday"
        for date in dates
    ]
    norm = (
        train.groupby(["sgg_nm", "day_type", "hour"], as_index=False)["avg_speed_kmh"]
        .mean()
        .rename(columns={"avg_speed_kmh": "speed_norm_kmh"})
    )
    norm.to_parquet(
        root / config["work_directory"] / "speed/speed_norm.parquet", index=False
    )
    report = {
        "rows": len(hist),
        "years": counts,
        "districts": districts,
        "aggregation": "existing notebook03 arithmetic link mean",
        "baseline_rows": len(norm),
        "baseline_years": config["train_years"],
    }
    (root / config["report_directory"] / "speed_hist.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report
