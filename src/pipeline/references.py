"""Prepare weather and center reference tables without fabricating observations."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.pipeline.ems import load_config
from src.weather.fetch_asos import extract_items


def rainfall(value: Any, quality: Any) -> tuple[float | None, str]:
    """Distinguish observed zero, absent readings, and explicit QC failures."""
    quality = "" if quality is None else str(quality).strip()
    if quality == "1":
        return None, "qc_error"
    if quality == "9":
        return None, "qc_missing"
    if quality not in ["", "0"]:
        return None, "unknown_quality"
    if value is None or str(value).strip() == "":
        return None, "not_reported"
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None, "invalid_value"
    if not math.isfinite(number) or number < 0:
        return None, "invalid_value"
    return number, "observed_zero" if number == 0 else "observed_positive"


def run_weather(root: Path) -> dict[str, Any]:
    """Retain all hourly records and preserve original values alongside QC cleanup."""
    config = load_config(root)
    directory = root / config["work_directory"] / "ref"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "asos108_hourly.parquet"
    report_path = root / config["report_directory"] / "weather.json"
    if target.exists():
        if report_path.exists():
            return json.loads(report_path.read_text())
        raise FileExistsError("Refusing to replace an unverified weather table")
    rows = []
    files = []
    for year in config["years"]:
        monthly = sorted(
            (root / config["weather_source_directory"] / str(year)).glob("*.json")
        )
        if len(monthly) != 12:
            raise ValueError("Expected twelve original monthly weather responses")
        for source in monthly:
            items, expected = extract_items(source.read_bytes())
            if len(items) != expected:
                raise ValueError("Weather monthly source was not fully paginated")
            rows.extend(items)
            files.append(source)
    frame = pd.DataFrame(rows)
    frame["observed_ts"] = pd.to_datetime(
        frame["tm"], format="%Y-%m-%d %H:%M"
    ).dt.tz_localize(config["timezone"])
    if (
        frame["observed_ts"].duplicated().any()
        or not frame["stnId"].astype(str).eq("108").all()
    ):
        raise ValueError("Duplicate weather timestamp or unexpected station")
    values = [
        rainfall(value, quality)
        for value, quality in zip(frame["rn"], frame["rnQcflg"])
    ]
    frame["rain_mm"] = [item[0] for item in values]
    frame["rain_state"] = [item[1] for item in values]
    frame["rain_missing"] = frame["rain_mm"].isna().astype("int8")
    frame["source_year"] = frame["observed_ts"].dt.year.astype("int16")
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False),
        target,
        compression="snappy",
        coerce_timestamps="us",
    )
    if pq.ParquetFile(target).metadata.num_rows != len(rows):
        raise ValueError("Weather conversion changed the row count")
    report = {
        "files": len(files),
        "rows": len(frame),
        "years": {
            str(year): int(frame["source_year"].eq(year).sum())
            for year in config["years"]
        },
        "rain_states": {
            str(key): int(value)
            for key, value in frame["rain_state"].value_counts().items()
        },
        "blank_rainfall_imputation": "none",
        "timestamps": config["timezone"],
        "winter_observation_interval": "original values retained; no 3h-to-1h interpolation",
        "source_documentation": "https://data.kma.go.kr/data/grnd/selectAsosList.do?pgmNo=36",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def center_fire_name(value: str) -> str:
    """Normalize the reference fire-station label without guessing a district."""
    value = re.sub(r"\s+", " ", value.strip())
    value = re.sub(r"^(서울특별시|서울)\s*", "", value)
    return value if value.endswith("소방서") else value + "소방서"


def center_district(address: str) -> str:
    """Extract the supplied district token rather than geocoding a new location."""
    for word in address.strip().split():
        if word.endswith("구"):
            return word
    raise ValueError("No district token in the reference location")


def build_centers(root: Path) -> dict[str, Any]:
    """Create the existing notebook center-to-district reference from the official CSV."""
    config = load_config(root)
    target = root / config["work_directory"] / "ref/center_to_sgg.parquet"
    report_path = root / config["report_directory"] / "centers.json"
    if target.exists():
        if report_path.exists():
            return json.loads(report_path.read_text())
        raise FileExistsError("Refusing to replace an unverified center reference")
    files = list((root / "raw/ref").glob("*.csv"))
    if len(files) != 1:
        raise ValueError("Expected one official center reference CSV")
    source = pd.read_csv(files[0], encoding="cp949", dtype=str, keep_default_na=False)
    names = [re.sub(r"\s+", " ", value.strip()) for value in source["명칭"]]
    centers = pd.DataFrame(
        {
            "center_id": [
                center_fire_name(fire) + " " + name
                for fire, name in zip(source["서별"], names)
            ],
            "center_sgg": [center_district(address) for address in source["위치"]],
        }
    )
    if centers["center_id"].duplicated().any() or len(centers) != 119:
        raise ValueError("Center reference IDs are duplicated or incomplete")
    target.parent.mkdir(parents=True, exist_ok=True)
    centers.to_parquet(target, index=False)
    report = {
        "rows": len(centers),
        "source_reference_date": "2022-11-30",
        "source": "https://data.seoul.go.kr/dataList/OA-22887/S/1/datasetView.do",
        "historical_changes_reconstructed": False,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
