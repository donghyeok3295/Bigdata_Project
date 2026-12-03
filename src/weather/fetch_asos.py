"""Download unchanged ASOS hourly responses on the project server."""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml


class AcquisitionError(RuntimeError):
    """An acquisition error that never includes a secret request URL."""


def extract_items(payload: bytes) -> tuple[list[dict[str, Any]], int]:
    """Validate the API envelope and return its records and declared count."""
    try:
        response = json.loads(payload)["response"]
        code = str(response["header"]["resultCode"])
        if code != "00":
            safe = code if code.isalnum() and len(code) <= 10 else "unknown"
            raise AcquisitionError(f"API result code {safe}")
        body = response["body"]
        count = int(body["totalCount"])
        container = body.get("items")
        items = container.get("item", []) if isinstance(container, dict) else []
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list) or any(not isinstance(x, dict) for x in items):
            raise ValueError
        return items, count
    except AcquisitionError:
        raise
    except (ValueError, TypeError, KeyError):
        raise AcquisitionError("Invalid response; no response body logged") from None


def validate_records(
    items: list[dict[str, Any]], station: int, start: dt.datetime, end: dt.datetime
) -> set[dt.datetime]:
    """Reject another station, wrong interval, or duplicate timestamp."""
    seen: set[dt.datetime] = set()
    for item in items:
        try:
            if int(item["stnId"]) != station:
                raise ValueError
            stamp = dt.datetime.strptime(str(item["tm"]), "%Y-%m-%d %H:%M")
            if stamp.minute or not start <= stamp <= end or stamp in seen:
                raise ValueError
            if "rn" not in item or "rnQcflg" not in item:
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise AcquisitionError(
                "Invalid station, time, duplicate, or fields"
            ) from None
        seen.add(stamp)
    return seen


def request_page(config: dict[str, Any], key: str, params: dict[str, Any]) -> bytes:
    """Fetch a page with bounded retries and sanitized failures."""
    query = dict(params, serviceKey=key)
    request = urllib.request.Request(
        config["endpoint"] + "?" + urllib.parse.urlencode(query),
        headers={"User-Agent": "Seoul119-research-data-acquisition/1.0"},
    )
    failure = "API request failed"
    for attempt in range(int(config["max_attempts"])):
        try:
            with urllib.request.urlopen(
                request, timeout=float(config["timeout_seconds"])
            ) as response:
                payload = response.read()
            extract_items(payload)
            return payload
        except urllib.error.HTTPError as error:
            failure = f"API HTTP status {error.code}"
        except AcquisitionError as error:
            failure = str(error)
        except (urllib.error.URLError, TimeoutError, OSError):
            failure = "API network or timeout failure"
        if attempt + 1 < int(config["max_attempts"]):
            time.sleep(min(2 ** (attempt + 1), 16))
    raise AcquisitionError(failure) from None


def read_key(root: Path, config: dict[str, Any]) -> str:
    """Read the existing service key without displaying or changing it."""
    key = os.environ.get("KMA_ASOS_SERVICE_KEY", "")
    if not key:
        env_file = root / config["env_file"]
        if env_file.exists():
            if env_file.stat().st_mode & 0o077:
                raise AcquisitionError("Credential file must have mode 600")
            for line in env_file.read_text(encoding="utf-8-sig").splitlines():
                if line.startswith("KMA_ASOS_SERVICE_KEY="):
                    key = line.partition("=")[2].strip()
    if not key:
        raise AcquisitionError("KMA_ASOS_SERVICE_KEY is missing")
    return urllib.parse.unquote(key)


def download(config_path: Path) -> dict[str, Any]:
    """Save monthly original responses and report temporal completeness."""
    root = config_path.resolve().parent.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    key = read_key(root, config)
    station = int(config["station_id"])
    raw = root / config["raw_directory"]
    report: dict[str, Any] = {
        "source": config["source_page"],
        "endpoint": config["endpoint"],
        "station_id": station,
        "timezone": config["timezone"],
        "start_year": int(config["start_year"]),
        "end_year": int(config["end_year"]),
        "preserves_raw_values_and_qc_flags": True,
        "files": [],
        "years": {},
    }
    for year in range(int(config["start_year"]), int(config["end_year"]) + 1):
        annual_rows = annual_expected = annual_missing = 0
        for month in range(1, 13):
            start = dt.datetime(year, month, 1)
            end = dt.datetime(year, month, calendar.monthrange(year, month)[1], 23)
            expected = int((end - start).total_seconds() // 3600) + 1
            annual_expected += expected
            seen: set[dt.datetime] = set()
            page = 1
            total = None
            while total is None or len(seen) < total:
                path = raw / str(year) / f"{year}{month:02d}_page{page:03d}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    payload = path.read_bytes()
                    method = "validated existing API response cache"
                else:
                    params = {
                        "pageNo": page,
                        "numOfRows": int(config["page_size"]),
                        "dataType": "JSON",
                        "dataCd": "ASOS",
                        "dateCd": "HR",
                        "startDt": start.strftime("%Y%m%d"),
                        "startHh": "00",
                        "endDt": end.strftime("%Y%m%d"),
                        "endHh": "23",
                        "stnIds": str(station),
                    }
                    payload = request_page(config, key, params)
                    method = "official API server download"
                items, current_total = extract_items(payload)
                if total is not None and current_total != total:
                    raise AcquisitionError("API count changed between pages")
                total = current_total
                page_seen = validate_records(items, station, start, end)
                if seen & page_seen or (not items and len(seen) < total):
                    raise AcquisitionError("Duplicate or incomplete API pagination")
                seen.update(page_seen)
                if len(seen) > total or total > expected:
                    raise AcquisitionError("API count exceeds requested interval")
                if not path.exists():
                    with path.open("xb") as stream:
                        stream.write(payload)
                    time.sleep(float(config["request_delay_seconds"]))
                report["files"].append(
                    {
                        "path": str(path.relative_to(root)),
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "rows": len(items),
                        "acquisition": method,
                    }
                )
                page += 1
            annual_rows += len(seen)
            annual_missing += expected - len(seen)
        report["years"][str(year)] = {
            "rows": annual_rows,
            "expected_hours": annual_expected,
            "missing_hours": annual_missing,
        }
        print(json.dumps({"year": year, **report["years"][str(year)]}), flush=True)
    report["total_rows"] = sum(v["rows"] for v in report["years"].values())
    report["missing_hours"] = sum(v["missing_hours"] for v in report["years"].values())
    report["total_bytes"] = sum(v["bytes"] for v in report["files"])
    report["checked_at"] = dt.datetime.now(ZoneInfo(config["timezone"])).isoformat()
    report["status"] = (
        "downloaded" if report["missing_hours"] == 0 else "downloaded_with_source_gaps"
    )
    target = root / config["report_file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(target)
    print(
        json.dumps(
            {
                "status": report["status"],
                "files": len(report["files"]),
                "rows": report["total_rows"],
                "missing_hours": report["missing_hours"],
                "bytes": report["total_bytes"],
            }
        ),
        flush=True,
    )
    return report


def main() -> int:
    """Run acquisition without logging request URLs or API secrets."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/weather.yaml"))
    args = parser.parse_args()
    try:
        download(args.config)
    except AcquisitionError as error:
        print(f"ACQUISITION_ERROR: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(
            f"ACQUISITION_ERROR: {type(error).__name__}; details omitted",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
