"""Execute server notebooks and keep their execution artifacts on the server."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import nbformat
import yaml
from nbclient import NotebookClient


def execute(root: Path, name: str) -> bool:
    """Run one notebook with the private interpreter and a sanitized status file."""
    config = yaml.safe_load((root / "configs/preprocessing.yaml").read_text())
    source = (root / "notebooks" / name).resolve()
    if source.parent != (root / "notebooks").resolve():
        raise ValueError("Notebook must be inside the project notebooks directory")
    os.environ["JUPYTER_PATH"] = str(
        (root / config["jupyter_data_directory"]).resolve()
    )
    os.environ["PYSPARK_SUBMIT_ARGS"] = (
        f"--driver-memory {config['spark_driver_memory']} --master {config['spark_master']} pyspark-shell"
    )
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    started = time.monotonic()
    now = dt.datetime.now(ZoneInfo(config["timezone"]))
    out = root / config["work_directory"] / "notebook_runs"
    out.mkdir(parents=True, exist_ok=True)
    destination = out / (source.stem + "_" + now.strftime("%Y%m%dT%H%M%S") + ".ipynb")
    status_path = (
        root / config["report_directory"] / ("execution_" + source.stem + ".json")
    )
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status = {"notebook": name, "status": "running", "started_at": now.isoformat()}
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    success = False
    try:
        client = NotebookClient(
            notebook,
            timeout=7200,
            kernel_name=config["kernel_name"],
            resources={"metadata": {"path": str(root)}},
        )
        client.execute()
        success = True
        status["status"] = "completed"
    except Exception as error:
        status["status"] = "failed"
        status["error_type"] = type(error).__name__
    finally:
        nbformat.write(notebook, destination)
        status["elapsed_seconds"] = round(time.monotonic() - started, 2)
        status["executed_copy"] = str(destination.relative_to(root))
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(status, ensure_ascii=True), flush=True)
    return success


def main() -> int:
    """Run the selected project notebook without exposing notebook error data."""
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    return 0 if execute(root, args.notebook) else 1


if __name__ == "__main__":
    raise SystemExit(main())
