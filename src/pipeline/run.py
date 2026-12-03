"""Run the extended server preprocessing notebooks in dependency order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import nbformat

from src.pipeline.execute_notebook import execute

STAGES = {
    "ems": "01A_구급_전체연도_전처리.ipynb",
    "speed-merge": "02_속도데이터_병합.ipynb",
    "speed-hist": "03_속도_구시간평균.ipynb",
    "references": "06_기상자료_전체연도_정리.ipynb",
    "audit": "07_전체연도_데이터_품질확인.ipynb",
}


def sources(path: Path) -> list[tuple[str, str]]:
    """Compare notebook source cells without considering saved execution outputs."""
    return [
        (cell.cell_type, cell.source)
        for cell in nbformat.read(path, as_version=4).cells
    ]


def main() -> int:
    """Reuse matching completed notebooks and stop on a failed stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["all", *STAGES], default="all")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    version = root / "results/preprocessing/version_manifest.json"
    if version.exists():
        manifest = json.loads(version.read_text())
        for entry in manifest["files"]:
            if (
                hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest()
                != entry["sha256"]
            ):
                raise RuntimeError(
                    "Preprocessing code changed; existing outputs are preserved"
                )
        for entry in manifest["inputs"]:
            source = root / entry["path"]
            if source.stat().st_size != entry["bytes"]:
                raise RuntimeError(
                    "Source data changed; existing outputs are preserved"
                )
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                    raise RuntimeError(
                        "Source data changed; existing outputs are preserved"
                    )
    selected = STAGES if args.step == "all" else {args.step: STAGES[args.step]}
    for stage, name in selected.items():
        status_path = (
            root / "results/preprocessing" / ("execution_" + Path(name).stem + ".json")
        )
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if status["status"] == "completed" and sources(
                root / status["executed_copy"]
            ) == sources(root / "notebooks" / name):
                print("COMPLETED_STAGE_REUSED " + stage, flush=True)
                continue
        if not execute(root, name):
            return 1
    print("SERVER_PREPROCESSING_STAGES_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
