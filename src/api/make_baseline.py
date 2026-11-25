import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.models.features import load_yaml
from src.models.splits import load_split

log = logging.getLogger(__name__)


def compute_baseline(train: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict:
    """학습 구간에서 수치 피처는 중앙값, 범주 피처는 최빈값을 기준값으로 정한다."""
    base: dict = {}
    for c in numeric:
        base[c] = float(train[c].median())
    for c in categorical:
        base[c] = str(train[c].mode(dropna=True).iloc[0])
    return base


def main() -> None:
    """CLI: python -m src.api.make_baseline --run models/g0/dplus/<run_id> (train 분할만 사용)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--splits-dir", help="기본: configs/system.yaml model.baseline_splits_dir")
    args = parser.parse_args()
    sys_cfg = load_yaml("configs/system.yaml")
    splits_dir = args.splits_dir or sys_cfg["model"]["baseline_splits_dir"]
    run = Path(args.run)
    feats = json.loads((run / "features.json").read_text("utf-8"))
    train = load_split("train", splits_dir)
    base = compute_baseline(train, feats["numeric"], feats["categorical"])
    (run / "baseline.json").write_text(json.dumps(base, ensure_ascii=False, indent=1), "utf-8")
    log.info(
        "baseline train_rows=%d features=%d -> %s", len(train), len(base), run / "baseline.json"
    )


if __name__ == "__main__":
    main()
