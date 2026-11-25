import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd

from src.models.dynamic_features import add_dynamic_features, load_dynamic_sources
from src.models.features import build_base_table, filter_safety_center, load_yaml
from src.models.splits import build_splits, variant_name

log = logging.getLogger(__name__)

FEATURE_SETS = ("v1", "v2")


def parse_range(text: str) -> tuple[int, int]:
    """'2019-2022' 형태의 구간 문자열을 (시작, 끝)으로 바꾼다."""
    lo, hi = text.split("-")
    if int(lo) > int(hi):
        raise ValueError(f"구간 순서가 거꾸로다: {text}")
    return int(lo), int(hi)


def read_export(base_dir: str) -> pd.DataFrame:
    """서버 내보내기 폴더(연도 파티션 가능)를 읽는다. 최소 열만 담긴 파생 표다."""
    df = pd.read_parquet(base_dir)
    if "year" in df:
        df = df.drop(columns="year")
    return df


def make_splits(
    data_cfg: dict,
    feat_cfg: dict,
    train_years: tuple[int, int],
    calib_months: tuple[int, int],
    feature_set: str = "v1",
) -> Path:
    """내보내기 표 → 기본 표 → 안전센터 필터 → (v2: 강수·활동량·정체 피처) → 분할 저장. 저장 폴더를 돌려준다."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"알 수 없는 피처 세트: {feature_set}")
    t0 = time.time()
    raw = read_export(data_cfg["base_dir"])
    log.info("export rows=%d", len(raw))
    base = build_base_table(raw, data_cfg, feat_cfg)
    kept, excl = filter_safety_center(base)
    if feature_set == "v2":
        kept = add_dynamic_features(kept, load_dynamic_sources(data_cfg), data_cfg, feat_cfg)
    results = Path(data_cfg["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    excl.to_csv(results / "model_cohort_exclusions.csv", index=False)
    split_years = {**data_cfg["split_years"], "train": list(train_years)}
    root = data_cfg["features_v2"]["splits_dir"] if feature_set == "v2" else data_cfg["splits_dir"]
    out_dir = Path(root) / variant_name(split_years, calib_months)
    parts = build_splits(kept, split_years, str(out_dir), calib_months)
    if feature_set == "v2":
        path = out_dir / "variant.json"
        variant = json.loads(path.read_text("utf-8"))
        path.write_text(json.dumps({**variant, "feature_set": "v2"}), "utf-8")
    unseen = ~parts["calib"]["center_id"].isin(parts["train"]["center_id"].unique())
    log.info(
        "make_splits feature_set=%s variant=%s rows in=%d out=%d calib_unseen_center_rate=%.4f sec=%.1f -> %s",
        feature_set,
        out_dir.name,
        len(raw),
        sum(len(p) for p in parts.values()),
        float(unseen.mean()) if len(unseen) else float("nan"),
        time.time() - t0,
        out_dir,
    )
    return out_dir


def main() -> None:
    """CLI: 내보내기 폴더에서 안전센터 분할을 만든다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-years", default="2019-2022", choices=["2019-2022", "2021-2022"])
    parser.add_argument("--calib-months", default="1-12", choices=["1-12", "2-12"])
    parser.add_argument("--feature-set", default="v1", choices=list(FEATURE_SETS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    make_splits(
        load_yaml("configs/data.yaml"),
        load_yaml("configs/features.yaml"),
        parse_range(args.train_years),
        parse_range(args.calib_months),
        args.feature_set,
    )


if __name__ == "__main__":
    main()
