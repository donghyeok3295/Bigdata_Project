import json
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

NAMES = ("train", "valid", "calib", "test")


def variant_name(split_years: dict, calib_months: tuple[int, int]) -> str:
    """학습 구간·보정 구간 변형 이름(산출물 폴더명)."""
    lo, hi = split_years["train"]
    return f"train{lo}-{hi}_calib{calib_months[0]}-{calib_months[1]}"


def build_splits(
    df: pd.DataFrame,
    split_years: dict,
    out_dir: str,
    calib_months: tuple[int, int] = (1, 12),
) -> dict[str, pd.DataFrame]:
    """연도로 train·valid·calib을 나눠 저장한다. 시험 구간 연도가 입력에 있으면 실패한다."""
    test_start = split_years["test"][0]
    if (df["year"] >= test_start).any():
        raise ValueError(f"입력에 시험 구간({test_start}년 이후)이 들어 있다")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("train", "valid", "calib"):
        lo, hi = split_years[name]
        mask = df["year"].between(lo, hi)
        if name == "calib":
            mask &= df["month"].between(*calib_months)
        part = df[mask].reset_index(drop=True)
        part.to_parquet(Path(out_dir) / f"{name}.parquet", index=False)
        log.info(
            "split %s years=%d-%d rows=%d y_late_rate=%.4f",
            name,
            lo,
            hi,
            len(part),
            float(part["y_late"].mean()) if len(part) else float("nan"),
        )
        out[name] = part
    variant = {
        "train_years": list(split_years["train"]),
        "calib_months": list(calib_months),
        "cohort": "center",
        "name": variant_name(split_years, calib_months),
    }
    (Path(out_dir) / "variant.json").write_text(json.dumps(variant), "utf-8")
    return out


def read_variant(splits_dir: str) -> dict:
    """분할 폴더의 변형 정보(variant.json). 없으면 unknown."""
    path = Path(splits_dir) / "variant.json"
    if not path.exists():
        return {"name": "unknown", "train_years": None, "calib_months": None, "cohort": "unknown"}
    return json.loads(path.read_text("utf-8"))


def train_categories(train: pd.DataFrame, cols: list[str]) -> dict[str, list]:
    """학습 구간에서만 범주 목록을 만든다."""
    return {c: sorted(train[c].dropna().unique().tolist()) for c in cols}


def fix_categories(df: pd.DataFrame, categories: dict[str, list]) -> pd.DataFrame:
    """범주형 열을 학습 구간 목록으로 고정한다. 목록에 없던 값은 NaN."""
    out = df.copy()
    for col, cats in categories.items():
        out[col] = pd.Categorical(out[col], categories=cats)
    return out


def load_split(name: str, splits_dir: str, final_eval: bool = False) -> pd.DataFrame:
    """분할 parquet을 읽는다. test는 final_eval=True일 때만 연다."""
    if name not in NAMES:
        raise ValueError(f"알 수 없는 분할: {name}")
    if name == "test" and not final_eval:
        raise ValueError("시험 구간은 --final-eval에서만 열 수 있다")
    return pd.read_parquet(Path(splits_dir) / f"{name}.parquet")
