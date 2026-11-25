import argparse
import logging
from pathlib import Path

import pandas as pd

from src.models.evaluate import freeze_tag_exists
from src.models.features import load_yaml
from src.models.splits import load_split

log = logging.getLogger(__name__)

DUP_KEY = ["dclr_ts", "center_id", "dist_km", "resp_min", "sgg"]
ACTIVITY = ["city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60", "open_dspt_at_t"]


def monthly_dup_report(df: pd.DataFrame) -> pd.DataFrame:
    """월별 행 수, 중복 묶음(DUP_KEY 같고 call_id만 다름) 행 비율, 활동량 평균(보고 전용, D-025 6번)."""
    size = df.groupby(DUP_KEY, dropna=False)["call_id"].transform("size")
    out = df.assign(ym=pd.to_datetime(df["date"]).dt.strftime("%Y-%m"), in_dup=size >= 2)
    cols = [c for c in ACTIVITY if c in out.columns]
    agg = out.groupby("ym").agg(n_rows=("call_id", "size"), dup_share=("in_dup", "mean"))
    return agg.join(out.groupby("ym")[cols].mean().add_prefix("mean_")).reset_index()


def write_report(
    split: str, splits_dir: str, results_dir: str, final_eval: bool = False, freeze_tag: str = ""
) -> Path:
    """분할 하나의 월별 보고표를 results/dup_monthly_{split}.csv로 쓴다. test는 동결 태그가 있을 때만."""
    if split == "test" and not (final_eval and freeze_tag_exists(freeze_tag)):
        raise RuntimeError("시험 구간 보고는 freeze 태그가 있고 --final-eval일 때만 만든다")
    table = monthly_dup_report(load_split(split, splits_dir, final_eval=final_eval))
    path = Path(results_dir) / f"dup_monthly_{split}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    log.info("dup report %s months=%d -> %s", split, len(table), path)
    return path


def main() -> None:
    """CLI: 분할별 월별 중복 비율·활동량 평균 보고표를 만든다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", required=True)
    parser.add_argument("--split", nargs="+", default=["train", "valid", "calib"])
    parser.add_argument("--final-eval", action="store_true")
    args = parser.parse_args()
    if "test" in args.split:
        parser.error("시험 구간 보고는 run_stages --final-eval 안에서만 만든다(단일 진입점)")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_cfg = load_yaml("configs/data.yaml")
    for split in args.split:
        write_report(
            split, args.splits_dir, data_cfg["paths"]["results"], args.final_eval,
            data_cfg["freeze_tag"],
        )  # fmt: skip


if __name__ == "__main__":
    main()
