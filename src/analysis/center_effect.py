import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.models.compare_stages import (
    block_ids,
    bootstrap_counts,
    load_aligned_predictions,
    paired_additive,
    row_losses,
)
from src.models.features import load_yaml
from src.models.metrics import brier
from src.models.train import TARGET

log = logging.getLogger(__name__)

CONFIG = "configs/analysis/center_effect.yaml"
ALL_LABEL = "ALL"


def check_split(split: str) -> None:
    """calib 외 분할(특히 test)을 요청하면 거부한다."""
    if split != "calib":
        raise ValueError(
            f"센터별 분석은 calib만 쓴다(요청: {split}). 시험 구간은 열지 않는다(규칙 3)"
        )


def center_masks(df: pd.DataFrame, min_rows: int) -> tuple[dict[str, np.ndarray], int]:
    """행 수가 min_rows 이상인 센터의 마스크와 제외된 센터 수."""
    counts = df["center_id"].value_counts()
    keep = sorted(counts[counts >= min_rows].index)
    masks = {c: (df["center_id"] == c).to_numpy() for c in keep}
    return masks, int(len(counts) - len(keep))


def two_sided_p(delta_boot: np.ndarray) -> float:
    """부트스트랩 Δ의 양측 p값: 2*min(#(Δ*<=0), #(Δ*>=0))에 +1 평활을 하고 (n+1)로 나눈 값, 상한 1."""
    n = len(delta_boot)
    k = min(int((delta_boot <= 0).sum()), int((delta_boot >= 0).sum()))
    return float(min(1.0, 2 * (k + 1) / (n + 1)))


def bh_significant(p: np.ndarray, alpha: float) -> np.ndarray:
    """Benjamini-Hochberg(FDR alpha) 보정 후 유의 여부."""
    p = np.asarray(p, dtype=float)
    out = np.zeros(len(p), dtype=bool)
    if len(p) == 0:
        return out
    order = np.argsort(p, kind="stable")
    passed = p[order] <= alpha * (np.arange(1, len(p) + 1) / len(p))
    if passed.any():
        out[order[: np.nonzero(passed)[0].max() + 1]] = True
    return out


def pair_row(
    y: np.ndarray,
    dates: np.ndarray,
    p_new: np.ndarray,
    p_ref: np.ndarray,
    n_boot: int,
    seed: int,
    cache: dict[int, np.ndarray],
) -> dict[str, float]:
    """한 집단의 두 모델 Brier, ΔBrier(후속-선행), 일 블록 부트스트랩 95% 구간·p값·개선 비율."""
    blocks = block_ids(dates, "day")
    n_blocks = int(blocks.max()) + 1
    if n_blocks not in cache:
        cache[n_blocks] = bootstrap_counts(n_blocks, n_boot, seed)
    boot = paired_additive(
        {"new": row_losses(y, p_new)["brier"], "ref": row_losses(y, p_ref)["brier"]},
        blocks,
        cache[n_blocks],
    )
    d = boot["new"] - boot["ref"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    b_new, b_ref = brier(y, p_new), brier(y, p_ref)
    return {
        "n_blocks": n_blocks,
        "brier_new": b_new,
        "brier_ref": b_ref,
        "delta_brier": b_new - b_ref,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_improve": float(np.mean(d < 0)),
        "p_value": two_sided_p(d),
    }


def center_delta_table(
    df: pd.DataFrame,
    preds: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    meta: dict,
    min_rows: int,
    n_boot: int,
    seed: int,
    alpha: float,
) -> tuple[pd.DataFrame, int]:
    """센터별(+전체 ALL) ΔBrier 표와 제외 센터 수. BH 보정은 쌍마다 센터들끼리만 한다."""
    y = df[TARGET].to_numpy()
    dates = df["date"].to_numpy()
    masks, n_excluded = center_masks(df, min_rows)
    groups = {ALL_LABEL: np.ones(len(df), bool), **masks}
    cache: dict[int, np.ndarray] = {}
    rows = []
    for name, mask in groups.items():
        for new, ref in pairs:
            r = pair_row(
                y[mask], dates[mask], preds[new][mask], preds[ref][mask], n_boot, seed, cache
            )
            rows.append(
                {
                    **meta,
                    "center_id": name,
                    "n_rows": int(mask.sum()),
                    "base_rate": float(y[mask].mean()),
                    "model": new,
                    "ref": ref,
                    **r,
                    "n_boot": n_boot,
                    "seed": seed,
                }
            )
    out = pd.DataFrame(rows)
    out["bh_significant"] = False
    centers = out[out["center_id"] != ALL_LABEL]
    for idx in centers.groupby(["model", "ref"]).groups.values():
        out.loc[idx, "bh_significant"] = bh_significant(out.loc[idx, "p_value"].to_numpy(), alpha)
    return out, n_excluded


def check_against_conditions(table: pd.DataFrame, ref_path: str | Path) -> pd.DataFrame:
    """ALL 행의 Brier를 기존 conditions 표 all 행(같은 family)과 대조한다."""
    ref = pd.read_csv(ref_path)
    ref = ref[(ref["subgroup"] == "all") & (ref["metric"] == "brier") & ref["ref"].isna()]
    recs = []
    for _, r in table[table["center_id"] == ALL_LABEL].iterrows():
        for stage, key in ((r["stage"], "brier_new"), (r["ref_stage"], "brier_ref")):
            m = ref[(ref["family"] == r["family"]) & (ref["model"] == stage)]
            old = float(m["value"].iloc[0]) if len(m) else np.nan
            recs.append(
                {
                    "family": r["family"],
                    "model": stage,
                    "new": r[key],
                    "conditions_all": old,
                    "abs_diff": abs(r[key] - old),
                }
            )
    return pd.DataFrame(recs)


def run(cfg: dict) -> pd.DataFrame:
    """calib cross-fit 예측으로 센터별 ΔBrier 표를 만들어 저장한다."""
    check_split(cfg["split"])
    info = json.loads(Path(cfg["runs"]).read_text("utf-8"))
    stages_cfg = load_yaml(cfg["stages_config"])
    tune_cfg = load_yaml(cfg["tuning_config"])
    dist = cfg["dist"]
    pairs_stage = [tuple(p) for p in cfg["pairs"]]
    needed = sorted({s for p in pairs_stage for s in p})
    tables = []
    for family in cfg["families"]:
        names = stages_cfg["families"][family]
        runs = {s: Path(info["runs"][names[s]][dist]) for s in needed}
        t0 = time.time()
        df, preds = load_aligned_predictions(
            runs, cfg["splits_dir"], cfg["split"], "crossfit", tune_cfg["calibration"],
            False, None, cfg["calib_from"],
        )  # fmt: skip
        log.info("center_effect %s 예측 rows=%d sec=%.1f", family, len(df), time.time() - t0)
        meta = {"split": cfg["split"], "stage": "crossfit", "dist": dist, "family": family,
                "calib_from": cfg["calib_from"]}  # fmt: skip
        t1 = time.time()
        table, n_excl = center_delta_table(
            df, preds, pairs_stage, meta, cfg["min_rows"], cfg["bootstrap"]["n_boot"],
            cfg["bootstrap"]["seed"], cfg["fdr_alpha"],
        )  # fmt: skip
        table["stage"], table["ref_stage"] = table["model"], table["ref"]
        for col in ("model", "ref"):
            table[col] = table[col].map(names)
        table["n_centers_excluded"] = n_excl
        log.info(
            "center_effect %s 센터=%d 제외=%d(행<%d) out=%d sec=%.1f",
            family, table["center_id"].nunique() - 1, n_excl, cfg["min_rows"], len(table),
            time.time() - t1,
        )  # fmt: skip
        tables.append(table)
    out = pd.concat(tables, ignore_index=True)
    path = Path(cfg["out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log.info("center_effect -> %s rows=%d", path, len(out))
    return out


def main() -> None:
    """CLI: 센터별 부하 변수 효과 표를 만든다(D-033)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text("utf-8"))
    log_path = Path(cfg["log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )
    out = run(cfg)
    chk = check_against_conditions(out, cfg["conditions_ref"])
    log.info("conditions all 대조\n%s", chk.to_string())


if __name__ == "__main__":
    main()
