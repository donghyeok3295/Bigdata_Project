import argparse
import hashlib
import json
import logging
import pickle
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.recal_frequency import metric_row, month_key, monthly_predictions, monthly_table
from src.models.calibrate import apply_calibrator
from src.models.compare_stages import load_aligned_predictions
from src.models.features import load_yaml
from src.models.train import TARGET

log = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/analysis/test_recal_monthly.yaml"


class ReproductionError(RuntimeError):
    """연 1회 기준이 공식 시험 수치와 다를 때."""


def check_not_done(out_dir: str | Path, done_file: str) -> None:
    """완료 표시가 있으면 다시 실행하지 않는다(D-036 7번)."""
    path = Path(out_dir) / done_file
    if path.exists():
        raise RuntimeError(f"{path}가 있다. 이 사후 분석은 한 번만 실행한다")


def check_reproduction(
    name: str, brier: float, n: int, ref: pd.DataFrame, dist: str, tol: float
) -> float:
    """연 1회 Brier·행 수를 final_metrics.csv의 시험 보정 후 행과 대조한다. 어긋나면 ReproductionError."""
    row = ref[
        (ref["model"] == name)
        & (ref["dist"] == dist)
        & (ref["split"] == "test")
        & (ref["stage"] == "calibrated")
        & (ref["group"] == "all")
    ]
    if len(row) != 1:
        raise ReproductionError(f"{name}: 기준 행이 {len(row)}개다")
    diff = abs(brier - float(row["brier"].iloc[0]))
    if int(row["n"].iloc[0]) != n or diff > tol:
        raise ReproductionError(
            f"{name}: 기준 재현 실패 brier={brier!r} ref={float(row['brier'].iloc[0])!r} "
            f"diff={diff:.3g} n={n} ref_n={int(row['n'].iloc[0])}"
        )
    return diff


def paired_boot_diffs(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, dates: np.ndarray, n_boot: int, seed: int
) -> np.ndarray:
    """두 전략에 같은 날짜 표본을 쓰는 날짜 블록 부트스트랩의 Brier(a)-Brier(b) 분포(paired_brier_diff_ci와 같은 추출)."""
    codes, uniques = pd.factorize(np.asarray(dates))
    yy = np.asarray(y, dtype=float)
    d = (yy - np.asarray(p_a, dtype=float)) ** 2 - (yy - np.asarray(p_b, dtype=float)) ** 2
    sums = np.bincount(codes, weights=d, minlength=len(uniques))
    cnts = np.bincount(codes, minlength=len(uniques)).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniques), len(uniques))
        out[i] = sums[pick].sum() / cnts[pick].sum()
    return out


def pair_summary(
    y: np.ndarray, p_monthly: np.ndarray, p_annual: np.ndarray, dates: np.ndarray, boot: dict
) -> dict[str, float | int]:
    """월별 − 연 1회 ΔBrier, 95% 구간, 부트스트랩에서 음수(개선)인 비율."""
    diffs = paired_boot_diffs(y, p_monthly, p_annual, dates, boot["n_boot"], boot["seed"])
    a = (1 - boot["ci_level"]) / 2
    lo, hi = np.quantile(diffs, [a, 1 - a])
    return {
        "n": len(y),
        "d_brier": float(np.mean((y - p_monthly) ** 2) - np.mean((y - p_annual) ** 2)),
        "d_brier_ci_lo": float(lo),
        "d_brier_ci_hi": float(hi),
        "boot_share_improved": float(np.mean(diffs < 0)),
    }


def sha256_text(path: str | Path) -> str:
    """파일의 sha256(줄바꿈 정규화)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return out.stdout.strip()


def git_state() -> dict:
    """git HEAD와 작업 트리 상태 요약."""
    lines = _git("status", "--porcelain").splitlines()
    tracked = [ln for ln in lines if not ln.startswith("??")]
    return {
        "git_head": _git("rev-parse", "HEAD"),
        "porcelain_total": len(lines),
        "porcelain_untracked": len(lines) - len(tracked),
        "porcelain_tracked_changes": tracked,
        "porcelain_head_lines": lines[:40],
    }


def run_dirs(cfg: dict) -> dict[str, Path]:
    """모델 이름 → run 폴더(1차 지표 모델은 설정의 고정 폴더)."""
    runs = json.loads(Path(cfg["stage_runs"]).read_text("utf-8"))["runs"]
    out = {}
    for name in cfg["models"]:
        override = cfg.get("run_override", {}).get(name)
        out[name] = Path(override or runs[name][cfg["dist"]])
    return out


def run(cfg: dict) -> dict:
    """세 모델의 보정 전 확률을 만들고 연 1회·월별 3개월 재보정을 비교한다."""
    out_dir = Path(cfg["out_dir"])
    check_not_done(out_dir, cfg["done_file"])
    t0 = time.time()
    runs = run_dirs(cfg)
    ev, raw_ev = load_aligned_predictions(
        runs, cfg["splits_dir"], "test", "raw", {}, True, cfg["freeze_tag"]
    )
    fit, raw_fit = load_aligned_predictions(
        runs, cfg["splits_dir"], "calib", "raw", {}, False, None, cfg["fit_from"]
    )
    log.info("predict test=%d fit=%d sec=%.1f", len(ev), len(fit), time.time() - t0)
    if set(pd.to_datetime(ev["date"]).dt.year) != {2025}:
        raise ValueError("시험 분할이 2025 단일 연도가 아니다")
    m_fit, m_ev = month_key(fit["date"]), month_key(ev["date"])
    if sorted(set(m_fit)) != ["2024-10", "2024-11", "2024-12"]:
        raise ValueError(f"보정 재료 달이 2024-10~12가 아니다: {sorted(set(m_fit))}")
    y_fit, y = fit[TARGET].to_numpy(), ev[TARGET].to_numpy()

    ref = pd.read_csv(cfg["final_metrics"])
    annual, repro = {}, []
    for name, run_dir in runs.items():
        cal = pickle.loads((run_dir / "calibrator.pkl").read_bytes())
        annual[name] = apply_calibrator(cal, raw_ev[name])
        b = float(np.mean((y - annual[name]) ** 2))
        diff = check_reproduction(name, b, len(y), ref, "dplus", cfg["repro_tol"])
        repro.append({"model": name, "brier": b, "abs_diff": diff})
        log.info("reproduce %s brier=%.12f diff=%.3g OK", name, b, diff)

    metrics, monthly, pairs = [], [], []
    dates = ev["date"].to_numpy()
    for name in runs:
        t1 = time.time()
        p_mon = monthly_predictions(
            raw_fit[name], y_fit, m_fit, raw_ev[name], y, m_ev, cfg["window_months"]
        )
        for strat, p in (("annual", annual[name]), ("monthly_3m", p_mon)):
            metrics.append({"model": name, "strategy": strat, **metric_row(y, p)})
            monthly.append(monthly_table(y, p, m_ev).assign(model=name, strategy=strat))
        row = pair_summary(y, p_mon, annual[name], dates, cfg["bootstrap"])
        pairs.append({"model": name, "strategy": "monthly_3m", "vs": "annual", **row})
        log.info("model %s in_rows=%d out_rows=%d sec=%.1f", name, len(y), 2, time.time() - t1)
    return {
        "metrics": pd.DataFrame(metrics),
        "monthly": pd.concat(monthly, ignore_index=True),
        "pairs": pd.DataFrame(pairs),
        "repro": pd.DataFrame(repro),
        "info": {"n_test": len(y), "n_fit": len(y_fit)},
    }


def write_results(res: dict, cfg: dict, config_path: str) -> None:
    """결과 CSV와 완료 표시(DONE.json)를 쓴다. DONE이 이미 있으면 실패한다."""
    out = Path(cfg["out_dir"])
    check_not_done(out, cfg["done_file"])
    out.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "monthly", "pairs"):
        res[name].to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    body = {
        "done_at": datetime.now().isoformat(timespec="seconds"),
        "decision": "D-036",
        **git_state(),
        "config_sha256": sha256_text(config_path),
        "code_sha256": sha256_text(__file__),
        "rows": res["info"],
        "reproduction": res["repro"].to_dict("records"),
    }
    (out / cfg["done_file"]).write_text(json.dumps(body, ensure_ascii=False, indent=1), "utf-8")


def main() -> None:
    """CLI 진입점. 단 한 번 실행한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    path = ap.parse_args().config
    cfg = load_yaml(path)
    check_not_done(cfg["out_dir"], cfg["done_file"])
    Path(cfg["log_file"]).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(cfg["log_file"], "w", "utf-8"), logging.StreamHandler()],
    )
    t0 = time.time()
    res = run(cfg)
    write_results(res, cfg, path)
    log.info("done sec=%.1f", time.time() - t0)


if __name__ == "__main__":
    main()
