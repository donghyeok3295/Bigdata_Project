"""results/의 결과 CSV를 읽어 웹 모델 탭용 요약 JSON을 만든다. 새 평가는 하지 않는다 (D-039)."""

import argparse
import hashlib
import json
import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

SERVICE_MODEL = "g5g"
ADDS = {
    "g0": "기본(센터·구·시간·관외 출동·거리)",
    "r": "+3시간 강수",
    "g1": "+서울 직전 60분 신고",
    "g2a": "+구 직전 60분 신고·출동",
    "g2b": "+센터 직전 60분 출동",
    "g3": "G1+구 정체 지수",
    "g4": "G2b+구 정체 지수",
    "g5": "+센터 복귀 전 출동",
    "g5g": "+구 관내 센터 출동 중",
    "g6": "+경로 예상 시간",
}
CENTER_PAIRS = [
    ("g5g", "g5", "gu_open_ctr"),
    ("g5", "g4", "open_dspt_at_t"),
    ("g2b", "g2a", "center_dspt_60"),
]
# 화면 요인 -> (모델 단계, 기준 단계)
EVIDENCE_PAIRS = {
    "gu_open_ctr": ("g5g", "g5"),
    "open_dspt_at_t": ("g5", "g4"),
    "center_dspt_60": ("g2b", "g2a"),
    "sgg_calls_60": ("g2a", "g1"),
    "sgg_dspt_60": ("g2a", "g1"),
    "city_calls_60": ("g1", "r"),
    "rain_3h_mm": ("r", "g0"),
    "cong_idx": ("g3", "g1"),
    "cong_missing": ("g3", "g1"),
}


def _read(path: Path) -> pd.DataFrame:
    """CSV를 BOM을 제거하고 읽는다. 파일이 없으면 FileNotFoundError."""
    if not path.exists():
        raise FileNotFoundError(f"결과 파일 없음: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def _pick(df: pd.DataFrame, what: str, **flt: object) -> pd.DataFrame:
    """조건에 맞는 행만 남긴다. 0행이면 ValueError."""
    out = df
    for col, val in flt.items():
        out = out[out[col] == val]
    if out.empty:
        raise ValueError(f"조건에 맞는 행이 없음: {what} {flt}")
    return out


def _one(df: pd.DataFrame, what: str, **flt: object) -> pd.Series:
    """조건에 맞는 행 하나를 돌려준다. 여러 행이면 ValueError."""
    out = _pick(df, what, **flt)
    if len(out) != 1:
        raise ValueError(f"조건에 맞는 행이 {len(out)}개(1개여야 함): {what} {flt}")
    return out.iloc[0]


def stage_table(final: pd.DataFrame, posthoc: pd.DataFrame, order: list[str]) -> list[dict]:
    """단계별 2025 Brier(D+, 연 1회 보정)와 G0 대비 사후 구간."""
    base = _pick(
        final, "final_metrics", split="test", stage="calibrated", dist_mode="dplus", group="all"
    )
    post = _pick(
        posthoc,
        "posthoc",
        pair_type="posthoc_g0_ref",
        dist="plus",
        family="lgb",
        block="day",
        metric="brier",
    )
    rows = []
    for s in order:
        row = {
            "stage": s,
            "label": s[:1].upper() + s[1:],
            "adds": ADDS[s],
            "brier": float(_one(base, "final_metrics", model=s)["brier"]),
            "d_vs_g0": None,
            "lo": None,
            "hi": None,
        }
        if s != "g0":
            p = _one(post, "posthoc", model=s, ref="g0")
            row.update(d_vs_g0=float(p["delta"]), lo=float(p["ci_lo"]), hi=float(p["ci_hi"]))
        rows.append(row)
    return rows


def stage_steps(delta: pd.DataFrame, compare: list[list[str]]) -> list[dict]:
    """사전 등록한 인접 단계 비교(delta.csv, 시험·보정 후·일 블록)."""
    main = _pick(
        delta,
        "delta",
        dist="plus",
        split="test",
        stage="calibrated",
        family="lgb",
        block="day",
        metric="brier",
        pair_type="main",
    )
    out = []
    for model, ref in compare:
        r = _one(main, "delta", model=model, ref=ref)
        out.append(
            {
                "stage": model,
                "ref": ref,
                "d": float(r["delta"]),
                "lo": float(r["ci_lo"]),
                "hi": float(r["ci_hi"]),
                "registered": True,
            }
        )
    return out


def _recal_stats(r: pd.Series) -> dict:
    """재보정 전략 한 줄의 지표."""
    return {k: float(r[k]) for k in ("brier", "mean_pred", "citl", "slope", "auc")}


def recal_block(metrics: pd.DataFrame, pairs: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    """보정 갱신(D-036) 요약. 값은 모두 8분 초과(late) 확률 기준."""
    m = _pick(metrics, "recal metrics", model=SERVICE_MODEL)
    annual = _one(m, "recal metrics", strategy="annual")
    m3 = _one(m, "recal metrics", strategy="monthly_3m")
    pr = _one(pairs, "recal pairs", model=SERVICE_MODEL, strategy="monthly_3m", vs="annual")
    mo = _pick(monthly, "recal monthly", model=SERVICE_MODEL)
    a = _pick(mo, "recal monthly", strategy="annual").set_index("month")
    b = _pick(mo, "recal monthly", strategy="monthly_3m").set_index("month")
    months = sorted(set(a.index) & set(b.index))
    return {
        "model": SERVICE_MODEL,
        "decision": "D-036",
        "target": "late",
        "base_rate": float(annual["base_rate"]),
        "annual": _recal_stats(annual),
        "monthly_3m": _recal_stats(m3),
        "d_brier": float(pr["d_brier"]),
        "lo": float(pr["d_brier_ci_lo"]),
        "hi": float(pr["d_brier_ci_hi"]),
        "monthly": [
            {
                "month": mm,
                "actual": float(a.loc[mm, "actual"]),
                "annual_pred": float(a.loc[mm, "mean_pred"]),
                "monthly_pred": float(b.loc[mm, "mean_pred"]),
                "annual_citl": float(a.loc[mm, "citl"]),
                "monthly_citl": float(b.loc[mm, "citl"]),
            }
            for mm in months
        ],
    }


def center_block(center: pd.DataFrame, fit_from: str) -> dict:
    """센터별 효과(2024 보정 구간): BH 유의 개선·악화 센터 수."""
    lgb = _pick(center, "center_effect", family="lgb")
    pairs = []
    for stage, ref, variable in CENTER_PAIRS:
        sub = _pick(lgb, "center_effect", model=stage, ref=ref)
        per = sub[sub["center_id"] != "ALL"]
        if per.empty:
            raise ValueError(f"센터별 행이 없음: {stage}-{ref}")
        sig = per["bh_significant"].astype(bool)
        pairs.append(
            {
                "stage": stage,
                "ref": ref,
                "variable": variable,
                "n_centers": len(per),
                "improved": int((sig & (per["delta_brier"] < 0)).sum()),
                "worsened": int((sig & (per["delta_brier"] > 0)).sum()),
                "n_excluded": int(per["n_centers_excluded"].iloc[0]),
            }
        )
    return {
        "split": "calib",
        "period_from": fit_from,
        "family": "lgb",
        "fdr": 0.05,
        "pairs": pairs,
    }


def factor_evidence(steps: list[dict], center: dict, stages: list[dict], g0_dminus: float) -> dict:
    """화면 요인별 근거 수치(단계 비교 + 센터별 개선·악화 + 거리 비교)."""
    by_step = {(s["stage"], s["ref"]): s for s in steps}
    by_center = {(p["stage"], p["ref"]): p for p in center["pairs"]}
    out: dict = {}
    for feat, (m, r) in EVIDENCE_PAIRS.items():
        if (m, r) not in by_step:
            raise ValueError(f"단계 비교 없음: {m}-{r}")
        s = by_step[(m, r)]
        item = {"pair": f"{m}-{r}", "d": s["d"], "lo": s["lo"], "hi": s["hi"]}
        if (m, r) in by_center:
            item["improved"] = by_center[(m, r)]["improved"]
            item["worsened"] = by_center[(m, r)]["worsened"]
        out[feat] = item
    g0 = next(x for x in stages if x["stage"] == "g0")
    out["dist_km"] = {"g0_dplus_brier": g0["brier"], "g0_dminus_brier": g0_dminus}
    return out


def count_trees(model_txt: Path) -> int:
    """model.txt에서 'Tree=' 줄 수(결정 나무 개수)를 센다."""
    with Path(model_txt).open(encoding="utf-8") as fh:
        return sum(1 for ln in fh if ln.startswith("Tree="))


def calibration_curve(cal_path: Path) -> dict | None:
    """기본 보정기가 등위 회귀면 (X, Y) 임계점(late 확률 공간)을, 아니면 None을 돌려준다."""
    with Path(cal_path).open("rb") as fh:
        cal = pickle.load(fh)
    if not isinstance(cal, dict) or cal.get("default") != "isotonic" or cal.get("isotonic") is None:
        return None
    iso = cal["isotonic"]
    return {
        "space": "late",
        "x": [float(v) for v in iso.X_thresholds_],
        "y": [float(v) for v in iso.y_thresholds_],
    }


def _sha256(path: Path) -> str:
    """파일 SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path, root: Path) -> str:
    """root 기준 상대 경로(불가능하면 그대로)."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_summary(
    results_dir: Path, sys_cfg: dict, stages_cfg: dict, freeze_cfg: dict, posthoc_path: Path
) -> dict:
    """결과 CSV들을 읽어 모델 탭용 요약 dict를 만든다."""
    results_dir = Path(results_dir)
    paths = {
        "final": results_dir / "final_metrics.csv",
        "delta": results_dir / "delta.csv",
        "metrics": results_dir / "test_recal_monthly" / "metrics.csv",
        "pairs": results_dir / "test_recal_monthly" / "pairs.csv",
        "monthly": results_dir / "test_recal_monthly" / "monthly.csv",
        "center": results_dir / "center_effect" / "center_delta_calib2_12.csv",
        "posthoc": Path(posthoc_path),
    }
    d = {k: _read(p) for k, p in paths.items()}
    order = list(stages_cfg["order"])
    stages = stage_table(d["final"], d["posthoc"], order)
    steps = stage_steps(d["delta"], stages_cfg["compare"])
    recal = recal_block(d["metrics"], d["pairs"], d["monthly"])
    fit_from = str(freeze_cfg["calibration"]["fit_from"])
    center = center_block(d["center"], fit_from)
    test_cal = _pick(d["final"], "final_metrics", split="test", stage="calibrated", group="all")
    g0_minus = float(_one(test_cal, "final_metrics", dist_mode="dminus", model="g0")["brier"])
    evidence = factor_evidence(steps, center, stages, g0_minus)

    post = _pick(
        d["posthoc"],
        "posthoc",
        pair_type="posthoc_g0_ref",
        dist="plus",
        block="day",
        metric="brier",
    )
    lr = _one(post, "posthoc lr", family="lr", model="g5g", ref="g0")
    lgb = _pick(post, "posthoc lgb", family="lgb")
    run_dir = str(sys_cfg["model"]["run_dir"])
    feats = json.loads((Path(run_dir) / "features.json").read_text("utf-8"))
    key = run_dir.replace("/", "\\")
    calib_n = freeze_cfg["calib_n"]
    if key not in calib_n:
        raise ValueError(f"freeze_v1 calib_n에 서비스 run 없음: {key}")
    final_g5g = float(
        _one(test_cal, "final_metrics", dist_mode="dplus", model=SERVICE_MODEL)["brier"]
    )
    annual_brier = recal["annual"]["brier"]
    assert abs(annual_brier - final_g5g) < 1e-9, (
        f"서비스 모델 연 1회 Brier 불일치: recal {annual_brier} vs final_metrics {final_g5g}"
    )
    root = results_dir.resolve().parent
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator": "src.api.make_model_summary",
        "sources": [{"path": _rel(p, root), "sha256": _sha256(p)} for p in paths.values()],
        "service": {
            "label": sys_cfg["model"].get("label"),
            "run_dir": run_dir,
            "features": list(feats["numeric"]) + list(feats["categorical"]),
            "n_trees": count_trees(Path(run_dir) / "model.txt"),
            "calibration": {
                "method": "isotonic",
                "fit_from": fit_from,
                "n": int(calib_n[key]["n"]),
                "frequency": "annual",
                "curve": calibration_curve(Path(run_dir) / "calibrator.pkl"),
            },
            "test_brier_annual": annual_brier,
        },
        "stages": {
            "split": "test",
            "family": "lgb",
            "dist": "plus",
            "calibration": "annual",
            "block": "day",
            "n_boot": int(lgb["n_boot"].iloc[0]),
            "seed": int(lgb["seed"].iloc[0]),
            "n_rows": int(lgb["n_rows"].iloc[0]),
            "highlight": SERVICE_MODEL,
            "rows": stages,
            "steps": steps,
        },
        "recal": recal,
        "center_effect": center,
        "lr_robustness": {
            "g5g_vs_g0": {
                "d": float(lr["delta"]),
                "lo": float(lr["ci_lo"]),
                "hi": float(lr["ci_hi"]),
            }
        },
        "factor_evidence": evidence,
    }


def main() -> None:
    """CLI: 요약 JSON을 static_dir(기본)에 쓴다."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    ap.add_argument("--posthoc", default="results/paper/g0_ref_test_posthoc.csv")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    def load(p: str) -> dict:
        return yaml.safe_load(Path(p).read_text("utf-8"))

    sys_cfg = load("configs/system.yaml")
    summary = build_summary(
        Path(args.results),
        sys_cfg,
        load("configs/models/stages.yaml"),
        load("configs/freeze_v1.yaml"),
        Path(args.posthoc),
    )
    out = Path(args.out) if args.out else Path(sys_cfg["static_dir"]) / "model_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    n_st, n_mo = len(summary["stages"]["rows"]), len(summary["recal"]["monthly"])
    print(f"저장: {out} (단계 {n_st}개, 월별 {n_mo}개)")


if __name__ == "__main__":
    main()
