# ruff: noqa: C408
import json
import pickle
from pathlib import Path

import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression

from src.api import make_model_summary as mms

ORDER = ["g0", "r", "g1", "g2a", "g2b", "g3", "g4", "g5", "g5g", "g6"]
COMPARE = [["r", "g0"], ["g1", "r"], ["g2a", "g1"], ["g2b", "g2a"], ["g3", "g1"],
           ["g4", "g2b"], ["g5", "g4"], ["g5g", "g5"], ["g6", "g5g"]]  # fmt: skip
EXTRA = [("g0", 0.25), ("r", 0.24), ("g1", 0.23), ("g2a", 0.22), ("g2b", 0.22), ("g3", 0.22),
         ("g4", 0.21), ("g5", 0.21), ("g5g", 0.2), ("g6", 0.2)]  # fmt: skip
RUN = "models\\g5g\\dplus\\x"


def _write(df: pd.DataFrame, path: Path, bom: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig" if bom else "utf-8")


def _final(brier_g5g: float = 0.2) -> pd.DataFrame:
    rows = []
    for m, b in EXTRA:
        b = brier_g5g if m == "g5g" else b
        rows.append(dict(model=m, split="test", stage="calibrated", dist_mode="dplus",
                         group="all", brier=b))  # fmt: skip
    rows.append(dict(model="g0", split="test", stage="calibrated", dist_mode="dminus",
                     group="all", brier=0.30))  # fmt: skip
    rows.append(dict(model="g0", split="valid", stage="calibrated", dist_mode="dplus",
                     group="all", brier=0.99))  # fmt: skip
    rows.append(dict(model="lr", split="test", stage="calibrated", dist_mode="dplus",
                     group="all", brier=0.98))  # fmt: skip
    rows.append(dict(model="g0", split="test", stage="calibrated", dist_mode="D��",
                     group="all", brier=0.97))  # fmt: skip
    return pd.DataFrame(rows)


def _posthoc() -> pd.DataFrame:
    base = dict(dist="plus", family="lgb", block="day", pair_type="posthoc_g0_ref",
                metric="brier", n_rows=100, n_boot=1000, seed=42)  # fmt: skip
    rows = [dict(base, model=m, ref="g0", delta=d, ci_lo=d - 0.1, ci_hi=d + 0.1)
            for m, d in [(m, -0.5 if m == "g5g" else 0.1) for m in ORDER[1:]]]  # fmt: skip
    rows.append(dict(base, model="g5g", ref="g0", delta=9.0, ci_lo=8, ci_hi=10, block="week"))
    rows.append(dict(base, model="g5g", ref="g0", delta=-0.4, ci_lo=-0.5, ci_hi=-0.3, family="lr"))
    return pd.DataFrame(rows)


def _delta() -> pd.DataFrame:
    base = dict(dist="plus", split="test", stage="calibrated", family="lgb", block="day",
                pair_type="main", metric="brier")  # fmt: skip
    rows = [dict(base, model=m, ref=r, delta=-0.03 if m == "g5g" else 0.01, ci_lo=-0.04,
                 ci_hi=0.02) for m, r in COMPARE] + [
            dict(base, model="g5g", ref="g5", delta=5.0, ci_lo=4, ci_hi=6, block="week"),
            dict(base, model="g5g", ref="g5", delta=7.0, ci_lo=6, ci_hi=8, split="calib")]  # fmt: skip
    return pd.DataFrame(rows)


def _center() -> pd.DataFrame:
    rows = []
    for m, ref in [("g5g", "g5"), ("g5", "g4"), ("g2b", "g2a")]:
        for fam in ("lgb", "lr"):
            rows.append(dict(family=fam, model=m, ref=ref, center_id="ALL", delta_brier=-1,
                             bh_significant=True, n_centers_excluded=3))  # fmt: skip
            for i, (d, sig) in enumerate([(-1, True), (-1, True), (1, True), (-1, False)]):
                rows.append(dict(family=fam, model=m, ref=ref, center_id=f"c{i}", delta_brier=d,
                                 bh_significant=sig, n_centers_excluded=3))  # fmt: skip
    return pd.DataFrame(rows)


def _recal(annual_brier: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    met = pd.DataFrame(
        [
            dict(model="g5g", strategy=s, base_rate=0.5, mean_pred=mp, brier=b, citl=c,
                 slope=1.0, auc=0.7)
            for s, mp, b, c in [("annual", 0.47, annual_brier, 0.2), ("monthly_3m", 0.5, 0.19, 0.0)]
        ]
        + [dict(model="lr", strategy="annual", base_rate=0.5, mean_pred=0.1, brier=0.9, citl=0,
                slope=1, auc=0.5)]
    )  # fmt: skip
    pairs = pd.DataFrame(
        [
            dict(model="g5g", strategy="monthly_3m", vs="annual", d_brier=-0.01,
                 d_brier_ci_lo=-0.02, d_brier_ci_hi=-0.005),
            dict(model="lr", strategy="monthly_3m", vs="annual", d_brier=-0.5,
                 d_brier_ci_lo=-0.6, d_brier_ci_hi=-0.4),
        ]
    )  # fmt: skip
    mon = []
    for strat in ("annual", "monthly_3m"):
        for m in [f"2025-{k:02d}" for k in range(12, 0, -1)]:
            mon.append(dict(month=m, mean_pred=0.4 if strat == "annual" else 0.5, actual=0.52,
                            citl=0.1, model="g5g", strategy=strat))  # fmt: skip
    mon.append(dict(month="2025-01", mean_pred=0.0, actual=0.0, citl=0, model="lr",
                    strategy="annual"))  # fmt: skip
    return met, pairs, pd.DataFrame(mon)


def _write_cal(run: Path, default: str) -> None:
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        [0.1, 0.3, 0.5, 0.7, 0.9], [0.0, 0.2, 0.2, 0.8, 1.0]
    )
    with (run / "calibrator.pkl").open("wb") as fh:
        pickle.dump({"isotonic": iso, "platt": None, "default": default}, fh)


@pytest.fixture
def env(tmp_path):
    res = tmp_path / "results"
    _write(_final(), res / "final_metrics.csv")
    _write(_delta(), res / "delta.csv")
    met, pairs, mon = _recal()
    _write(met, res / "test_recal_monthly" / "metrics.csv", bom=True)
    _write(pairs, res / "test_recal_monthly" / "pairs.csv", bom=True)
    _write(mon, res / "test_recal_monthly" / "monthly.csv", bom=True)
    _write(_center(), res / "center_effect" / "center_delta_calib2_12.csv")
    post = tmp_path / "posthoc.csv"
    _write(_posthoc(), post)
    run = tmp_path / "models" / "g5g" / "dplus" / "x"
    run.mkdir(parents=True)
    (run / "features.json").write_text(
        json.dumps({"numeric": ["hour"], "categorical": ["sgg"]}), "utf-8"
    )
    (run / "model.txt").write_text("tree\nTree=0\nx=1\nTree=1\nTree=2\nend of trees\n", "utf-8")
    _write_cal(run, "isotonic")
    sys_cfg = {"model": {"run_dir": str(run), "label": "T"}}
    freeze = {
        "calibration": {"fit_from": "2024-02-01"},
        "calib_n": {str(run).replace("/", "\\"): {"n": 123}},
    }
    return res, sys_cfg, {"order": ORDER, "compare": COMPARE}, freeze, post


def _build(env):
    res, sys_cfg, stages, freeze, post = env
    return mms.build_summary(res, sys_cfg, stages, freeze, post)


def test_build_summary_values(env):
    s = _build(env)
    rows = s["stages"]["rows"]
    assert [r["stage"] for r in rows] == ORDER
    assert rows[0]["d_vs_g0"] is None and rows[0]["brier"] == 0.25
    assert rows[8]["d_vs_g0"] == pytest.approx(-0.5)  # week 블록·LR 행 제외
    steps = s["stages"]["steps"]
    assert [[x["stage"], x["ref"]] for x in steps] == COMPARE
    assert [x["d"] for x in steps if x["stage"] == "g5g"] == [-0.03]
    assert s["factor_evidence"]["dist_km"] == {"g0_dplus_brier": 0.25, "g0_dminus_brier": 0.30}
    assert s["lr_robustness"]["g5g_vs_g0"]["d"] == pytest.approx(-0.4)
    assert s["service"]["calibration"]["n"] == 123


def test_n_trees_and_curve(env):
    svc = _build(env)["service"]
    assert svc["n_trees"] == 3
    curve = svc["calibration"]["curve"]
    assert curve["space"] == "late"
    assert len(curve["x"]) == len(curve["y"]) > 1
    assert curve["x"] == sorted(curve["x"])


def test_curve_none_when_not_isotonic(env):
    sys_cfg = env[1]
    _write_cal(Path(sys_cfg["model"]["run_dir"]), "platt")
    assert _build(env)["service"]["calibration"]["curve"] is None


def test_center_and_recal(env):
    s = _build(env)
    p = s["center_effect"]["pairs"][0]
    assert (p["n_centers"], p["improved"], p["worsened"], p["n_excluded"]) == (4, 2, 1, 3)
    r = s["recal"]
    assert r["target"] == "late" and r["d_brier"] == -0.01 and r["lo"] == -0.02
    assert [m["month"] for m in r["monthly"]] == [f"2025-{k:02d}" for k in range(1, 13)]
    assert r["monthly"][0]["annual_pred"] == 0.4 and r["monthly"][0]["monthly_pred"] == 0.5


def test_factor_evidence_pairs(env):
    fe = _build(env)["factor_evidence"]
    assert fe["gu_open_ctr"]["pair"] == "g5g-g5" and fe["gu_open_ctr"]["improved"] == 2
    assert fe["rain_3h_mm"]["pair"] == "r-g0" and "improved" not in fe["rain_3h_mm"]


def test_missing_posthoc_raises(env):
    res, sys_cfg, stages, freeze, post = env
    with pytest.raises(FileNotFoundError):
        mms.build_summary(res, sys_cfg, stages, freeze, post.with_name("none.csv"))


def test_empty_filter_raises(env):
    res, sys_cfg, stages, freeze, post = env
    _write(_posthoc().assign(family="lr"), post)
    with pytest.raises(ValueError):
        mms.build_summary(res, sys_cfg, stages, freeze, post)


def test_brier_mismatch_asserts(env):
    res, *rest = env
    _write(_final(brier_g5g=0.2001), res / "final_metrics.csv")
    with pytest.raises(AssertionError):
        mms.build_summary(res, *rest)
