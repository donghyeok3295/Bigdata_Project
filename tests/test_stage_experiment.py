import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import compare_stages as cs
from src.models import evaluate as ev
from src.models.features import load_yaml
from src.models.metrics import auc, block_bootstrap, brier, log_loss
from src.models.run_stages import run_stages
from src.models.splits import build_splits, train_categories
from src.models.train import (
    assert_no_weights,
    boundary_side,
    fit_lr,
    lr_frame,
    resolve_features,
)

DATA = load_yaml("configs/data.yaml")
FEAT = load_yaml("configs/features.yaml")
TUNE = load_yaml("configs/models/tuning.yaml")
STAGES = load_yaml("configs/models/stages.yaml")

EXTRA = {
    "g0": [],
    "r": ["rain_3h_mm"],
    "g1": ["rain_3h_mm", "city_calls_60"],
    "g2a": ["rain_3h_mm", "city_calls_60", "sgg_calls_60", "sgg_dspt_60"],
    "g2b": ["rain_3h_mm", "city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60"],
    "g3": ["rain_3h_mm", "city_calls_60", "cong_idx", "cong_missing"],
    "g4": [
        "rain_3h_mm",
        "city_calls_60",
        "sgg_calls_60",
        "sgg_dspt_60",
        "center_dspt_60",
        "cong_idx",
        "cong_missing",
    ],
    "g5": [
        "rain_3h_mm",
        "city_calls_60",
        "sgg_calls_60",
        "sgg_dspt_60",
        "center_dspt_60",
        "cong_idx",
        "cong_missing",
        "open_dspt_at_t",
    ],
    "g5g": [
        "rain_3h_mm",
        "city_calls_60",
        "sgg_calls_60",
        "sgg_dspt_60",
        "center_dspt_60",
        "cong_idx",
        "cong_missing",
        "open_dspt_at_t",
        "gu_open_ctr",
    ],
    "g6": [
        "rain_3h_mm",
        "city_calls_60",
        "sgg_calls_60",
        "sgg_dspt_60",
        "center_dspt_60",
        "cong_idx",
        "cong_missing",
        "open_dspt_at_t",
        "gu_open_ctr",
        "route_eta_min",
        "route_eta_spread",
        "route_missing",
    ],
}


def cfg(name):
    return load_yaml(f"configs/models/{name}.yaml")


# 6. 설정 체인
@pytest.mark.parametrize("family", ["lgb", "lr"])
def test_config_chain_adds_exactly_the_d014_features(family):
    names = STAGES["families"][family]
    assert list(names) == STAGES["order"]
    base = resolve_features(cfg("g0"), FEAT, "plus")
    for stage in STAGES["order"]:
        model_cfg = cfg(names[stage])
        assert_no_weights(model_cfg)
        plus = resolve_features(model_cfg, FEAT, "plus")
        minus = resolve_features(model_cfg, FEAT, "minus")
        added = [c for c in plus["numeric"] + plus["categorical"] if c not in
                 base["numeric"] + base["categorical"]]  # fmt: skip
        assert added == EXTRA[stage]
        assert set(plus["numeric"]) - set(minus["numeric"]) == {"dist_km"}
        assert plus["categorical"] == minus["categorical"]
        assert "rain_3h_missing" not in plus["numeric"]
    if family == "lr":
        assert {"hour", "dow", "month"} <= set(
            resolve_features(cfg("lr_g4"), FEAT, "plus")["categorical"]
        )


def test_stage_pairs_and_shared_settings():
    assert STAGES["compare"] == [
        ["r", "g0"],
        ["g1", "r"],
        ["g2a", "g1"],
        ["g2b", "g2a"],
        ["g3", "g1"],
        ["g4", "g2b"],
        ["g5", "g4"],
        ["g5g", "g5"],
        ["g6", "g5g"],
    ]
    assert STAGES["supplementary"] == [["g4", "g3"], ["g4", "g0"], ["g6", "g0"]]
    assert STAGES["bootstrap"] == {
        "n_boot": 1000, "seed": 42, "blocks": ["day", "week"], "week_days": 7
    }  # fmt: skip
    assert TUNE["lr_c_grid"] == {"low": 1e-5, "high": 10.0, "n": 8}
    assert TUNE["n_trials"] == 20 and TUNE["seed"] == 42
    skip = ("name", "extra_numeric", "dist_modes")  # G6는 D+ 전용이라 dist_modes만 다르다
    lgb_cfgs = [{k: v for k, v in cfg(n).items() if k not in skip}
                for n in STAGES["families"]["lgb"].values()]  # fmt: skip
    assert all(c == lgb_cfgs[0] for c in lgb_cfgs)
    for fam in STAGES["families"].values():
        for stage, name in fam.items():
            want = ["plus"] if stage == "g6" else ["plus", "minus"]
            assert cfg(name)["dist_modes"] == want


# 7. 부트스트랩
def test_paired_additive_matches_block_bootstrap_same_seed():
    rng = np.random.default_rng(1)
    n = 600
    dates = np.repeat(pd.date_range("2024-01-01", periods=60).strftime("%Y-%m-%d"), 10)
    y = (rng.random(n) < 0.3).astype(int)
    pa, pb = rng.uniform(0.05, 0.95, n), rng.uniform(0.05, 0.95, n)
    blocks = cs.block_ids(pd.Series(dates), "day")
    counts = cs.bootstrap_counts(int(blocks.max()) + 1, 50, 42)
    boot = cs.paired_additive(
        {"a": cs.row_losses(y, pa)["brier"], "b": cs.row_losses(y, pb)["log_loss"]}, blocks, counts
    )
    np.testing.assert_allclose(boot["a"], block_bootstrap(y, pa, dates, brier, 50, 42))
    np.testing.assert_allclose(boot["b"], block_bootstrap(y, pb, dates, log_loss, 50, 42))


def test_identical_models_have_zero_delta_and_auc_note():
    rng = np.random.default_rng(2)
    n = 400
    dates = pd.Series(np.repeat(pd.date_range("2024-01-01", periods=40).strftime("%Y-%m-%d"), 10))
    y = (rng.random(n) < 0.3).astype(int)
    p = rng.uniform(0.05, 0.95, n)
    counts = cs.bootstrap_counts(40, 30, 42)
    table = cs.stage_delta_table(
        y, {"a": p, "b": p.copy()}, dates, [("a", "b", "main")], "day", counts,
        {"dist": "plus", "split": "calib", "stage": "crossfit", "family": "lgb"},
    )  # fmt: skip
    assert (table["delta"] == 0).all()
    assert (table["ci_lo"] == 0).all() and (table["ci_hi"] == 0).all()
    assert table[table["metric"] == "auc"]["note"].iloc[0] == "해석 안 함"
    assert set(table["metric"]) == {"brier", "log_loss", "auc"}


def test_one_row_per_day_equals_row_bootstrap():
    rng = np.random.default_rng(3)
    n = 80
    dates = pd.Series(pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"))
    y = (rng.random(n) < 0.4).astype(int)
    p = rng.uniform(0.05, 0.95, n)
    blocks = cs.block_ids(dates, "day")
    counts = cs.bootstrap_counts(n, 20, 7)
    boot = cs.paired_additive({"m": cs.row_losses(y, p)["brier"]}, blocks, counts)["m"]
    gen = np.random.default_rng(7)
    expect = [np.mean((y[i] - p[i]) ** 2) for i in (gen.integers(0, n, n) for _ in range(20))]
    np.testing.assert_allclose(boot, expect)


def test_weighted_auc_equals_auc_of_resampled_rows_with_ties():
    rng = np.random.default_rng(4)
    n = 300
    dates = pd.Series(np.repeat(np.arange(30), 10))
    y = (rng.random(n) < 0.35).astype(int)
    p = np.round(rng.uniform(0, 1, n), 1)
    blocks = cs.block_ids(dates, "day")
    counts = cs.bootstrap_counts(30, 5, 42)
    for i in range(5):
        idx = np.repeat(np.arange(n), counts[i][blocks])
        assert cs.weighted_auc(y, p, counts[i][blocks]) == pytest.approx(auc(y[idx], p[idx]))
    assert cs.weighted_auc(y, p, np.ones(n)) == pytest.approx(auc(y, p))


def test_week_blocks_group_seven_days():
    dates = pd.Series(pd.date_range("2024-01-01", periods=21).strftime("%Y-%m-%d"))
    ids = cs.block_ids(dates, "week", 7)
    assert ids.max() == 2 and (np.bincount(ids) == 7).all()


# 8. 순서 불일치와 시험 구간 보호
def test_call_id_order_mismatch_raises(synth_base, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build_splits(synth_base, DATA["split_years"], str(a))
    build_splits(synth_base.sample(frac=1.0, random_state=0), DATA["split_years"], str(b))
    with pytest.raises(ValueError, match="call_id"):
        cs.load_aligned_predictions(
            {"x": tmp_path, "y": tmp_path}, {"x": str(a), "y": str(b)}, "calib", "raw",
            TUNE["calibration"],
        )  # fmt: skip


def test_test_split_requires_final_eval_and_freeze_tag(monkeypatch, tmp_path):
    runs = {"x": tmp_path}
    with pytest.raises(ValueError):
        cs.load_aligned_predictions(runs, str(tmp_path), "test", "calibrated", TUNE["calibration"])
    monkeypatch.setattr(cs, "freeze_tag_exists", lambda tag: False)
    with pytest.raises(RuntimeError):
        cs.load_aligned_predictions(
            runs, str(tmp_path), "test", "calibrated", TUNE["calibration"], True, "freeze-v1"
        )
    with pytest.raises(RuntimeError):
        cs.load_aligned_predictions(
            runs, str(tmp_path), "test", "calibrated", TUNE["calibration"], True, None
        )


# 10. LR 경계 판정
def test_boundary_side():
    assert boundary_side(0, 8) == "low"
    assert boundary_side(7, 8) == "high"
    assert boundary_side(3, 8) is None
    assert boundary_side(0, 1) is None


def test_fit_lr_reports_best_at_boundary_and_handles_nan_extras():
    rng = np.random.default_rng(5)
    n = 3000
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x": x,
            "act": np.where(rng.random(n) < 0.1, np.nan, rng.poisson(5, n).astype(float)),
            "y_late": (rng.random(n) < 1 / (1 + np.exp(-2 * x))).astype(int),
        }
    )
    train, valid = df.iloc[:2000], df.iloc[2000:]
    spec = {"numeric": ["x", "act"], "categorical": []}
    frame = lr_frame(train, spec, {})
    assert frame["act"].isna().sum() > 0
    tight = {"seed": 42, "lr_c_grid": {"low": 1e-8, "high": 1e-6, "n": 3}}
    _, info = fit_lr(spec, tight, train, valid, {})
    assert info["best_at_boundary"] is True and info["boundary_side"] == "high"
    assert len(info["c_curve"]) == 3 and info["C"] == pytest.approx(1e-6)
    wide = {"seed": 42, "lr_c_grid": {"low": 1e-8, "high": 1e2, "n": 6}}
    _, info = fit_lr(spec, wide, train, valid, {})
    assert info["best_at_boundary"] == (info["boundary_side"] is not None)
    assert len(info["trials"]) == 6
    assert train_categories(train, []) == {}


# 11. 스모크: 합성 v2 분할, g0·r, D±, run_stages → compare
def v2_synth(base: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    n = len(base)
    out = base.copy()
    rain = rng.exponential(1.0, n)
    out["rain_3h_mm"] = np.where(rng.random(n) < 0.03, np.nan, rain)
    out["rain_3h_missing"] = out["rain_3h_mm"].isna().astype("int8")
    for col in ("city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60"):
        out[col] = np.where(rng.random(n) < 0.02, np.nan, rng.poisson(5, n).astype(float))
    out["cong_idx"] = rng.uniform(0.6, 1.2, n)
    out["cong_missing"] = (rng.random(n) < 0.01).astype("int8")
    return out


def test_smoke_run_stages_then_compare(synth_base, tmp_path):
    t0 = time.time()
    splits = str(tmp_path / "splits_v2")
    build_splits(v2_synth(synth_base), DATA["split_years"], splits)
    (tmp_path / "splits_v2" / "variant.json").write_text(
        json.dumps({"train_years": [2019, 2022], "calib_months": [1, 12], "cohort": "center",
                    "name": "smoke", "feature_set": "v2"}), "utf-8")  # fmt: skip
    data_cfg = {
        **DATA,
        "models_dir": str(tmp_path / "models"),
        "paths": {**DATA["paths"], "work": str(tmp_path / "work"),
                  "results": str(tmp_path / "results")},
    }  # fmt: skip
    tune = {**TUNE, "n_trials": 2}
    runs = run_stages("both", splits, ["g0", "r"], "final", data_cfg, tune, "smoke1")
    assert set(runs) == {"g0", "r"} and set(runs["r"]) == {"plus", "minus"}
    for name in runs:
        for d, path in runs[name].items():
            feats = json.loads((Path(path) / "features.json").read_text("utf-8"))
            assert ("dist_km" in feats["numeric"]) == (d == "plus")
            assert ("rain_3h_mm" in feats["numeric"]) == (name == "r")
    runs_file = tmp_path / "work" / "stage_runs_v2_smoke_main.json"
    assert json.loads(runs_file.read_text("utf-8"))["splits_dir"] == splits
    assert (tmp_path / "results" / "final_metrics.csv").exists()
    assert (tmp_path / "results" / "calibration_final.csv").exists()
    assert not (tmp_path / "results" / "midterm_metrics.csv").exists()
    stages = {**STAGES, "bootstrap": {**STAGES["bootstrap"], "n_boot": 20}}
    table = cs.run_compare(runs_file, "both", "calib", "crossfit", ["lgb"], data_cfg, tune, stages)
    assert set(table["dist"]) == {"plus", "minus"} and set(table["block"]) == {"day", "week"}
    assert set(zip(table["model"], table["ref"], strict=True)) == {("r", "g0")}
    assert (table["n_boot"] == 20).all() and np.isfinite(table["delta"]).all()
    saved = pd.read_csv(tmp_path / "results" / "delta.csv")
    assert len(saved) == len(table) == 2 * 2 * 3
    cs.run_compare(runs_file, "plus", "calib", "crossfit", ["lgb"], data_cfg, tune, stages)
    assert len(pd.read_csv(tmp_path / "results" / "delta.csv")) == len(table)
    valid = cs.run_compare(runs_file, "plus", "valid", "raw", ["lgb"], data_cfg, tune, stages)
    assert valid["note"].str.contains("selection_set").all()
    with pytest.raises(ValueError, match="results-dir"):
        cs.run_compare(runs_file, "plus", "calib", "crossfit", ["lgb"], data_cfg, tune, stages,
                       calib_from="2024-02-01")  # fmt: skip
    sub = cs.run_compare(runs_file, "plus", "calib", "crossfit", ["lgb"], data_cfg, tune, stages,
                         delta_path=tmp_path / "c212" / "delta.csv", calib_from="2024-02-01")  # fmt: skip
    full_n = table.loc[table["dist"] == "plus", "n_rows"].iloc[0]
    assert 0 < sub["n_rows"].iloc[0] < full_n
    assert len(pd.read_csv(tmp_path / "results" / "delta.csv")) == len(table) + len(valid)
    with pytest.raises(ValueError, match="calib"):
        cs.load_aligned_predictions({}, splits, "valid", "raw", TUNE["calibration"],
                                    calib_from="2024-02-01")  # fmt: skip
    assert time.time() - t0 < 180


def test_result_paths_by_tag():
    mid = ev.result_paths(TUNE, "results", "midterm")
    fin = ev.result_paths(TUNE, "results", "final")
    assert mid[0].name == "midterm_metrics.csv" and mid[1].name == "calibration_midterm.csv"
    assert fin[0].name == "final_metrics.csv" and fin[1].name == "calibration_final.csv"
    with pytest.raises(ValueError):
        ev.result_paths(TUNE, "results", "x")
