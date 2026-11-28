import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.models import calibrate as cal_mod
from src.models import compare_stages as cs
from src.models import dup_report, freeze, make_test, run_stages
from src.models import evaluate as ev
from src.models import final_guard as fg
from src.models.dynamic_features import add_dynamic_features
from src.models.features import load_yaml
from src.models.splits import build_splits, load_split
from src.models.train import assert_no_weights, build_lr, lr_frame, search_signature
from src.stream.export_events import check_end_exclusive
from tests.test_stage_experiment import DATA, STAGES, TUNE, cfg, v2_synth

FEAT = load_yaml("configs/features.yaml")


def fake_run(root: Path, name: str, splits_dir: str, tune: dict, model: str = "g0") -> Path:
    run = root / name
    run.mkdir(parents=True)
    params = {"splits_dir": splits_dir, "search": search_signature(cfg(model), tune)}
    (run / "params.json").write_text(json.dumps(params), "utf-8")
    return run


# 지적 1: 시행 횟수·시드·탐색 공간·분할이 다른 run은 비교 불가
def test_search_signature_changes_with_trials_space_and_seed():
    base = search_signature(cfg("g0"), TUNE)
    assert base["n_trials"] == 20 and base["seed"] == 42
    assert search_signature(cfg("g4"), TUNE) == base
    assert (
        search_signature(cfg("g5"), TUNE) == base
    )  # 탐색 서명은 탐색 공간만 해시: G5 추가로 안 바뀐다
    assert search_signature(cfg("lr_g5"), TUNE) == search_signature(cfg("lr_g4"), TUNE)
    assert search_signature(cfg("g0"), {**TUNE, "n_trials": 5}) != base
    assert search_signature(cfg("g0"), {**TUNE, "seed": 1}) != base
    space = {**TUNE["lgb_space"], "num_leaves": {"type": "int", "low": 15, "high": 300}}
    assert search_signature(cfg("g0"), {**TUNE, "lgb_space": space}) != base
    lr = search_signature(cfg("lr"), TUNE)
    assert lr["n_trials"] == 8 and lr == search_signature(cfg("lr_g4"), TUNE)
    wide = {**TUNE, "lr_c_grid": {**TUNE["lr_c_grid"], "high": 100.0}}
    assert search_signature(cfg("lr"), wide) != lr


def test_check_run_compat_rejects_mismatches(tmp_path):
    a = fake_run(tmp_path, "a", "data/splits_v2/x", TUNE)
    b = fake_run(tmp_path, "b", "data/splits_v2/x", TUNE, "r")
    cs.check_run_compat({"g0": a, "r": b}, "data/splits_v2/x/")
    short = fake_run(tmp_path, "c", "data/splits_v2/x", {**TUNE, "n_trials": 2})
    with pytest.raises(ValueError, match="탐색 설정"):
        cs.check_run_compat({"g0": a, "r": short}, "data/splits_v2/x")
    other = fake_run(tmp_path, "d", "data/splits/v1", TUNE)
    with pytest.raises(ValueError, match="분할"):
        cs.check_run_compat({"g0": a, "r": other}, "data/splits_v2/x")
    old = tmp_path / "old"
    old.mkdir()
    (old / "params.json").write_text(json.dumps({"n_trials": 20}), "utf-8")
    with pytest.raises(ValueError, match="구버전"):
        cs.check_run_compat({"g0": old}, "data/splits_v2/x")


def test_n_trials_override_refused_on_main_set(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_stages", "--n-trials", "2"])
    with pytest.raises(SystemExit):
        run_stages.main()


def test_repro_check_compares_to_midterm_value(tmp_path):
    run = tmp_path / "g0"
    run.mkdir()
    ref = STAGES["repro"]["valid_log_loss"]
    info = {"runs": {"g0": {"plus": str(run)}}}
    (run / "params.json").write_text(
        json.dumps({"best_valid_log_loss": ref + 5e-5, "search": {"n_trials": 20}}), "utf-8"
    )
    assert run_stages.check_repro(info, STAGES)["ok"] is True
    (run / "params.json").write_text(
        json.dumps({"best_valid_log_loss": ref + 1e-2, "search": {"n_trials": 20}}), "utf-8"
    )
    assert run_stages.check_repro(info, STAGES)["ok"] is False
    (run / "params.json").write_text(
        json.dumps({"best_valid_log_loss": ref + 1e-2, "search": {"n_trials": 2}}), "utf-8"
    )
    assert run_stages.check_repro(info, STAGES) == {}
    assert run_stages.check_repro({"runs": {}}, STAGES) == {}


# 지적 3: LR 결측 대체는 학습 구간 통계만 쓴다
def test_lr_median_imputer_uses_train_only():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "y_late": [0, 1, 0, 1]})
    valid = pd.DataFrame({"a": [100.0, 200.0, np.nan, 300.0], "y_late": [0, 1, 0, 1]})
    spec = {"numeric": ["a"], "categorical": []}
    model = build_lr(spec, 1.0, 42).fit(lr_frame(train, spec, {}), train["y_late"])
    imp = model.named_steps["prep"].named_transformers_["num"].named_steps["imp"]
    assert imp.statistics_[0] == 2.0
    assert model.predict_proba(lr_frame(valid, spec, {})).shape == (4, 2)


# 지적 4: 가중치 키 금지
def test_weight_keys_forbidden_in_all_configs():
    assert_no_weights(TUNE)
    for fam in STAGES["families"].values():
        for name in fam.values():
            assert_no_weights(cfg(name))
    for name in ("simple", "b0"):
        assert_no_weights(cfg(name))
    with pytest.raises(ValueError):
        assert_no_weights({"lgb_fixed": {"scale_pos_weight": 3}})


# 지적 5: 시험 구간 보호 (동결 태그 + final-eval + 매니페스트 + 완료 표시)
def synth_data_cfg(tmp_path: Path) -> dict:
    for n in ("speed_norm.parquet", "speed_hist.parquet", "weather.parquet", "events.parquet"):
        (tmp_path / n).write_bytes(n.encode())
    return {
        **DATA,
        "ref": {
            **DATA["ref"],
            "speed_norm": str(tmp_path / "speed_norm.parquet"),
            "speed_hist": str(tmp_path / "speed_hist.parquet"),
        },
        "weather": {**DATA["weather"], "out": str(tmp_path / "weather.parquet")},
        "features_v2": {**DATA["features_v2"], "events": str(tmp_path / "events.parquet")},
        "models_dir": str(tmp_path / "models"),
        "paths": {
            **DATA["paths"],
            "work": str(tmp_path / "work"),
            "results": str(tmp_path / "results"),
        },
        "final": {
            **DATA["final"],
            "manifest": str(tmp_path / "freeze_v1.yaml"),
            "route_seal": None,  # 합성 입력에는 경로 피처 파일이 없다(봉인 대상은 test_route_models에서 따로 본다)
        },
    }


@pytest.fixture
def frozen(synth_base, tmp_path, monkeypatch):
    """합성 v2 분할에서 g0·r D±를 짧게 학습하고 동결 매니페스트를 쓴 상태."""
    splits = str(tmp_path / "splits_v2")
    build_splits(v2_synth(synth_base), DATA["split_years"], splits)
    variant = {
        "train_years": [2019, 2022],
        "calib_months": [1, 12],
        "cohort": "center",
        "name": "smoke",
        "feature_set": "v2",
    }
    (tmp_path / "splits_v2" / "variant.json").write_text(json.dumps(variant), "utf-8")
    data_cfg = synth_data_cfg(tmp_path)
    tune = {**TUNE, "n_trials": 2}
    run_stages.run_stages("both", splits, ["g0", "r"], "smoke", data_cfg, tune, "t1", "smoke")
    runs_file = run_stages.stage_runs_path(data_cfg, STAGES, splits, "smoke")
    expected = {"g0": ["plus", "minus"], "r": ["plus", "minus"]}
    manifest = freeze.build_manifest(runs_file, data_cfg, STAGES, tune, expected)
    mpath = Path(data_cfg["final"]["manifest"])
    mpath.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), "utf-8")
    monkeypatch.setattr(fg, "tag_exists", lambda tag: True)
    monkeypatch.setattr(fg, "tagged_text", lambda tag, path: mpath.read_text("utf-8"))
    return data_cfg, mpath, manifest, runs_file, tune


def test_freeze_manifest_contents(frozen):
    data_cfg, _, manifest, _, _ = frozen
    assert (
        manifest["service_model"] == {"model": "lr_g6", "dist": "plus"} == STAGES["service_model"]
    )
    assert "g5" in freeze.expected_runs(STAGES)
    assert manifest["feature_set"] == "v2"
    assert set(manifest["data_sha256"]) == {
        "train", "valid", "calib", "speed_norm", "speed_hist", "weather", "events",
        "holidays", "data_yaml", "tuning_yaml", "features_yaml", "stages_yaml",
        "eval_conditions_yaml",
    }  # fmt: skip
    assert manifest["calibration"] == {
        "fit_from": TUNE["calibration"]["fit_from"],
        "clip_eps": TUNE["calibration"]["clip_eps"],
    }
    assert set(manifest["calib_n"]) == set(manifest["artifact_sha256"])
    assert all({"n", "fit_from"} == set(v) and v["n"] > 0 for v in manifest["calib_n"].values())
    assert all({"features", "threshold"} <= set(v) for v in manifest["artifact_sha256"].values())
    assert set(manifest["code"]) == {"git_head", "git_dirty", "code_sha256"}
    assert manifest["bootstrap"]["n_boot"] == 1000 and manifest["bootstrap"]["seed"] == 42
    assert len(manifest["artifact_sha256"]) == 4
    assert fg.verify_manifest(manifest, data_cfg) == []


def test_freeze_requires_all_expected_runs(frozen):
    data_cfg, _, _, runs_file, tune = frozen
    with pytest.raises(ValueError, match="run이 없다"):
        freeze.build_manifest(runs_file, data_cfg, STAGES, tune)


def test_ready_for_final_passes_then_blocks(frozen, monkeypatch):
    data_cfg, mpath, _, _, _ = frozen
    assert fg.check_ready_for_final(data_cfg)["service_model"]["model"] == "lr_g6"
    monkeypatch.setattr(fg, "tag_exists", lambda tag: False)
    with pytest.raises(RuntimeError, match="태그"):
        fg.check_ready_for_final(data_cfg)
    monkeypatch.setattr(fg, "tag_exists", lambda tag: True)
    monkeypatch.setattr(fg, "tagged_text", lambda tag, path: "다른 내용")
    with pytest.raises(RuntimeError, match="커밋된"):
        fg.check_ready_for_final(data_cfg)
    monkeypatch.setattr(fg, "tagged_text", lambda tag, path: mpath.read_text("utf-8"))
    Path(data_cfg["ref"]["speed_norm"]).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="바뀌었다"):
        fg.check_ready_for_final(data_cfg)


def test_model_file_change_after_freeze_is_detected(frozen):
    data_cfg, _, manifest, _, _ = frozen
    run = Path(next(iter(manifest["artifact_sha256"])))
    (run / "calibrator.pkl").write_bytes(b"x")
    assert any("해시" in m for m in fg.verify_manifest(manifest, data_cfg))


def test_done_marker_blocks_second_run(frozen):
    data_cfg, _, _, _, _ = frozen
    fg.mark_final_done(data_cfg, {"note": "t"})
    with pytest.raises(RuntimeError, match="한 번만"):
        fg.check_ready_for_final(data_cfg)
    with pytest.raises(RuntimeError):
        make_test.make_test(data_cfg, FEAT)
    with pytest.raises(RuntimeError):
        run_stages.run_final_eval(data_cfg, TUNE)
    with pytest.raises(RuntimeError):
        fg.mark_final_done(data_cfg, {})


def test_make_test_refuses_without_tag(frozen, monkeypatch):
    data_cfg, _, _, _, _ = frozen
    monkeypatch.setattr(fg, "tag_exists", lambda tag: False)
    with pytest.raises(RuntimeError, match="태그"):
        make_test.make_test(data_cfg, FEAT)


def test_make_test_refuses_hash_mismatch(frozen):
    data_cfg, _, _, _, _ = frozen
    Path(data_cfg["weather"]["out"]).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="바뀌었다"):
        make_test.make_test(data_cfg, FEAT)


def test_make_test_refuses_existing_test_parquet(frozen):
    data_cfg, _, manifest, _, _ = frozen
    (Path(manifest["splits_dir"]) / "test.parquet").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="이미 있다"):
        make_test.make_test(data_cfg, FEAT)


def test_final_compare_needs_final_flag_and_everything_at_once(frozen):
    data_cfg, mpath, _, _, tune = frozen
    both = ["lgb", "lr"]
    with pytest.raises(ValueError, match="--final-eval"):
        cs.run_compare(mpath, "both", "test", "calibrated", both, data_cfg, tune, STAGES)
    with pytest.raises(ValueError, match="한 번뿐"):
        cs.run_compare(mpath, "plus", "test", "calibrated", ["lgb"], data_cfg, tune, STAGES, True)
    with pytest.raises(ValueError, match="--final-eval"):
        cs.run_compare(mpath, "both", "calib", "crossfit", both, data_cfg, tune, STAGES, True)


def test_dynamic_features_year_guards():
    base = pd.DataFrame({"year": [2024, 2025], "call_id": ["a", "b"]})
    with pytest.raises(ValueError, match="시험 구간"):
        add_dynamic_features(base, {}, DATA, FEAT)
    with pytest.raises(ValueError, match="이전 행"):
        add_dynamic_features(base, {}, DATA, FEAT, final_eval=True)


def test_export_events_guard_needs_confirm_flag():
    check_end_exclusive("2025-01-01", 2025)
    with pytest.raises(ValueError):
        check_end_exclusive("2026-01-01", 2025)
    check_end_exclusive("2026-01-01", 2025, confirm_freeze=True)
    server = load_yaml("configs/server/events_test.yaml")["export_events"]
    with pytest.raises(ValueError):
        check_end_exclusive(server["end_exclusive"], server["test_year"])


# 스모크: LR 계열과 기준 모델이 NaN 활동량이 있는 v2 분할에서 끝까지 돈다
def test_smoke_lr_and_baselines_with_nan_extras(synth_base, tmp_path):
    splits = str(tmp_path / "s")
    build_splits(v2_synth(synth_base), DATA["split_years"], splits)
    data_cfg = synth_data_cfg(tmp_path)
    runs = run_stages.run_stages(
        "both", splits, ["lr", "lr_g1", "simple", "b0"], "smoke", data_cfg, TUNE, "t2", "smoke"
    )
    assert set(runs["simple"]) == {"plus"} and set(runs["lr_g1"]) == {"plus", "minus"}
    for run in runs["lr_g1"].values():
        info = json.loads((Path(run) / "params.json").read_text("utf-8"))
        assert info["search"]["n_trials"] == 8 and len(info["c_curve"]) == 8
        assert "best_at_boundary" in info


# ---- D-023 ----
def test_weight_aliases_forbidden():
    for key in (
        "unbalance", "unbalanced_sets", "is_unbalance", "pos_bagging_fraction",
        "neg_bagging_fraction", "weight_column", "class_weight", "scale_pos_weight",
    ):  # fmt: skip
        with pytest.raises(ValueError):
            assert_no_weights({"lgb_fixed": {key: 1}})


def test_clip_eps_not_in_search_signature():
    assert TUNE["calibration"]["clip_eps"] == 0.001
    changed = {**TUNE, "calibration": {**TUNE["calibration"], "clip_eps": 0.01}}
    assert search_signature(cfg("g0"), changed) == search_signature(cfg("g0"), TUNE)


def test_apply_calibrator_clips_and_counts_extremes():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, 4000)
    y = (rng.random(4000) < p).astype(int)
    y[p < 0.1] = 0
    y[p > 0.9] = 1
    cal = cal_mod.fit_calibrators(p, y)
    raw = cal_mod.calibrate_raw(cal, p)
    n0, n1 = cal_mod.extreme_counts(raw)
    assert n0 > 0 and n1 > 0 and raw.min() == 0.0 and raw.max() == 1.0
    out = cal_mod.apply_calibrator(cal, p)
    assert out.min() == pytest.approx(0.001) and out.max() == pytest.approx(0.999)
    wide = cal_mod.apply_calibrator(cal, p, eps=0.05)
    assert wide.min() == pytest.approx(0.05) and wide.max() == pytest.approx(0.95)
    mid = cal_mod.apply_calibrator(cal, np.array([0.5]))
    assert 0.001 < mid[0] < 0.999
    assert cal_mod.extreme_counts(np.array([0.0, 0.001, 0.999, 1.0, 0.5])) == (1, 1)


def test_crossfit_clips_and_records_counts():
    rng = np.random.default_rng(1)
    n = 2000
    p = rng.uniform(0.01, 0.99, n)
    y = (p > 0.5).astype(int)
    dates = pd.Series(np.repeat(pd.date_range("2024-01-01", periods=100).strftime("%Y-%m-%d"), 20))
    cnt: dict = {}
    out = cal_mod.crossfit_calibrate(p, y, dates, 7, 2, counts=cnt)
    assert out.min() >= 0.001 and out.max() <= 0.999
    assert cnt["n_p0"] > 0 and cnt["n_p1"] > 0


def test_p_model_better_direction_for_all_three_metrics():
    rng = np.random.default_rng(3)
    n = 3000
    dates = pd.Series(np.repeat(pd.date_range("2024-01-01", periods=100).strftime("%Y-%m-%d"), 30))
    y = (rng.random(n) < 0.4).astype(int)
    good = np.clip(0.15 + 0.7 * y + rng.normal(0, 0.1, n), 0.01, 0.99)
    bad = np.clip(rng.uniform(0.2, 0.8, n), 0.01, 0.99)
    counts = cs.bootstrap_counts(100, 100, 42)
    table = cs.stage_delta_table(
        y, {"good": good, "bad": bad}, dates, [("good", "bad", "main"), ("bad", "good", "main")],
        "day", counts, {"dist": "plus", "split": "calib", "stage": "crossfit", "family": "lgb"},
    )  # fmt: skip
    assert "p_delta_lt0" not in table and "p_model_better" in table
    up = table[table["model"] == "good"]
    down = table[table["model"] == "bad"]
    assert len(up) == 3 and (up["p_model_better"] > 0.95).all()
    assert (down["p_model_better"] < 0.05).all()


def test_evaluate_final_eval_flag_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--run", "x", "--final-eval"])
    with pytest.raises(SystemExit):
        ev.main()


def test_run_final_eval_refuses_second_run(frozen, monkeypatch):
    data_cfg, _, _, _, _ = frozen
    fg.mark_stage_done(data_cfg, "evaluate", {})
    monkeypatch.setattr(run_stages, "evaluate_run", lambda *a, **k: pytest.fail("평가가 불렸다"))
    with pytest.raises(RuntimeError, match="이미 끝났다"):
        run_stages.run_final_eval(data_cfg, TUNE)
    with pytest.raises(RuntimeError):
        fg.mark_stage_done(data_cfg, "evaluate", {})


def test_new_hash_targets_and_code_hash_are_verified(frozen):
    data_cfg, _, manifest, _, _ = frozen
    assert fg.verify_manifest(manifest, data_cfg) == []
    tampered = {**manifest, "code": {**manifest["code"], "code_sha256": "0" * 64}}
    assert any("코드" in m for m in fg.verify_manifest(tampered, data_cfg))
    stale = {**manifest, "code": {**manifest["code"], "git_head": "0" * 40}}
    assert any("조상" in m for m in fg.verify_manifest(stale, data_cfg))
    no_code = {k: v for k, v in manifest.items() if k != "code"}
    assert fg.verify_manifest(no_code, data_cfg)
    Path(data_cfg["ref"]["speed_hist"]).write_bytes(b"changed")
    assert any("speed_hist" in m for m in fg.verify_manifest(manifest, data_cfg))


def test_make_test_source_range_asserts_and_zero_hours(tmp_path):
    ok = {
        "events": pd.DataFrame({"call_ts": ["2025-01-01 00:00:05", "2025-12-31 23:59:00"]}),
        "weather": pd.DataFrame({"ts": pd.to_datetime(["2025-01-01", "2025-06-01"])}),
        "speed_hist": pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]).date}),
    }
    make_test.check_test_sources(ok, 2025)
    for key, col, bad in (
        ("events", "call_ts", ["2024-12-31 23:59:59"]),
        ("weather", "ts", pd.to_datetime(["2026-01-01"])),
        ("speed_hist", "date", pd.to_datetime(["2024-12-31"]).date),
    ):
        broken = {**ok, key: pd.DataFrame({col: bad})}
        with pytest.raises(ValueError, match=key):
            make_test.check_test_sources(broken, 2025)
    hours = pd.date_range("2025-01-01", "2026-01-01", freq="h", inclusive="left")
    counts = pd.DataFrame({"hour": hours.strftime("%Y-%m-%d %H:%M:%S"), "n_rows": 5})
    counts.loc[[10, 11, 12, 500], "n_rows"] = 0
    path = tmp_path / "h.csv"
    counts.to_csv(path, index=False)
    gaps = make_test.zero_hour_gaps(path, 2025)
    assert gaps == [
        {"start": "2025-01-01 10:00:00", "end": "2025-01-01 13:00:00"},
        {"start": str(hours[500]), "end": str(hours[500] + pd.Timedelta(hours=1))},
    ]
    counts.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="정확히"):
        make_test.zero_hour_gaps(path, 2025)


def test_load_dynamic_sources_has_no_final_eval_switch():
    import inspect

    from src.models.dynamic_features import load_dynamic_sources

    assert "final_eval" not in inspect.signature(load_dynamic_sources).parameters


def test_recalibrate_does_not_train_and_rewrites_results(synth_base, tmp_path, monkeypatch):
    splits = str(tmp_path / "splits_v2")
    build_splits(v2_synth(synth_base), DATA["split_years"], splits)
    variant = {"train_years": [2019, 2022], "calib_months": [1, 12], "cohort": "center",
               "name": "smoke", "feature_set": "v2"}  # fmt: skip
    (tmp_path / "splits_v2" / "variant.json").write_text(json.dumps(variant), "utf-8")
    data_cfg = synth_data_cfg(tmp_path)
    tune = {**TUNE, "n_trials": 2}
    stages = {**STAGES, "bootstrap": {**STAGES["bootstrap"], "n_boot": 20}}
    run_stages.run_stages("both", splits, ["g0", "r"], "final", data_cfg, tune, "t9", "smoke")
    runs_file = run_stages.stage_runs_path(data_cfg, STAGES, splits, "smoke")
    results = Path(data_cfg["paths"]["results"])
    old_metrics = (results / "final_metrics.csv").read_text("utf-8")

    def no_train(*a, **k):
        pytest.fail("재학습·재보정이 호출됐다")

    monkeypatch.setattr(run_stages, "train_model", no_train)
    monkeypatch.setattr(run_stages, "calibrate_run", no_train)
    info = json.loads(runs_file.read_text("utf-8"))
    pkls = {r: (Path(r) / "calibrator.pkl").read_bytes() for d in info["runs"].values()
            for r in d.values()}  # fmt: skip
    metrics = run_stages.recalibrate(runs_file, data_cfg, tune, stages)
    assert all((Path(r) / "calibrator.pkl").read_bytes() == b for r, b in pkls.items())
    assert next(iter(results.glob("final_metrics.csv.bak_*"))).read_text("utf-8") == old_metrics
    new = pd.read_csv(results / "final_metrics.csv")
    assert not new.duplicated(["model", "dist", "split", "stage", "group"]).any()
    cf = new[(new["stage"] == "crossfit") & (new["group"] == "all")]
    assert cf["n_p0"].notna().all() and (cf[["n_p0", "n_p1"]] >= 0).all().all()
    assert new[new["stage"] == "raw"]["n_p0"].isna().all()
    assert len(metrics) == len(new)
    delta = pd.read_csv(results / "delta.csv")
    assert "p_model_better" in delta and not delta.duplicated(cs.DELTA_KEY).any()


def test_refit_calibrator_uses_fit_from_and_keeps_delta(synth_base, tmp_path):
    splits = str(tmp_path / "splits_v2")
    build_splits(v2_synth(synth_base), DATA["split_years"], splits)
    variant = {"train_years": [2019, 2022], "calib_months": [1, 12], "cohort": "center",
               "name": "smoke", "feature_set": "v2"}  # fmt: skip
    (tmp_path / "splits_v2" / "variant.json").write_text(json.dumps(variant), "utf-8")
    data_cfg = synth_data_cfg(tmp_path)
    full = {**TUNE, "n_trials": 2, "calibration": {**TUNE["calibration"], "fit_from": None}}
    stages = {**STAGES, "bootstrap": {**STAGES["bootstrap"], "n_boot": 20}}
    run_stages.run_stages("both", splits, ["g0", "r"], "final", data_cfg, full, "t10", "smoke")
    runs_file = run_stages.stage_runs_path(data_cfg, STAGES, splits, "smoke")
    results = Path(data_cfg["paths"]["results"])
    cs.run_compare(runs_file, "plus", "calib", "crossfit", ["lgb"], data_cfg, full, stages)
    delta_before = (results / "delta.csv").read_text("utf-8")
    run = Path(json.loads(runs_file.read_text("utf-8"))["runs"]["g0"]["plus"])
    n_full = json.loads((run / "threshold.json").read_text("utf-8"))["n"]
    tune = {**full, "calibration": {**full["calibration"], "fit_from": "2024-02-01"}}
    run_stages.recalibrate(runs_file, data_cfg, tune, stages, refit=True)
    info = json.loads((run / "threshold.json").read_text("utf-8"))
    calib = load_split("calib", splits)
    n_feb = int((pd.to_datetime(calib["date"]) >= "2024-02-01").sum())
    assert info["fit_from"] == "2024-02-01" and info["n"] == n_feb < n_full
    assert (results / "delta.csv").read_text("utf-8") == delta_before
    assert not list(results.glob("delta.csv.bak_*"))


def test_dup_report_counts_duplicate_groups_and_guards_test(monkeypatch, tmp_path):
    base = {"dclr_ts": "2024-01-01 10:00", "center_id": "A", "dist_km": 2.0, "resp_min": 7.5,
            "sgg": "가구", "date": "2024-01-01", "city_calls_60": 100, "open_dspt_at_t": 1}  # fmt: skip
    rows = [
        {**base, "call_id": "1"},
        {**base, "call_id": "2"},
        {**base, "call_id": "3", "dclr_ts": "2024-01-01 11:00"},
        {**base, "call_id": "4", "date": "2024-02-01", "dist_km": None, "city_calls_60": 50},
        {**base, "call_id": "5", "date": "2024-02-01", "dist_km": None, "city_calls_60": 70},
    ]
    rep = dup_report.monthly_dup_report(pd.DataFrame(rows)).set_index("ym")
    assert rep.loc["2024-01", "n_rows"] == 3
    assert rep.loc["2024-01", "dup_share"] == pytest.approx(2 / 3)
    assert rep.loc["2024-02", "dup_share"] == 1.0  # 결측 거리도 같은 키로 묶는다
    assert rep.loc["2024-02", "mean_city_calls_60"] == 60
    monkeypatch.setattr(dup_report, "freeze_tag_exists", lambda tag: False)
    with pytest.raises(RuntimeError, match="freeze"):
        dup_report.write_report("test", str(tmp_path), str(tmp_path), True, "freeze-v1")


def test_features_and_threshold_change_after_freeze_is_detected(frozen):
    data_cfg, _, manifest, _, _ = frozen
    run = Path(next(iter(manifest["artifact_sha256"])))
    (run / "threshold.json").write_text("{}", "utf-8")
    assert any("해시" in m for m in fg.verify_manifest(manifest, data_cfg))
    assert "features_yaml" in manifest["data_sha256"] and "stages_yaml" in manifest["data_sha256"]


def test_code_state_marks_untracked_code_files_dirty(monkeypatch, tmp_path):
    cfg_ = {"final": {"manifest": "m.yaml", "code_paths": [str(tmp_path)]}}
    (tmp_path / "a.py").write_text("x = 1", "utf-8")
    out = {"untracked": ""}

    def fake_git(*args):
        text = out["untracked"] if args[0] == "ls-files" else ""
        return type("R", (), {"stdout": text, "returncode": 0})()

    monkeypatch.setattr(fg, "_git", fake_git)
    assert fg.code_state(cfg_)["git_dirty"] is False
    out["untracked"] = "src/models/new.py"
    assert fg.code_state(cfg_)["git_dirty"] is True


# ---- 시험 단일 진입점 재개·완료 표시 순서 ----
@pytest.fixture
def final_stubs(frozen, monkeypatch):
    """run_final의 무거운 단계를 가짜로 바꾸되 실제 완료 표시 함수는 그대로 쓴다."""
    data_cfg, _, manifest, _, tune = frozen
    calls: list[str] = []
    state = {"compare_fails": 0, "dup_fails": 0}

    def fake_make_test(dc, fc):
        calls.append("make_test")
        (Path(manifest["splits_dir"]) / "test.parquet").write_bytes(b"x")
        fg.mark_stage_done(dc, "make_test")

    def fake_eval(dc, tc, results_tag="final"):
        calls.append("evaluate")
        fg.check_stage_open(dc, "evaluate")
        fg.mark_stage_done(dc, "evaluate")
        return 1

    def fake_compare(*a, **k):
        calls.append("compare")
        if state["compare_fails"]:
            state["compare_fails"] -= 1
            raise RuntimeError("compare 실패")
        fg.check_stage_open(a[5], "compare")
        fg.mark_stage_done(a[5], "compare")

    def fake_report(*a, **k):
        calls.append("dup")
        assert not fg.done_path(data_cfg).exists()
        if state["dup_fails"]:
            state["dup_fails"] -= 1
            raise RuntimeError("dup 실패")

    monkeypatch.setattr(run_stages, "make_test", fake_make_test)

    def fake_conditions(out_path, cfg, dc, sc, tc, mf):
        calls.append("conditions")
        fg.check_stage_open(dc, "conditions")
        if state["conditions_fails"]:
            state["conditions_fails"] -= 1
            raise RuntimeError("conditions 실패")
        fg.mark_stage_done(dc, "conditions")

    state["conditions_fails"] = 0
    monkeypatch.setattr(run_stages, "run_final_eval", fake_eval)
    monkeypatch.setattr(run_stages, "run_compare", fake_compare)
    monkeypatch.setattr(run_stages, "run_final_conditions", fake_conditions)
    monkeypatch.setattr(run_stages, "write_report", fake_report)
    return data_cfg, tune, calls, state


def test_run_final_resumes_after_compare_failure(final_stubs):
    data_cfg, tune, calls, state = final_stubs
    state["compare_fails"] = 1
    with pytest.raises(RuntimeError, match="compare 실패"):
        run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert fg.stage_done(data_cfg, "evaluate") and not fg.done_path(data_cfg).exists()
    calls.clear()
    run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert calls == ["compare", "conditions", "dup"]
    assert fg.done_path(data_cfg).exists()


def test_run_final_resumes_after_conditions_failure_and_skips_done(final_stubs):
    data_cfg, tune, calls, state = final_stubs
    state["conditions_fails"] = 1
    with pytest.raises(RuntimeError, match="conditions 실패"):
        run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert fg.stage_done(data_cfg, "compare") and not fg.stage_done(data_cfg, "conditions")
    calls.clear()
    run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert calls == ["conditions", "dup"]  # 재개: 앞 단계는 건너뛴다


def test_run_final_skips_conditions_when_already_done(final_stubs):
    data_cfg, tune, calls, state = final_stubs
    state["dup_fails"] = 1
    with pytest.raises(RuntimeError, match="dup 실패"):
        run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert fg.stage_done(data_cfg, "conditions")
    calls.clear()
    run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert calls == ["dup"]


def test_run_final_refuses_after_everything_done(final_stubs):
    data_cfg, tune, calls, _ = final_stubs
    run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert calls == ["make_test", "evaluate", "compare", "conditions", "dup"]
    calls.clear()
    with pytest.raises(RuntimeError, match="한 번만"):
        run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert calls == []


def test_final_done_is_marked_after_dup_report(final_stubs):
    data_cfg, tune, calls, state = final_stubs
    state["dup_fails"] = 1
    with pytest.raises(RuntimeError, match="dup 실패"):
        run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert fg.stage_done(data_cfg, "compare") and not fg.done_path(data_cfg).exists()
    calls.clear()
    run_stages.run_final(data_cfg, tune, FEAT, STAGES)
    assert calls == ["dup"] and fg.done_path(data_cfg).exists()


def test_dup_report_cli_refuses_test_split(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["dup_report", "--splits-dir", "x", "--split", "test", "--final-eval"]
    )
    monkeypatch.setattr(dup_report, "write_report", lambda *a, **k: pytest.fail("test가 열렸다"))
    with pytest.raises(SystemExit):
        dup_report.main()


def test_eval_conditions_yaml_change_blocks_final(frozen, monkeypatch, tmp_path):
    data_cfg, _, manifest, _, _ = frozen
    assert "eval_conditions_yaml" in manifest["data_sha256"]
    edited = tmp_path / "eval_conditions.yaml"
    edited.write_text(Path(fg.EVAL_CONDITIONS_YAML).read_text("utf-8") + "\n# 변경\n", "utf-8")
    monkeypatch.setattr(fg, "EVAL_CONDITIONS_YAML", str(edited))
    assert any(m.startswith("eval_conditions_yaml") for m in fg.verify_manifest(manifest, data_cfg))
    with pytest.raises(RuntimeError, match="eval_conditions_yaml"):
        fg.check_ready_for_final(data_cfg)


def test_run_final_writes_conditions_csv_once(frozen, monkeypatch, tmp_path):
    from src.models import eval_conditions as ec
    from tests.test_eval_conditions import synth

    data_cfg, _, _, _, tune = frozen
    weather = tmp_path / "weather_2025.parquet"
    pd.DataFrame({"ts": pd.date_range("2025-01-01", periods=5, freq="h")}).to_parquet(weather)
    data_cfg = {**data_cfg, "final": {**data_cfg["final"], "test_weather": str(weather)}}
    cond_cfg = yaml.safe_load(Path("configs/eval_conditions.yaml").read_text("utf-8"))
    cond_cfg["bootstrap"]["n_boot"] = 20
    stages = {"families": {"x": {"g0": "g0", "g5": "r", "g5g": "r", "g6": "r"}}}
    reads = []

    def fake_load(runs, splits_dir, split, stage, cal_cfg, final_eval, freeze_tag, *a):
        reads.append((split, stage, final_eval, freeze_tag))
        df = synth(40, 30)
        rng = np.random.default_rng(3)
        return df, {s: rng.uniform(0.2, 0.8, len(df)) for s in runs}

    for name in ("make_test", "run_final_eval", "run_compare", "write_report"):
        monkeypatch.setattr(run_stages, name, lambda *a, **k: None)
    monkeypatch.setattr(ec, "load_aligned_predictions", fake_load)
    monkeypatch.setattr(run_stages, "load_yaml", lambda p: cond_cfg)
    monkeypatch.setattr(run_stages, "stage_done", lambda dc, s: s != "conditions")

    run_stages.run_final(data_cfg, tune, FEAT, STAGES | stages)
    out = Path(data_cfg["paths"]["results"]) / "conditions" / "conditions_test.csv"
    table = pd.read_csv(out)
    assert reads == [("test", "calibrated", True, data_cfg["freeze_tag"])]
    assert set(table["split"]) == {"test"} and set(table["n_boot"]) == {20}
    snow = table[(table["subgroup"] == "snow") & (table["metric"] == "brier")]
    assert snow["n_rows"].eq(0).all() and snow["note"].str.contains(ec.NOTE_NODATA).all()
    assert (table.loc[table["subgroup"] == "all", "n_rows"] > 0).all()  # 다른 집단은 계산된다
    assert fg.stage_done(data_cfg, "conditions") and fg.done_path(data_cfg).exists()
    with pytest.raises(RuntimeError, match="한 번만"):
        run_stages.run_final(data_cfg, tune, FEAT, STAGES | stages)
    assert len(reads) == 1


def test_load_weather_without_snow_column_is_no_data(tmp_path):
    from src.models import eval_conditions as ec

    p = tmp_path / "w.parquet"
    pd.DataFrame({"ts": pd.date_range("2025-01-01", periods=3, freq="h")}).to_parquet(p)
    assert ec.load_weather(p) is None
    assert ec.load_weather(tmp_path / "none.parquet") is None
    pd.DataFrame(
        {"ts": pd.date_range("2025-01-01", periods=3, freq="h"), "snow_cm": 0.0}
    ).to_parquet(p)
    assert list(ec.load_weather(p).columns) == ["ts", "snow_cm"]
