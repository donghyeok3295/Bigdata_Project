from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.models import eval_conditions as ec

CFG = yaml.safe_load(Path("configs/eval_conditions.yaml").read_text("utf-8"))
WCFG = {"winter_interval_h": 3, "publish_delay_min": 60}


def synth(n_days: int = 40, per_day: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = np.repeat(pd.date_range("2024-02-01", periods=n_days), per_day)
    n = len(days)
    hour = rng.integers(0, 24, n)
    ts = pd.to_datetime(days) + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(30, unit="m")
    df = pd.DataFrame(
        {
            "date": days.astype(str),
            "dclr_ts": ts.astype(str),
            "hour": hour,
            "dow": ts.dayofweek.astype("int8"),
            "is_holiday": 0,
            "rain_3h_mm": rng.choice([0.0, 5.0, 10.0, 20.0, np.nan], n),
            "cong_idx": rng.uniform(0.6, 1.1, n),
            "open_dspt_at_t": rng.integers(0, 3, n).astype(float),
            "out_of_jur": rng.choice([0.0, 1.0, np.nan], n),
            "dist_km": rng.choice([0, 1, 2, 3, 4, 5, 6, 7, np.nan], n),
            "route_missing": rng.integers(0, 2, n),
            "center_id": rng.choice(["a", "b", "z"], n),
        }
    )
    df["y_late"] = rng.integers(0, 2, n)
    return df


def test_subgroup_masks_match_definitions():
    df = ec.add_derived(synth(), {"a", "b"}, None, WCFG)
    m = ec.subgroup_masks(df, CFG["subgroups"])
    assert m["all"].all()
    assert (df.loc[m["rain_ge10"], "rain_3h_mm"] >= 10).all()
    assert m["rain_ge10"].sum() == (df["rain_3h_mm"] >= 10).sum()
    rush = df["is_weekday"].eq(1) & df["hour"].isin([7, 8, 9, 17, 18, 19])
    assert np.array_equal(m["weekday_rush"], rush.to_numpy())
    assert not (m["weekday_rush"] & df["hour"].eq(10).to_numpy()).any()
    assert np.array_equal(m["cong_lt_0.8"], (df["cong_idx"] < 0.8).to_numpy())
    assert (df.loc[m["dist_0_1km"], "dist_km"] <= 1).all()
    assert df.loc[m["dist_4_6km"], "dist_km"].between(4, 6).all()
    assert not (m["dist_4_6km"] & df["dist_km"].isna().to_numpy()).any()  # 결측은 제외
    assert not (m["out_of_jur"] & df["out_of_jur"].isna().to_numpy()).any()
    assert not (m["seen_center"] & m["unseen_center"]).any()
    assert (m["seen_center"] | m["unseen_center"]).all()
    assert not m["snow"].any()  # 적설 자료 없음 -> 집단이 비어 있다


def test_weekday_excludes_holiday_and_weekend():
    df = synth(10, 5)
    df.loc[:, "is_holiday"] = 1
    out = ec.add_derived(df, set(), None, WCFG)
    assert out["is_weekday"].sum() == 0


def test_snow_flag_uses_published_block():
    df = pd.DataFrame({"dclr_ts": ["2024-01-10 12:30:00", "2024-01-10 12:10:00"]})
    ts = pd.date_range("2024-01-10", periods=24, freq="h")
    snow = np.zeros(24)
    snow[9] = 1.0  # 09시
    snow[12] = 5.0  # 12시 블록은 12:30 신고에는 아직 공개되지 않는다
    out = ec.add_snow_flag(df, pd.DataFrame({"ts": ts, "snow_cm": snow}), WCFG)
    # 12:30 - 60분 = 11:30 -> 09시 블록, 12:10 -> 11:10 -> 09시 블록
    assert out["snow_flag"].tolist() == [1.0, 1.0]
    out2 = ec.add_snow_flag(df, pd.DataFrame({"ts": ts[12:], "snow_cm": snow[12:]}), WCFG)
    assert out2["snow_flag"].isna().all()  # 자료 없음은 NaN


def test_evaluate_groups_day_block_bootstrap_and_small_note():
    df = ec.add_derived(synth(), {"a", "b"}, None, WCFG)
    rng = np.random.default_rng(1)
    y = df["y_late"].to_numpy()
    good = np.clip(0.5 + (y - 0.5) * 0.3 + rng.normal(0, 0.05, len(y)), 0.01, 0.99)
    flat = np.full(len(y), 0.5)
    preds = {"g6": good, "g5g": flat}
    masks = ec.subgroup_masks(df, CFG["subgroups"])
    out = ec.evaluate_groups(
        df, preds, masks, [("g6", "g5g")], {"family": "lr"}, CFG["small_sample"], 200, 42
    )
    allrows = out[(out["subgroup"] == "all") & (out["ref"] == "g5g")]
    assert set(allrows["metric"]) == {"brier", "log_loss"}
    r = allrows[allrows["metric"] == "brier"].iloc[0]
    assert r["n_blocks"] == df["date"].nunique() == 40
    assert r["delta"] < 0 and r["ci_hi"] < 0 and r["ci_lo"] <= r["delta"] <= r["ci_hi"]
    assert r["n_boot"] == 200 and r["seed"] == 42
    auc = out[(out["metric"] == "auc") & (out["subgroup"] == "all")]
    assert (auc["note"].str.contains(ec.NOTE_AUC)).all()
    # 블록이 30 미만인 집단은 표본 작음
    small = ec.evaluate_groups(
        df.iloc[:200], {m: p[:200] for m, p in preds.items()}, {"x": np.ones(200, bool)},
        [("g6", "g5g")], {}, CFG["small_sample"], 50, 42,
    )  # fmt: skip
    assert small["note"].str.contains(ec.NOTE_SMALL).all()


def test_same_seed_reproducible():
    df = ec.add_derived(synth(), {"a"}, None, WCFG)
    y = df["y_late"].to_numpy()
    preds = {"g6": np.clip(y * 0.2 + 0.4, 0, 1), "g5g": np.full(len(y), 0.5)}
    masks = {"all": np.ones(len(df), bool)}
    a = ec.evaluate_groups(df, preds, masks, [("g6", "g5g")], {}, CFG["small_sample"], 100, 42)
    b = ec.evaluate_groups(df, preds, masks, [("g6", "g5g")], {}, CFG["small_sample"], 100, 42)
    pd.testing.assert_frame_equal(a, b)


def test_final_conditions_refuses_when_stage_done(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("완료된 단계에서 test를 읽었다")

    monkeypatch.setattr(ec, "load_aligned_predictions", boom)
    monkeypatch.setattr(ec.pd, "read_parquet", boom)
    data_cfg = {"paths": {"results": str(tmp_path)}}
    (tmp_path / "final_stage_conditions_done.json").write_text("{}", "utf-8")
    with pytest.raises(RuntimeError, match="이미 끝났다"):
        ec.run_final_conditions(tmp_path / "o.csv", CFG, data_cfg, {"families": {}}, {}, {})
    assert not (tmp_path / "o.csv").exists()


def test_cli_final_is_blocked(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["eval_conditions", "--final"])
    monkeypatch.setattr(ec, "run_final_conditions", lambda *a, **k: pytest.fail("test가 열렸다"))
    with pytest.raises(SystemExit) as e:
        ec.main()
    assert e.value.code == 2


def test_run_conditions_has_no_test_path():
    import inspect

    src = inspect.getsource(ec.run_conditions)
    assert '"calib", "crossfit"' in src and "test" not in src.replace("시험", "")


def test_csv_name():
    assert ec.csv_name("2024-02-01") == "conditions_calib2_12.csv"
    assert ec.csv_name(None) == "conditions_calib1_12.csv"
