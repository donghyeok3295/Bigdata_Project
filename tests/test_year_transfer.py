import numpy as np
import pandas as pd
import pytest

from src.analysis.year_transfer import (
    brier_ci,
    check_years,
    drop_features,
    filter_year_start,
    level_adjust,
    paired_brier_diff_ci,
    recalibrate_on,
    split_dates,
    split_year_frame,
)
from src.models.calibrate import apply_calibrator, fit_calibrators
from src.models.metrics import block_bootstrap, brier, calibration_slope_intercept
from src.models.train import TARGET, build_lr, lr_frame

FRAC = {"train": 0.8, "valid": 0.1, "test": 0.1}


def logit(x: np.ndarray) -> np.ndarray:
    return np.log(x / (1 - x))


def make_frame(n_days: int = 200, per_day: int = 5) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=n_days).repeat(per_day)
    return pd.DataFrame({"date": dates, "v": np.arange(len(dates))})


def test_split_no_date_overlap_and_ratio() -> None:
    parts = split_year_frame(make_frame(), FRAC, 42)
    sets = {k: set(v["date"]) for k, v in parts.items()}
    assert not (sets["train"] & sets["valid"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["valid"] & sets["test"])
    assert sum(len(v) for v in parts.values()) == 1000
    assert (len(sets["train"]), len(sets["valid"]), len(sets["test"])) == (160, 20, 20)


def test_split_is_reproducible_and_seed_dependent() -> None:
    d = make_frame()["date"]
    a, b = split_dates(d, FRAC, 42), split_dates(d, FRAC, 42)
    assert all((a[k] == b[k]).all() for k in a)
    assert not (split_dates(d, FRAC, 7)["test"] == a["test"]).all()


def test_check_years_rejects_test_year() -> None:
    check_years([2019, 2024], [2025])
    with pytest.raises(ValueError):
        check_years([2024, 2025], [2025])


def test_level_adjust_only_shifts_intercept() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.1, 0.9, 5000)
    y = (rng.uniform(size=5000) < np.clip(p + 0.15, 0, 1)).astype(float)
    q = level_adjust(y, p)
    assert abs(q.mean() - y.mean()) < 1e-3
    shift = logit(q) - logit(p)
    assert np.allclose(shift, shift[0])
    assert brier(y, q) < brier(y, p)
    assert calibration_slope_intercept(y, q)[0] == pytest.approx(
        calibration_slope_intercept(y, p)[0], abs=1e-3
    )


def test_brier_ci_matches_block_bootstrap() -> None:
    rng = np.random.default_rng(1)
    dates = np.repeat(np.arange(40), 25)
    p = rng.uniform(size=len(dates))
    y = (rng.uniform(size=len(dates)) < p).astype(float)
    ref = block_bootstrap(y, p, dates, brier, 200, 42)
    lo, hi = brier_ci(y, p, dates, 200, 0.95, 42)
    assert lo == pytest.approx(np.quantile(ref, 0.025))
    assert hi == pytest.approx(np.quantile(ref, 0.975))


def test_drop_features_removes_excluded_column() -> None:
    spec = {"numeric": ["a", "cong_idx", "cong_missing"], "categorical": ["sgg"]}
    out = drop_features(spec, ["cong_missing"])
    assert out == {"numeric": ["a", "cong_idx"], "categorical": ["sgg"]}


def test_filter_year_start_only_affects_given_year() -> None:
    dates = pd.to_datetime(["2023-01-05", "2024-01-31", "2024-02-01", "2024-12-31"])
    df = pd.DataFrame({"date": dates, "year": [2023, 2024, 2024, 2024]})
    out = filter_year_start(df, {2024: "2024-02-01"})
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2023-01-05", "2024-02-01", "2024-12-31"]


def make_xy(n: int, shift: float, seed: int, start: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(x + shift)))).astype(float)
    dates = pd.date_range(start, periods=n // 5 + 1).repeat(5)[:n]
    return pd.DataFrame({"x": x, TARGET: y, "date": dates})


def test_recalibrate_uses_target_valid_only_and_applies_to_target_test() -> None:
    spec = {"numeric": ["x"], "categorical": []}
    train_y = make_xy(4000, 0.0, 0, "2019-01-01")
    model = build_lr(spec, 1.0, 42).fit(lr_frame(train_y, spec, {}), train_y[TARGET])
    valid_z = make_xy(2000, 1.0, 1, "2021-01-01")
    test_z = make_xy(1000, 1.0, 2, "2021-09-01")
    p = recalibrate_on(model, spec, {}, valid_z, test_z)
    cal = fit_calibrators(
        model.predict_proba(lr_frame(valid_z, spec, {}))[:, 1], valid_z[TARGET].to_numpy()
    )
    ref = apply_calibrator(cal, model.predict_proba(lr_frame(test_z, spec, {}))[:, 1])
    assert len(p) == len(test_z)
    assert np.allclose(p, ref)
    flipped = test_z.assign(**{TARGET: 1 - test_z[TARGET]})
    assert np.allclose(recalibrate_on(model, spec, {}, valid_z, flipped), p)
    assert abs(p.mean() - valid_z[TARGET].mean()) < 0.03


def test_paired_ci_uses_same_dates_for_both_models() -> None:
    rng = np.random.default_rng(3)
    dates = np.repeat(np.arange(40), 25)
    p_b = rng.uniform(0.2, 0.8, len(dates))
    y = (rng.uniform(size=len(dates)) < p_b).astype(float)
    p_a = np.clip(p_b + 0.1, 0.01, 0.99)
    lo, hi = paired_brier_diff_ci(y, p_a, p_b, dates, 300, 0.95, 42)
    ref = block_bootstrap(y, p_a, dates, brier, 300, 42) - block_bootstrap(
        y, p_b, dates, brier, 300, 42
    )
    assert lo == pytest.approx(np.quantile(ref, 0.025))
    assert hi == pytest.approx(np.quantile(ref, 0.975))
    same = paired_brier_diff_ci(y, p_b, p_b, dates, 100, 0.95, 42)
    assert same == (0.0, 0.0)


def test_share_reduced_formula_and_missing() -> None:
    from src.analysis.year_transfer import share_reduced

    assert share_reduced(0.002, 0.008) == pytest.approx(0.75)
    assert share_reduced(0.008, 0.008) == pytest.approx(0.0)
    assert np.isnan(share_reduced(0.002, 0.0))
    assert np.isnan(share_reduced(0.002, -0.001))


def test_recal_vs_diag_row_has_raw_columns() -> None:
    from src.analysis.year_transfer import recal_vs_diag_row

    rng = np.random.default_rng(5)
    dates = np.repeat(np.arange(30), 20)
    p_diag = rng.uniform(0.2, 0.8, len(dates))
    y = (rng.uniform(size=len(dates)) < p_diag).astype(float)
    p_raw = np.clip(p_diag + 0.1, 0.01, 0.99)
    p_rec = np.clip(p_diag + 0.02, 0.01, 0.99)
    cfg = {"n_boot": 50, "ci_level": 0.95, "seed": 42}
    row = recal_vs_diag_row(y, p_rec, p_diag, dates, cfg, p_raw)
    assert row["brier_raw_same_test"] == pytest.approx(np.mean((y - p_raw) ** 2))
    assert row["d_brier_raw"] == pytest.approx(row["brier_raw_same_test"] - row["brier_diag"])
    assert row["share_reduced"] == pytest.approx(1 - row["d_brier"] / row["d_brier_raw"])
