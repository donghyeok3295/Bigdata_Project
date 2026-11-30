import numpy as np
import pandas as pd
import pytest

from src.analysis.rolling_origin import (
    brier_skill_score,
    check_windows,
    fit_predict,
    window_years,
)
from src.analysis.year_transfer import filter_year_start, split_year_frame
from src.models.train import TARGET

FIRST = 2019


@pytest.mark.parametrize(
    "t, expand, roll2, one",
    [
        (2021, [2019], None, [2019]),
        (2022, [2019, 2020], [2019, 2020], [2020]),
        (2023, [2019, 2020, 2021], [2020, 2021], [2021]),
        (2024, [2019, 2020, 2021, 2022], [2021, 2022], [2022]),
    ],
)
def test_window_years(t, expand, roll2, one) -> None:
    assert window_years(t, "expand", FIRST, 2) == expand
    assert window_years(t, "roll2", FIRST, 2) == roll2
    assert window_years(t, "one", FIRST, 2) == one


def test_windows_never_overlap_calib_or_test() -> None:
    for t in (2021, 2022, 2023, 2024):
        for w in ("expand", "roll2", "one"):
            years = window_years(t, w, FIRST, 2)
            if years is None:
                continue
            check_windows(t, years, [2025])
            assert max(years) <= t - 2


def test_check_windows_rejects_overlap_and_2025() -> None:
    with pytest.raises(ValueError):
        check_windows(2023, [2021, 2022], [2025])
    with pytest.raises(ValueError):
        check_windows(2025, [2022], [2025])
    with pytest.raises(ValueError):
        check_windows(2024, [2025], [2025])


def test_unknown_window_rejected() -> None:
    with pytest.raises(ValueError):
        window_years(2023, "x", FIRST, 2)


def test_filter_2024_starts_in_february() -> None:
    dates = pd.to_datetime(["2024-01-15", "2024-02-01", "2023-01-15"])
    df = pd.DataFrame({"date": dates, "year": [2024, 2024, 2023]})
    out = filter_year_start(df, {2024: "2024-02-01"})
    assert len(out) == 2
    assert pd.Timestamp("2024-01-15") not in set(out["date"])


def test_test10_split_matches_year_transfer_function() -> None:
    dates = pd.date_range("2022-01-01", periods=365).repeat(3)
    df = pd.DataFrame({"date": dates, "v": np.arange(len(dates))})
    frac = {"train": 0.8, "valid": 0.1, "test": 0.1}
    a = split_year_frame(df, frac, 42)["test"]
    b = split_year_frame(df.sample(frac=1, random_state=1), frac, 42)["test"]
    assert set(a["date"]) == set(b["date"])


def test_brier_skill_score() -> None:
    assert brier_skill_score(0.25, 0.5) == pytest.approx(0.0)
    assert brier_skill_score(0.0, 0.3) == pytest.approx(1.0)


def make(n: int, seed: int, start: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-x))).astype(float)
    dates = pd.date_range(start, periods=n // 5 + 1).repeat(5)[:n]
    return pd.DataFrame({"x": x, TARGET: y, "date": dates})


def test_fit_predict_returns_calibrated_and_raw_for_each_frame() -> None:
    spec = {"numeric": ["x"], "categorical": []}
    train, cal = make(3000, 0, "2019-01-01"), make(2000, 1, "2021-01-01")
    t1, t2 = make(500, 2, "2022-01-01"), make(300, 3, "2022-06-01")
    out = fit_predict(spec, 1.0, 42, train, cal, [t1, t2])
    assert [len(p) for p, _ in out] == [500, 300]
    assert all(((p >= 0) & (p <= 1)).all() for p, _ in out)
    assert abs(out[0][0].mean() - cal[TARGET].mean()) < 0.06
