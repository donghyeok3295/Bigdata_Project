import numpy as np
import pandas as pd
import pytest

from src.analysis import recal_frequency as rf
from src.analysis.year_transfer import paired_brier_diff_ci


def _months():
    return ["2023-10", "2023-11", "2023-12", "2024-02", "2024-03", "2024-04"]


def test_window_skips_2024_01_and_fills_earlier():
    avail = _months()
    assert rf.window_months(avail, "2024-02", 3) == ["2023-10", "2023-11", "2023-12"]
    assert rf.window_months(avail, "2024-02", 1) == ["2023-12"]
    assert rf.window_months(avail, "2024-04", 3) == ["2023-12", "2024-02", "2024-03"]


def test_window_too_short_raises():
    with pytest.raises(ValueError):
        rf.window_months(["2023-12"], "2024-02", 3)


def _synth(seed=0):
    rng = np.random.default_rng(seed)
    months = np.repeat(_months(), 200)
    p = rng.uniform(0.05, 0.6, len(months))
    y = (rng.uniform(size=len(months)) < p).astype(int)
    return months, p, y


def test_monthly_calibrator_uses_only_past_labels():
    months, p, y = _synth()
    fit = np.isin(months, ["2023-10", "2023-11", "2023-12"])
    args = (p[fit], y[fit], months[fit])
    ev = ~fit
    base = rf.monthly_predictions(*args, p[ev], y[ev], months[ev], 1)
    y2 = y.copy()
    y2[months == "2024-04"] = 1 - y2[months == "2024-04"]
    changed = rf.monthly_predictions(*args, p[ev], y2[ev], months[ev], 1)
    em = months[ev]
    past = em != "2024-04"
    assert np.allclose(base[past], changed[past])
    # 04월 예측은 03월 라벨로 맞춘 것이므로 04월 라벨을 바꿔도 같다
    assert np.allclose(base, changed)
    y3 = y.copy()
    y3[months == "2024-03"] = 1 - y3[months == "2024-03"]
    shifted = rf.monthly_predictions(*args, p[ev], y3[ev], months[ev], 1)
    assert not np.allclose(base[em == "2024-04"], shifted[em == "2024-04"])
    assert np.allclose(base[em == "2024-02"], shifted[em == "2024-02"])


def test_forbidden_year_rejected():
    with pytest.raises(ValueError):
        rf.check_eval_years([2024, 2025], [2025])
    with pytest.raises(ValueError):
        rf.run({"fit_split": "valid", "eval_split": "test"})


def test_pair_row_uses_same_date_sample():
    rng = np.random.default_rng(1)
    dates = np.repeat(pd.date_range("2024-02-01", periods=40).strftime("%Y-%m-%d"), 20)
    p = rng.uniform(0.1, 0.5, len(dates))
    q = np.clip(p + 0.05, 0, 1)
    y = (rng.uniform(size=len(dates)) < p).astype(int)
    boot = {"n_boot": 200, "ci_level": 0.95, "seed": 42}
    row = rf.pair_row("m", "monthly_1m", y, q, p, dates, boot)
    lo, hi = paired_brier_diff_ci(y, q, p, dates, 200, 0.95, 42)
    assert (row["d_brier_ci_lo"], row["d_brier_ci_hi"]) == (lo, hi)
    # 반대 방향이면 부호가 뒤집혀 같은 표본임이 드러난다
    lo2, hi2 = paired_brier_diff_ci(y, p, q, dates, 200, 0.95, 42)
    assert lo2 == pytest.approx(-hi) and hi2 == pytest.approx(-lo)
    assert row["d_brier"] == pytest.approx(np.mean((y - q) ** 2) - np.mean((y - p) ** 2))


def test_new_pair_window_2023_01_uses_2022_10_to_12():
    avail = [f"2022-{m:02d}" for m in range(1, 13)] + [f"2023-{m:02d}" for m in range(1, 13)]
    assert rf.window_months(avail, "2023-01", 3) == ["2022-10", "2022-11", "2022-12"]
    assert rf.window_months(avail, "2023-01", 1) == ["2022-12"]
    assert rf.window_months(avail, "2023-03", 3) == ["2022-12", "2023-01", "2023-02"]


def test_check_pair_requires_train_before_fit_before_eval():
    rf.check_pair([2019, 2020, 2021], 2022, 2023, [2025])
    with pytest.raises(ValueError):
        rf.check_pair([2019, 2020, 2021, 2022], 2022, 2023, [2025])
    with pytest.raises(ValueError):
        rf.check_pair([2019], 2023, 2022, [2025])
    with pytest.raises(ValueError):
        rf.check_pair([2019], 2024, 2025, [2025])


def test_main_run_model_rejected_for_2022_to_2023(monkeypatch):
    fit = pd.DataFrame({"year": [2022], "date": ["2022-06-01"], "y": [0]})
    ev = pd.DataFrame({"year": [2023], "date": ["2023-06-01"], "y": [0]})
    monkeypatch.setattr(rf, "load_split", lambda name, d: fit if name == "valid" else ev)
    cfg = {
        "fit_split": "valid",
        "eval_split": "calib",
        "splits_dir": "x",
        "forbidden_years": [2025],
        "main_train_years": [2019, 2020, 2021, 2022],
    }
    with pytest.raises(ValueError, match="main run"):
        rf.run(cfg)


def test_evaluate_ranges_subsets_without_refitting_windows():
    rng = np.random.default_rng(3)
    months = [f"2022-{m:02d}" for m in range(1, 13)] + [f"2023-{m:02d}" for m in range(1, 13)]
    mm = np.repeat(months, 60)
    dates = pd.to_datetime([m + "-15" for m in mm])
    p = rng.uniform(0.1, 0.7, len(mm))
    y = (rng.uniform(size=len(mm)) < p).astype(int)
    f = pd.DataFrame({"date": dates[:720], "y_late": y[:720]})
    e = pd.DataFrame({"date": dates[720:], "y_late": y[720:]})
    cfg = {
        "strategies": {"annual": None, "monthly_3m": 3},
        "eval_ranges": {"full": None, "from_02": "2023-02-01"},
        "bootstrap": {"n_boot": 20, "ci_level": 0.95, "seed": 42},
        "notes": {"annual": "a", "monthly": "m"},
    }
    m, _, pa = rf.evaluate_ranges("lr", f, e, p[:720], p[720:], cfg)
    n = {(r["eval_range"], r["strategy"]): r["n"] for r in m}
    assert n[("full", "annual")] == 720 and n[("from_02", "annual")] == 660
    assert len(pa) == 2
