import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import test_recal_monthly as tm
from src.analysis.recal_frequency import monthly_predictions, window_months
from src.analysis.year_transfer import paired_brier_diff_ci
from src.models.calibrate import apply_calibrator, fit_calibrators

FIT = ["2024-10", "2024-11", "2024-12"]
EVAL = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05"]


def _synth(seed=0, n=300):
    rng = np.random.default_rng(seed)
    months = np.repeat(FIT + EVAL, n)
    p = rng.uniform(0.05, 0.7, len(months))
    y = (rng.uniform(size=len(months)) < p).astype(int)
    return months, p, y


def test_window_picks_previous_three_calendar_months():
    avail = FIT + EVAL
    assert window_months(avail, "2025-01", 3) == FIT
    assert window_months(avail, "2025-04", 3) == ["2025-01", "2025-02", "2025-03"]


def test_monthly_calibrator_matches_window_fit_and_ignores_target_labels():
    months, p, y = _synth()
    fit = np.isin(months, FIT)
    ev = ~fit
    out = monthly_predictions(p[fit], y[fit], months[fit], p[ev], y[ev], months[ev], 3)

    jan = months[ev] == "2025-01"
    cal = fit_calibrators(p[fit], y[fit])
    assert np.allclose(out[jan], apply_calibrator(cal, p[ev][jan]))

    apr = months[ev] == "2025-04"
    win = np.isin(months, ["2025-01", "2025-02", "2025-03"])
    cal = fit_calibrators(p[win], y[win])
    assert np.allclose(out[apr], apply_calibrator(cal, p[ev][apr]))

    for m in ("2025-01", "2025-04"):
        y2 = y.copy()
        y2[months == m] = 1 - y2[months == m]
        out2 = monthly_predictions(p[fit], y2[fit], months[fit], p[ev], y2[ev], months[ev], 3)
        sel = months[ev] == m
        assert np.array_equal(out[sel], out2[sel])
        # 다음 달은 바뀐 라벨을 창에 쓰므로 달라진다
        nxt = months[ev] == EVAL[EVAL.index(m) + 1]
        assert not np.array_equal(out[nxt], out2[nxt])


def test_done_file_blocks_rerun(tmp_path):
    tm.check_not_done(tmp_path, "DONE.json")
    (tmp_path / "DONE.json").write_text("{}", "utf-8")
    with pytest.raises(RuntimeError):
        tm.check_not_done(tmp_path, "DONE.json")
    cfg = {"out_dir": str(tmp_path), "done_file": "DONE.json"}
    with pytest.raises(RuntimeError):
        tm.write_results({}, cfg, "unused")
    with pytest.raises(RuntimeError):
        tm.run(cfg)


def _ref(brier, n=100):
    return pd.DataFrame(
        [
            {
                "model": "m",
                "dist": "dplus",
                "split": "test",
                "stage": "calibrated",
                "group": "all",
                "brier": brier,
                "n": n,
            }
        ]
    )


def test_reproduction_mismatch_stops():
    assert tm.check_reproduction("m", 0.2, 100, _ref(0.2), "dplus", 1e-9) == 0.0
    with pytest.raises(tm.ReproductionError):
        tm.check_reproduction("m", 0.2 + 1e-6, 100, _ref(0.2), "dplus", 1e-9)
    with pytest.raises(tm.ReproductionError):
        tm.check_reproduction("m", 0.2, 99, _ref(0.2), "dplus", 1e-9)
    with pytest.raises(tm.ReproductionError):
        tm.check_reproduction("other", 0.2, 100, _ref(0.2), "dplus", 1e-9)


def test_pair_bootstrap_uses_same_dates():
    rng = np.random.default_rng(1)
    dates = np.repeat(pd.date_range("2025-01-01", periods=60).to_numpy(), 20)
    p = rng.uniform(0.1, 0.9, len(dates))
    y = (rng.uniform(size=len(dates)) < p).astype(int)
    a = np.clip(p + 0.05, 0.01, 0.99)
    boot = {"n_boot": 200, "seed": 42, "ci_level": 0.95}
    s = tm.pair_summary(y, a, p, dates, boot)
    lo, hi = paired_brier_diff_ci(y, a, p, dates, 200, 0.95, 42)
    assert (s["d_brier_ci_lo"], s["d_brier_ci_hi"]) == (lo, hi)
    # 같은 전략 쌍이면 모든 표본에서 차이가 0이다(두 전략이 같은 날짜 표본을 쓴다)
    same = tm.paired_boot_diffs(y, p, p, dates, 50, 42)
    assert np.all(same == 0)
    # Brier 차이는 각 전략의 부트스트랩 Brier 차이와 같다
    da = tm.paired_boot_diffs(y, a, np.zeros_like(a), dates, 50, 42)
    db = tm.paired_boot_diffs(y, p, np.zeros_like(a), dates, 50, 42)
    assert np.allclose(tm.paired_boot_diffs(y, a, p, dates, 50, 42), da - db)


def test_git_state_and_run_dirs(tmp_path):
    assert "git_head" in tm.git_state()
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"runs": {"lr": {"plus": "a"}, "lr_g6": {"plus": "b"}}}), "utf-8")
    cfg = {
        "stage_runs": str(runs),
        "dist": "plus",
        "models": ["lr_g6", "lr"],
        "run_override": {"lr_g6": "x"},
    }
    d = tm.run_dirs(cfg)
    assert str(d["lr_g6"]) == "x" and str(d["lr"]) == "a"
