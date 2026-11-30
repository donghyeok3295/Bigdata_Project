import numpy as np
import pandas as pd
import pytest

from src.analysis.center_effect import (
    ALL_LABEL,
    bh_significant,
    center_delta_table,
    center_masks,
    check_split,
    two_sided_p,
)
from src.models.metrics import brier
from src.models.train import TARGET


def synth(seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 3000
    dates = pd.date_range("2024-02-01", periods=60).strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "center_id": rng.choice(["A", "B", "C"], n, p=[0.5, 0.45, 0.05]),
            "date": rng.choice(dates, n),
        }
    )
    base = rng.uniform(0.2, 0.8, n)
    df[TARGET] = (rng.uniform(size=n) < base).astype(int)
    return df, base


def test_masks_min_rows():
    df, _ = synth()
    masks, excl = center_masks(df, 500)
    assert set(masks) == {"A", "B"} and excl == 1
    assert masks["A"].sum() == (df["center_id"] == "A").sum()


def test_bh_known():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert bh_significant(p, 0.05).tolist() == [True, True] + [False] * 8
    assert bh_significant(np.array([]), 0.05).size == 0


def test_p_value_bounds():
    assert two_sided_p(np.full(999, -1.0)) == pytest.approx(2 / 1000)
    assert two_sided_p(np.zeros(100)) == 1.0


def test_delta_sign_seed_and_all():
    df, base = synth()
    y = df[TARGET].to_numpy()
    good = np.where(y == 1, 0.9, 0.1)
    preds = {"new": good, "ref": base}
    args = ([("new", "ref")], {"family": "x"}, 500, 100, 42, 0.05)
    t1, excl = center_delta_table(df, preds, *args)
    t2, _ = center_delta_table(df, preds, *args)
    pd.testing.assert_frame_equal(t1, t2)
    assert excl == 1
    assert (t1["delta_brier"] < 0).all()
    centers = t1[t1["center_id"] != ALL_LABEL]
    assert centers["bh_significant"].all()
    allrow = t1[t1["center_id"] == ALL_LABEL].iloc[0]
    assert allrow["delta_brier"] == pytest.approx(brier(y, good) - brier(y, base))
    assert not allrow["bh_significant"]


def test_test_split_rejected():
    check_split("calib")
    with pytest.raises(ValueError):
        check_split("test")
