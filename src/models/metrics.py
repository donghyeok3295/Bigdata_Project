from collections.abc import Callable

import numpy as np
import pandas as pd

EPS = 1e-6


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Brier 점수."""
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """로그 손실. p는 [1e-6, 1-1e-6]로 자른다."""
    y, p = np.asarray(y, dtype=float), _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC(동점은 평균 순위)."""
    y = np.asarray(y)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank = pd.Series(np.asarray(p, dtype=float)).rank().to_numpy()
    return float((rank[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """평균 정밀도(동점은 한 임계값으로 묶음)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    last = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    precision = tp[last] / (last + 1)
    recall = tp[last] / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """logit(p)에 대한 로지스틱 회귀의 (기울기, 절편). 뉴턴법."""
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    x = np.log(p / (1 - p))
    design = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-np.clip(design @ beta, -30, 30)))
        w = np.maximum(mu * (1 - mu), 1e-12)
        step = np.linalg.solve(design.T @ (design * w[:, None]), design.T @ (y - mu))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[1]), float(beta[0])


def calibration_in_the_large(y: np.ndarray, p: np.ndarray) -> float:
    """기울기를 1로 고정한 평균 수준 보정 절편(offset 모형). 0이면 평균이 맞고, 양수면 과소예측."""
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    x = np.log(p / (1 - p))
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-np.clip(a + x, -30, 30)))
        step = (y.sum() - mu.sum()) / max(float((mu * (1 - mu)).sum()), 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def all_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """주 지표(Brier, log loss, slope, intercept, citl)와 보조 지표(AUC, AP)."""
    slope, intercept = calibration_slope_intercept(y, p)
    return {
        "brier": brier(y, p),
        "log_loss": log_loss(y, p),
        "slope": slope,
        "intercept": intercept,
        "citl": calibration_in_the_large(y, p),
        "auc": auc(y, p),
        "ap": average_precision(y, p),
    }


def block_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    dates: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int,
    seed: int = 42,
) -> np.ndarray:
    """날짜 블록 단위 재표본으로 지표 분포를 만든다."""
    y, p = np.asarray(y), np.asarray(p)
    codes, uniques = pd.factorize(np.asarray(dates))
    groups = [np.flatnonzero(codes == k) for k in range(len(uniques))]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        out[i] = metric(y[idx], p[idx])
    return out
