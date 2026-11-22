"""Calibration and paired-comparison statistics for classifier outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

N_BINS = 15


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax with max subtraction for numerical stability."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> tuple[float, pd.DataFrame]:
    """Expected calibration error: sum_b (n_b / N) |acc_b - conf_b| over equal-width bins of
    the top-class confidence."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    rows, total = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, cf = correct[m].mean(), conf[m].mean()
            total += m.mean() * abs(acc - cf)
            rows.append(
                {"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()), "accuracy": acc, "confidence": cf}
            )
    return float(total), pd.DataFrame(rows)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """T minimising the validation negative log-likelihood of softmax(logits / T)."""

    def nll(log_t: float) -> float:
        z = logits / np.exp(log_t)
        z = z - z.max(1, keepdims=True)
        return float(-np.mean(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))))

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def mcnemar(y, pred_a, pred_b) -> dict:
    """McNemar's test on paired predictions; b = A right & B wrong, c = A wrong & B right.

    Chi-square with continuity correction: (|b - c| - 1)^2 / (b + c), 1 degree of freedom;
    the exact two-sided binomial p-value is reported as well.
    """
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    chi2 = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return {
        "n": int(len(y)),
        "a_right_b_wrong": b,
        "a_wrong_b_right": c,
        "chi2": float(chi2),
        "p_value_chi2": float(stats.chi2.sf(chi2, 1)),
        "p_value_exact": float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5))),
    }
