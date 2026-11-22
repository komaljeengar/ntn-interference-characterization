"""Shared evaluation for every classifier (Phases 3 and 4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from ntn.classes import CLASS_LABELS, N_CLASSES

SNR_BANDS = {"low": (-np.inf, -10.0), "mid": (-8.0, 4.0), "high": (6.0, np.inf)}


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, snr: np.ndarray) -> dict[str, Any]:
    """Overall, per-class and per-SNR metrics.

    Returns
    -------
    dict with keys
        accuracy, macro_precision, macro_recall, macro_f1,
        accuracy_low/mid/high (SNR <= -10, -8..+4, >= +6 dB),
        per_class (precision/recall/f1/support per class),
        confusion (counts), confusion_normalized (rows sum to 1),
        per_snr (accuracy and macro-F1 per SNR level),
        per_class_f1_per_snr (class x SNR).
    """
    labels = list(range(N_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {
            CLASS_LABELS[c]: {
                "precision": float(p[c]),
                "recall": float(r[c]),
                "f1": float(f[c]),
                "support": int(s[c]),
            }
            for c in labels
        },
        "confusion": cm.tolist(),
        "confusion_normalized": (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)).tolist(),
    }
    for band, (lo, hi) in SNR_BANDS.items():
        m = (snr >= lo) & (snr <= hi)
        out[f"accuracy_{band}"] = (
            float(accuracy_score(y_true[m], y_pred[m])) if m.any() else float("nan")
        )
    per_snr, per_class_snr = {}, {}
    for v in np.unique(snr):
        m = snr == v
        per_snr[f"{v:g}"] = {
            "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
            "macro_f1": float(
                f1_score(y_true[m], y_pred[m], labels=labels, average="macro", zero_division=0)
            ),
            "n": int(m.sum()),
        }
        per_class_snr[f"{v:g}"] = f1_score(
            y_true[m], y_pred[m], labels=labels, average=None, zero_division=0
        ).tolist()
    out["per_snr"] = per_snr
    out["per_class_f1_per_snr"] = per_class_snr
    return out


def per_snr_frame(metrics: dict[str, Any], key: str = "accuracy") -> pd.Series:
    """Series indexed by SNR (float) of a per-SNR metric."""
    d = {float(k): v[key] for k, v in metrics["per_snr"].items()}
    return pd.Series(d).sort_index()


def per_class_report(metrics: dict[str, Any], model: str) -> pd.DataFrame:
    rows = [{"model": model, "class": c, **v} for c, v in metrics["per_class"].items()]
    return pd.DataFrame(rows)
