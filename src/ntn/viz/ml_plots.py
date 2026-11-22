"""Plot helpers for classifier results (shared by Phases 3 and 4)."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ntn.classes import CLASS_LABELS, N_CLASSES
from ntn.viz.style import OKABE_ITO

MODEL_COLORS = {
    "KNN": OKABE_ITO[3],
    "SVM": OKABE_ITO[4],
    "RF": OKABE_ITO[2],
    "XGBoost": OKABE_ITO[0],
    "CNN": OKABE_ITO[1],
    "CNN-LSTM": OKABE_ITO[7],
}
MODEL_MARKERS = {"KNN": "s", "SVM": "D", "RF": "^", "XGBoost": "o", "CNN": "v", "CNN-LSTM": "P"}
SHORT = [
    CLASS_LABELS[c].split(" ", 1)[0] + "\n" + CLASS_LABELS[c].split(" ", 1)[1]
    for c in range(N_CLASSES)
]


def plot_metric_vs_snr(
    ax: plt.Axes, curves: Mapping[str, pd.Series], ylabel: str, chance: float | None = 1 / N_CLASSES
) -> None:
    """One line per model of a metric (in %) against SNR."""
    for name, s in curves.items():
        ax.plot(
            s.index,
            100 * s.values,
            marker=MODEL_MARKERS.get(name, "o"),
            ms=4.5,
            color=MODEL_COLORS.get(name),
            label=name,
        )
    if chance is not None:
        ax.axhline(100 * chance, color="0.5", ls=":", lw=1, label=f"Chance ({100 * chance:.1f} %)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 101)
    ax.set_xlim(-21, 21)
    ax.set_xticks(np.arange(-20, 21, 4))
    ax.legend(loc="lower right")


def plot_confusion(
    ax: plt.Axes,
    cm: np.ndarray,
    title: str,
    normalized: bool = True,
    annotate: bool = True,
    fontsize: float = 7.0,
) -> plt.cm.ScalarMappable:
    """Confusion matrix with readable class labels (rows: true class)."""
    cm = np.asarray(cm, dtype=float)
    if normalized:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(
        100 * cm if normalized else cm, cmap="Blues", vmin=0, vmax=100 if normalized else None
    )
    ax.set_xticks(range(N_CLASSES), [f"C{c + 1}" for c in range(N_CLASSES)], fontsize=8)
    ax.set_yticks(range(N_CLASSES), [CLASS_LABELS[c] for c in range(N_CLASSES)], fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    ax.grid(False)
    if annotate:
        for (i, j), v in np.ndenumerate(cm):
            val = 100 * v if normalized else v
            if val >= 0.5:
                txt = f"{val:.0f}" if normalized else f"{int(val)}"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    color="white" if (val > 60 if normalized else v > cm.max() * 0.6) else "black",
                )
    return im


def plot_class_f1_heatmap(
    ax: plt.Axes, per_class_f1_per_snr: Mapping[str, list[float]], title: str
) -> plt.cm.ScalarMappable:
    """Per-class F1 (rows) against SNR (columns), in %."""
    snrs = sorted(per_class_f1_per_snr, key=float)
    data = 100 * np.array([per_class_f1_per_snr[s] for s in snrs]).T
    im = ax.imshow(data, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    ax.set_xticks(range(len(snrs)), [f"{float(s):.0f}" for s in snrs], fontsize=8)
    ax.set_yticks(range(N_CLASSES), [CLASS_LABELS[c] for c in range(N_CLASSES)])
    ax.set_xlabel("SNR (dB)")
    ax.set_title(title)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{v:.0f}",
            ha="center",
            va="center",
            fontsize=6.5,
            color="white" if v < 55 else "black",
        )
    return im
