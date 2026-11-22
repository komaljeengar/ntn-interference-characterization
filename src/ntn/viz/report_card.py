"""Per-frame characterization report card: spectrogram, annotated PSD and estimate-vs-truth table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ntn.characterization.engine import CharacterizationResult
from ntn.viz.signal_plots import plot_spectrogram
from ntn.viz.style import OKABE_ITO


def _fmt(v, unit="dB", nd=1):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "+inf" if v == np.inf else ("-inf" if v == -np.inf else "n/a")
    return f"{v:.{nd}f} {unit}".strip()


def report_card(
    iq: np.ndarray,
    res: CharacterizationResult,
    fs: float,
    truth: dict | None = None,
    title: str = "",
) -> plt.Figure:
    """Spectrogram | PSD with noise floor, fitted NTN template and interference mask | text panel."""
    est = res.spectral
    fig = plt.figure(figsize=(17, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 1.05])
    ax0 = fig.add_subplot(gs[0])
    plot_spectrogram(ax0, iq, fs, nperseg=64, noverlap=48, dynamic_range_db=45)
    ax0.set_title("Spectrogram")

    ax1 = fig.add_subplot(gs[1])
    f = est.f / 1e6
    ax1.plot(f, 10 * np.log10(est.psd), color=OKABE_ITO[7], lw=1.1, label="Received PSD (Welch)")
    ax1.plot(
        f,
        10 * np.log10(est.model_psd),
        color=OKABE_ITO[0],
        lw=1.3,
        ls="--",
        label="Fitted NTN template + noise (+ background)",
    )
    ax1.axhline(10 * np.log10(est.n0), color=OKABE_ITO[2], lw=1.1, label="Estimated noise floor N0")
    ylo, yhi = ax1.get_ylim()
    mask = est.mask
    if mask.any():
        ax1.fill_between(
            f,
            ylo,
            yhi,
            where=mask,
            color=OKABE_ITO[1],
            alpha=0.18,
            step="mid",
            label="Interference mask",
        )
    for g in (-2.1, 2.1):
        ax1.axvline(g, color="0.5", ls=":", lw=0.8)
    ax1.set_ylim(ylo, yhi)
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_xlabel("Frequency (MHz)")
    ax1.set_ylabel("PSD (dB/Hz)")
    ax1.set_title(f"PSD analysis (mask strategy: {est.strategy}; dotted: noise-only guard)")
    ax1.legend(loc="upper right", fontsize=7.5)

    ax2 = fig.add_subplot(gs[2])
    ax2.axis("off")
    t = truth or {}
    has_t = bool(t)

    def tr(key, fn=_fmt):
        return fn(t[key]) if has_t and key in t else ""

    rows = [
        ("Class", res.class_name, "", tr("class_name", str)),
        ("Confidence", f"{100 * res.confidence:.1f} %", "", ""),
        ("In-band INR", _fmt(res.inr_inband_db), _fmt(res.inr_inband_spec_db), tr("inr_inband_db")),
        (
            "In-band SINR",
            _fmt(res.sinr_inband_db),
            _fmt(res.sinr_inband_spec_db),
            tr("sinr_inband_db"),
        ),
        ("In-band SNR", _fmt(res.snr_inband_db), _fmt(res.snr_inband_spec_db), tr("snr_inband_db")),
        (
            "I power (wideband)",
            _fmt(10 * np.log10(max(res.i_power, 1e-30))),
            _fmt(10 * np.log10(max(est.i, 1e-30))),
            tr("i_db"),
        ),
        (f"BER ({res.modulation.upper()})", f"{res.ber:.1e}", "", tr("ber", lambda v: f"{v:.1e}")),
        ("ACM MODCOD", res.acm_modcod, "", tr("modcod", str)),
        (
            "ACM throughput loss",
            (
                f"{res.throughput_loss_acm_pct:.0f} %"
                if np.isfinite(res.throughput_loss_acm_pct)
                else "n/a (outage)"
            ),
            "",
            tr("tput_loss", lambda v: f"{v:.0f} %" if np.isfinite(v) else "n/a (outage)"),
        ),
        ("Severity", res.severity, "", tr("severity_true", str)),
    ]
    header = (
        "Quantity",
        f"Estimate ({res.primary_estimator})",
        "Spectral (A)",
        "Truth" if has_t else "",
    )
    tab = ax2.table(
        cellText=[list(r) for r in rows],
        colLabels=header,
        loc="center",
        cellLoc="left",
        colWidths=[0.31, 0.25, 0.22, 0.22],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(8.6)
    tab.scale(1, 1.45)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("0.8")
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eef3f8")
    top = ", ".join(f"{n.split(' ', 1)[1]} {100 * p:.0f}%" for n, p in res.top3)
    ax2.set_title(f"Characterization (top-3: {top})", fontsize=9.5)
    fig.suptitle(title or "Interference characterization report", fontsize=12)
    fig.tight_layout()
    return fig
