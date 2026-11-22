"""Axis-level plot helpers for complex baseband signals."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sps_signal

from ntn.viz.style import OKABE_ITO


def welch_psd_db(
    x: np.ndarray, fs: float, nperseg: int = 128, normalize_power: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Welch PSD in dB/Hz, frequency axis centred with fftshift.

    Hann window, 50 % overlap, no per-segment detrending (the SciPy default
    ``detrend='constant'`` would subtract each segment's mean and notch the DC bin,
    which holds genuine signal energy for complex baseband data). With ``normalize_power`` the input is scaled to unit
    mean power first, so the plotted level is relative to the total power (dBFS/Hz).
    """
    x = np.asarray(x, dtype=complex)
    if normalize_power:
        x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    f, p = sps_signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=min(nperseg, len(x)),
        noverlap=None,
        return_onesided=False,
        scaling="density",
        detrend=False,
    )
    f = np.fft.fftshift(f)
    p = np.fft.fftshift(p)
    with np.errstate(divide="ignore"):
        return f, 10 * np.log10(np.maximum(p, 1e-30))


def plot_time_domain(
    ax: plt.Axes,
    x: np.ndarray,
    fs: float,
    n_max: int | None = None,
    envelope: bool = True,
    legend: bool = True,
) -> None:
    """I, Q and envelope |x| against time in microseconds."""
    x = np.asarray(x)[: n_max or len(x)]
    t_us = np.arange(len(x)) / fs * 1e6
    ax.plot(t_us, x.real, color=OKABE_ITO[0], lw=0.8, label="I")
    ax.plot(t_us, x.imag, color=OKABE_ITO[1], lw=0.8, label="Q")
    if envelope:
        ax.plot(t_us, np.abs(x), color=OKABE_ITO[7], lw=1.0, label="|x|")
    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("Amplitude (linear)")
    ax.set_xlim(t_us[0], t_us[-1])
    if legend:
        ax.legend(loc="upper right", ncol=3, framealpha=0.8)


def plot_psd(
    ax: plt.Axes,
    x: np.ndarray,
    fs: float,
    nperseg: int = 128,
    label: str | None = None,
    color: str | None = None,
    normalize_power: bool = True,
) -> None:
    """Welch PSD in dB/Hz against frequency in MHz."""
    f, p_db = welch_psd_db(x, fs, nperseg, normalize_power)
    ax.plot(f / 1e6, p_db, label=label, color=color)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("PSD (dBFS/Hz)" if normalize_power else "PSD (dB/Hz)")
    ax.set_xlim(-fs / 2e6, fs / 2e6)


def plot_spectrogram(
    ax: plt.Axes,
    x: np.ndarray,
    fs: float,
    nperseg: int = 64,
    noverlap: int | None = None,
    time_unit: str = "us",
    dynamic_range_db: float = 50.0,
    colorbar: bool = True,
) -> None:
    """Two-sided spectrogram (dB) with frequency in MHz and time in µs or ms."""
    x = np.asarray(x, dtype=complex)
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    noverlap = nperseg * 3 // 4 if noverlap is None else noverlap
    f, t, s = sps_signal.spectrogram(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        return_onesided=False,
        scaling="density",
        mode="psd",
        detrend=False,
    )
    f = np.fft.fftshift(f)
    s_db = 10 * np.log10(np.maximum(np.fft.fftshift(s, axes=0), 1e-30))
    scale = 1e6 if time_unit == "us" else 1e3
    vmax = np.max(s_db)
    mesh = ax.pcolormesh(
        t * scale,
        f / 1e6,
        s_db,
        shading="nearest",
        vmin=vmax - dynamic_range_db,
        vmax=vmax,
        rasterized=True,
    )
    ax.set_xlabel("Time (µs)" if time_unit == "us" else "Time (ms)")
    ax.set_ylabel("Frequency (MHz)")
    ax.grid(False)
    if colorbar:
        cb = plt.colorbar(mesh, ax=ax, pad=0.02)
        cb.set_label("PSD (dBFS/Hz)")


def plot_constellation(
    ax: plt.Axes,
    symbols: np.ndarray,
    reference: np.ndarray | None = None,
    lim: float = 1.6,
    color: str | None = None,
    size: float = 6.0,
) -> None:
    """Scatter of symbols in the I/Q plane, optionally with ideal points marked."""
    s = np.asarray(symbols)
    ax.scatter(s.real, s.imag, s=size, alpha=0.6, color=color or OKABE_ITO[0], linewidths=0)
    if reference is not None:
        ax.scatter(reference.real, reference.imag, s=40, marker="+", color=OKABE_ITO[1], lw=1.2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.axvline(0, color="0.6", lw=0.5)


def plot_eye(
    ax: plt.Axes,
    x: np.ndarray,
    sps: int,
    first_symbol_index: int,
    n_traces: int = 200,
    span_symbols: int = 2,
    component: str = "real",
    fs: float | None = None,
) -> None:
    """Eye diagram: overlaid traces of ``span_symbols`` symbol periods centred on symbol instants.

    The x axis is in symbol periods, with 0 at the ideal sampling instant.
    """
    x = np.asarray(x)
    data = x.real if component == "real" else x.imag
    half = span_symbols * sps // 2
    offsets = np.arange(-half, half + 1)
    t_sym = offsets / sps
    starts = first_symbol_index + sps * np.arange(n_traces)
    starts = starts[(starts - half >= 0) & (starts + half < len(data))]
    traces = data[starts[:, None] + offsets[None, :]]
    ax.plot(t_sym, traces.T, color=OKABE_ITO[0], lw=0.4, alpha=0.25)
    ax.axvline(0, color=OKABE_ITO[1], lw=1.0, ls="--", label="Sampling instant")
    ax.set_xlabel("Time (symbol periods)")
    ax.set_ylabel("In-phase amplitude" if component == "real" else "Quadrature amplitude")
    ax.set_xlim(t_sym[0], t_sym[-1])
