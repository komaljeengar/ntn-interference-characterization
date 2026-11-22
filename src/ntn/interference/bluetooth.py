"""Bluetooth-like interferer: GFSK with frequency hopping (time-scaled for a short frame).

GFSK: BT = 0.5, modulation index h = 0.32, 1 Msym/s (5 samples/symbol at 5 MSPS).
The instantaneous frequency is (h Rs / 2) * (g * NRZ)(t), with g a unit-area
Gaussian pulse, so the phase is phi[n] = pi h / sps * sum_{m <= n} (g * NRZ)[m].

Hopping uses a 1 MHz channel grid inside +-2 MHz (centres -1.5, -0.5, +0.5, +1.5 MHz).
A real Bluetooth slot (625 us) is longer than the 204.8 us frame, so hop timing is
scaled: a frame contains 0 or 1 hop at a random instant, separated by a short
10 us silent re-tuning gap, and the packet occupies only part of the frame.
Every segment has 4 us raised-cosine power ramps at its edges.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import fftconvolve

from ntn.interference.common import SpectrumContext, band_overlap, finalize, power_ramp

SPS = 5
BT = 0.5
H_INDEX = 0.32
CHANNELS_HZ = np.array([-1.5e6, -0.5e6, 0.5e6, 1.5e6])
BW_HZ = 1.0e6
GAP_S = 10e-6
RAMP_S = 4e-6  # power ramp-up / ramp-down duration at burst edges


def gaussian_pulse(bt: float, sps: int, span: int = 4) -> np.ndarray:
    """Unit-area Gaussian frequency pulse, h(t) ~ exp(-2 pi^2 BT^2 t^2 / ln 2), t in symbols."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    g = np.exp(-2 * np.pi**2 * bt**2 * t**2 / np.log(2))
    return g / g.sum()


def gfsk(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Constant-envelope GFSK baseband of ``n_samples`` samples."""
    n_sym = n_samples // SPS + 8
    nrz = np.repeat(2.0 * rng.integers(0, 2, n_sym) - 1.0, SPS)
    freq = fftconvolve(nrz, gaussian_pulse(BT, SPS), mode="same")  # +-1 after smoothing
    phase = np.pi * H_INDEX / SPS * np.cumsum(freq)
    return np.exp(1j * (phase + rng.uniform(0, 2 * np.pi)))[:n_samples]


def generate_bt(
    ctx: SpectrumContext, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate a unit-power hopping GFSK interferer frame.

    Returns
    -------
    iq : ndarray
        ``ctx.n`` samples, unit mean power.
    meta : dict
        subtype ("gfsk" or "gfsk_hop"), center_hz (first channel), hop_center_hz
        (second channel or NaN), bw_hz, duty_cycle, overlap_frac (time-weighted).
    """
    duty = rng.uniform(0.3, 1.0)
    on_len = int(round(duty * ctx.n))
    start = int(rng.integers(0, ctx.n - on_len + 1))
    hop = bool(rng.integers(0, 2))
    ch = rng.choice(len(CHANNELS_HZ), 2, replace=False)
    centers = CHANNELS_HZ[ch]
    gap = int(round(GAP_S * ctx.fs))

    segments: list[tuple[int, int, float]] = []
    if hop and on_len > 2 * gap + 50:
        t_hop = int(rng.integers(25, on_len - gap - 25))
        segments.append((start, t_hop, centers[0]))
        segments.append((start + t_hop + gap, on_len - t_hop - gap, centers[1]))
    else:
        hop = False
        segments.append((start, on_len, centers[0]))

    x = np.zeros(ctx.n_total, dtype=complex)
    t = ctx.time()
    for s, length, fc in segments:
        a = ctx.pad + s
        seg = gfsk(length, rng) * np.exp(2j * np.pi * fc * t[a : a + length])
        x[a : a + length] = power_ramp(seg, int(round(RAMP_S * ctx.fs)))

    on_total = sum(length for _, length, _ in segments)
    overlap = sum(length * band_overlap(fc, BW_HZ, ctx) for _, length, fc in segments) / on_total
    meta = {
        "type": "bt",
        "subtype": "gfsk_hop" if hop else "gfsk",
        "center_hz": float(centers[0]),
        "hop_center_hz": float(centers[1]) if hop else float("nan"),
        "bw_hz": BW_HZ,
        "duty_cycle": on_total / ctx.n,
        "overlap_frac": float(overlap),
        "placement": "grid",
    }
    return finalize(x, ctx), meta
