"""Wideband jammer: band-limited Gaussian barrage noise or a linear frequency sweep.

barrage: complex white Gaussian noise low-pass filtered to bandwidth B ~ U[2, 4] MHz,
         then shifted to fc.
sweep:   constant-envelope chirp whose instantaneous frequency is a sawtooth
         f(t) = fc - B/2 + B frac(n_sweeps t / T_frame + u0) (up or down), with
         B ~ U[2, 4] MHz and 1-3 sweeps per frame; phase = 2 pi cumsum(f) / fs.
In both cases |fc| + B/2 <= 2.0 MHz, so the jammer always covers the NTN band
at least partly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import fftconvolve, firwin

from ntn.interference.common import SpectrumContext, band_overlap, finalize

SUBTYPES = ("barrage", "sweep")


def generate_wb(
    ctx: SpectrumContext, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate a unit-power wideband jammer frame."""
    subtype = str(rng.choice(SUBTYPES))
    bw = rng.uniform(2.0e6, 4.0e6)
    max_abs = ctx.band_limit_hz - bw / 2
    fc = rng.uniform(-max_abs, max_abs)
    t = ctx.time()
    extra: dict[str, Any] = {}

    if subtype == "barrage":
        w = rng.standard_normal(ctx.n_total + 256) + 1j * rng.standard_normal(ctx.n_total + 256)
        taps = firwin(129, bw / 2, window=("kaiser", 8.0), fs=ctx.fs)
        x = fftconvolve(w, taps, mode="same")[128 : 128 + ctx.n_total]
        x = x * np.exp(2j * np.pi * fc * t)
    else:
        n_sweeps = int(rng.integers(1, 4))
        direction = 1.0 if rng.random() < 0.5 else -1.0
        frame_s = ctx.n / ctx.fs
        frac = np.mod(n_sweeps * t / frame_s + rng.uniform(0, 1), 1.0)
        f_inst = fc + direction * bw * (frac - 0.5)
        x = np.exp(1j * (2 * np.pi * np.cumsum(f_inst) / ctx.fs + rng.uniform(0, 2 * np.pi)))
        extra = {"n_sweeps": n_sweeps, "sweep_direction": "up" if direction > 0 else "down"}

    meta = {
        "type": "wb",
        "subtype": subtype,
        "center_hz": float(fc),
        "bw_hz": float(bw),
        "duty_cycle": 1.0,
        "overlap_frac": band_overlap(fc, bw, ctx),
        "placement": "co-channel" if band_overlap(fc, bw, ctx) >= 1.0 else "partial",
        **extra,
    }
    return finalize(x, ctx), meta
