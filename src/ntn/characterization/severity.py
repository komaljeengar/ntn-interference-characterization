"""Severity rule: SINR loss relative to the interference-free baseline.

SINR loss = SNR_inband - SINR_inband = 10 log10(1 + INR_inband) dB, and

    loss < 2 dB      -> Low
    2 dB <= loss <= 5 dB -> Moderate
    loss > 5 dB      -> High

Inverting the loss formula gives the equivalent in-band INR thresholds
INR = 10 log10(10^(L/10) - 1): about -2.33 dB for L = 2 dB and +3.35 dB for L = 5 dB.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

SEVERITY_LEVELS: tuple[str, ...] = ("Low", "Moderate", "High")


def sinr_loss_db(inr_inband_db: ArrayLike) -> np.ndarray:
    """SINR loss 10 log10(1 + INR) in dB; -inf INR (no interference) gives 0 dB."""
    inr = np.asarray(inr_inband_db, dtype=float)
    return 10.0 * np.log10(1.0 + 10.0 ** (inr / 10.0))


def inr_threshold_db(loss_db: float) -> float:
    """In-band INR (dB) at which the SINR loss equals ``loss_db``."""
    return float(10.0 * np.log10(10.0 ** (loss_db / 10.0) - 1.0))


def severity_from_loss(
    loss_db: ArrayLike, low_max_db: float = 2.0, moderate_max_db: float = 5.0
) -> np.ndarray:
    """Map SINR loss (dB) to "Low" / "Moderate" / "High"."""
    loss = np.asarray(loss_db, dtype=float)
    out = np.full(loss.shape, "Moderate", dtype=object)
    out[loss < low_max_db] = "Low"
    out[loss > moderate_max_db] = "High"
    return out
