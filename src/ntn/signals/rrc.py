"""Root-raised-cosine (RRC) pulse shaping and matched filtering.

``rrc_taps`` reproduces MATLAB ``rcosdesign(beta, span, sps, 'sqrt')``:
``span * sps + 1`` taps, normalised to unit energy.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def rrc_taps(beta: float, span: int, sps: int) -> np.ndarray:
    """Root-raised-cosine impulse response with unit energy.

    Parameters
    ----------
    beta : float
        Roll-off factor, 0 < beta <= 1.
    span : int
        Filter length in symbols (``span * sps`` must be even).
    sps : int
        Samples per symbol.

    Returns
    -------
    ndarray of float
        ``span * sps + 1`` taps with sum(h^2) = 1.

    Notes
    -----
    With t in symbol periods,

        h(t) = [sin(pi t (1 - b)) + 4 b t cos(pi t (1 + b))] / [pi t (1 - (4 b t)^2)]

    and the removable singularities

        h(0)            = 1 - b + 4 b / pi
        h(+-1 / (4 b))  = (b / sqrt 2) [(1 + 2/pi) sin(pi / (4 b)) + (1 - 2/pi) cos(pi / (4 b))].
    """
    if not 0.0 < beta <= 1.0:
        raise ValueError("beta must lie in (0, 1]")
    if (span * sps) % 2:
        raise ValueError("span * sps must be even")
    n = np.arange(-span * sps // 2, span * sps // 2 + 1)
    t = n / sps
    h = np.empty_like(t, dtype=float)

    at_zero = np.isclose(t, 0.0)
    at_sing = np.isclose(np.abs(4.0 * beta * t), 1.0)
    regular = ~(at_zero | at_sing)

    tr = t[regular]
    num = np.sin(np.pi * tr * (1 - beta)) + 4 * beta * tr * np.cos(np.pi * tr * (1 + beta))
    den = np.pi * tr * (1 - (4 * beta * tr) ** 2)
    h[regular] = num / den
    h[at_zero] = 1.0 - beta + 4.0 * beta / np.pi
    h[at_sing] = (beta / np.sqrt(2.0)) * (
        (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
    )
    return h / np.sqrt(np.sum(h**2))


def raised_cosine_cascade(beta: float, span: int, sps: int) -> np.ndarray:
    """Transmit RRC convolved with receive RRC; a raised cosine with peak 1 at its centre."""
    h = rrc_taps(beta, span, sps)
    return np.convolve(h, h)


def isi_at_symbol_instants(beta: float, span: int, sps: int) -> float:
    """Largest |RC(k Ts)| for k != 0 in the TX-RRC * RX-RRC cascade (ideal value 0).

    Residual ISI is non-zero only because the RRC is truncated to ``span`` symbols.
    """
    rc = raised_cosine_cascade(beta, span, sps)
    centre = len(rc) // 2
    idx = centre + sps * np.arange(-(centre // sps), centre // sps + 1)
    others = idx[idx != centre]
    return float(np.max(np.abs(rc[others])) / abs(rc[centre]))


def upsample_and_filter(symbols: np.ndarray, taps: np.ndarray, sps: int) -> np.ndarray:
    """Insert ``sps - 1`` zeros between symbols and filter with the RRC (full convolution).

    The output has ``len(symbols) * sps + len(taps) - 1`` samples; symbol k is centred
    at sample ``k * sps + (len(taps) - 1) // 2``.
    """
    up = np.zeros(len(symbols) * sps, dtype=complex)
    up[::sps] = symbols
    return fftconvolve(up, taps)


def matched_filter(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Receive filter h*(-t); identical to ``taps`` for the real, symmetric RRC.

    Uses ``mode="same"`` so the output is time-aligned with the input.
    """
    return fftconvolve(x, np.conj(taps[::-1]), mode="same")


def rrc_power_spectrum(f_hz: np.ndarray, beta: float, symbol_rate_hz: float) -> np.ndarray:
    """Normalised raised-cosine power spectrum |H_rrc(f)|^2 (peak 1).

    Flat for |f| <= (1 - b) Rs / 2, cosine roll-off up to (1 + b) Rs / 2, zero beyond.
    """
    f = np.abs(np.asarray(f_hz, dtype=float))
    rs = symbol_rate_hz
    f1 = (1 - beta) * rs / 2
    f2 = (1 + beta) * rs / 2
    out = np.zeros_like(f)
    out[f <= f1] = 1.0
    band = (f > f1) & (f <= f2)
    out[band] = 0.5 * (1 + np.cos(np.pi / (beta * rs) * (f[band] - f1)))
    return out


def isi_power_db(beta: float, span: int, sps: int) -> float:
    """Total residual ISI power of the cascade, 10 log10(sum_{k != 0} RC(k Ts)^2 / RC(0)^2)."""
    rc = raised_cosine_cascade(beta, span, sps)
    centre = len(rc) // 2
    idx = centre + sps * np.arange(-(centre // sps), centre // sps + 1)
    others = rc[idx[idx != centre]] / rc[centre]
    return float(10 * np.log10(np.sum(others**2)))
