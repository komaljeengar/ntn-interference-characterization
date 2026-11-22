"""Gray-coded QPSK and 16QAM mapping and hard-decision demapping.

Both constellations are scaled to unit average symbol energy, E[|a|^2] = 1,
which matches MATLAB ``pskmod``/``qammod`` with ``'UnitAveragePower', true``.
"""

from __future__ import annotations

import numpy as np

_SCHEMES = ("qpsk", "16qam")

# 4-PAM Gray mapping used on each axis of 16QAM: bit pair (b0 b1) -> level.
# Adjacent levels differ in exactly one bit: 00 -> -3, 01 -> -1, 11 -> +1, 10 -> +3.
_PAM4_LEVELS = np.array([-3.0, -1.0, 3.0, 1.0])  # indexed by 2*b0 + b1
_QAM16_SCALE = 1.0 / np.sqrt(10.0)  # E[|a|^2] = 2 * (9 + 1) / 2 = 10 before scaling
_QPSK_SCALE = 1.0 / np.sqrt(2.0)


def bits_per_symbol(scheme: str) -> int:
    """Number of bits carried by one symbol, log2(M)."""
    scheme = _check(scheme)
    return 2 if scheme == "qpsk" else 4


def constellation(scheme: str) -> np.ndarray:
    """All constellation points, ordered by their integer bit label (MSB first)."""
    k = bits_per_symbol(scheme)
    labels = np.arange(2**k)
    bits = ((labels[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)
    return map_bits(bits.ravel(), scheme)


def map_bits(bits: np.ndarray, scheme: str) -> np.ndarray:
    """Map a bit stream to Gray-coded unit-energy symbols.

    Parameters
    ----------
    bits : ndarray of {0, 1}
        Bit stream; its length must be a multiple of log2(M).
    scheme : {"qpsk", "16qam"}
        Modulation scheme.

    Returns
    -------
    ndarray of complex128
        Symbols with E[|a|^2] = 1.

    Notes
    -----
    QPSK:  a = ((1 - 2 b0) + j (1 - 2 b1)) / sqrt(2)
    16QAM: a = (L(b0, b1) + j L(b2, b3)) / sqrt(10), with L the Gray 4-PAM map.
    """
    scheme = _check(scheme)
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    k = bits_per_symbol(scheme)
    if bits.size % k:
        raise ValueError(f"number of bits ({bits.size}) must be a multiple of {k}")
    b = bits.reshape(-1, k).astype(float)
    if scheme == "qpsk":
        return _QPSK_SCALE * ((1.0 - 2.0 * b[:, 0]) + 1j * (1.0 - 2.0 * b[:, 1]))
    bi = b.astype(int)
    i_level = _PAM4_LEVELS[2 * bi[:, 0] + bi[:, 1]]
    q_level = _PAM4_LEVELS[2 * bi[:, 2] + bi[:, 3]]
    return _QAM16_SCALE * (i_level + 1j * q_level)


def demap(symbols: np.ndarray, scheme: str) -> np.ndarray:
    """Hard-decision demapper (minimum Euclidean distance, Gray labels).

    Parameters
    ----------
    symbols : ndarray of complex
        Received symbols on the unit-energy scale.
    scheme : {"qpsk", "16qam"}
        Modulation scheme.

    Returns
    -------
    ndarray of uint8
        Detected bits, log2(M) per symbol.
    """
    scheme = _check(scheme)
    y = np.asarray(symbols).ravel()
    if scheme == "qpsk":
        out = np.empty((y.size, 2), dtype=np.uint8)
        out[:, 0] = y.real < 0
        out[:, 1] = y.imag < 0
        return out.ravel()
    out = np.empty((y.size, 4), dtype=np.uint8)
    for col, axis in ((0, y.real), (2, y.imag)):
        a = axis / _QAM16_SCALE
        # Gray 4-PAM decision: first bit = sign (level > 0 -> 1), second bit = inner level.
        out[:, col] = a > 0
        out[:, col + 1] = np.abs(a) < 2.0
    return out.ravel()


def random_bits(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` equiprobable bits."""
    return rng.integers(0, 2, size=n, dtype=np.uint8)


def _check(scheme: str) -> str:
    s = scheme.lower()
    if s not in _SCHEMES:
        raise ValueError(f"unsupported modulation {scheme!r}; expected one of {_SCHEMES}")
    return s
