"""Normalised higher-order cumulants, standard features for modulation/interference recognition.

Moments M_pq = E[x^(p-q) conj(x)^q]. For a zero-mean signal:

    C20 = M20                         C21 = M21
    C40 = M40 - 3 M20^2               C41 = M41 - 3 M20 M21
    C42 = M42 - |M20|^2 - 2 M21^2
    C61 = M61 - 5 M21 M40 - 10 M20 M41 + 30 M20^2 M21
    C63 = M63 - 9 M21 M42 + 12 M21^3 - 3 M20 M43 - 3 M22 M41 + 18 M20 M21 M22

Each |C_pq| is normalised by C21^(p/2) so it is scale invariant. After unit-power
normalisation C21 = 1 identically, so |C21| is not returned as a feature.
For complex Gaussian noise all normalised cumulants above order 2 are 0.
"""

from __future__ import annotations

import numpy as np

NAMES = ("c20", "c40", "c41", "c42", "c61", "c63")


def _m(x: np.ndarray, p: int, q: int) -> np.ndarray:
    return np.mean(x ** (p - q) * np.conj(x) ** q, axis=1)


def cumulant_features(x: np.ndarray) -> np.ndarray:
    """|C20|, |C40|, |C41|, |C42|, |C61|, |C63| normalised by C21, shape (N, 6)."""
    m20, m21, m22 = _m(x, 2, 0), _m(x, 2, 1), _m(x, 2, 2)
    m40, m41, m42, m43 = _m(x, 4, 0), _m(x, 4, 1), _m(x, 4, 2), _m(x, 4, 3)
    m61, m63 = _m(x, 6, 1), _m(x, 6, 3)
    c21 = np.real(m21)
    c40 = m40 - 3 * m20**2
    c41 = m41 - 3 * m20 * m21
    c42 = m42 - np.abs(m20) ** 2 - 2 * m21**2
    c61 = m61 - 5 * m21 * m40 - 10 * m20 * m41 + 30 * m20**2 * m21
    c63 = m63 - 9 * m21 * m42 + 12 * m21**3 - 3 * m20 * m43 - 3 * m22 * m41 + 18 * m20 * m21 * m22
    return np.column_stack(
        [
            np.abs(m20) / c21,
            np.abs(c40) / c21**2,
            np.abs(c41) / c21**2,
            np.abs(c42) / c21**2,
            np.abs(c61) / c21**3,
            np.abs(c63) / c21**3,
        ]
    )
