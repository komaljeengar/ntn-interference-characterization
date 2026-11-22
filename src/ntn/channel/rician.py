"""Rician fading channel in the style of MATLAB ``comm.RicianChannel``.

Each path p has a time-varying complex gain

    g_p(t) = sqrt(Omega_p) [ sqrt(K_p / (K_p + 1)) exp(j (2 pi f_LOS t + phi_LOS))
                             + sqrt(1 / (K_p + 1)) u_p(t) ]

with Omega_p the average path power, K_p the Rician K-factor (linear; applied to
the first path only, as in MATLAB with a scalar ``KFactor``, later paths are
Rayleigh) and u_p(t) a unit-power diffuse process synthesised by the
sum-of-sinusoids model of Zheng and Xiao (2003):

    u(t) = sqrt(1/M) sum_n cos(2 pi f_d t cos(a_n) + phi_n)
         + j sqrt(1/M) sum_n cos(2 pi f_d t sin(a_n) + psi_n),
    a_n  = (2 pi n - pi + theta) / (4 M),   n = 1..M,

where theta, phi_n, psi_n ~ U[-pi, pi). Its autocorrelation approximates the
Jakes (Clarke) spectrum J0(2 pi f_d tau).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats

from ntn.channel.impairments import fractional_delay


class RicianChannel:
    """Flat or tapped-delay-line Rician fading channel.

    Parameters
    ----------
    sample_rate : float
        Input sample rate in Hz.
    path_delays : sequence of float
        Discrete path delays in seconds (``PathDelays``).
    average_path_gains : sequence of float
        Average path gains in dB (``AveragePathGains``).
    k_factor : float
        Linear Rician K-factor of the first path (``KFactor``).
    direct_path_doppler_shift : float
        Doppler shift of the line-of-sight component in Hz (``DirectPathDopplerShift``).
    direct_path_initial_phase : float
        Initial phase of the line-of-sight component in radians.
    maximum_doppler_shift : float
        Maximum Doppler shift f_d of the diffuse component in Hz (``MaximumDopplerShift``).
    normalize_path_gains : bool
        Scale the path powers so that they sum to 1 (``NormalizePathGains``).
    n_sinusoids : int
        Number of sinusoids M per quadrature branch.
    rng : numpy.random.Generator, optional
        Random source for the sum-of-sinusoids phases.
    """

    def __init__(
        self,
        sample_rate: float,
        path_delays: Sequence[float] = (0.0,),
        average_path_gains: Sequence[float] = (0.0,),
        k_factor: float = 3.0,
        direct_path_doppler_shift: float = 0.0,
        direct_path_initial_phase: float = 0.0,
        maximum_doppler_shift: float = 0.001,
        normalize_path_gains: bool = True,
        n_sinusoids: int = 16,
        rng: np.random.Generator | None = None,
    ) -> None:
        if len(path_delays) != len(average_path_gains):
            raise ValueError("path_delays and average_path_gains must have equal length")
        if k_factor < 0:
            raise ValueError("k_factor must be non-negative (linear scale)")
        self.sample_rate = float(sample_rate)
        self.path_delays = np.asarray(path_delays, dtype=float)
        gains = 10.0 ** (np.asarray(average_path_gains, dtype=float) / 10.0)
        self.path_powers = gains / gains.sum() if normalize_path_gains else gains
        self.k_factor = float(k_factor)
        self.direct_path_doppler_shift = float(direct_path_doppler_shift)
        self.direct_path_initial_phase = float(direct_path_initial_phase)
        self.maximum_doppler_shift = float(maximum_doppler_shift)
        self.n_sinusoids = int(n_sinusoids)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.last_path_gains: np.ndarray | None = None

    def diffuse_process(self, n_samples: int) -> np.ndarray:
        """One unit-power sum-of-sinusoids realisation u(t) of length ``n_samples``."""
        m = self.n_sinusoids
        t = np.arange(n_samples) / self.sample_rate
        theta = self.rng.uniform(-np.pi, np.pi)
        phi = self.rng.uniform(-np.pi, np.pi, m)
        psi = self.rng.uniform(-np.pi, np.pi, m)
        alpha = (2 * np.pi * np.arange(1, m + 1) - np.pi + theta) / (4 * m)
        wd = 2 * np.pi * self.maximum_doppler_shift
        u_i = np.cos(wd * np.outer(t, np.cos(alpha)) + phi).sum(axis=1)
        u_q = np.cos(wd * np.outer(t, np.sin(alpha)) + psi).sum(axis=1)
        return (u_i + 1j * u_q) / np.sqrt(m)

    def path_gains(self, n_samples: int) -> np.ndarray:
        """Complex gains g_p[n] of every path, shape (n_paths, n_samples)."""
        n_paths = len(self.path_delays)
        g = np.empty((n_paths, n_samples), dtype=complex)
        t = np.arange(n_samples) / self.sample_rate
        for p in range(n_paths):
            diffuse = self.diffuse_process(n_samples)
            k = self.k_factor if p == 0 else 0.0
            los = np.exp(
                1j
                * (2 * np.pi * self.direct_path_doppler_shift * t + self.direct_path_initial_phase)
            )
            g[p] = np.sqrt(self.path_powers[p]) * (
                np.sqrt(k / (k + 1)) * los + np.sqrt(1 / (k + 1)) * diffuse
            )
        return g

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the channel: y[n] = sum_p g_p[n] x[n - tau_p fs]."""
        x = np.asarray(x, dtype=complex)
        g = self.path_gains(len(x))
        self.last_path_gains = g
        y = np.zeros_like(x)
        for p, tau in enumerate(self.path_delays):
            xp = x if tau == 0 else fractional_delay(x, tau * self.sample_rate)
            y += g[p] * xp
        return y


def rician_pdf(r: np.ndarray, k_factor: float, omega: float = 1.0) -> np.ndarray:
    """Rician envelope PDF with linear K-factor and mean power Omega = E[r^2].

    nu^2 = K Omega / (K + 1) (LOS power), 2 sigma^2 = Omega / (K + 1) (diffuse power).
    """
    nu = np.sqrt(k_factor * omega / (k_factor + 1))
    sigma = np.sqrt(omega / (2 * (k_factor + 1)))
    return stats.rice.pdf(r, nu / sigma, scale=sigma)


def estimate_k_factor(h: np.ndarray) -> float:
    """Moment-based K estimate (Greenstein et al., 1999).

    With G_a = E[|h|^2] and G_v = Var(|h|^2):  K = sqrt(G_a^2 - G_v) / (G_a - sqrt(G_a^2 - G_v)).
    """
    p = np.abs(np.asarray(h)) ** 2
    ga = p.mean()
    gv = p.var()
    root = np.sqrt(max(ga**2 - gv, 0.0))
    return float(root / (ga - root)) if ga > root else float("inf")
