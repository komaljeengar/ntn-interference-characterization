import numpy as np

from ntn.channel.awgn import awgn
from ntn.utils.db import db10, power


def test_measured_snr_mean_within_tolerance(rng):
    x = np.exp(1j * 2 * np.pi * 0.01 * np.arange(1024)) * 0.3
    for snr in (-20.0, 0.0, 20.0):
        errs = []
        for _ in range(300):
            y, n = awgn(x, snr, measured=True, rng=rng, return_noise=True)
            errs.append(db10(power(x) / power(n)) - snr)
        assert abs(np.mean(errs)) < 0.1


def test_exact_power_option(rng):
    x = rng.standard_normal(1024) + 1j * rng.standard_normal(1024)
    y, n = awgn(x, 7.0, measured=True, rng=rng, exact_power=True, return_noise=True)
    assert abs(db10(power(x) / power(n)) - 7.0) < 1e-9
    assert np.allclose(y, x + n)


def test_unmeasured_uses_signal_power(rng):
    x = np.zeros(200_000, dtype=complex)
    _, n = awgn(x, 10.0, measured=False, signal_power=1.0, rng=rng, return_noise=True)
    assert abs(power(n) - 0.1) / 0.1 < 0.02
