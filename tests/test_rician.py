import numpy as np
import pytest

from ntn.channel.rician import RicianChannel, estimate_k_factor, rician_pdf


def _envelope_samples(k_db, seed, n_real=60, n_samp=20_000):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_real):
        ch = RicianChannel(
            sample_rate=10e3,
            k_factor=10 ** (k_db / 10),
            maximum_doppler_shift=100.0,
            rng=rng,
            direct_path_initial_phase=rng.uniform(0, 2 * np.pi),
        )
        out.append(ch.path_gains(n_samp)[0])
    return np.concatenate(out)


@pytest.mark.parametrize("k_db", [0.0, 5.0, 10.0])
def test_k_factor_estimate_and_pdf(k_db):
    h = _envelope_samples(k_db, seed=int(k_db) + 1)
    assert abs(np.mean(np.abs(h) ** 2) - 1.0) < 0.05
    k_est_db = 10 * np.log10(estimate_k_factor(h))
    assert abs(k_est_db - k_db) < 1.0
    r = np.abs(h)
    hist, edges = np.histogram(r, bins=60, density=True)
    centres = 0.5 * (edges[1:] + edges[:-1])
    pdf = rician_pdf(centres, 10 ** (k_db / 10))
    # Total-variation style distance between the histogram and the theoretical PDF.
    tv = 0.5 * np.sum(np.abs(hist - pdf) * np.diff(edges))
    assert tv < 0.05


def test_flat_channel_applies_gain():
    rng = np.random.default_rng(0)
    ch = RicianChannel(5e6, k_factor=10.0, maximum_doppler_shift=50.0, rng=rng)
    x = np.ones(1024, dtype=complex)
    y = ch(x)
    assert np.allclose(y, ch.last_path_gains[0])


def test_tdl_path_power_normalisation():
    ch = RicianChannel(5e6, path_delays=(0.0, 400e-9), average_path_gains=(0.0, -3.0))
    assert np.isclose(ch.path_powers.sum(), 1.0)
    y = ch(np.ones(256, dtype=complex))
    assert y.shape == (256,)
