import numpy as np
import pytest

from ntn.features.cumulants import cumulant_features
from ntn.features.extract import FEATURE_NAMES, extract_features
from ntn.features.preprocess import preprocess
from ntn.signals.modulation import constellation

FS = 5e6


def _symbols(scheme, n, rng):
    pts = constellation(scheme)
    return pts[rng.integers(0, len(pts), n)]


@pytest.mark.parametrize(
    "scheme,c40,c42",
    # Theoretical normalised cumulants: QPSK |C40| = 1, |C42| = 1; 16QAM 0.68, 0.68.
    [("qpsk", 1.0, 1.0), ("16qam", 0.68, 0.68)],
)
def test_cumulants_match_theory(scheme, c40, c42):
    rng = np.random.default_rng(0)
    x = preprocess(_symbols(scheme, 200_000, rng)[None, :])
    c = cumulant_features(x)[0]
    assert abs(c[1] - c40) < 0.02
    assert abs(c[3] - c42) < 0.02


def test_cumulants_near_zero_for_gaussian_noise():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((1, 200_000)) + 1j * rng.standard_normal((1, 200_000))
    c = cumulant_features(preprocess(w))[0]
    assert np.all(c[1:] < 0.05)


def test_features_are_scale_and_dc_invariant():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 1024)) + 1j * rng.standard_normal((4, 1024))
    a = extract_features(x, FS)
    b = extract_features(7.5 * x + (0.3 - 0.2j) * 7.5, FS)
    assert np.allclose(a, b, rtol=1e-4, atol=1e-5)


def test_feature_vector_shape_and_finite():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((10, 1024)) + 1j * rng.standard_normal((10, 1024))
    f = extract_features(x, FS)
    assert f.shape == (10, len(FEATURE_NAMES))
    assert 70 <= len(FEATURE_NAMES) <= 90
    assert np.isfinite(f).all()


def test_tone_features():
    """A pure tone: one PSD peak, high peak-to-median ratio, near-zero spectral entropy share."""
    t = np.arange(1024) / FS
    x = np.exp(2j * np.pi * 1.0e6 * t)[None, :]
    f = extract_features(x, FS)[0]
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    assert abs(f[idx["spec_centroid_mhz"]] - 1.0) < 0.05
    assert f[idx["psd_peak_to_median_db"]] > 40
    assert f[idx["papr_db"]] < 0.1
