import numpy as np
import pytest

from ntn.signals.modulation import bits_per_symbol, constellation, demap, map_bits


@pytest.mark.parametrize("scheme", ["qpsk", "16qam"])
def test_unit_average_energy(scheme):
    pts = constellation(scheme)
    assert len(pts) == 2 ** bits_per_symbol(scheme)
    assert np.isclose(np.mean(np.abs(pts) ** 2), 1.0)


@pytest.mark.parametrize("scheme", ["qpsk", "16qam"])
def test_map_demap_roundtrip(scheme, rng):
    bits = rng.integers(0, 2, 4000 * bits_per_symbol(scheme)).astype(np.uint8)
    assert np.array_equal(demap(map_bits(bits, scheme), scheme), bits)


@pytest.mark.parametrize("scheme", ["qpsk", "16qam"])
def test_gray_property(scheme):
    """Nearest neighbours (minimum distance) differ in exactly one bit."""
    k = bits_per_symbol(scheme)
    pts = constellation(scheme)
    labels = np.arange(2**k)
    d = np.abs(pts[:, None] - pts[None, :])
    dmin = np.min(d[d > 1e-9])
    for a in range(len(pts)):
        for b in range(len(pts)):
            if a != b and np.isclose(d[a, b], dmin):
                assert bin(labels[a] ^ labels[b]).count("1") == 1
