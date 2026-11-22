import numpy as np

from ntn.viz.signal_plots import welch_psd_db


def test_welch_psd_has_no_dc_notch(rng):
    """White noise must have a flat PSD, including the DC bin (no per-segment detrending)."""
    x = rng.standard_normal(1 << 16) + 1j * rng.standard_normal(1 << 16)
    f, p = welch_psd_db(x, 5e6, nperseg=128)
    dc = p[np.argmin(np.abs(f))]
    assert abs(dc - np.median(p)) < 1.0
