import numpy as np
import pytest

from ntn.channel.doppler import doppler_closed_form, orbit_doppler, orbital_speed
from ntn.channel.platforms import max_doppler_hz, sample_platform_parameters


def test_geometry_matches_closed_form():
    e = np.linspace(10, 90, 33)
    for h in (600e3, 10_000e3):
        fd, _ = orbit_doppler(h, e, 2e9, approaching=True)
        assert np.allclose(fd, doppler_closed_form(orbital_speed(h), 2e9, h, e), rtol=1e-9)


def test_orbit_speeds():
    assert abs(orbital_speed(600e3) - 7560) < 20
    assert abs(orbital_speed(10_000e3) - 4934) < 20


@pytest.mark.parametrize(
    "name,expected,tol",
    [
        ("LEO", 45.4e3, 1.0e3),
        ("MEO", 12.6e3, 0.6e3),
        ("GEO", 5.0, 1e-9),
        ("HAPS", 197.0, 3.0),
        ("UAV", 197.0, 3.0),
    ],
)
def test_max_doppler_per_platform(cfg, name, expected, tol):
    fd = max_doppler_hz(cfg.channel.platforms[name], cfg.signal.fc_hz, 10.0)
    assert abs(fd - expected) < tol


def test_leo_doppler_rate_at_zenith():
    _, rate = orbit_doppler(600e3, 90.0, 2e9)
    assert -620 < rate < -560


def test_sampled_parameters_within_ranges(cfg, rng):
    for name, p in cfg.channel.platforms.items():
        bound = max_doppler_hz(p, cfg.signal.fc_hz, cfg.channel.elevation_deg[0])
        for _ in range(200):
            d = sample_platform_parameters(p, cfg.channel, cfg.signal.fc_hz, rng)
            assert abs(d["doppler_hz"]) <= bound + 1e-6
            assert abs(d["cfo_hz"]) <= cfg.channel.cfo_ppm_max * 1e-6 * cfg.signal.fc_hz
            assert p.k_factor_db[0] <= d["k_factor_db"] <= p.k_factor_db[1]
