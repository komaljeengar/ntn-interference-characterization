"""Per-frame random sampling of NTN platform parameters (Section 1.4)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ntn.channel.doppler import (
    SPEED_OF_LIGHT,
    doppler_closed_form,
    orbit_doppler,
    orbital_speed,
)
from ntn.config import ChannelConfig, PlatformConfig

PLATFORM_NAMES = ("LEO", "MEO", "GEO", "HAPS", "UAV")


def max_doppler_hz(p: PlatformConfig, fc_hz: float, min_elevation_deg: float) -> float:
    """Largest Doppler magnitude the profile can produce (at the lowest elevation)."""
    if p.kind == "orbit":
        return float(
            doppler_closed_form(
                orbital_speed(p.altitude_m[0]), fc_hz, p.altitude_m[0], min_elevation_deg
            )
        )
    if p.kind == "geostationary":
        return p.residual_doppler_hz
    return float(doppler_closed_form(p.speed_mps[1], fc_hz, p.altitude_m[0], min_elevation_deg))


def sample_platform_parameters(
    p: PlatformConfig, ch: ChannelConfig, fc_hz: float, rng: np.random.Generator
) -> dict[str, Any]:
    """Draw one realisation of the geometry, Doppler, CFO and fading parameters.

    Parameters
    ----------
    p : PlatformConfig
        Platform profile.
    ch : ChannelConfig
        Channel ranges (elevation, CFO, Doppler spread).
    fc_hz : float
        Carrier frequency used for the Doppler computation.
    rng : numpy.random.Generator
        Random source.

    Returns
    -------
    dict
        ``platform, altitude_m, elevation_deg, speed_mps, approaching, doppler_hz,
        doppler_rate_hz_s, cfo_hz, k_factor_db, max_doppler_spread_hz``.
    """
    elevation = rng.uniform(*ch.elevation_deg)
    altitude = rng.uniform(*p.altitude_m)
    approaching = bool(rng.integers(0, 2))
    k_over_c = fc_hz / SPEED_OF_LIGHT

    if p.kind == "orbit":
        speed = orbital_speed(altitude)
        doppler, rate = orbit_doppler(altitude, elevation, fc_hz, approaching)
        doppler, rate = float(doppler), float(rate)
    elif p.kind == "geostationary":
        speed = 0.0
        doppler = float(rng.uniform(-p.residual_doppler_hz, p.residual_doppler_hz))
        rate = 0.0
    else:
        # Aerial platform: closed-form Doppler with a random drift speed; the
        # Doppler rate comes from a random along-track acceleration, (fc / c) a.
        speed = rng.uniform(*p.speed_mps)
        sign = 1.0 if approaching else -1.0
        doppler = sign * float(doppler_closed_form(speed, fc_hz, altitude, elevation))
        rate = float(k_over_c * rng.uniform(-p.accel_mps2, p.accel_mps2))

    # Residual LO mismatch: U[-ppm, +ppm] * 1e-6 * fc.
    cfo = rng.uniform(-ch.cfo_ppm_max, ch.cfo_ppm_max) * 1e-6 * fc_hz

    return {
        "platform": p.name,
        "altitude_m": float(altitude),
        "elevation_deg": float(elevation),
        "speed_mps": float(speed),
        "approaching": approaching,
        "doppler_hz": doppler,
        "doppler_rate_hz_s": rate,
        "cfo_hz": float(cfo),
        "k_factor_db": float(rng.uniform(*p.k_factor_db)),
        "max_doppler_spread_hz": float(rng.uniform(*ch.max_doppler_spread_hz)),
    }
