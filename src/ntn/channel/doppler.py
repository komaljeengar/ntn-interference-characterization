"""Doppler shift and Doppler rate from NTN platform geometry.

Geometry: a ground terminal on a spherical Earth (radius R_E) and a platform at
altitude h on a circular path whose ground track passes through the terminal
(an overhead pass). Earth rotation is neglected.

For an elevation angle e the Earth-centre angle between terminal and platform is

    psi = arccos(R_E cos(e) / R_s) - e,        R_s = R_E + h,

the slant range is d = sqrt(R_s^2 + R_E^2 - 2 R_s R_E cos psi), and with the
orbital angular rate w = v / R_s the range rate and range acceleration are

    d'  = R_s R_E w sin(psi) / d
    d'' = (R_s R_E w^2 cos(psi) - d'^2) / d.

Using the sine rule (sin(psi) / d = cos(e) / R_s), d' = v (R_E / R_s) cos(e), so
the Doppler shift is the closed form used in the specification:

    f_D = (v fc / c) (R_E / (R_E + h)) cos(e),     Doppler rate = -(fc / c) d''.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

SPEED_OF_LIGHT = 299_792_458.0  # m/s
EARTH_RADIUS = 6_371_000.0  # m, mean Earth radius
EARTH_MU = 3.986004418e14  # m^3/s^2, standard gravitational parameter


def orbital_speed(altitude_m: float) -> float:
    """Circular-orbit speed v = sqrt(mu / (R_E + h)) in m/s."""
    return float(np.sqrt(EARTH_MU / (EARTH_RADIUS + altitude_m)))


def doppler_closed_form(
    speed_mps: ArrayLike, fc_hz: float, altitude_m: ArrayLike, elevation_deg: ArrayLike
) -> np.ndarray:
    """Doppler magnitude f_D = (v fc / c) (R_E / (R_E + h)) cos(e) in Hz."""
    v = np.asarray(speed_mps, dtype=float)
    h = np.asarray(altitude_m, dtype=float)
    e = np.deg2rad(np.asarray(elevation_deg, dtype=float))
    return v * fc_hz / SPEED_OF_LIGHT * EARTH_RADIUS / (EARTH_RADIUS + h) * np.cos(e)


def overhead_pass_kinematics(
    altitude_m: float, elevation_deg: ArrayLike, speed_mps: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slant range, range rate and range acceleration of an overhead pass.

    Parameters
    ----------
    altitude_m : float
        Platform altitude h.
    elevation_deg : array_like
        Elevation angle(s) e in degrees, 0 < e <= 90.
    speed_mps : float, optional
        Platform speed along its path; defaults to the circular orbital speed.

    Returns
    -------
    d, d_dot, d_ddot : ndarray
        Range (m), range rate magnitude (m/s, receding branch) and range
        acceleration (m/s^2).
    """
    r_s = EARTH_RADIUS + altitude_m
    v = orbital_speed(altitude_m) if speed_mps is None else float(speed_mps)
    w = v / r_s
    e = np.deg2rad(np.asarray(elevation_deg, dtype=float))
    psi = np.arccos(EARTH_RADIUS * np.cos(e) / r_s) - e
    d = np.sqrt(r_s**2 + EARTH_RADIUS**2 - 2 * r_s * EARTH_RADIUS * np.cos(psi))
    d_dot = r_s * EARTH_RADIUS * w * np.sin(psi) / d
    d_ddot = (r_s * EARTH_RADIUS * w**2 * np.cos(psi) - d_dot**2) / d
    return d, d_dot, d_ddot


def orbit_doppler(
    altitude_m: float,
    elevation_deg: ArrayLike,
    fc_hz: float,
    approaching: ArrayLike = True,
    speed_mps: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Doppler shift and Doppler rate for an orbiting platform.

    Returns
    -------
    doppler_hz, doppler_rate_hz_s : ndarray
        f_D = -(fc / c) d' (positive while approaching) and the rate
        -(fc / c) d'' (negative over a pass: the Doppler decreases with time).
    """
    _, d_dot, d_ddot = overhead_pass_kinematics(altitude_m, elevation_deg, speed_mps)
    sign = np.where(np.asarray(approaching), 1.0, -1.0)
    k = fc_hz / SPEED_OF_LIGHT
    return sign * k * d_dot, -k * d_ddot
