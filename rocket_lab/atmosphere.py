"""Atmosphere and gravity models.

Models (deliberately simple, and labelled as approximations)
------------------------------------------------------------
* Density: exponential atmosphere ``rho(h) = rho0 * exp(-h / H)`` with
  ``rho0 = 1.225 kg/m^3`` and scale height ``H = 8 500 m``.  This is a
  documented approximation: the real atmosphere's scale height varies
  with altitude, temperature and weather.
* Pressure: same exponential form from ``p0 = 101 325 Pa`` (approximation).
* Gravity: inverse-square ``g(h) = g0 * (Re / (Re + h))^2`` with mean
  Earth radius ``Re = 6 371 000 m``.  At ``h = Re`` this gives ``g0 / 4``.
* Speed of sound: ``a = sqrt(gamma * R * T)`` with a linear temperature
  lapse rate in the troposphere, floored at the tropopause temperature.
  Approximate; provided for Mach-number estimates only.
"""

from __future__ import annotations

import math

from .constants import (
    EARTH_RADIUS_M,
    G0,
    GAMMA_AIR,
    GAS_CONSTANT_AIR,
    SCALE_HEIGHT_M,
    SEA_LEVEL_DENSITY_KG_M3,
    SEA_LEVEL_PRESSURE_PA,
    SEA_LEVEL_TEMPERATURE_K,
    TEMPERATURE_LAPSE_RATE_K_PER_M,
    TROPOPAUSE_TEMPERATURE_K,
)


def _check_altitude(altitude_m: float) -> float:
    if not math.isfinite(altitude_m) or altitude_m < 0:
        raise ValueError(f"altitude_m must be >= 0, got {altitude_m!r}")
    return float(altitude_m)


def density(altitude_m: float) -> float:
    """Air density in kg/m^3: ``rho0 * exp(-h / H)`` (approximation)."""
    h = _check_altitude(altitude_m)
    return SEA_LEVEL_DENSITY_KG_M3 * math.exp(-h / SCALE_HEIGHT_M)


def pressure(altitude_m: float) -> float:
    """Air pressure in Pa: ``p0 * exp(-h / H)`` (approximation)."""
    h = _check_altitude(altitude_m)
    return SEA_LEVEL_PRESSURE_PA * math.exp(-h / SCALE_HEIGHT_M)


def gravity(altitude_m: float) -> float:
    """Gravitational acceleration in m/s^2: ``g0 * (Re / (Re + h))^2``."""
    h = _check_altitude(altitude_m)
    return G0 * (EARTH_RADIUS_M / (EARTH_RADIUS_M + h)) ** 2


def temperature(altitude_m: float) -> float:
    """Approximate air temperature in kelvin (linear lapse, floored)."""
    h = _check_altitude(altitude_m)
    return max(
        SEA_LEVEL_TEMPERATURE_K - TEMPERATURE_LAPSE_RATE_K_PER_M * h,
        TROPOPAUSE_TEMPERATURE_K,
    )


def speed_of_sound(altitude_m: float) -> float:
    """Approximate speed of sound in m/s: ``sqrt(gamma * R * T)``."""
    return math.sqrt(GAMMA_AIR * GAS_CONSTANT_AIR * temperature(altitude_m))


def dynamic_pressure(altitude_m: float, speed_m_s: float) -> float:
    """Dynamic pressure ``q = 0.5 * rho * v^2`` in Pa."""
    if not math.isfinite(speed_m_s) or speed_m_s < 0:
        raise ValueError(f"speed_m_s must be >= 0, got {speed_m_s!r}")
    return 0.5 * density(altitude_m) * speed_m_s**2


def drag_force(
    altitude_m: float,
    speed_m_s: float,
    drag_coefficient: float,
    reference_area_m2: float,
) -> float:
    """Drag force magnitude in N: ``0.5 * rho * v^2 * Cd * A``."""
    if drag_coefficient < 0 or reference_area_m2 < 0:
        raise ValueError("drag_coefficient and reference_area_m2 must be >= 0")
    return (
        dynamic_pressure(altitude_m, speed_m_s)
        * drag_coefficient
        * reference_area_m2
    )
