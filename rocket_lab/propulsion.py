"""Single-stage rocket propulsion: the Tsiolkovsky rocket equation.

Core relations (SI units throughout)
------------------------------------
* Exhaust velocity:        ``ve = Isp * g0``                       [m/s]
* Tsiolkovsky delta-v:     ``dv = Isp * g0 * ln(m0 / mf)``         [m/s]
* Thrust:                  ``F  = mdot * Isp * g0``                [N]
* Mass flow rate:          ``mdot = F / (Isp * g0)``               [kg/s]
* Burn time:               ``tb = m_prop / mdot``                  [s]

where ``Isp`` is specific impulse in seconds, ``g0 = 9.80665 m/s^2`` is
standard gravity, ``m0`` is the initial (wet) mass and ``mf`` the final
(dry + payload) mass.  These relations assume constant ``Isp`` and no
external forces; gravity and drag losses are handled separately in
:mod:`rocket_lab.trajectory`.
"""

from __future__ import annotations

import math

from .constants import G0


def _positive(name: str, value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _non_negative(name: str, value: float) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return float(value)


def exhaust_velocity(isp_s: float) -> float:
    """Effective exhaust velocity ``ve = Isp * g0`` in m/s."""
    return _positive("isp_s", isp_s) * G0


def delta_v(isp_s: float, initial_mass_kg: float, final_mass_kg: float) -> float:
    """Tsiolkovsky delta-v in m/s: ``Isp * g0 * ln(m0 / mf)``."""
    isp = _positive("isp_s", isp_s)
    m0 = _positive("initial_mass_kg", initial_mass_kg)
    mf = _positive("final_mass_kg", final_mass_kg)
    if mf > m0:
        raise ValueError("final_mass_kg must not exceed initial_mass_kg")
    return isp * G0 * math.log(m0 / mf)


def delta_v_from_mass_ratio(isp_s: float, mass_ratio: float) -> float:
    """Delta-v in m/s from a mass ratio ``m0 / mf`` (>= 1)."""
    isp = _positive("isp_s", isp_s)
    ratio = _positive("mass_ratio", mass_ratio)
    if ratio < 1.0:
        raise ValueError("mass_ratio must be >= 1")
    return isp * G0 * math.log(ratio)


def mass_ratio_for_delta_v(isp_s: float, delta_v_m_s: float) -> float:
    """Mass ratio ``m0 / mf = exp(dv / (Isp * g0))`` needed for a delta-v."""
    isp = _positive("isp_s", isp_s)
    dv = _non_negative("delta_v_m_s", delta_v_m_s)
    return math.exp(dv / (isp * G0))


def propellant_mass_for_delta_v(
    isp_s: float, initial_mass_kg: float, delta_v_m_s: float
) -> float:
    """Propellant mass (kg) burned to gain ``delta_v_m_s`` from ``m0``.

    ``m_prop = m0 * (1 - exp(-dv / (Isp * g0)))``
    """
    isp = _positive("isp_s", isp_s)
    m0 = _positive("initial_mass_kg", initial_mass_kg)
    dv = _non_negative("delta_v_m_s", delta_v_m_s)
    return m0 * (1.0 - math.exp(-dv / (isp * G0)))


def final_mass_for_delta_v(
    isp_s: float, initial_mass_kg: float, delta_v_m_s: float
) -> float:
    """Final mass (kg) after gaining ``delta_v_m_s`` starting from ``m0``."""
    m0 = _positive("initial_mass_kg", initial_mass_kg)
    return m0 - propellant_mass_for_delta_v(isp_s, m0, delta_v_m_s)


def initial_mass_for_delta_v(
    isp_s: float, final_mass_kg: float, delta_v_m_s: float
) -> float:
    """Initial mass (kg) needed so that ``mf`` remains after the burn."""
    mf = _positive("final_mass_kg", final_mass_kg)
    return mf * mass_ratio_for_delta_v(isp_s, delta_v_m_s)


def thrust(mass_flow_kg_s: float, isp_s: float) -> float:
    """Thrust in newtons: ``F = mdot * Isp * g0``."""
    mdot = _non_negative("mass_flow_kg_s", mass_flow_kg_s)
    return mdot * exhaust_velocity(isp_s)


def mass_flow_rate(thrust_n: float, isp_s: float) -> float:
    """Propellant mass flow rate in kg/s: ``mdot = F / (Isp * g0)``."""
    force = _non_negative("thrust_n", thrust_n)
    return force / exhaust_velocity(isp_s)


def burn_time(
    propellant_mass_kg: float,
    *,
    thrust_n: float | None = None,
    isp_s: float | None = None,
    mass_flow_kg_s: float | None = None,
) -> float:
    """Burn time in seconds for a propellant load.

    Provide either ``mass_flow_kg_s`` directly, or both ``thrust_n`` and
    ``isp_s`` (from which the mass flow rate is derived).
    """
    prop = _non_negative("propellant_mass_kg", propellant_mass_kg)
    if mass_flow_kg_s is not None:
        mdot = _positive("mass_flow_kg_s", mass_flow_kg_s)
    elif thrust_n is not None and isp_s is not None:
        mdot = mass_flow_rate(thrust_n, isp_s)
        if mdot <= 0:
            raise ValueError("thrust_n must be positive to define a burn time")
    else:
        raise ValueError(
            "provide mass_flow_kg_s, or both thrust_n and isp_s"
        )
    return prop / mdot
