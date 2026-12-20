"""Two-dimensional ascent trajectory simulation (planar, flat Earth).

Model
-----
* State: ``(x, y, vx, vy, mass)`` -- downrange distance, altitude,
  velocity components and total vehicle mass, all SI.
* **Flat Earth**: gravity always points in ``-y`` with magnitude
  ``g(y) = g0 * (Re / (Re + y))^2``.  Earth curvature and rotation are
  ignored, so this cannot truly insert into orbit; it is an ascent /
  suborbital-arc model whose speeds can still be orbit-*like*.
* Atmosphere: exponential density ``rho(y) = rho0 * exp(-y / H)``
  (see :mod:`rocket_lab.atmosphere`).
* Drag: ``F_drag = 0.5 * rho * v^2 * Cd * A`` opposite the velocity.
* Thrust direction (pitch program), two modes:
    - ``"program"`` (default): thrust starts vertical, stays vertical for
      ``vertical_rise_s``, then the pitch angle from vertical ramps
      smoothly (cosine profile) to ``final_pitch_deg`` by
      ``pitch_end_s`` and stays there.  Open-loop and predictable.
    - ``"gravity_turn"``: vertical rise, a short pitch-kick ramp to
      ``kick_deg``, then thrust aligned with the velocity vector so
      gravity naturally bends the trajectory over.
* Stages burn bottom-first at constant thrust / ``Isp``.  When a stage's
  propellant is exhausted its dry mass is dropped (separation event) and
  the next stage ignites immediately; the final stage's dry mass stays
  attached to the payload.
* Integration: classic fixed-step RK4.  Steps are truncated at stage
  burnout so propellant never goes negative.
* Stop conditions: ``max_time_s``, ground impact (``y < 0`` after
  liftoff), or -- if ``stop_at_apogee`` -- apogee after final burnout
  (``vy`` crossing below zero).
* Loss bookkeeping (powered flight only): gravity loss
  ``integral g(y) * vy / v dt`` and drag loss
  ``integral |a_drag| dt``, accumulated with the trapezoidal rule on the
  recorded samples.  These are estimates for the delta-v budget, in the
  usual textbook sense.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .atmosphere import density, gravity
from .constants import G0
from .propulsion import mass_flow_rate
from .staging import Stage, multistage_delta_v


@dataclass(frozen=True)
class RocketStage:
    """A stage with an engine: masses kg, ``isp_s`` s, ``thrust_n`` N."""

    name: str
    dry_mass_kg: float
    propellant_mass_kg: float
    isp_s: float
    thrust_n: float

    def __post_init__(self) -> None:
        if self.dry_mass_kg < 0 or self.propellant_mass_kg < 0:
            raise ValueError("stage masses must be >= 0")
        if self.isp_s <= 0 or self.thrust_n <= 0:
            raise ValueError("isp_s and thrust_n must be positive")

    @property
    def total_mass_kg(self) -> float:
        return self.dry_mass_kg + self.propellant_mass_kg

    @property
    def mass_flow_kg_s(self) -> float:
        return mass_flow_rate(self.thrust_n, self.isp_s)

    @property
    def burn_time_s(self) -> float:
        return self.propellant_mass_kg / self.mass_flow_kg_s

    def as_stage(self) -> Stage:
        return Stage(
            self.name, self.dry_mass_kg, self.propellant_mass_kg, self.isp_s
        )


@dataclass(frozen=True)
class SimConfig:
    """Simulation settings; defaults describe the demo ascent."""

    dt_s: float = 0.25
    max_time_s: float = 900.0
    drag_coefficient: float = 0.3
    reference_area_m2: float = 7.0
    pitch_mode: str = "program"  # "program" or "gravity_turn"
    vertical_rise_s: float = 10.0
    pitch_end_s: float = 220.0
    final_pitch_deg: float = 85.0
    kick_deg: float = 4.0
    kick_duration_s: float = 10.0
    stop_at_apogee: bool = True

    def __post_init__(self) -> None:
        if self.dt_s <= 0 or self.max_time_s <= 0:
            raise ValueError("dt_s and max_time_s must be positive")
        if self.drag_coefficient < 0 or self.reference_area_m2 < 0:
            raise ValueError("drag_coefficient and reference_area_m2 must be >= 0")
        if self.pitch_mode not in ("program", "gravity_turn"):
            raise ValueError("pitch_mode must be 'program' or 'gravity_turn'")
        if self.pitch_end_s <= self.vertical_rise_s:
            raise ValueError("pitch_end_s must exceed vertical_rise_s")


@dataclass
class TrajectoryResult:
    """Recorded time series plus headline numbers for one simulation."""

    times_s: list[float] = field(default_factory=list)
    x_m: list[float] = field(default_factory=list)
    y_m: list[float] = field(default_factory=list)
    vx_m_s: list[float] = field(default_factory=list)
    vy_m_s: list[float] = field(default_factory=list)
    mass_kg: list[float] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    gravity_loss_m_s: float = 0.0
    drag_loss_m_s: float = 0.0
    ideal_delta_v_m_s: float = 0.0
    stop_reason: str = ""

    @property
    def speeds_m_s(self) -> list[float]:
        return [math.hypot(vx, vy) for vx, vy in zip(self.vx_m_s, self.vy_m_s)]

    @property
    def apogee_m(self) -> float:
        return max(self.y_m) if self.y_m else 0.0

    @property
    def max_speed_m_s(self) -> float:
        return max(self.speeds_m_s) if self.times_s else 0.0

    @property
    def final_speed_m_s(self) -> float:
        return self.speeds_m_s[-1] if self.times_s else 0.0

    @property
    def downrange_m(self) -> float:
        return self.x_m[-1] if self.x_m else 0.0

    def summary(self) -> dict:
        """Headline numbers as a plain dict (SI units)."""
        return {
            "apogee_m": self.apogee_m,
            "max_speed_m_s": self.max_speed_m_s,
            "final_speed_m_s": self.final_speed_m_s,
            "downrange_m": self.downrange_m,
            "flight_time_s": self.times_s[-1] if self.times_s else 0.0,
            "ideal_delta_v_m_s": self.ideal_delta_v_m_s,
            "gravity_loss_m_s": self.gravity_loss_m_s,
            "drag_loss_m_s": self.drag_loss_m_s,
            "stop_reason": self.stop_reason,
            "events": list(self.events),
        }


def pitch_angle_rad(t_s: float, config: SimConfig) -> float:
    """Programmed pitch angle from vertical (rad) at time ``t_s``.

    Cosine ramp from 0 to ``final_pitch_deg`` between ``vertical_rise_s``
    and ``pitch_end_s``; vertical before, constant after.
    """
    if t_s <= config.vertical_rise_s:
        return 0.0
    final = math.radians(config.final_pitch_deg)
    if t_s >= config.pitch_end_s:
        return final
    fraction = (t_s - config.vertical_rise_s) / (
        config.pitch_end_s - config.vertical_rise_s
    )
    return final * 0.5 * (1.0 - math.cos(math.pi * fraction))


def rk4_step(derivative, state: tuple[float, ...], t: float, dt: float):
    """One classic Runge-Kutta 4 step for ``dstate/dt = derivative(t, state)``."""
    k1 = derivative(t, state)
    s2 = tuple(s + 0.5 * dt * k for s, k in zip(state, k1))
    k2 = derivative(t + 0.5 * dt, s2)
    s3 = tuple(s + 0.5 * dt * k for s, k in zip(state, k2))
    k3 = derivative(t + 0.5 * dt, s3)
    s4 = tuple(s + dt * k for s, k in zip(state, k3))
    k4 = derivative(t + dt, s4)
    return tuple(
        s + dt * (a + 2.0 * b + 2.0 * c + d) / 6.0
        for s, a, b, c, d in zip(state, k1, k2, k3, k4)
    )


def demo_vehicle() -> tuple[list[RocketStage], float]:
    """A generic, illustrative two-stage vehicle (NOT a real rocket).

    Round, internally consistent numbers chosen so the ideal delta-v is
    roughly orbit-class (~9.5 km/s before losses): a 500 kg payload, a
    first stage with Isp 280 s and a second stage with Isp 320 s.  These
    Isp values are in the typical range for chemical stages but are not
    the specification of any specific real engine or vehicle.
    """
    stages = [
        RocketStage(
            name="stage-1",
            dry_mass_kg=4_000.0,
            propellant_mass_kg=36_000.0,
            isp_s=280.0,
            thrust_n=700_000.0,
        ),
        RocketStage(
            name="stage-2",
            dry_mass_kg=1_000.0,
            propellant_mass_kg=9_000.0,
            isp_s=320.0,
            thrust_n=180_000.0,
        ),
    ]
    return stages, 500.0  # payload mass, kg


def simulate(
    stages: list[RocketStage],
    payload_mass_kg: float,
    config: SimConfig | None = None,
    *,
    initial_state: tuple[float, float, float, float] | None = None,
) -> TrajectoryResult:
    """Simulate an ascent.  Stages are listed bottom first.

    ``initial_state`` optionally overrides ``(x, y, vx, vy)`` at t = 0
    (used by tests for projectile / free-fall cases); mass always starts
    at the full stack mass.
    """
    config = config or SimConfig()
    if payload_mass_kg < 0:
        raise ValueError("payload_mass_kg must be >= 0")
    total_mass = payload_mass_kg + sum(s.total_mass_kg for s in stages)
    if total_mass <= 0:
        raise ValueError("vehicle must have some mass")
    if stages and initial_state is None:
        weight = total_mass * G0
        if stages[0].thrust_n <= weight:
            raise ValueError(
                f"first-stage thrust {stages[0].thrust_n:.0f} N does not "
                f"exceed liftoff weight {weight:.0f} N"
            )

    result = TrajectoryResult(
        ideal_delta_v_m_s=(
            multistage_delta_v([s.as_stage() for s in stages], payload_mass_kg)
            if stages
            else 0.0
        )
    )

    x0, y0, vx0, vy0 = initial_state or (0.0, 0.0, 0.0, 0.0)
    state = (x0, y0, vx0, vy0, total_mass)
    t = 0.0
    stage_index = 0  # currently burning stage; == len(stages) when done

    def inert_mass(idx: int) -> float:
        """Mass that remains when stage ``idx`` has burned all propellant."""
        return (
            payload_mass_kg
            + stages[idx].dry_mass_kg
            + sum(s.total_mass_kg for s in stages[idx + 1 :])
        )

    def record(t_now: float, st: tuple[float, ...]) -> None:
        result.times_s.append(t_now)
        result.x_m.append(st[0])
        result.y_m.append(st[1])
        result.vx_m_s.append(st[2])
        result.vy_m_s.append(st[3])
        result.mass_kg.append(st[4])

    # Loss-rate samples for trapezoidal integration (powered flight only).
    loss_samples: list[tuple[float, float, float]] = []  # t, grav rate, drag rate

    def loss_rates(st: tuple[float, ...]) -> tuple[float, float]:
        _, y, vx, vy, mass = st
        speed = math.hypot(vx, vy)
        grav_rate = gravity(max(y, 0.0)) * (vy / speed if speed > 1e-9 else 1.0)
        rho = density(max(y, 0.0))
        drag_accel = (
            0.5 * rho * speed**2 * config.drag_coefficient
            * config.reference_area_m2 / mass
        )
        return grav_rate, drag_accel

    record(t, state)
    result.events.append(
        {"event": "liftoff", "time_s": 0.0, "altitude_m": y0, "speed_m_s": math.hypot(vx0, vy0)}
    )
    if stage_index < len(stages):
        loss_samples.append((t, *loss_rates(state)))

    stop_reason = "max_time"
    while t < config.max_time_s - 1e-12:
        burning = stage_index < len(stages)
        if burning:
            prop_remaining = state[4] - inert_mass(stage_index)
            if prop_remaining <= 1e-9:
                spent = stages[stage_index]
                is_final = stage_index == len(stages) - 1
                if not is_final:
                    # Separate the spent stage and ignite the next one.
                    # The final stage's dry mass stays with the payload.
                    state = (*state[:4], state[4] - spent.dry_mass_kg)
                    result.events.append(
                        {
                            "event": f"{spent.name} separation",
                            "time_s": t,
                            "altitude_m": state[1],
                            "speed_m_s": math.hypot(state[2], state[3]),
                        }
                    )
                stage_index += 1
                record(t, state)
                if stage_index >= len(stages):
                    result.events.append(
                        {
                            "event": "final burnout",
                            "time_s": t,
                            "altitude_m": state[1],
                            "speed_m_s": math.hypot(state[2], state[3]),
                        }
                    )
                continue

        current = stages[stage_index] if burning else None
        idx_snapshot = stage_index

        def derivative(t_now: float, st: tuple[float, ...]):
            _, y, vx, vy, mass = st
            speed = math.hypot(vx, vy)
            ax = ay = 0.0
            mdot = 0.0
            if current is not None and mass > inert_mass(idx_snapshot) + 1e-12:
                if config.pitch_mode == "gravity_turn" and t_now > (
                    config.vertical_rise_s + config.kick_duration_s
                ) and speed > 1e-9:
                    dir_x, dir_y = vx / speed, vy / speed
                elif config.pitch_mode == "gravity_turn":
                    # Pitch-kick ramp from vertical to kick_deg.
                    if t_now <= config.vertical_rise_s:
                        angle = 0.0
                    else:
                        frac = min(
                            1.0,
                            (t_now - config.vertical_rise_s)
                            / config.kick_duration_s,
                        )
                        angle = math.radians(config.kick_deg) * frac
                    dir_x, dir_y = math.sin(angle), math.cos(angle)
                else:
                    angle = pitch_angle_rad(t_now, config)
                    dir_x, dir_y = math.sin(angle), math.cos(angle)
                ax += current.thrust_n * dir_x / mass
                ay += current.thrust_n * dir_y / mass
                mdot = current.mass_flow_kg_s
            if speed > 1e-12 and config.drag_coefficient > 0:
                rho = density(max(y, 0.0))
                drag_factor = (
                    0.5 * rho * speed * config.drag_coefficient
                    * config.reference_area_m2 / mass
                )
                ax -= drag_factor * vx
                ay -= drag_factor * vy
            ay -= gravity(max(y, 0.0))
            return (vx, vy, ax, ay, -mdot)

        dt = min(config.dt_s, config.max_time_s - t)
        if current is not None:
            prop_remaining = state[4] - inert_mass(stage_index)
            dt = min(dt, prop_remaining / current.mass_flow_kg_s)
        if dt <= 1e-12:
            break
        state = rk4_step(derivative, state, t, dt)
        t += dt
        # Guard against tiny negative propellant from rounding.
        if current is not None:
            floor_mass = inert_mass(stage_index)
            if state[4] < floor_mass:
                state = (*state[:4], floor_mass)
        record(t, state)
        if stage_index < len(stages):
            loss_samples.append((t, *loss_rates(state)))

        if state[1] < 0.0 and t > 0.0:
            stop_reason = "ground_impact"
            break
        if (
            config.stop_at_apogee
            and stage_index >= len(stages)
            and state[3] < 0.0
            and state[1] > 0.0
        ):
            stop_reason = "apogee"
            break
    else:
        stop_reason = "max_time"

    result.stop_reason = stop_reason

    # Trapezoidal integration of the powered-flight loss rates.
    gravity_loss = drag_loss = 0.0
    for (t_a, g_a, d_a), (t_b, g_b, d_b) in zip(loss_samples, loss_samples[1:]):
        gravity_loss += 0.5 * (g_a + g_b) * (t_b - t_a)
        drag_loss += 0.5 * (d_a + d_b) * (t_b - t_a)
    result.gravity_loss_m_s = gravity_loss
    result.drag_loss_m_s = drag_loss
    return result
