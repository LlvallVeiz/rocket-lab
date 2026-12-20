# rocket-lab

Rocket propulsion, multi-stage delta-v accounting with a staging
optimizer, and a two-dimensional ascent trajectory simulator — built from
scratch in Python 3.12. The core uses only the standard library;
`matplotlib` is needed solely for the `plot` subcommand.

The demo vehicle is a **generic, illustrative** two-stage rocket with
round, internally consistent numbers. It is not the specification of any
real rocket or engine. Its stage specific impulses (280 s and 320 s) are
in the typical range for chemical stages, nothing more specific is claimed.

## What it does

- **Propulsion** — Tsiolkovsky rocket equation, exhaust velocity, thrust,
  propellant mass flow rate, burn time, and propellant mass for a target
  delta-v.
- **Staging** — per-stage delta-v breakdown of a stack (payload + upper
  stages ride as inert mass), structural coefficients, and a grid-search
  optimizer that splits a total delta-v budget across 2–3 stages to
  minimise gross (liftoff) mass for a fixed payload, per-stage `Isp` and
  per-stage structural coefficient.
- **Atmosphere** — exponential density/pressure model, inverse-square
  gravity, approximate speed of sound, dynamic pressure and drag force.
- **Trajectory** — planar 2D ascent integrated with classic RK4: thrust
  pitch program (or gravity-turn mode), aerodynamic drag, altitude-varying
  gravity, stage separation events, stop at apogee / ground impact /
  max time, and a delta-v budget with estimated gravity and drag losses.

## Formulas (SI units)

| Quantity | Formula | Units |
|---|---|---|
| Standard gravity | `g0 = 9.80665` (exact conventional value) | m/s² |
| Exhaust velocity | `ve = Isp · g0` | m/s |
| Delta-v (Tsiolkovsky) | `Δv = Isp · g0 · ln(m0 / mf)` | m/s |
| Mass ratio for a Δv | `m0 / mf = exp(Δv / (Isp · g0))` | — |
| Propellant for a Δv | `m_prop = m0 · (1 − exp(−Δv / (Isp · g0)))` | kg |
| Thrust | `F = ṁ · Isp · g0` | N |
| Mass flow rate | `ṁ = F / (Isp · g0)` | kg/s |
| Burn time | `t_b = m_prop / ṁ` | s |
| Stage structural coefficient | `ε = m_dry / (m_dry + m_prop)` | — |
| Stage own mass (optimizer) | `S = M·(λ − 1) / (1 − λ·ε)`, `λ = exp(Δv_stage / (Isp · g0))`, `M` = mass above the stage | kg |
| Air density | `ρ(h) = ρ0 · exp(−h / H)`, `ρ0 = 1.225 kg/m³`, `H = 8500 m` | kg/m³ |
| Gravity | `g(h) = g0 · (Re / (Re + h))²`, `Re = 6 371 000 m` | m/s² |
| Drag force | `F_drag = ½ · ρ · v² · Cd · A`, opposite the velocity | N |
| Gravity loss (estimate) | `∫ g(h) · (vy / v) dt` over powered flight | m/s |
| Drag loss (estimate) | `∫ |a_drag| dt` over powered flight | m/s |

Multi-stage delta-v is the sum of the per-stage values, where each stage's
initial mass includes the payload and every (wet) stage above it, and its
final mass is that minus the stage's own propellant.

## Assumptions and limits

- **Flat Earth** in the trajectory model: gravity always points in `−y`
  (magnitude varies with altitude). Earth curvature and rotation are
  ignored, so the simulator models an ascent / suborbital arc; speeds can
  be orbit-like but true orbit insertion is out of scope.
- **Exponential atmosphere** with a fixed 8500 m scale height — a standard
  approximation; the real scale height varies with altitude and weather.
- **Pitch program** (default): thrust is vertical for the first 10 s, then
  the pitch angle from vertical ramps smoothly (cosine profile) to 85° by
  t = 220 s. The alternative `gravity_turn` mode does a short pitch kick
  and then aligns thrust with the velocity vector.
- Constant thrust and `Isp` per stage, instant stage separation and
  ignition, no wind, no thrust vectoring losses beyond the pitch program,
  constant drag coefficient and reference area.
- The staging optimizer is an idealised textbook model: it ignores
  gravity/drag losses, thrust sizing, propellant residuals and margins.
  A stage can deliver at most `Δv < −Isp · g0 · ln(ε)`; infeasible splits
  are rejected/skipped.
- Loss figures are powered-flight integral estimates for budgeting, not
  exact bookkeeping (in `program` mode there is additional steering loss
  because thrust is not aligned with velocity).

## Demo vehicle

Generic illustrative vehicle: 500 kg payload; stage 1 dry 4 000 kg /
propellant 36 000 kg / Isp 280 s / thrust 700 kN; stage 2 dry 1 000 kg /
propellant 9 000 kg / Isp 320 s / thrust 180 kN; `Cd = 0.3`, reference
area 7 m². Gross mass 50 500 kg, ideal delta-v ≈ 9 533 m/s. A default
simulation reaches apogee ≈ 264 km at max speed ≈ 7 535 m/s, with
estimated powered-flight gravity loss ≈ 1 774 m/s and drag loss
≈ 112 m/s.

## Usage

Requires Python 3.12+. Run from the project directory:

```bash
# Single-stage Tsiolkovsky calculation
python3 -m rocket_lab deltav --isp 300 --initial-mass 1000 --final-mass 400 --thrust 50000

# Multi-stage breakdown of the demo vehicle + staging optimizer
python3 -m rocket_lab stage --payload 500 --total-dv 9000
python3 -m rocket_lab stage --payload 500 --total-dv 9500 --isp 280 320 340 --epsilon 0.10 0.10 0.12

# Simulate the demo two-stage ascent (add --pitch-mode gravity_turn or --no-drag to compare)
python3 -m rocket_lab simulate

# Simulate and save altitude / velocity / mass vs time plots as PNG
python3 -m rocket_lab plot --output /tmp/rocket-lab.png
```

Every subcommand accepts `--help` for its options.

## Module map

```
rocket_lab/
  __init__.py     public API re-exports
  __main__.py     python -m rocket_lab entry point
  constants.py    g0, Earth radius, atmosphere constants (with sources)
  propulsion.py   Tsiolkovsky equation, thrust, mass flow, burn time
  staging.py      Stage, multi-stage breakdown, grid-search optimizer
  atmosphere.py   exponential density/pressure, gravity, speed of sound, drag
  trajectory.py   RocketStage, SimConfig, RK4 ascent simulation, demo vehicle
  cli.py          deltav / stage / simulate / plot subcommands
tests/
  test_rocket_lab.py   unittest suite (50 tests)
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The suite covers known Tsiolkovsky cases (e.g. Isp 300 s with mass ratio
`e` gives `Δv = 300 · g0`), mass-flow/burn-time relations, multi-stage
sums against hand calculations, optimizer behaviour (beats or matches the
equal split, respects constraints, favours the higher-Isp stage),
atmosphere/gravity reference values (including `g(Re) = g0/4`), RK4
accuracy (exponential decay, oscillator energy), projectile/free-fall
cases, drag reducing apogee, stage separation mass drop, demo-flight
sanity, and CLI smoke tests.
