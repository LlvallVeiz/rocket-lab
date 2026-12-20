"""Command-line interface for rocket-lab.

Subcommands
-----------
* ``deltav``   -- single-stage Tsiolkovsky calculation.
* ``stage``    -- demo-vehicle multi-stage breakdown + staging optimizer.
* ``simulate`` -- 2D ascent simulation of the generic demo vehicle.
* ``plot``     -- simulate and save altitude/velocity/mass plots as PNG.

Examples
--------
    python -m rocket_lab deltav --isp 300 --initial-mass 1000 --final-mass 400
    python -m rocket_lab stage --payload 500 --total-dv 9000
    python -m rocket_lab simulate
    python -m rocket_lab plot --output /tmp/rocket-lab.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .propulsion import burn_time, delta_v, exhaust_velocity, mass_flow_rate
from .staging import (
    gross_mass_kg,
    multistage_breakdown,
    optimize_staging,
)
from .trajectory import SimConfig, demo_vehicle, simulate


def _cmd_deltav(args: argparse.Namespace) -> int:
    if args.mass_ratio is not None:
        final_mass = args.initial_mass / args.mass_ratio
    else:
        final_mass = args.final_mass
    dv = delta_v(args.isp, args.initial_mass, final_mass)
    propellant = args.initial_mass - final_mass
    print(f"Isp:              {args.isp:.1f} s")
    print(f"Exhaust velocity: {exhaust_velocity(args.isp):.1f} m/s")
    print(f"Initial mass:     {args.initial_mass:.1f} kg")
    print(f"Final mass:       {final_mass:.1f} kg")
    print(f"Mass ratio:       {args.initial_mass / final_mass:.4f}")
    print(f"Propellant mass:  {propellant:.1f} kg")
    print(f"Delta-v:          {dv:.1f} m/s")
    if args.thrust is not None:
        mdot = mass_flow_rate(args.thrust, args.isp)
        print(f"Thrust:           {args.thrust:.0f} N")
        print(f"Mass flow rate:   {mdot:.2f} kg/s")
        print(
            "Burn time:        "
            f"{burn_time(propellant, thrust_n=args.thrust, isp_s=args.isp):.1f} s"
        )
    return 0


def _cmd_stage(args: argparse.Namespace) -> int:
    stages, demo_payload = demo_vehicle()
    plain_stages = [s.as_stage() for s in stages]
    print("Generic demo vehicle (illustrative, not a real rocket):")
    print(f"  payload: {demo_payload:.0f} kg, "
          f"gross mass: {gross_mass_kg(plain_stages, demo_payload):.0f} kg")
    total = 0.0
    for result in multistage_breakdown(plain_stages, demo_payload):
        total += result.delta_v_m_s
        print(
            f"  {result.name}: Isp {result.isp_s:.0f} s, "
            f"m0 {result.initial_mass_kg:.0f} kg -> "
            f"mf {result.final_mass_kg:.0f} kg, "
            f"mass ratio {result.mass_ratio:.3f}, "
            f"epsilon {result.structural_coefficient:.3f}, "
            f"delta-v {result.delta_v_m_s:.1f} m/s"
        )
    print(f"  total ideal delta-v: {total:.1f} m/s")
    print()
    print(
        f"Staging optimizer: payload {args.payload:.0f} kg, "
        f"total delta-v {args.total_dv:.0f} m/s, "
        f"Isp {args.isp} s, epsilon {args.epsilon}"
    )
    optimized = optimize_staging(
        args.total_dv, args.payload, list(args.isp), list(args.epsilon)
    )
    for i, (dv, mass) in enumerate(
        zip(optimized.stage_delta_vs_m_s, optimized.stage_masses_kg), start=1
    ):
        print(f"  stage {i}: delta-v {dv:.1f} m/s, own wet mass {mass:.1f} kg")
    print(f"  optimized gross mass:   {optimized.gross_mass_kg:.1f} kg")
    print(
        "  equal-split gross mass: "
        f"{optimized.equal_split_gross_mass_kg:.1f} kg"
    )
    return 0


def _run_demo_simulation(args: argparse.Namespace):
    stages, payload = demo_vehicle()
    config = SimConfig(
        dt_s=args.dt,
        max_time_s=args.max_time,
        drag_coefficient=0.0 if args.no_drag else args.cd,
        reference_area_m2=args.area,
        pitch_mode=args.pitch_mode,
    )
    return simulate(stages, payload, config)


def _cmd_simulate(args: argparse.Namespace) -> int:
    result = _run_demo_simulation(args)
    summary = result.summary()
    print("Generic two-stage demo vehicle (illustrative, not a real rocket)")
    for event in result.events:
        print(
            f"  {event['event']}: t={event['time_s']:.1f} s, "
            f"altitude={event['altitude_m'] / 1000:.1f} km, "
            f"speed={event['speed_m_s']:.0f} m/s"
        )
    print(f"Apogee:            {summary['apogee_m'] / 1000:.1f} km")
    print(f"Max velocity:      {summary['max_speed_m_s']:.0f} m/s")
    print(f"Downrange:         {summary['downrange_m'] / 1000:.1f} km")
    print(f"Flight time:       {summary['flight_time_s']:.1f} s "
          f"(stop: {summary['stop_reason']})")
    print("Delta-v budget (ideal, before losses):")
    print(f"  ideal delta-v:   {summary['ideal_delta_v_m_s']:.0f} m/s")
    print(f"  gravity loss:    {summary['gravity_loss_m_s']:.0f} m/s "
          "(powered flight estimate)")
    print(f"  drag loss:       {summary['drag_loss_m_s']:.0f} m/s "
          "(powered flight estimate)")
    print(
        "  ideal - losses:  "
        f"{summary['ideal_delta_v_m_s'] - summary['gravity_loss_m_s'] - summary['drag_loss_m_s']:.0f} m/s"
    )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    # Imported here so the other subcommands never need matplotlib.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = _run_demo_simulation(args)
    output = Path(args.output)
    if output.parent and not output.parent.exists():
        output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 9))
    axes[0].plot(result.times_s, [y / 1000 for y in result.y_m])
    axes[0].set_ylabel("Altitude (km)")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(result.times_s, result.speeds_m_s)
    axes[1].set_ylabel("Speed (m/s)")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(result.times_s, result.mass_kg)
    axes[2].set_ylabel("Mass (kg)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.3)
    fig.suptitle("rocket-lab demo ascent (generic illustrative vehicle)")
    fig.tight_layout()
    fig.savefig(output, dpi=120)
    plt.close(fig)
    print(f"Wrote plot to {output}")
    print(f"Apogee: {result.apogee_m / 1000:.1f} km, "
          f"max velocity: {result.max_speed_m_s:.0f} m/s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rocket-lab",
        description="Rocket propulsion, staging and 2D ascent simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("deltav", help="single-stage Tsiolkovsky calculation")
    p.add_argument("--isp", type=float, default=300.0, help="specific impulse (s)")
    p.add_argument("--initial-mass", type=float, default=1000.0, help="m0 (kg)")
    p.add_argument("--final-mass", type=float, default=400.0, help="mf (kg)")
    p.add_argument("--mass-ratio", type=float, default=None,
                   help="m0/mf; overrides --final-mass")
    p.add_argument("--thrust", type=float, default=None,
                   help="thrust (N); adds mass flow and burn time")
    p.set_defaults(func=_cmd_deltav)

    p = sub.add_parser("stage", help="multi-stage breakdown + optimizer")
    p.add_argument("--payload", type=float, default=500.0, help="payload (kg)")
    p.add_argument("--total-dv", type=float, default=9000.0,
                   help="total delta-v budget (m/s)")
    p.add_argument("--isp", type=float, nargs="+", default=[280.0, 320.0],
                   help="per-stage Isp (s), bottom first, 2-3 values")
    p.add_argument("--epsilon", type=float, nargs="+", default=[0.10, 0.10],
                   help="per-stage structural coefficient, bottom first")
    p.set_defaults(func=_cmd_stage)

    for name, help_text, func in (
        ("simulate", "simulate the demo two-stage ascent", _cmd_simulate),
        ("plot", "simulate and save altitude/velocity/mass plots", _cmd_plot),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--dt", type=float, default=0.25, help="time step (s)")
        p.add_argument("--max-time", type=float, default=900.0,
                       help="maximum simulated time (s)")
        p.add_argument("--cd", type=float, default=0.3, help="drag coefficient")
        p.add_argument("--area", type=float, default=7.0,
                       help="reference area (m^2)")
        p.add_argument("--no-drag", action="store_true", help="disable drag")
        p.add_argument("--pitch-mode", choices=["program", "gravity_turn"],
                       default="program", help="thrust direction program")
        if name == "plot":
            p.add_argument("--output", default="rocket-lab.png",
                           help="PNG output path")
        p.set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
