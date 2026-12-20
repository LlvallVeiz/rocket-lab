"""Unit tests for rocket-lab.  Run: python3 -m unittest discover -s tests -v"""

import contextlib
import io
import math
import unittest

from rocket_lab import atmosphere, propulsion, staging, trajectory
from rocket_lab.cli import main
from rocket_lab.constants import EARTH_RADIUS_M, G0
from rocket_lab.staging import Stage
from rocket_lab.trajectory import RocketStage, SimConfig


class TestPropulsion(unittest.TestCase):
    def test_delta_v_mass_ratio_e(self):
        # Isp 300 s, mass ratio e -> dv = 300 * g0 exactly.
        dv = propulsion.delta_v_from_mass_ratio(300.0, math.e)
        self.assertAlmostEqual(dv, 300.0 * G0, places=9)

    def test_delta_v_known_masses(self):
        dv = propulsion.delta_v(300.0, 1000.0, 400.0)
        self.assertAlmostEqual(dv, 300.0 * G0 * math.log(2.5), places=9)

    def test_delta_v_no_propellant_is_zero(self):
        self.assertEqual(propulsion.delta_v(300.0, 500.0, 500.0), 0.0)

    def test_exhaust_velocity(self):
        self.assertAlmostEqual(propulsion.exhaust_velocity(300.0), 300.0 * G0)

    def test_mass_flow_rate(self):
        mdot = propulsion.mass_flow_rate(50_000.0, 300.0)
        self.assertAlmostEqual(mdot, 50_000.0 / (300.0 * G0), places=12)

    def test_thrust_inverts_mass_flow(self):
        mdot = propulsion.mass_flow_rate(123_456.0, 275.0)
        self.assertAlmostEqual(propulsion.thrust(mdot, 275.0), 123_456.0, places=6)

    def test_burn_time_from_thrust(self):
        # 600 kg at mdot = 50000/(300*g0) kg/s.
        expected = 600.0 * 300.0 * G0 / 50_000.0
        got = propulsion.burn_time(600.0, thrust_n=50_000.0, isp_s=300.0)
        self.assertAlmostEqual(got, expected, places=9)

    def test_burn_time_from_mass_flow(self):
        self.assertAlmostEqual(
            propulsion.burn_time(600.0, mass_flow_kg_s=20.0), 30.0
        )

    def test_burn_time_requires_inputs(self):
        with self.assertRaises(ValueError):
            propulsion.burn_time(600.0)

    def test_propellant_mass_from_mass_ratio(self):
        # dv = Isp*g0 (mass ratio e): propellant = m0 * (1 - 1/e).
        prop = propulsion.propellant_mass_for_delta_v(300.0, 1000.0, 300.0 * G0)
        self.assertAlmostEqual(prop, 1000.0 * (1.0 - 1.0 / math.e), places=9)

    def test_mass_ratio_round_trip(self):
        ratio = propulsion.mass_ratio_for_delta_v(320.0, 4000.0)
        self.assertAlmostEqual(
            propulsion.delta_v_from_mass_ratio(320.0, ratio), 4000.0, places=9
        )

    def test_initial_final_mass_round_trip(self):
        m0 = propulsion.initial_mass_for_delta_v(300.0, 400.0, 2000.0)
        mf = propulsion.final_mass_for_delta_v(300.0, m0, 2000.0)
        self.assertAlmostEqual(mf, 400.0, places=9)
        self.assertAlmostEqual(propulsion.delta_v(300.0, m0, mf), 2000.0, places=9)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            propulsion.delta_v(300.0, 400.0, 1000.0)  # mf > m0
        with self.assertRaises(ValueError):
            propulsion.delta_v(0.0, 1000.0, 400.0)
        with self.assertRaises(ValueError):
            propulsion.mass_flow_rate(1000.0, -10.0)


class TestStaging(unittest.TestCase):
    def setUp(self):
        self.stages = [
            Stage("stage-1", dry_mass_kg=4000.0, propellant_mass_kg=36000.0, isp_s=280.0),
            Stage("stage-2", dry_mass_kg=1000.0, propellant_mass_kg=9000.0, isp_s=320.0),
        ]
        self.payload = 500.0

    def test_multistage_delta_v_manual_sum(self):
        # Stage 1: 50500 -> 14500 kg at Isp 280; stage 2: 10500 -> 1500 at 320.
        manual = (
            280.0 * G0 * math.log(50500.0 / 14500.0)
            + 320.0 * G0 * math.log(10500.0 / 1500.0)
        )
        self.assertAlmostEqual(
            staging.multistage_delta_v(self.stages, self.payload), manual, places=9
        )

    def test_breakdown_masses_and_ratios(self):
        first, second = staging.multistage_breakdown(self.stages, self.payload)
        self.assertEqual(first.initial_mass_kg, 50500.0)
        self.assertEqual(first.final_mass_kg, 14500.0)
        self.assertEqual(second.initial_mass_kg, 10500.0)
        self.assertEqual(second.final_mass_kg, 1500.0)
        self.assertAlmostEqual(second.mass_ratio, 7.0)

    def test_mass_fractions(self):
        stage = self.stages[0]
        self.assertAlmostEqual(stage.structural_coefficient, 0.1)
        self.assertAlmostEqual(stage.propellant_fraction, 0.9)
        self.assertAlmostEqual(
            stage.structural_coefficient + stage.propellant_fraction, 1.0
        )

    def test_single_stage_matches_propulsion(self):
        only = [Stage("only", 100.0, 900.0, 300.0)]
        self.assertAlmostEqual(
            staging.multistage_delta_v(only, 0.0),
            propulsion.delta_v(300.0, 1000.0, 100.0),
            places=9,
        )

    def test_gross_mass(self):
        self.assertEqual(staging.gross_mass_kg(self.stages, self.payload), 50500.0)

    def test_stage_own_mass_formula(self):
        # Reconstruct: stage with epsilon 0.1 carrying 500 kg, dv from its
        # own mass ratio must match the requested dv.
        own = staging.stage_own_mass_kg(3000.0, 320.0, 0.1, 500.0)
        stage = Stage("s", dry_mass_kg=0.1 * own, propellant_mass_kg=0.9 * own, isp_s=320.0)
        self.assertAlmostEqual(staging.stage_delta_v(stage, 500.0), 3000.0, places=6)

    def test_stage_own_mass_infeasible(self):
        # Max dv for epsilon 0.1 at Isp 300 is -300*g0*ln(0.1) ~= 6773 m/s.
        with self.assertRaises(ValueError):
            staging.stage_own_mass_kg(9000.0, 300.0, 0.1, 500.0)

    def test_optimizer_beats_equal_split(self):
        result = staging.optimize_staging(9000.0, 500.0, [280.0, 320.0], [0.10, 0.10])
        self.assertLessEqual(
            result.gross_mass_kg, result.equal_split_gross_mass_kg + 1e-6
        )

    def test_optimizer_respects_constraints(self):
        result = staging.optimize_staging(9000.0, 500.0, [280.0, 320.0], [0.10, 0.10])
        self.assertAlmostEqual(sum(result.stage_delta_vs_m_s), 9000.0, places=6)
        self.assertTrue(all(dv > 0 for dv in result.stage_delta_vs_m_s))
        gross, masses = staging.gross_mass_for_split(
            list(result.stage_delta_vs_m_s), 500.0, [280.0, 320.0], [0.10, 0.10]
        )
        self.assertAlmostEqual(gross, result.gross_mass_kg, places=6)
        self.assertAlmostEqual(
            500.0 + sum(masses), result.gross_mass_kg, places=6
        )

    def test_optimizer_favours_higher_isp_stage(self):
        # Upper stage has the better Isp, so it should take more delta-v.
        result = staging.optimize_staging(9000.0, 500.0, [280.0, 320.0], [0.10, 0.10])
        self.assertGreater(result.stage_delta_vs_m_s[1], result.stage_delta_vs_m_s[0])

    def test_optimizer_three_stages(self):
        result = staging.optimize_staging(
            9500.0, 500.0, [280.0, 320.0, 340.0], [0.10, 0.10, 0.12]
        )
        self.assertEqual(len(result.stage_delta_vs_m_s), 3)
        self.assertAlmostEqual(sum(result.stage_delta_vs_m_s), 9500.0, places=6)
        self.assertLessEqual(
            result.gross_mass_kg, result.equal_split_gross_mass_kg + 1e-6
        )

    def test_optimizer_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            staging.optimize_staging(9000.0, 500.0, [300.0], [0.1])  # 1 stage
        with self.assertRaises(ValueError):
            staging.optimize_staging(9000.0, 500.0, [280.0, 320.0], [0.1])
        with self.assertRaises(ValueError):
            staging.optimize_staging(9000.0, 500.0, [280.0, 320.0], [0.1, 1.5])


class TestAtmosphere(unittest.TestCase):
    def test_density_sea_level(self):
        self.assertAlmostEqual(atmosphere.density(0.0), 1.225)

    def test_density_one_scale_height(self):
        self.assertAlmostEqual(atmosphere.density(8500.0), 1.225 / math.e, places=12)

    def test_density_decays_monotonically(self):
        values = [atmosphere.density(h) for h in (0, 1000, 5000, 20000, 100000)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_gravity_sea_level(self):
        self.assertAlmostEqual(atmosphere.gravity(0.0), G0)

    def test_gravity_at_one_earth_radius(self):
        self.assertAlmostEqual(
            atmosphere.gravity(EARTH_RADIUS_M), G0 / 4.0, places=12
        )

    def test_pressure_sea_level_and_decay(self):
        self.assertAlmostEqual(atmosphere.pressure(0.0), 101325.0)
        self.assertLess(atmosphere.pressure(8500.0), atmosphere.pressure(0.0))

    def test_speed_of_sound_sea_level(self):
        # sqrt(1.4 * 287.05 * 288.15) ~= 340.3 m/s.
        self.assertAlmostEqual(atmosphere.speed_of_sound(0.0), 340.3, delta=0.5)

    def test_drag_force_formula(self):
        expected = 0.5 * 1.225 * 100.0**2 * 0.3 * 7.0
        self.assertAlmostEqual(atmosphere.drag_force(0.0, 100.0, 0.3, 7.0), expected)

    def test_negative_altitude_raises(self):
        with self.assertRaises(ValueError):
            atmosphere.density(-1.0)
        with self.assertRaises(ValueError):
            atmosphere.gravity(-100.0)


class TestTrajectory(unittest.TestCase):
    def test_rk4_exponential_decay(self):
        state = (1.0,)
        t, dt = 0.0, 0.01
        for _ in range(100):
            state = trajectory.rk4_step(lambda _t, s: (-s[0],), state, t, dt)
            t += dt
        self.assertAlmostEqual(state[0], math.exp(-1.0), places=8)

    def test_rk4_harmonic_oscillator_energy(self):
        # x'' = -x: energy 0.5*(x^2 + v^2) is conserved.
        state = (1.0, 0.0)
        t, dt = 0.0, 0.01
        for _ in range(628):
            state = trajectory.rk4_step(lambda _t, s: (s[1], -s[0]), state, t, dt)
            t += dt
        energy = 0.5 * (state[0] ** 2 + state[1] ** 2)
        self.assertAlmostEqual(energy, 0.5, places=6)

    def test_projectile_no_drag(self):
        config = SimConfig(
            dt_s=0.05, max_time_s=5.0, drag_coefficient=0.0,
            stop_at_apogee=False,
        )
        result = trajectory.simulate(
            [], 100.0, config, initial_state=(0.0, 0.0, 100.0, 100.0)
        )
        self.assertAlmostEqual(result.x_m[-1], 500.0, delta=0.1)
        # y = 100*5 - 0.5*g*25 with g ~= 9.81 -> about 377 m.
        self.assertAlmostEqual(result.y_m[-1], 377.4, delta=2.0)
        self.assertAlmostEqual(result.vx_m_s[-1], 100.0, delta=1e-6)

    def test_free_fall(self):
        config = SimConfig(
            dt_s=0.05, max_time_s=10.0, drag_coefficient=0.0,
            stop_at_apogee=False,
        )
        result = trajectory.simulate(
            [], 100.0, config, initial_state=(0.0, 10000.0, 0.0, 0.0)
        )
        # g at ~10 km is about 9.78 m/s^2: vy ~= -98 m/s, drop ~= 489 m.
        self.assertAlmostEqual(result.vy_m_s[-1], -97.8, delta=1.0)
        self.assertAlmostEqual(result.y_m[-1], 10000.0 - 489.0, delta=5.0)

    def test_drag_reduces_apogee(self):
        base = dict(dt_s=0.05, max_time_s=300.0, stop_at_apogee=True)
        no_drag = trajectory.simulate(
            [], 100.0, SimConfig(drag_coefficient=0.0, **base),
            initial_state=(0.0, 0.0, 0.0, 500.0),
        )
        with_drag = trajectory.simulate(
            [], 100.0,
            SimConfig(drag_coefficient=1.0, reference_area_m2=1.0, **base),
            initial_state=(0.0, 0.0, 0.0, 500.0),
        )
        self.assertLess(with_drag.apogee_m, no_drag.apogee_m)

    def test_pitch_program_endpoints(self):
        config = SimConfig()
        self.assertEqual(trajectory.pitch_angle_rad(0.0, config), 0.0)
        self.assertEqual(trajectory.pitch_angle_rad(10.0, config), 0.0)
        self.assertAlmostEqual(
            trajectory.pitch_angle_rad(220.0, config), math.radians(85.0)
        )
        mid = trajectory.pitch_angle_rad(115.0, config)
        self.assertAlmostEqual(mid, math.radians(42.5), places=9)

    def test_demo_simulation_headline_numbers(self):
        stages, payload = trajectory.demo_vehicle()
        result = trajectory.simulate(stages, payload, SimConfig(dt_s=0.5))
        self.assertGreater(result.apogee_m, 100_000.0)
        self.assertGreater(result.max_speed_m_s, 5_000.0)
        self.assertEqual(result.stop_reason, "apogee")
        self.assertGreater(result.gravity_loss_m_s, 0.0)
        self.assertGreater(result.drag_loss_m_s, 0.0)
        self.assertLess(result.drag_loss_m_s, result.gravity_loss_m_s)

    def test_demo_mass_never_negative_and_monotonic(self):
        stages, payload = trajectory.demo_vehicle()
        result = trajectory.simulate(stages, payload, SimConfig(dt_s=0.5))
        self.assertTrue(all(m > 0 for m in result.mass_kg))
        for earlier, later in zip(result.mass_kg, result.mass_kg[1:]):
            self.assertLessEqual(later, earlier + 1e-9)
        # Final mass: payload + final stage dry mass.
        self.assertAlmostEqual(result.mass_kg[-1], 1500.0, places=6)

    def test_stage_separation_drops_dry_mass(self):
        stages, payload = trajectory.demo_vehicle()
        result = trajectory.simulate(stages, payload, SimConfig(dt_s=0.5))
        drops = [
            a - b for a, b in zip(result.mass_kg, result.mass_kg[1:])
        ]
        # Stage-1 dry mass is 4000 kg: one sample-to-sample drop near that.
        self.assertGreater(max(drops), 3900.0)
        event_names = [e["event"] for e in result.events]
        self.assertIn("stage-1 separation", event_names)
        self.assertIn("final burnout", event_names)

    def test_gravity_turn_mode_reaches_high_speed(self):
        stages, payload = trajectory.demo_vehicle()
        result = trajectory.simulate(
            stages, payload,
            SimConfig(dt_s=0.5, pitch_mode="gravity_turn"),
        )
        self.assertGreater(result.apogee_m, 100_000.0)
        self.assertGreater(result.max_speed_m_s, 5_000.0)
        # Thrust along velocity: ideal dv - losses ~= burnout speed.
        accounted = (
            result.ideal_delta_v_m_s
            - result.gravity_loss_m_s
            - result.drag_loss_m_s
        )
        self.assertAlmostEqual(accounted, result.max_speed_m_s, delta=25.0)

    def test_insufficient_thrust_raises(self):
        weak = [RocketStage("weak", 1000.0, 9000.0, 300.0, thrust_n=1000.0)]
        with self.assertRaises(ValueError):
            trajectory.simulate(weak, 500.0, SimConfig())

    def test_burn_time_of_demo_stages(self):
        stages, _ = trajectory.demo_vehicle()
        for stage in stages:
            self.assertAlmostEqual(
                stage.burn_time_s * stage.mass_flow_kg_s,
                stage.propellant_mass_kg,
                places=6,
            )


class TestCli(unittest.TestCase):
    def run_cli(self, argv):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(argv)
        return code, buffer.getvalue()

    def test_cli_deltav(self):
        code, out = self.run_cli(
            ["deltav", "--isp", "300", "--initial-mass", "1000",
             "--final-mass", "400", "--thrust", "50000"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Delta-v:", out)
        self.assertIn("2695.7", out)
        self.assertIn("Burn time:", out)

    def test_cli_stage(self):
        code, out = self.run_cli(["stage", "--payload", "500", "--total-dv", "9000"])
        self.assertEqual(code, 0)
        self.assertIn("total ideal delta-v", out)
        self.assertIn("optimized gross mass", out)

    def test_cli_simulate(self):
        code, out = self.run_cli(["simulate", "--dt", "1.0"])
        self.assertEqual(code, 0)
        self.assertIn("Apogee:", out)
        self.assertIn("gravity loss", out)
        self.assertIn("drag loss", out)

    def test_cli_invalid_input_returns_error_code(self):
        code, _ = self.run_cli(
            ["deltav", "--initial-mass", "400", "--final-mass", "1000"]
        )
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
