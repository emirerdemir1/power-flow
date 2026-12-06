"""Tests for :mod:`power_flow.gs`."""

from __future__ import annotations

import math
import unittest

from power_flow.bus import PQ, SLACK, Bus
from power_flow.cases import five_bus, three_bus
from power_flow.flow import slack_generation
from power_flow.gs import gauss_seidel
from power_flow.newton import newton_raphson
from power_flow.ybus import Line, build_ybus


class TestGaussSeidel(unittest.TestCase):
    def test_two_bus_lossless_slack_real_power(self):
        buses = [Bus(1, SLACK, Vm=1.0), Bus(2, PQ, Pl=0.5, Ql=0.2)]
        ybus = build_ybus(buses, [Line(1, 2, 0.0, 0.1)])
        result = gauss_seidel(buses, ybus, tolerance=1e-12, max_iterations=5000)
        self.assertTrue(result.converged)
        p, _ = slack_generation(buses, ybus, result.Vm, result.Va)
        self.assertAlmostEqual(p, 0.5, places=9)

    def test_two_bus_reactive_hand_value(self):
        buses = [Bus(1, SLACK, Vm=1.0), Bus(2, PQ, Pl=0.0, Ql=0.5)]
        ybus = build_ybus(buses, [Line(1, 2, 0.0, 0.1)])
        result = gauss_seidel(buses, ybus, tolerance=1e-12, max_iterations=5000)
        expected_v2 = (1.0 + math.sqrt(0.8)) / 2.0
        self.assertAlmostEqual(result.Vm[1], expected_v2, places=8)

    def test_agrees_with_newton_three_bus(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        newton = newton_raphson(buses, ybus, tolerance=1e-10)
        gs = gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=20000)
        self.assertTrue(gs.converged)
        for a, b in zip(newton.Vm, gs.Vm):
            self.assertAlmostEqual(a, b, places=8)
        for a, b in zip(newton.Va, gs.Va):
            self.assertAlmostEqual(a, b, places=8)

    def test_agrees_with_newton_five_bus(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        newton = newton_raphson(buses, ybus, tolerance=1e-10)
        gs = gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=20000)
        self.assertTrue(gs.converged)
        self.assertLess(max(abs(a - b) for a, b in zip(newton.Vm, gs.Vm)), 1e-8)
        self.assertLess(max(abs(a - b) for a, b in zip(newton.Va, gs.Va)), 1e-8)

    def test_pv_magnitude_is_held(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=20000)
        self.assertAlmostEqual(result.Vm[1], 1.0, places=12)
        self.assertAlmostEqual(result.Vm[2], 1.0, places=12)

    def test_slack_is_untouched(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=20000)
        self.assertAlmostEqual(result.Vm[0], 1.05, places=14)
        self.assertAlmostEqual(result.Va[0], 0.0, places=14)

    def test_tolerance_is_respected(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = gauss_seidel(buses, ybus, tolerance=1e-9, max_iterations=20000)
        self.assertTrue(result.converged)
        self.assertLess(result.max_mismatch, 1e-9)

    def test_history_last_equals_max_mismatch(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=20000)
        self.assertEqual(result.history[-1], result.max_mismatch)

    def test_history_length_matches_iterations(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=20000)
        self.assertEqual(len(result.history), result.iterations)

    def test_not_converged_with_one_iteration(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = gauss_seidel(buses, ybus, tolerance=1e-12, max_iterations=1)
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 1)

    def test_acceleration_factor(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        plain = gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=20000)
        relaxed = gauss_seidel(
            buses, ybus, tolerance=1e-10, max_iterations=20000, acceleration=0.5
        )
        self.assertTrue(relaxed.converged)
        for a, b in zip(plain.Vm, relaxed.Vm):
            self.assertAlmostEqual(a, b, places=8)

    def test_solver_name(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        self.assertEqual(
            gauss_seidel(buses, ybus, max_iterations=1).solver, "gs"
        )

    def test_two_slack_buses_raises(self):
        buses = [Bus(1, SLACK), Bus(2, SLACK)]
        ybus = build_ybus(buses, [Line(1, 2, 0.0, 0.1)])
        with self.assertRaises(ValueError):
            gauss_seidel(buses, ybus)


if __name__ == "__main__":
    unittest.main()
