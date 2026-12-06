"""Tests for :mod:`power_flow.newton`."""

from __future__ import annotations

import math
import unittest

from power_flow.bus import PQ, PV, SLACK, Bus
from power_flow.cases import five_bus, three_bus, two_bus
from power_flow.flow import branch_flows, slack_generation
from power_flow.newton import (
    build_jacobian,
    classify_buses,
    mismatch_vector,
    newton_raphson,
    power_injections,
    reactive_power_injection,
    real_power_injection,
    solve_linear,
)
from power_flow.ybus import Line, build_ybus


def _numeric_jacobian(buses, ybus, Vm, Va, angle_buses, vm_buses, step=1e-7):
    ncol = len(angle_buses) + len(vm_buses)
    J = [[0.0] * ncol for _ in range(ncol)]
    for col in range(ncol):
        Vm_p, Va_p = list(Vm), list(Va)
        Vm_m, Va_m = list(Vm), list(Va)
        if col < len(angle_buses):
            i = angle_buses[col]
            Va_p[i] += step
            Va_m[i] -= step
        else:
            i = vm_buses[col - len(angle_buses)]
            Vm_p[i] += step
            Vm_m[i] -= step
        P_p, Q_p = power_injections(ybus, Vm_p, Va_p)
        P_m, Q_m = power_injections(ybus, Vm_m, Va_m)
        for row, i in enumerate(angle_buses):
            J[row][col] = (P_p[i] - P_m[i]) / (2.0 * step)
        for row, i in enumerate(vm_buses):
            J[len(angle_buses) + row][col] = (Q_p[i] - Q_m[i]) / (2.0 * step)
    return J


class TestSolveLinear(unittest.TestCase):
    def test_two_by_two(self):
        x = solve_linear([[2.0, 1.0], [1.0, 3.0]], [3.0, 4.0])
        self.assertAlmostEqual(x[0], 1.0, places=12)
        self.assertAlmostEqual(x[1], 1.0, places=12)

    def test_identity(self):
        x = solve_linear([[1.0, 0.0], [0.0, 1.0]], [5.0, 7.0])
        self.assertEqual(x, [5.0, 7.0])

    def test_three_by_three(self):
        A = [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]
        x = solve_linear(A, [2.0, 6.0, 8.0])
        self.assertAlmostEqual(x[0], 1.0, places=12)
        self.assertAlmostEqual(x[1], 2.0, places=12)
        self.assertAlmostEqual(x[2], 2.0, places=12)

    def test_partial_pivoting(self):
        # The leading pivot is zero, so a row swap is required.
        A = [[0.0, 2.0], [1.0, 1.0]]
        x = solve_linear(A, [4.0, 3.0])
        self.assertAlmostEqual(x[0], 1.0, places=12)
        self.assertAlmostEqual(x[1], 2.0, places=12)

    def test_singular_raises(self):
        with self.assertRaises(ValueError):
            solve_linear([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])

    def test_dimension_mismatch_raises(self):
        with self.assertRaises(ValueError):
            solve_linear([[1.0]], [1.0, 2.0])

    def test_input_not_modified(self):
        A = [[2.0, 1.0], [1.0, 3.0]]
        b = [3.0, 4.0]
        solve_linear(A, b)
        self.assertEqual(A, [[2.0, 1.0], [1.0, 3.0]])
        self.assertEqual(b, [3.0, 4.0])


class TestPowerInjections(unittest.TestCase):
    def test_known_two_bus_values(self):
        buses = [Bus(1, SLACK), Bus(2, PQ)]
        ybus = build_ybus(buses, [Line(1, 2, 0.0, 0.1)])
        Vm = [1.0, 1.0]
        Va = [0.1, 0.0]
        P1 = real_power_injection(ybus, Vm, Va, 0)
        Q1 = reactive_power_injection(ybus, Vm, Va, 0)
        # B12 = 10, so P1 = 10 sin(0.1) and Q1 = 10 - 10 cos(0.1).
        self.assertAlmostEqual(P1, 10.0 * math.sin(0.1), places=10)
        self.assertAlmostEqual(Q1, 10.0 - 10.0 * math.cos(0.1), places=10)

    def test_angle_opposite_sign(self):
        buses = [Bus(1, SLACK), Bus(2, PQ)]
        ybus = build_ybus(buses, [Line(1, 2, 0.0, 0.1)])
        P2 = real_power_injection(ybus, [1.0, 1.0], [0.1, 0.0], 1)
        self.assertAlmostEqual(P2, -10.0 * math.sin(0.1), places=10)

    def test_resistive_network(self):
        # A purely resistive Y with a magnitude difference drives real loss.
        ybus = [[1 + 0j, -1 + 0j], [-1 + 0j, 1 + 0j]]
        Vm = [1.0, 2.0]
        Va = [0.0, 0.0]
        P1 = real_power_injection(ybus, Vm, Va, 0)
        P2 = real_power_injection(ybus, Vm, Va, 1)
        self.assertAlmostEqual(P1, -1.0, places=12)
        self.assertAlmostEqual(P2, 2.0, places=12)
        self.assertAlmostEqual(P1 + P2, 1.0, places=12)

    def test_isolated_bus_has_no_injection(self):
        P = real_power_injection([[0j]], [1.0], [0.0], 0)
        Q = reactive_power_injection([[0j]], [1.0], [0.0], 0)
        self.assertEqual(P, 0.0)
        self.assertEqual(Q, 0.0)

    def test_power_injections_returns_lists(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        P, Q = power_injections(ybus, [1.05, 1.02, 1.0], [0.0, 0.0, 0.0])
        self.assertEqual(len(P), 3)
        self.assertEqual(len(Q), 3)


class TestClassify(unittest.TestCase):
    def test_counts(self):
        buses, _ = three_bus()
        slack, pv, pq = classify_buses(buses)
        self.assertEqual(len(slack), 1)
        self.assertEqual(len(pv), 1)
        self.assertEqual(len(pq), 1)

    def test_indices(self):
        buses, _ = five_bus()
        slack, pv, pq = classify_buses(buses)
        self.assertEqual(slack, [0])
        self.assertEqual(pv, [1, 2])
        self.assertEqual(pq, [3, 4])


class TestJacobian(unittest.TestCase):
    def _compare(self, buses, branches):
        ybus = build_ybus(buses, branches)
        slack, pv, pq = classify_buses(buses)
        angle_buses = [i for i in range(len(buses)) if buses[i].type != SLACK]
        vm_buses = list(pq)
        Vm = [buses[i].Vm if buses[i].type != PQ else 0.98
              for i in range(len(buses))]
        Va = [0.0, 0.04, -0.03, -0.05, -0.06][: len(buses)]
        P, Q = power_injections(ybus, Vm, Va)
        analytic = build_jacobian(ybus, Vm, Va, P, Q, angle_buses, vm_buses)
        numeric = _numeric_jacobian(
            buses, ybus, Vm, Va, angle_buses, vm_buses
        )
        for i in range(len(analytic)):
            for j in range(len(analytic)):
                self.assertAlmostEqual(
                    analytic[i][j], numeric[i][j], places=5,
                    msg="J[%d][%d]" % (i, j),
                )

    def test_two_bus(self):
        self._compare(*two_bus())

    def test_three_bus(self):
        self._compare(*three_bus())

    def test_five_bus_with_transformer(self):
        self._compare(*five_bus())


class TestNewtonSolves(unittest.TestCase):
    def test_two_bus_lossless_slack_real_power(self):
        # The line is lossless, so the slack must supply the load's real power
        # exactly: 0.5 pu.
        buses = [Bus(1, SLACK, Vm=1.0), Bus(2, PQ, Pl=0.5, Ql=0.2)]
        ybus = build_ybus(buses, [Line(1, 2, 0.0, 0.1)])
        result = newton_raphson(buses, ybus, tolerance=1e-12, max_iterations=50)
        p, _ = slack_generation(buses, ybus, result.Vm, result.Va)
        self.assertAlmostEqual(p, 0.5, places=10)

    def test_two_bus_reactive_hand_value(self):
        # A lossless line j0.1 feeding a pure 0.5 pu reactive load has
        # V2 = (1 + sqrt(0.8)) / 2 and slack Q = (1 - V2) / 0.1.
        buses = [Bus(1, SLACK, Vm=1.0), Bus(2, PQ, Pl=0.0, Ql=0.5)]
        ybus = build_ybus(buses, [Line(1, 2, 0.0, 0.1)])
        result = newton_raphson(buses, ybus, tolerance=1e-12, max_iterations=50)
        expected_v2 = (1.0 + math.sqrt(0.8)) / 2.0
        self.assertAlmostEqual(result.Vm[1], expected_v2, places=10)
        self.assertAlmostEqual(result.Va[1], 0.0, places=10)
        p, q = slack_generation(buses, ybus, result.Vm, result.Va)
        self.assertAlmostEqual(p, 0.0, places=10)
        self.assertAlmostEqual(q, (1.0 - expected_v2) / 0.1, places=10)

    def test_converges_three_bus(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-10)
        self.assertTrue(result.converged)
        self.assertLess(result.max_mismatch, 1e-10)
        self.assertGreaterEqual(result.iterations, 1)

    def test_converges_five_bus(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-10)
        self.assertTrue(result.converged)

    def test_slack_angle_is_fixed(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        self.assertAlmostEqual(result.Va[0], 0.0, places=14)

    def test_pv_magnitude_is_fixed(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        self.assertAlmostEqual(result.Vm[1], 1.0, places=12)
        self.assertAlmostEqual(result.Vm[2], 1.0, places=12)

    def test_slack_magnitude_is_fixed(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        self.assertAlmostEqual(result.Vm[0], 1.05, places=14)

    def test_mismatch_is_zero_at_solution(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-12)
        slack, pv, pq = classify_buses(buses)
        angle_buses = [i for i in range(len(buses)) if buses[i].type != SLACK]
        P, Q = power_injections(ybus, result.Vm, result.Va)
        _, norm = mismatch_vector(buses, P, Q, angle_buses, list(pq))
        self.assertLess(norm, 1e-10)

    def test_history_length(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-10)
        self.assertEqual(len(result.history), result.iterations + 1)
        self.assertLess(result.history[-1], 1e-10)

    def test_max_iterations_zero(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, max_iterations=0)
        self.assertEqual(result.iterations, 0)
        self.assertFalse(result.converged)

    def test_injection_balance_equals_losses(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-12)
        P, _ = power_injections(ybus, result.Vm, result.Va)
        flows = branch_flows(buses, branches, result.Vm, result.Va)
        total_loss = sum(f.p_loss for f in flows)
        self.assertAlmostEqual(sum(P), total_loss, places=9)

    def test_two_slack_buses_raises(self):
        buses = [Bus(1, SLACK), Bus(2, SLACK)]
        ybus = build_ybus(buses, [Line(1, 2, 0.0, 0.1)])
        with self.assertRaises(ValueError):
            newton_raphson(buses, ybus)

    def test_solver_name(self):
        buses, branches = two_bus()
        ybus = build_ybus(buses, branches)
        self.assertEqual(newton_raphson(buses, ybus).solver, "newton")


if __name__ == "__main__":
    unittest.main()
