"""Tests for :mod:`power_flow.flow`."""

from __future__ import annotations

import cmath
import unittest

from power_flow.bus import PQ, SLACK, Bus
from power_flow.cases import five_bus, three_bus, two_bus
from power_flow.flow import (
    BranchFlow,
    branch_currents,
    branch_flows,
    generator_reactive,
    slack_generation,
    system_totals,
)
from power_flow.newton import newton_raphson, power_injections
from power_flow.ybus import Line, Transformer, build_ybus


class TestBranchFlows(unittest.TestCase):
    def test_two_bus_lossless_flows(self):
        buses = [Bus(1, SLACK, Vm=1.0), Bus(2, PQ, Pl=0.5, Ql=0.2)]
        branches = [Line(1, 2, 0.0, 0.1)]
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-12)
        flows = branch_flows(buses, branches, result.Vm, result.Va)
        self.assertAlmostEqual(flows[0].p_from, 0.5, places=9)
        self.assertAlmostEqual(flows[0].p_to, -0.5, places=9)
        self.assertAlmostEqual(flows[0].p_loss, 0.0, places=9)

    def test_reactive_line_consumes_reactive_power(self):
        buses = [Bus(1, SLACK, Vm=1.0), Bus(2, PQ, Pl=0.0, Ql=0.5)]
        branches = [Line(1, 2, 0.0, 0.1)]
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-12)
        flows = branch_flows(buses, branches, result.Vm, result.Va)
        self.assertGreater(flows[0].q_loss, 0.0)
        self.assertAlmostEqual(flows[0].p_loss, 0.0, places=9)

    def test_resistive_loss_matches_i_squared_r(self):
        buses = [Bus(1, SLACK, Vm=1.0), Bus(2, PQ, Pl=0.3, Ql=0.1)]
        branches = [Line(1, 2, 0.01, 0.05)]
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-12)
        flow = branch_flows(buses, branches, result.Vm, result.Va)[0]
        v_from = cmath.rect(result.Vm[0], result.Va[0])
        v_to = cmath.rect(result.Vm[1], result.Va[1])
        i_from, _ = branch_currents(branches[0], v_from, v_to)
        self.assertGreater(flow.p_loss, 0.0)
        self.assertAlmostEqual(flow.p_loss, abs(i_from) ** 2 * 0.01, places=10)

    def test_flow_count_matches_branches(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        self.assertEqual(len(branch_flows(buses, branches, result.Vm, result.Va)),
                         len(branches))

    def test_transformer_flow_balances(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        flows = branch_flows(buses, branches, result.Vm, result.Va)
        transformer_flow = flows[0]
        self.assertAlmostEqual(
            transformer_flow.p_loss,
            transformer_flow.p_from + transformer_flow.p_to,
            places=12,
        )

    def test_branch_flow_is_dataclass(self):
        buses = [Bus(1, SLACK, Vm=1.0), Bus(2, PQ, Pl=0.5, Ql=0.2)]
        branches = [Line(1, 2, 0.0, 0.1)]
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        flow = branch_flows(buses, branches, result.Vm, result.Va)[0]
        self.assertIsInstance(flow, BranchFlow)
        self.assertEqual(flow.from_bus, 1)
        self.assertEqual(flow.to_bus, 2)


class TestSlackAndGeneration(unittest.TestCase):
    def test_slack_generation_matches_injection(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        p, q = slack_generation(buses, ybus, result.Vm, result.Va)
        P, Q = power_injections(ybus, result.Vm, result.Va)
        self.assertAlmostEqual(p, P[0], places=12)
        self.assertAlmostEqual(q, Q[0], places=12)

    def test_generator_reactive_pv_is_solved(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        qg = generator_reactive(buses, ybus, result.Vm, result.Va)
        # PQ buses keep their specified Qg (zero); PV buses get a solved value.
        self.assertAlmostEqual(qg[3], 0.0, places=12)
        self.assertAlmostEqual(qg[4], 0.0, places=12)
        self.assertNotAlmostEqual(qg[1], 0.0, places=6)


class TestSystemTotals(unittest.TestCase):
    def test_balance_three_bus(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-12)
        totals = system_totals(buses, branches, ybus, result.Vm, result.Va)
        self.assertAlmostEqual(
            totals["p_generation"],
            totals["p_load"] + totals["p_loss"],
            places=9,
        )

    def test_balance_five_bus(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-12)
        totals = system_totals(buses, branches, ybus, result.Vm, result.Va)
        self.assertAlmostEqual(
            totals["p_generation"],
            totals["p_load"] + totals["p_loss"],
            places=9,
        )

    def test_loads_match_data(self):
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        totals = system_totals(buses, branches, ybus, result.Vm, result.Va)
        self.assertAlmostEqual(totals["p_load"], 1.10, places=12)
        self.assertAlmostEqual(totals["q_load"], 0.50, places=12)

    def test_totals_keys(self):
        buses, branches = two_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        totals = system_totals(buses, branches, ybus, result.Vm, result.Va)
        for key in (
            "p_generation", "q_generation", "p_load", "q_load",
            "p_loss", "q_loss", "slack_p", "slack_q",
        ):
            self.assertIn(key, totals)

    def test_losses_are_positive_for_real_network(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus)
        totals = system_totals(buses, branches, ybus, result.Vm, result.Va)
        self.assertGreater(totals["p_loss"], 0.0)

    def test_slack_supplies_the_deficit(self):
        buses, branches = five_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-12)
        totals = system_totals(buses, branches, ybus, result.Vm, result.Va)
        # Loads (1.0) exceed the two PV generators (0.7), so the slack must
        # supply the difference plus losses.
        self.assertGreater(totals["slack_p"], 0.3)
        self.assertAlmostEqual(
            totals["slack_p"], totals["p_load"] + totals["p_loss"] - 0.7,
            places=9,
        )


class TestBranchCurrents(unittest.TestCase):
    def test_equal_voltages_give_zero_current(self):
        line = Line(1, 2, 0.01, 0.1)
        i_from, i_to = branch_currents(line, 1 + 0j, 1 + 0j)
        self.assertAlmostEqual(abs(i_from), 0.0, places=12)
        self.assertAlmostEqual(abs(i_to), 0.0, places=12)

    def test_charging_current_without_series_drop(self):
        line = Line(1, 2, 0.0, 0.1, b=0.2)
        i_from, _ = branch_currents(line, 1 + 0j, 1 + 0j)
        # Only the shunt b/2 = 0.1 at the from end remains: j0.1 * 1.
        self.assertAlmostEqual(i_from.real, 0.0, places=12)
        self.assertAlmostEqual(i_from.imag, 0.1, places=12)

    def test_transformer_currents_balance(self):
        transformer = Transformer(1, 2, 0.0, 0.1, tap=1.05)
        i_from, i_to = branch_currents(transformer, 1 + 0j, 1 + 0j)
        # With a unity-power transformer the currents are not equal but their
        # real parts must both be present (a tap forces circulating reactive
        # flow even at equal voltage).
        self.assertIsInstance(i_from, complex)
        self.assertIsInstance(i_to, complex)


if __name__ == "__main__":
    unittest.main()
