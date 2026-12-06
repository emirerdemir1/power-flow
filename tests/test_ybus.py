"""Tests for :mod:`power_flow.ybus`."""

from __future__ import annotations

import unittest

from power_flow.bus import PQ, SLACK, Bus
from power_flow.ybus import (
    Line,
    Transformer,
    branch_parameters,
    build_ybus,
    series_admittance,
    ybus_density,
    ybus_nonzeros,
    ybus_structure,
)


def _two_bus():
    return [Bus(1, SLACK), Bus(2, PQ)]


class TestSeriesAdmittance(unittest.TestCase):
    def test_pure_reactance(self):
        y = series_admittance(0.0, 0.5)
        self.assertAlmostEqual(y.real, 0.0, places=12)
        self.assertAlmostEqual(y.imag, -2.0, places=12)

    def test_resistive_inductive(self):
        # 1 / (3 + 4j) = (3 - 4j) / 25.
        y = series_admittance(3.0, 4.0)
        self.assertAlmostEqual(y.real, 3.0 / 25.0, places=12)
        self.assertAlmostEqual(y.imag, -4.0 / 25.0, places=12)

    def test_zero_impedance_raises(self):
        with self.assertRaises(ValueError):
            series_admittance(0.0, 0.0)


class TestBuildYbusTwoBus(unittest.TestCase):
    def setUp(self):
        self.buses = _two_bus()
        self.branches = [Line(1, 2, r=0.0, x=0.5)]
        self.ybus = build_ybus(self.buses, self.branches)

    def test_size(self):
        self.assertEqual(len(self.ybus), 2)
        self.assertEqual(len(self.ybus[0]), 2)

    def test_diagonal(self):
        # Y11 = Y22 = 1/(j0.5) = -2j.
        self.assertAlmostEqual(self.ybus[0][0].real, 0.0, places=12)
        self.assertAlmostEqual(self.ybus[0][0].imag, -2.0, places=12)
        self.assertAlmostEqual(self.ybus[1][1].imag, -2.0, places=12)

    def test_off_diagonal(self):
        # Y12 = Y21 = -1/(j0.5) = +2j.
        self.assertAlmostEqual(self.ybus[0][1].real, 0.0, places=12)
        self.assertAlmostEqual(self.ybus[0][1].imag, 2.0, places=12)
        self.assertAlmostEqual(self.ybus[1][0].imag, 2.0, places=12)

    def test_symmetric(self):
        self.assertEqual(self.ybus[0][1], self.ybus[1][0])

    def test_row_sum_is_shunt(self):
        # No charging on this line, so every row sums to zero.
        for row in self.ybus:
            self.assertAlmostEqual(abs(sum(row)), 0.0, places=12)


class TestCharging(unittest.TestCase):
    def test_charging_is_split(self):
        buses = _two_bus()
        ybus = build_ybus(buses, [Line(1, 2, r=0.0, x=0.1, b=0.04)])
        series = series_admittance(0.0, 0.1)
        # Diagonal gains j*b/2 = +0.02j on top of the series admittance.
        self.assertAlmostEqual(ybus[0][0].real, series.real, places=12)
        self.assertAlmostEqual(ybus[0][0].imag, series.imag + 0.02, places=12)
        self.assertAlmostEqual(ybus[1][1].imag, series.imag + 0.02, places=12)

    def test_row_sum_equals_shunt(self):
        buses = _two_bus()
        ybus = build_ybus(buses, [Line(1, 2, r=0.0, x=0.1, b=0.04)])
        row_sum = ybus[0][0] + ybus[0][1]
        self.assertAlmostEqual(row_sum.real, 0.0, places=12)
        self.assertAlmostEqual(row_sum.imag, 0.02, places=12)


class TestTransformers(unittest.TestCase):
    def test_tap_scales_diagonal_and_off_diagonal(self):
        buses = _two_bus()
        ybus = build_ybus(buses, [Transformer(1, 2, r=0.0, x=0.1, tap=1.1)])
        y = series_admittance(0.0, 0.1)
        # Y11 = y / a**2 ; Y12 = Y21 = -y / a ; Y22 = y.
        self.assertAlmostEqual(ybus[0][0], y / 1.1 ** 2, places=12)
        self.assertAlmostEqual(ybus[1][1], y, places=12)
        self.assertAlmostEqual(ybus[0][1], -y / 1.1, places=12)
        self.assertAlmostEqual(ybus[1][0], -y / 1.1, places=12)

    def test_unit_tap_matches_line(self):
        buses = _two_bus()
        transformer = build_ybus(
            buses, [Transformer(1, 2, r=0.01, x=0.1, tap=1.0)]
        )
        line = build_ybus(buses, [Line(1, 2, r=0.01, x=0.1)])
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    transformer[i][j].real, line[i][j].real, places=12
                )
                self.assertAlmostEqual(
                    transformer[i][j].imag, line[i][j].imag, places=12
                )

    def test_zero_tap_raises(self):
        with self.assertRaises(ValueError):
            build_ybus(_two_bus(), [Transformer(1, 2, 0.0, 0.1, tap=0.0)])

    def test_branch_parameters(self):
        y, b, tap = branch_parameters(Line(1, 2, 0.0, 0.1, b=0.02))
        self.assertAlmostEqual(tap, 1.0, places=12)
        self.assertAlmostEqual(b, 0.02, places=12)
        self.assertAlmostEqual(y.imag, -10.0, places=12)


class TestStructure(unittest.TestCase):
    def test_nonzeros_two_bus(self):
        ybus = build_ybus(_two_bus(), [Line(1, 2, 0.0, 0.5)])
        self.assertEqual(ybus_nonzeros(ybus), 4)

    def test_density_two_bus(self):
        ybus = build_ybus(_two_bus(), [Line(1, 2, 0.0, 0.5)])
        self.assertAlmostEqual(ybus_density(ybus), 1.0, places=12)

    def test_structure_entries(self):
        ybus = build_ybus(_two_bus(), [Line(1, 2, 0.0, 0.5)])
        entries = ybus_structure(_two_bus(), ybus)
        self.assertEqual(len(entries), 4)
        diagonal = [e for e in entries if e[0] == e[1]]
        self.assertEqual(len(diagonal), 2)
        self.assertAlmostEqual(diagonal[0][3], -2.0, places=12)

    def test_sparse_three_bus(self):
        buses = [Bus(1, SLACK), Bus(2, PQ), Bus(3, PQ)]
        # Bus 3 is only connected to bus 1, so Y23 and Y32 stay zero.
        branches = [Line(1, 2, 0.1, 0.2), Line(1, 3, 0.1, 0.2)]
        ybus = build_ybus(buses, branches)
        self.assertEqual(ybus[1][2], 0j)
        self.assertEqual(ybus[2][1], 0j)
        self.assertEqual(ybus_nonzeros(ybus), 7)
        self.assertAlmostEqual(ybus_density(ybus), 7.0 / 9.0, places=12)


class TestValidation(unittest.TestCase):
    def test_duplicate_bus_id_raises(self):
        with self.assertRaises(ValueError):
            build_ybus([Bus(1, SLACK), Bus(1, PQ)], [])

    def test_unknown_from_bus_raises(self):
        with self.assertRaises(ValueError):
            build_ybus(_two_bus(), [Line(1, 3, 0.0, 0.1)])

    def test_unknown_to_bus_raises(self):
        with self.assertRaises(ValueError):
            build_ybus(_two_bus(), [Line(9, 2, 0.0, 0.1)])

    def test_empty_matrix(self):
        self.assertEqual(build_ybus([], []), [])
        self.assertEqual(ybus_density([]), 0.0)


if __name__ == "__main__":
    unittest.main()
