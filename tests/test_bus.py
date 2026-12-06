"""Tests for :mod:`power_flow.bus`."""

from __future__ import annotations

import math
import unittest

from power_flow.bus import (
    BUS_TYPES,
    PQ,
    PV,
    SLACK,
    Bus,
    admittance_from_impedance,
    base_impedance,
    complex_power,
    mw_to_per_unit,
    ohms_to_per_unit,
    per_unit_to_mw,
    per_unit_to_ohms,
    polar_to_rect,
    rect_to_polar,
)


class TestBus(unittest.TestCase):
    def test_defaults(self):
        bus = Bus(1)
        self.assertEqual(bus.type, PQ)
        self.assertEqual(bus.Pg, 0.0)
        self.assertEqual(bus.Qg, 0.0)
        self.assertEqual(bus.Pl, 0.0)
        self.assertEqual(bus.Ql, 0.0)
        self.assertEqual(bus.Vm, 1.0)
        self.assertEqual(bus.Va, 0.0)

    def test_p_injection(self):
        bus = Bus(1, PQ, Pg=0.7, Pl=0.2)
        self.assertAlmostEqual(bus.p_injection, 0.5, places=12)

    def test_q_injection(self):
        bus = Bus(1, PQ, Qg=0.5, Ql=0.3)
        self.assertAlmostEqual(bus.q_injection, 0.2, places=12)

    def test_unknown_type_raises(self):
        with self.assertRaises(ValueError):
            Bus(1, "GEN")

    def test_bus_types_constant(self):
        self.assertEqual(set(BUS_TYPES), {SLACK, PV, PQ})

    def test_slack_fields(self):
        bus = Bus(1, SLACK, Vm=1.05, Va=0.1)
        self.assertEqual(bus.type, SLACK)
        self.assertAlmostEqual(bus.Vm, 1.05, places=12)
        self.assertAlmostEqual(bus.Va, 0.1, places=12)

    def test_pv_bus(self):
        bus = Bus(2, PV, Pg=0.6, Vm=1.02)
        self.assertEqual(bus.type, PV)
        self.assertAlmostEqual(bus.p_injection, 0.6, places=12)


class TestPerUnitHelpers(unittest.TestCase):
    def test_base_impedance(self):
        # 230 kV, 100 MVA -> 230**2 / 100 = 529 ohm.
        self.assertAlmostEqual(base_impedance(230.0, 100.0), 529.0, places=9)

    def test_base_impedance_raises(self):
        with self.assertRaises(ValueError):
            base_impedance(230.0, 0.0)

    def test_ohms_to_per_unit(self):
        self.assertAlmostEqual(
            ohms_to_per_unit(52.9, 230.0, 100.0), 0.1, places=12
        )

    def test_per_unit_roundtrip(self):
        z = 0.03
        back = per_unit_to_ohms(ohms_to_per_unit(z, 138.0, 100.0), 138.0, 100.0)
        self.assertAlmostEqual(back, z, places=12)

    def test_admittance_from_impedance(self):
        y = admittance_from_impedance(complex(0.0, 0.5))
        self.assertAlmostEqual(y.real, 0.0, places=12)
        self.assertAlmostEqual(y.imag, -2.0, places=12)

    def test_admittance_from_impedance_raises(self):
        with self.assertRaises(ValueError):
            admittance_from_impedance(0)

    def test_mw_to_per_unit(self):
        self.assertAlmostEqual(mw_to_per_unit(50.0, 100.0), 0.5, places=12)

    def test_per_unit_to_mw(self):
        self.assertAlmostEqual(per_unit_to_mw(0.5, 100.0), 50.0, places=12)

    def test_mw_roundtrip(self):
        value = per_unit_to_mw(0.7, 100.0)
        self.assertAlmostEqual(mw_to_per_unit(value, 100.0), 0.7, places=12)

    def test_polar_to_rect_zero_angle(self):
        v = polar_to_rect(1.0, 0.0)
        self.assertAlmostEqual(v.real, 1.0, places=12)
        self.assertAlmostEqual(v.imag, 0.0, places=12)

    def test_polar_to_rect_quarter_turn(self):
        v = polar_to_rect(2.0, math.pi / 2.0)
        self.assertAlmostEqual(v.real, 0.0, places=12)
        self.assertAlmostEqual(v.imag, 2.0, places=12)

    def test_rect_to_polar(self):
        magnitude, angle = rect_to_polar(complex(3.0, 4.0))
        self.assertAlmostEqual(magnitude, 5.0, places=12)
        self.assertAlmostEqual(angle, math.atan2(4.0, 3.0), places=12)

    def test_complex_power(self):
        s = complex_power(complex(1.0, 0.0), complex(2.0, 3.0))
        # V * conj(I) = 1 * (2 - 3j).
        self.assertAlmostEqual(s.real, 2.0, places=12)
        self.assertAlmostEqual(s.imag, -3.0, places=12)


if __name__ == "__main__":
    unittest.main()
