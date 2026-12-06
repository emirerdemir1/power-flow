"""Tests for :mod:`power_flow.cases`."""

from __future__ import annotations

import unittest

from power_flow.bus import PQ, PV, SLACK
from power_flow.cases import (
    CASES,
    case_names,
    describe,
    five_bus,
    get_case,
    three_bus,
    two_bus,
)
from power_flow.ybus import Line, Transformer


class TestRegistry(unittest.TestCase):
    def test_names_sorted(self):
        self.assertEqual(case_names(), sorted(CASES))

    def test_expected_names(self):
        self.assertEqual(set(case_names()), {"two_bus", "three_bus", "five_bus"})

    def test_get_case_unknown_raises(self):
        with self.assertRaises(ValueError):
            get_case("nine_bus")

    def test_get_case_normalises_hyphens(self):
        buses, _ = get_case("three-bus")
        self.assertEqual(len(buses), 3)

    def test_describe_unknown_raises(self):
        with self.assertRaises(ValueError):
            describe("nine_bus")

    def test_describe_counts(self):
        description, nbus, nbranch = describe("three_bus")
        self.assertTrue(description)
        self.assertEqual(nbus, 3)
        self.assertEqual(nbranch, 3)


class TestCaseContents(unittest.TestCase):
    def test_bus_counts(self):
        self.assertEqual(len(two_bus()[0]), 2)
        self.assertEqual(len(three_bus()[0]), 3)
        self.assertEqual(len(five_bus()[0]), 5)

    def test_exactly_one_slack(self):
        for name in case_names():
            buses, _ = get_case(name)
            slack = [b for b in buses if b.type == SLACK]
            self.assertEqual(len(slack), 1, msg=name)

    def test_five_bus_has_two_pv_and_two_pq(self):
        buses, _ = five_bus()
        self.assertEqual(len([b for b in buses if b.type == PV]), 2)
        self.assertEqual(len([b for b in buses if b.type == PQ]), 2)

    def test_three_bus_has_one_pv(self):
        buses, _ = three_bus()
        self.assertEqual(len([b for b in buses if b.type == PV]), 1)

    def test_two_bus_line_is_lossless(self):
        _, branches = two_bus()
        self.assertEqual(branches[0].r, 0.0)
        self.assertIsInstance(branches[0], Line)

    def test_five_bus_contains_a_transformer(self):
        _, branches = five_bus()
        self.assertTrue(any(isinstance(b, Transformer) for b in branches))

    def test_bus_ids_are_sequential(self):
        for name in case_names():
            buses, _ = get_case(name)
            self.assertEqual([b.id for b in buses], list(range(1, len(buses) + 1)))

    def test_branches_reference_existing_buses(self):
        for name in case_names():
            buses, branches = get_case(name)
            ids = {b.id for b in buses}
            for branch in branches:
                self.assertIn(branch.from_bus, ids, msg=name)
                self.assertIn(branch.to_bus, ids, msg=name)


if __name__ == "__main__":
    unittest.main()
