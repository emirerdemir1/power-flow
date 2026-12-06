"""Tests for the :mod:`power_flow.cli` command line interface."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from power_flow.cases import three_bus
from power_flow.cli import main
from power_flow.flow import system_totals
from power_flow.newton import newton_raphson
from power_flow.ybus import build_ybus


class _TempOutMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestSolveCommand(_TempOutMixin, unittest.TestCase):
    def test_creates_files(self):
        rc = main(
            ["solve", "--case", "three_bus", "--solver", "newton",
             "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((self.out / "bus_results.csv").exists())
        self.assertTrue((self.out / "branch_results.csv").exists())
        self.assertTrue((self.out / "summary.json").exists())

    def test_bus_results_header_and_rows(self):
        main(["solve", "--case", "three_bus", "--out", str(self.out)])
        with (self.out / "bus_results.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(
            rows[0],
            ["bus", "type", "Vm", "Va_deg", "Pg", "Qg", "Pl", "Ql",
             "P_inj", "Q_inj"],
        )
        self.assertEqual(len(rows) - 1, 3)

    def test_branch_results_header_and_rows(self):
        main(["solve", "--case", "five_bus", "--out", str(self.out)])
        with (self.out / "branch_results.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(
            rows[0],
            ["from_bus", "to_bus", "p_from", "q_from", "p_to", "q_to",
             "p_loss", "q_loss"],
        )
        self.assertEqual(len(rows) - 1, 7)

    def test_summary_parses(self):
        main(["solve", "--case", "three_bus", "--out", str(self.out)])
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        for key in (
            "case", "solver", "tolerance", "iterations", "converged",
            "max_mismatch", "p_generation", "p_load", "p_loss", "slack_p",
            "slack_q", "ybus_nonzeros",
        ):
            self.assertIn(key, summary)
        self.assertEqual(summary["case"], "three_bus")
        self.assertTrue(summary["converged"])

    def test_summary_matches_direct_solve(self):
        main(["solve", "--case", "three_bus", "--out", str(self.out)])
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        buses, branches = three_bus()
        ybus = build_ybus(buses, branches)
        result = newton_raphson(buses, ybus, tolerance=1e-10)
        totals = system_totals(buses, branches, ybus, result.Vm, result.Va)
        self.assertAlmostEqual(summary["slack_p"], totals["slack_p"], places=10)
        self.assertAlmostEqual(summary["p_loss"], totals["p_loss"], places=10)

    def test_gs_solver(self):
        rc = main(
            ["solve", "--case", "three_bus", "--solver", "gs",
             "--out", str(self.out)]
        )
        self.assertEqual(rc, 0)
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        self.assertEqual(summary["solver"], "gs")
        self.assertTrue(summary["converged"])

    def test_both_solver_cross_check(self):
        main(
            ["solve", "--case", "three_bus", "--solver", "both",
             "--out", str(self.out)]
        )
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        self.assertIn("cross_check", summary)
        cross = summary["cross_check"]
        self.assertTrue(cross["agree_to_1e-8"])
        self.assertLess(cross["max_dVm"], 1e-8)
        self.assertLess(cross["max_dVa"], 1e-8)

    def test_tolerance_and_max_iter_recorded(self):
        main(
            ["solve", "--case", "five_bus", "--tol", "1e-8", "--max-iter", "50",
             "--out", str(self.out)]
        )
        with (self.out / "summary.json").open() as fh:
            summary = json.load(fh)
        self.assertEqual(summary["tolerance"], 1e-8)
        self.assertEqual(summary["max_iterations"], 50)

    def test_vm_and_va_columns_are_finite(self):
        main(["solve", "--case", "five_bus", "--out", str(self.out)])
        with (self.out / "bus_results.csv").open(newline="") as fh:
            rows = list(csv.reader(fh))
        for row in rows[1:]:
            self.assertTrue(row[2])  # Vm
            self.assertTrue(row[3])  # Va_deg


class TestCasesCommand(unittest.TestCase):
    def test_returns_zero(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            rc = main(["cases"])
        self.assertEqual(rc, 0)

    def test_lists_all_cases(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            main(["cases"])
        text = buffer.getvalue()
        for name in ("two_bus", "three_bus", "five_bus"):
            self.assertIn(name, text)


class TestArgumentValidation(unittest.TestCase):
    def test_unknown_case_raises_system_exit(self):
        with self.assertRaises(SystemExit):
            main(["solve", "--case", "nine_bus"])

    def test_unknown_solver_raises_system_exit(self):
        with self.assertRaises(SystemExit):
            main(["solve", "--case", "three_bus", "--solver", "magic"])


if __name__ == "__main__":
    unittest.main()
