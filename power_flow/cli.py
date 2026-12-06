"""Command line interface for power-flow.

Two subcommands are provided:

``solve``
    Load a built-in case, run the Newton-Raphson or Gauss-Seidel solver (or
    both, to cross-check them) and write ``bus_results.csv``,
    ``branch_results.csv`` and ``summary.json``.

``cases``
    List the built-in test systems.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .cases import CASE_DESCRIPTIONS, case_names, get_case
from .flow import branch_flows, system_totals
from .gs import gauss_seidel
from .newton import newton_raphson, power_injections
from .ybus import build_ybus, ybus_density, ybus_nonzeros

__all__ = ["build_parser", "main"]


def _degrees(radians):
    return math.degrees(radians)


def _solve_case(case_name, solver, tolerance, max_iterations):
    """Run the requested solver(s) and return ``(buses, branches, ybus, nr, gs)``."""
    buses, branches = get_case(case_name)
    ybus = build_ybus(buses, branches)

    newton_result = None
    gs_result = None
    if solver in ("newton", "both"):
        newton_result = newton_raphson(
            buses, ybus, tolerance=tolerance, max_iterations=max_iterations
        )
    if solver in ("gs", "both"):
        gs_result = gauss_seidel(
            buses, ybus, tolerance=tolerance, max_iterations=max_iterations
        )
    return buses, branches, ybus, newton_result, gs_result


def _write_outputs(out_dir, buses, branches, ybus, result, summary):
    out_dir.mkdir(parents=True, exist_ok=True)

    P, Q = power_injections(ybus, result.Vm, result.Va)

    with (out_dir / "bus_results.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["bus", "type", "Vm", "Va_deg", "Pg", "Qg", "Pl", "Ql",
             "P_inj", "Q_inj"]
        )
        for i, bus in enumerate(buses):
            writer.writerow(
                [
                    bus.id,
                    bus.type,
                    result.Vm[i],
                    _degrees(result.Va[i]),
                    P[i] + bus.Pl,
                    Q[i] + bus.Ql,
                    bus.Pl,
                    bus.Ql,
                    P[i],
                    Q[i],
                ]
            )

    flows = branch_flows(buses, branches, result.Vm, result.Va)
    with (out_dir / "branch_results.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["from_bus", "to_bus", "p_from", "q_from", "p_to", "q_to",
             "p_loss", "q_loss"]
        )
        for flow in flows:
            writer.writerow(
                [
                    flow.from_bus,
                    flow.to_bus,
                    flow.p_from,
                    flow.q_from,
                    flow.p_to,
                    flow.q_to,
                    flow.p_loss,
                    flow.q_loss,
                ]
            )

    with (out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")


def _run_solve(args):
    tolerance = args.tolerance
    max_iterations = args.max_iterations
    buses, branches, ybus, newton_result, gs_result = _solve_case(
        args.case, args.solver, tolerance, max_iterations
    )
    primary = newton_result if newton_result is not None else gs_result

    totals = system_totals(buses, branches, ybus, primary.Vm, primary.Va)
    flows = branch_flows(buses, branches, primary.Vm, primary.Va)

    summary = {
        "case": args.case,
        "solver": args.solver,
        "tolerance": tolerance,
        "max_iterations": max_iterations,
        "converged": primary.converged,
        "iterations": primary.iterations,
        "max_mismatch": primary.max_mismatch,
        "ybus_nonzeros": ybus_nonzeros(ybus),
        "ybus_density": ybus_density(ybus),
    }
    summary.update(totals)

    if newton_result is not None and gs_result is not None:
        max_dVm = max(
            abs(a - b) for a, b in zip(newton_result.Vm, gs_result.Vm)
        )
        max_dVa = max(
            abs(a - b) for a, b in zip(newton_result.Va, gs_result.Va)
        )
        summary["cross_check"] = {
            "newton_iterations": newton_result.iterations,
            "gs_iterations": gs_result.iterations,
            "max_dVm": max_dVm,
            "max_dVa": max_dVa,
            "agree_to_1e-8": bool(max_dVm < 1e-8 and max_dVa < 1e-8),
        }

    out_dir = Path(args.out)
    _write_outputs(out_dir, buses, branches, ybus, primary, summary)

    P, Q = power_injections(ybus, primary.Vm, primary.Va)

    print("power-flow solve")
    print("  case          : %s" % args.case)
    print("  solver        : %s" % args.solver)
    print("  tolerance     : %g" % tolerance)
    print("  max_iterations: %d" % max_iterations)
    print("  converged     : %s" % primary.converged)
    print("  iterations    : %d" % primary.iterations)
    print("  max_mismatch  : %.3e" % primary.max_mismatch)
    print("")
    print("Bus results (per unit):")
    print(
        "  %-4s %-6s %9s %9s %9s %9s %9s %9s"
        % ("bus", "type", "Vm", "Va(deg)", "Pg", "Qg", "Pl", "Ql")
    )
    for i, bus in enumerate(buses):
        print(
            "  %-4d %-6s %9.5f %9.4f %9.4f %9.4f %9.4f %9.4f"
            % (bus.id, bus.type, primary.Vm[i], _degrees(primary.Va[i]),
               P[i] + bus.Pl, Q[i] + bus.Ql, bus.Pl, bus.Ql)
        )
    print("")
    print("Branch results (per unit):")
    print(
        "  %-4s %-4s %9s %9s %9s %9s %9s %9s"
        % ("from", "to", "Pfrom", "Qfrom", "Pto", "Qto", "Ploss", "Qloss")
    )
    for flow in flows:
        print(
            "  %-4d %-4d %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f"
            % (flow.from_bus, flow.to_bus, flow.p_from, flow.q_from,
               flow.p_to, flow.q_to, flow.p_loss, flow.q_loss)
        )
    print("")
    print("Totals (per unit):")
    print("  total gen P : %.6f" % totals["p_generation"])
    print("  total load P: %.6f" % totals["p_load"])
    print("  total loss P: %.6f" % totals["p_loss"])
    print("  total gen Q : %.6f" % totals["q_generation"])
    print("  total load Q: %.6f" % totals["q_load"])
    print("  total loss Q: %.6f" % totals["q_loss"])
    print("  slack P     : %.6f" % totals["slack_p"])
    print("  slack Q     : %.6f" % totals["slack_q"])
    if "cross_check" in summary:
        cc = summary["cross_check"]
        print("")
        print("Cross-check (newton vs gauss-seidel):")
        print("  newton iters: %d" % cc["newton_iterations"])
        print("  gs iters    : %d" % cc["gs_iterations"])
        print("  max |dVm|   : %.3e" % cc["max_dVm"])
        print("  max |dVa|   : %.3e" % cc["max_dVa"])
        print("  agree 1e-8  : %s" % cc["agree_to_1e-8"])
    print("")
    print("  wrote       : %s" % (out_dir / "bus_results.csv"))
    print("  wrote       : %s" % (out_dir / "branch_results.csv"))
    print("  wrote       : %s" % (out_dir / "summary.json"))
    return 0


def _run_cases(args):
    print("power-flow cases")
    for name in case_names():
        description = CASE_DESCRIPTIONS.get(name, "")
        buses, branches = get_case(name)
        bus_word = "bus" if len(buses) == 1 else "buses"
        branch_word = "branch" if len(branches) == 1 else "branches"
        print(
            "  %-10s %2d %-5s  %2d %-8s  %s"
            % (name, len(buses), bus_word, len(branches), branch_word, description)
        )
    return 0


def build_parser():
    """Build and return the argument parser for the ``power-flow`` CLI."""
    parser = argparse.ArgumentParser(
        prog="power-flow",
        description="Dependency-free electric power-flow analysis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("solve", help="solve a built-in case")
    sp.add_argument(
        "--case", choices=case_names(), default="three_bus",
        help="built-in case name",
    )
    sp.add_argument(
        "--solver", choices=["newton", "gs", "both"], default="newton",
        help="power-flow solver",
    )
    sp.add_argument(
        "--tol", dest="tolerance", type=float, default=1e-10,
        help="convergence tolerance on the mismatch norm",
    )
    sp.add_argument(
        "--max-iter", dest="max_iterations", type=int, default=1000,
        help="maximum number of iterations",
    )
    sp.add_argument("--out", default="out", help="output directory")
    sp.set_defaults(func=_run_solve)

    cp = sub.add_parser("cases", help="list the built-in cases")
    cp.set_defaults(func=_run_cases)

    return parser


def main(argv=None):
    """Entry point.  ``argv`` defaults to ``sys.argv[1:]`` when ``None``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
