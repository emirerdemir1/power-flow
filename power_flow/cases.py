"""Built-in power-flow test systems.

Every case returns ``(buses, branches)`` on a 100 MVA base, with powers in per
unit.  The three systems are small enough that both :mod:`power_flow.newton`
and :mod:`power_flow.gs` converge to a tight tolerance and can be cross-checked
against each other.

``two_bus``
    A lossless radial line feeding a single PQ load.  Hand-checkable: because
    the line has no resistance the slack must supply exactly the load's real
    power.

``three_bus``
    A slack bus, one PV generator and one PQ load connected by three pi-model
    lines.

``five_bus``
    A slack bus, two PV generators and two PQ loads, with six pi-model lines
    and one off-nominal-ratio transformer.
"""

from __future__ import annotations

from .bus import PQ, PV, SLACK, Bus
from .ybus import Line, Transformer

__all__ = [
    "CASES",
    "CASE_DESCRIPTIONS",
    "case_names",
    "get_case",
    "describe",
    "two_bus",
    "three_bus",
    "five_bus",
]


def two_bus():
    """Return the lossless two-bus system.

    Bus 1 is the slack at ``1.0`` pu; bus 2 is a PQ load of ``0.5 + j0.2`` pu
    fed by a purely reactive line of ``j0.1`` pu.
    """
    buses = [
        Bus(1, SLACK, Vm=1.0, Va=0.0),
        Bus(2, PQ, Pl=0.5, Ql=0.2),
    ]
    branches = [
        Line(1, 2, r=0.0, x=0.1),
    ]
    return buses, branches


def three_bus():
    """Return the three-bus system (slack, one PV generator, one PQ load)."""
    buses = [
        Bus(1, SLACK, Vm=1.05, Va=0.0),
        Bus(2, PV, Pg=0.60, Vm=1.02),
        Bus(3, PQ, Pl=1.10, Ql=0.50),
    ]
    branches = [
        Line(1, 2, r=0.02, x=0.04, b=0.030),
        Line(1, 3, r=0.01, x=0.03, b=0.020),
        Line(2, 3, r=0.0125, x=0.025, b=0.016),
    ]
    return buses, branches


def five_bus():
    """Return the five-bus system with two PV generators and a transformer."""
    buses = [
        Bus(1, SLACK, Vm=1.06, Va=0.0),
        Bus(2, PV, Pg=0.40, Vm=1.00),
        Bus(3, PV, Pg=0.30, Vm=1.00),
        Bus(4, PQ, Pl=0.60, Ql=0.20),
        Bus(5, PQ, Pl=0.40, Ql=0.15),
    ]
    branches = [
        Transformer(1, 2, r=0.0, x=0.06, tap=1.05),
        Line(1, 3, r=0.08, x=0.24, b=0.050),
        Line(2, 3, r=0.06, x=0.18, b=0.040),
        Line(2, 4, r=0.06, x=0.18, b=0.040),
        Line(2, 5, r=0.04, x=0.12, b=0.030),
        Line(3, 4, r=0.01, x=0.03, b=0.020),
        Line(4, 5, r=0.08, x=0.24, b=0.050),
    ]
    return buses, branches


#: Registry of built-in cases, mapping name to factory function.
CASES = {
    "two_bus": two_bus,
    "three_bus": three_bus,
    "five_bus": five_bus,
}

#: One-line human summaries used by the ``cases`` command.
CASE_DESCRIPTIONS = {
    "two_bus": "2 buses, 1 lossless line, 1 PQ load",
    "three_bus": "3 buses, 3 lines, 1 PV generator, 1 PQ load",
    "five_bus": "5 buses, 6 lines + 1 transformer, 2 PV generators, 2 PQ loads",
}


def case_names():
    """Return the sorted list of built-in case names."""
    return sorted(CASES)


def get_case(name):
    """Return ``(buses, branches)`` for the case called ``name``.

    Raises :class:`ValueError` for an unknown name.
    """
    key = str(name).lower().replace("-", "_")
    try:
        factory = CASES[key]
    except KeyError:
        raise ValueError(
            "unknown case %r (choose from: %s)" % (name, ", ".join(case_names()))
        )
    return factory()


def describe(name):
    """Return ``(description, bus_count, branch_count)`` for ``name``."""
    key = str(name).lower().replace("-", "_")
    if key not in CASES:
        raise ValueError(
            "unknown case %r (choose from: %s)" % (name, ", ".join(case_names()))
        )
    buses, branches = CASES[key]()
    description = CASE_DESCRIPTIONS.get(key, "")
    return description, len(buses), len(branches)
