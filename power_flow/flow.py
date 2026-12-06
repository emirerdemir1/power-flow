"""Branch power flows, line losses and system totals.

Given a solved voltage profile this module reports, for every branch, the
complex power leaving each end (``p_from + j q_from`` and ``p_to + j q_to``)
and the series/shunt losses ``S_from + S_to``.  It also reports the real and
reactive generation at the slack bus and the system-wide generation, load and
loss totals, which must balance.
"""

from __future__ import annotations

from dataclasses import dataclass

from .bus import PV, SLACK, polar_to_rect
from .newton import power_injections
from .ybus import branch_parameters

__all__ = [
    "BranchFlow",
    "branch_currents",
    "branch_flows",
    "slack_generation",
    "generator_reactive",
    "system_totals",
]


@dataclass
class BranchFlow:
    """Complex power flows and losses for one branch, all in per unit."""

    from_bus: int
    to_bus: int
    p_from: float
    q_from: float
    p_to: float
    q_to: float
    p_loss: float
    q_loss: float


def branch_currents(branch, V_from, V_to):
    """Return the complex currents leaving each end of ``branch``.

    ``V_from`` and ``V_to`` are the complex bus voltages at the from- and
    to-bus.  The tap ratio (if any) is applied on the from-bus side.  The
    convention is positive current flowing *into* the branch at each end.
    """
    y, b, tap = branch_parameters(branch)
    a = complex(tap)
    shunt = complex(0.0, b / 2.0)

    i_from = (y / (a * a.conjugate()) + shunt) * V_from - (y / a.conjugate()) * V_to
    i_to = -(y / a) * V_from + (y + shunt) * V_to
    return i_from, i_to


def branch_flows(buses, branches, Vm, Va):
    """Return a :class:`BranchFlow` for every branch."""
    index = {bus.id: i for i, bus in enumerate(buses)}
    flows = []
    for branch in branches:
        i = index[branch.from_bus]
        j = index[branch.to_bus]
        v_from = polar_to_rect(Vm[i], Va[i])
        v_to = polar_to_rect(Vm[j], Va[j])
        i_from, i_to = branch_currents(branch, v_from, v_to)
        s_from = v_from * i_from.conjugate()
        s_to = v_to * i_to.conjugate()
        flows.append(
            BranchFlow(
                from_bus=branch.from_bus,
                to_bus=branch.to_bus,
                p_from=s_from.real,
                q_from=s_from.imag,
                p_to=s_to.real,
                q_to=s_to.imag,
                p_loss=s_from.real + s_to.real,
                q_loss=s_from.imag + s_to.imag,
            )
        )
    return flows


def slack_generation(buses, ybus, Vm, Va):
    """Return ``(P, Q)`` injected by the slack bus (its solved generation)."""
    P, Q = power_injections(ybus, Vm, Va)
    for i, bus in enumerate(buses):
        if bus.type == SLACK:
            return P[i], Q[i]
    raise ValueError("no slack bus found")


def generator_reactive(buses, ybus, Vm, Va):
    """Return the solved reactive generation ``Qg`` at every bus in per unit.

    PQ buses keep their specified ``Qg``; slack and PV buses take the value
    required by the solution.
    """
    P, Q = power_injections(ybus, Vm, Va)
    result = []
    for i, bus in enumerate(buses):
        if bus.type == SLACK or bus.type == PV:
            result.append(Q[i] + bus.Ql)
        else:
            result.append(bus.Qg)
    return result


def system_totals(buses, branches, ybus, Vm, Va):
    """Return a dict of generation, load and loss totals in per unit.

    The slack bus generation is recovered from the solved injection so the
    balance ``p_generation == p_load + p_loss`` holds to rounding.
    """
    flows = branch_flows(buses, branches, Vm, Va)
    slack_p, slack_q = slack_generation(buses, ybus, Vm, Va)

    slack_index = next(i for i, b in enumerate(buses) if b.type == SLACK)
    p_load = sum(b.Pl for b in buses)
    q_load = sum(b.Ql for b in buses)
    p_loss = sum(f.p_loss for f in flows)
    q_loss = sum(f.q_loss for f in flows)

    p_generation = slack_p + buses[slack_index].Pl
    q_generation = slack_q + buses[slack_index].Ql
    for i, bus in enumerate(buses):
        if i != slack_index:
            p_generation += bus.Pg
            q_generation += bus.Qg

    return {
        "p_generation": p_generation,
        "q_generation": q_generation,
        "p_load": p_load,
        "q_load": q_load,
        "p_loss": p_loss,
        "q_loss": q_loss,
        "slack_p": slack_p,
        "slack_q": slack_q,
    }
