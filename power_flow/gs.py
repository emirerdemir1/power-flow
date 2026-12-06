"""Gauss-Seidel admittance-matrix power flow as a cross-check.

For every non-slack bus ``i`` the injection equation

    S_i = V_i * (sum_k Y_ik * V_k)^*

is rearranged into the Gauss-Seidel update

    V_i = (1 / Y_ii) * [ (P_i - j Q_i) / conj(V_i) - sum_{k != i} Y_ik V_k ]

using the most recently updated neighbour voltages.  PQ buses take the
specified ``P_i`` and ``Q_i``; PV buses estimate ``Q_i`` from the current
voltage and then restore the specified magnitude while keeping the new angle.
The slack bus is never touched.

The iteration stops when the maximum real/reactive mismatch falls below the
tolerance, exactly the quantity :mod:`power_flow.newton` drives to zero, so the
two solvers can be compared directly.
"""

from __future__ import annotations

import cmath

from .bus import PQ, PV, SLACK, PowerFlowResult
from .newton import classify_buses, power_injections

__all__ = ["gauss_seidel"]


def _flat_start(buses):
    """Return the complex flat-start voltage vector."""
    V = [0j] * len(buses)
    for i, bus in enumerate(buses):
        if bus.type == SLACK:
            V[i] = cmath.rect(bus.Vm, bus.Va)
        elif bus.type == PV:
            V[i] = cmath.rect(bus.Vm, 0.0)
        else:
            V[i] = complex(1.0, 0.0)
    return V


def gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=10000,
                 acceleration=1.0):
    """Solve the power flow by the Gauss-Seidel admittance-matrix method.

    Returns a :class:`~power_flow.bus.PowerFlowResult`.  ``acceleration`` is
    the successive-over-relaxation factor applied to each bus update
    (``1.0`` is plain Gauss-Seidel).
    """
    n = len(buses)
    slack, pv, pq = classify_buses(buses)
    if len(slack) != 1:
        raise ValueError("exactly one slack bus is required, found %d" % len(slack))
    angle_buses = [i for i in range(n) if buses[i].type != SLACK]

    V = _flat_start(buses)
    history = []
    iterations = 0
    converged = False
    norm = float("inf")

    for iterations in range(1, max_iterations + 1):
        for i in range(n):
            bus = buses[i]
            if bus.type == SLACK:
                continue

            neighbour_sum = 0j
            for k in range(n):
                if k != i:
                    neighbour_sum += ybus[i][k] * V[k]

            p = bus.p_injection
            if bus.type == PQ:
                q = bus.q_injection
            else:
                # PV bus: estimate Q from the present voltage, then the update
                # rebuilds the angle while the magnitude is restored below.
                s_total = neighbour_sum + ybus[i][i] * V[i]
                q = (V[i] * s_total.conjugate()).imag

            v_new = (1.0 / ybus[i][i]) * (
                (p - 1j * q) / V[i].conjugate() - neighbour_sum
            )

            if bus.type == PV:
                v_new = cmath.rect(bus.Vm, cmath.phase(v_new))

            if acceleration != 1.0:
                v_new = V[i] + acceleration * (v_new - V[i])
                if bus.type == PV:
                    v_new = cmath.rect(bus.Vm, cmath.phase(v_new))

            V[i] = v_new

        Vm = [abs(v) for v in V]
        Va = [cmath.phase(v) for v in V]
        P, Q = power_injections(ybus, Vm, Va)
        mismatch = [buses[i].p_injection - P[i] for i in angle_buses]
        mismatch += [buses[i].q_injection - Q[i] for i in pq]
        norm = max((abs(m) for m in mismatch), default=0.0)
        history.append(norm)
        if norm < tolerance:
            converged = True
            break

    Vm = [abs(v) for v in V]
    Va = [cmath.phase(v) for v in V]
    return PowerFlowResult(
        solver="gs",
        Vm=Vm,
        Va=Va,
        iterations=iterations,
        converged=converged,
        tolerance=tolerance,
        max_mismatch=norm,
        history=history,
    )
