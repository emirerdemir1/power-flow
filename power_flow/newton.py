"""Polar Newton-Raphson power flow solved from scratch.

The solver works in polar coordinates.  At every bus the complex power
injection is::

    P_i =   Vm_i * sum_k Vm_k * (G_ik cos(theta_ik) + B_ik sin(theta_ik))
    Q_i =   Vm_i * sum_k Vm_k * (G_ik sin(theta_ik) - B_ik cos(theta_ik))

where ``Y_ik = G_ik + j B_ik`` and ``theta_ik = Va_i - Va_k``.  The mismatch
vector stacks ``P_spec - P_calc`` over all non-slack buses followed by
``Q_spec - Q_calc`` over the PQ buses.  It is driven to zero with a full Newton
step whose Jacobian has the usual ``H/N/M/L`` structure::

        [ dP/dVa  dP/dVm ] [ dVa ]   [ dP ]
        [ dQ/dVa  dQ/dVm ] [ dVm ] = [ dQ ]

The linear system is solved by a hand-written Gaussian elimination with partial
pivoting.  Only the Python standard library is used.
"""

from __future__ import annotations

import math

from .bus import PQ, PV, SLACK, PowerFlowResult

__all__ = [
    "classify_buses",
    "real_power_injection",
    "reactive_power_injection",
    "power_injections",
    "mismatch_vector",
    "build_jacobian",
    "solve_linear",
    "newton_raphson",
]


def classify_buses(buses):
    """Return ``(slack, pv, pq)`` as lists of bus indices."""
    slack, pv, pq = [], [], []
    for i, bus in enumerate(buses):
        if bus.type == SLACK:
            slack.append(i)
        elif bus.type == PV:
            pv.append(i)
        else:
            pq.append(i)
    return slack, pv, pq


def real_power_injection(ybus, Vm, Va, i):
    """Return the calculated real injection ``P_i`` in per unit."""
    total = 0.0
    for k in range(len(Vm)):
        y = ybus[i][k]
        theta = Va[i] - Va[k]
        total += Vm[k] * (y.real * math.cos(theta) + y.imag * math.sin(theta))
    return Vm[i] * total


def reactive_power_injection(ybus, Vm, Va, i):
    """Return the calculated reactive injection ``Q_i`` in per unit."""
    total = 0.0
    for k in range(len(Vm)):
        y = ybus[i][k]
        theta = Va[i] - Va[k]
        total += Vm[k] * (y.real * math.sin(theta) - y.imag * math.cos(theta))
    return Vm[i] * total


def power_injections(ybus, Vm, Va):
    """Return the lists ``(P, Q)`` of calculated injections at every bus."""
    n = len(Vm)
    P = [0.0] * n
    Q = [0.0] * n
    for i in range(n):
        P[i] = real_power_injection(ybus, Vm, Va, i)
        Q[i] = reactive_power_injection(ybus, Vm, Va, i)
    return P, Q


def mismatch_vector(buses, P, Q, angle_buses, vm_buses):
    """Return ``(mismatch, norm)`` for the current injection state."""
    mismatch = []
    for i in angle_buses:
        mismatch.append(buses[i].p_injection - P[i])
    for i in vm_buses:
        mismatch.append(buses[i].q_injection - Q[i])
    norm = max((abs(m) for m in mismatch), default=0.0)
    return mismatch, norm


def _dP_dVa(ybus, Vm, Va, P, Q, i, k):
    if i == k:
        return -Q[i] - ybus[i][i].imag * Vm[i] * Vm[i]
    y = ybus[i][k]
    theta = Va[i] - Va[k]
    return Vm[i] * Vm[k] * (y.real * math.sin(theta) - y.imag * math.cos(theta))


def _dP_dVm(ybus, Vm, Va, P, i, k):
    if i == k:
        return P[i] / Vm[i] + ybus[i][i].real * Vm[i]
    y = ybus[i][k]
    theta = Va[i] - Va[k]
    return Vm[i] * (y.real * math.cos(theta) + y.imag * math.sin(theta))


def _dQ_dVa(ybus, Vm, Va, P, i, k):
    if i == k:
        return P[i] - ybus[i][i].real * Vm[i] * Vm[i]
    y = ybus[i][k]
    theta = Va[i] - Va[k]
    return -Vm[i] * Vm[k] * (y.real * math.cos(theta) + y.imag * math.sin(theta))


def _dQ_dVm(ybus, Vm, Va, Q, i, k):
    if i == k:
        return Q[i] / Vm[i] - ybus[i][i].imag * Vm[i]
    y = ybus[i][k]
    theta = Va[i] - Va[k]
    return Vm[i] * (y.real * math.sin(theta) - y.imag * math.cos(theta))


def build_jacobian(ybus, Vm, Va, P, Q, angle_buses, vm_buses):
    """Return the polar power-flow Jacobian for the given voltage state.

    Variable order is all ``Va`` in ``angle_buses`` followed by all ``Vm`` in
    ``vm_buses``.
    """
    na = len(angle_buses)
    nv = len(vm_buses)
    size = na + nv
    J = [[0.0] * size for _ in range(size)]

    for r, i in enumerate(angle_buses):
        for c, k in enumerate(angle_buses):
            J[r][c] = _dP_dVa(ybus, Vm, Va, P, Q, i, k)
        for c, k in enumerate(vm_buses):
            J[r][na + c] = _dP_dVm(ybus, Vm, Va, P, i, k)

    for r, i in enumerate(vm_buses):
        for c, k in enumerate(angle_buses):
            J[na + r][c] = _dQ_dVa(ybus, Vm, Va, P, i, k)
        for c, k in enumerate(vm_buses):
            J[na + r][na + c] = _dQ_dVm(ybus, Vm, Va, Q, i, k)

    return J


def solve_linear(A, b):
    """Solve ``A x = b`` by Gaussian elimination with partial pivoting.

    ``A`` is a square list-of-lists of floats and ``b`` a list; the input is
    copied and left untouched.  Raises :class:`ValueError` if a pivot is
    effectively zero (singular matrix).
    """
    n = len(A)
    if n != len(b):
        raise ValueError("matrix size %d does not match rhs length %d" % (n, len(b)))
    augmented = [list(A[i]) + [b[i]] for i in range(n)]

    for col in range(n):
        pivot_row = col
        pivot_value = abs(augmented[col][col])
        for row in range(col + 1, n):
            candidate = abs(augmented[row][col])
            if candidate > pivot_value:
                pivot_value = candidate
                pivot_row = row
        if pivot_value < 1e-14:
            raise ValueError("matrix is singular at column %d" % col)
        if pivot_row != col:
            augmented[col], augmented[pivot_row] = augmented[pivot_row], augmented[col]

        pivot = augmented[col][col]
        for row in range(col + 1, n):
            factor = augmented[row][col] / pivot
            if factor != 0.0:
                for c in range(col, n + 1):
                    augmented[row][c] -= factor * augmented[col][c]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = augmented[i][n]
        for c in range(i + 1, n):
            total -= augmented[i][c] * x[c]
        x[i] = total / augmented[i][i]
    return x


def newton_raphson(buses, ybus, tolerance=1e-10, max_iterations=20):
    """Solve the power flow with polar Newton-Raphson.

    Returns a :class:`~power_flow.bus.PowerFlowResult`.  A flat start is used:
    slack buses keep their ``Vm``/``Va`` setpoints, PV buses keep their ``Vm``
    setpoint with zero angle, and PQ buses start at ``1.0 + j0``.
    """
    n = len(buses)
    slack, pv, pq = classify_buses(buses)
    if len(slack) != 1:
        raise ValueError("exactly one slack bus is required, found %d" % len(slack))

    angle_buses = [i for i in range(n) if buses[i].type != SLACK]
    vm_buses = list(pq)

    Vm = [1.0] * n
    Va = [0.0] * n
    for i, bus in enumerate(buses):
        if bus.type in (SLACK, PV):
            Vm[i] = bus.Vm
        if bus.type == SLACK:
            Va[i] = bus.Va

    P, Q = power_injections(ybus, Vm, Va)
    mismatch, norm = mismatch_vector(buses, P, Q, angle_buses, vm_buses)
    history = [norm]
    iterations = 0
    converged = norm < tolerance

    while not converged and iterations < max_iterations:
        J = build_jacobian(ybus, Vm, Va, P, Q, angle_buses, vm_buses)
        dx = solve_linear(J, mismatch)
        for r, i in enumerate(angle_buses):
            Va[i] += dx[r]
        for r, i in enumerate(vm_buses):
            Vm[i] += dx[len(angle_buses) + r]
        iterations += 1
        P, Q = power_injections(ybus, Vm, Va)
        mismatch, norm = mismatch_vector(buses, P, Q, angle_buses, vm_buses)
        history.append(norm)
        if norm < tolerance:
            converged = True

    return PowerFlowResult(
        solver="newton",
        Vm=Vm,
        Va=Va,
        iterations=iterations,
        converged=converged,
        tolerance=tolerance,
        max_mismatch=norm,
        history=history,
    )
