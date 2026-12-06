"""Admittance (Y-bus) matrix construction for power-flow analysis.

Two branch models are provided:

``Line``
    A pi-model transmission line with series impedance ``r + jx`` and total
    charging susceptance ``b`` split evenly as ``b/2`` at each end.

``Transformer``
    A two-winding transformer with series impedance ``r + jx`` and an
    off-nominal real tap ratio ``tap`` applied on the from-bus side.

The complex Y-bus matrix is assembled by accumulating each branch contribution
into the four entries ``(i, i)``, ``(i, j)``, ``(j, i)`` and ``(j, j)``.
For a branch with series admittance ``y``, total shunt susceptance ``b`` and
real tap ``a`` on the from-bus side the stamp is::

    Y[i][i] += y / a**2 + 1j * b / 2
    Y[j][j] += y        + 1j * b / 2
    Y[i][j] -= y / a
    Y[j][i] -= y / a

A plain line is simply the special case ``a == 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "Line",
    "Transformer",
    "series_admittance",
    "branch_parameters",
    "build_ybus",
    "ybus_structure",
    "ybus_nonzeros",
    "ybus_density",
]


@dataclass
class Line:
    """A pi-model transmission line.

    ``r`` and ``x`` are the series resistance and reactance in per unit;
    ``b`` is the *total* line charging susceptance split into ``b/2`` at each
    end.
    """

    from_bus: int
    to_bus: int
    r: float
    x: float
    b: float = 0.0


@dataclass
class Transformer:
    """A two-winding transformer with an off-nominal tap on the from-bus side.

    ``r`` and ``x`` are the series impedance in per unit, ``tap`` the real tap
    ratio (``1.0`` for a nominal-ratio transformer) and ``b`` an optional total
    magnetising/charging susceptance split as ``b/2`` at each end.
    """

    from_bus: int
    to_bus: int
    r: float
    x: float
    tap: float = 1.0
    b: float = 0.0


def series_admittance(r, x):
    """Return the series admittance ``1 / (r + jx)``.

    Raises :class:`ValueError` when the impedance is exactly zero.
    """
    z = complex(r, x)
    if z == 0:
        raise ValueError("branch series impedance must be nonzero")
    return 1.0 / z


def branch_parameters(branch):
    """Return ``(y_series, b_shunt_total, tap)`` for a line or transformer."""
    y = series_admittance(branch.r, branch.x)
    if isinstance(branch, Transformer):
        if branch.tap == 0.0:
            raise ValueError("transformer tap ratio must be nonzero")
        return y, branch.b, branch.tap
    return y, getattr(branch, "b", 0.0), 1.0


def build_ybus(buses, branches):
    """Assemble the complex Y-bus matrix as a list of lists.

    ``buses`` is a sequence of :class:`~power_flow.bus.Bus` objects whose ``id``
    values index the matrix; ``branches`` is a sequence of :class:`Line` and
    :class:`Transformer` objects referencing those ids.  The returned matrix
    has one row and column per bus, in the order the buses were given.
    """
    n = len(buses)
    index = {}
    for position, bus in enumerate(buses):
        if bus.id in index:
            raise ValueError("duplicate bus id %r" % bus.id)
        index[bus.id] = position

    ybus = [[0j] * n for _ in range(n)]
    for branch in branches:
        if branch.from_bus not in index:
            raise ValueError("branch references unknown bus %r" % branch.from_bus)
        if branch.to_bus not in index:
            raise ValueError("branch references unknown bus %r" % branch.to_bus)
        i = index[branch.from_bus]
        j = index[branch.to_bus]

        y, b, tap = branch_parameters(branch)
        a = complex(tap)

        ybus[i][i] += y / (a * a.conjugate())
        ybus[j][j] += y
        ybus[i][j] -= y / a.conjugate()
        ybus[j][i] -= y / a

        if b != 0.0:
            shunt = complex(0.0, b / 2.0)
            ybus[i][i] += shunt
            ybus[j][j] += shunt

    return ybus


def ybus_structure(buses, ybus):
    """Return the nonzero Y-bus entries as ``(from_id, to_id, G, B)`` tuples."""
    entries = []
    for i in range(len(ybus)):
        for j in range(len(ybus)):
            value = ybus[i][j]
            if value != 0.0:
                entries.append(
                    (buses[i].id, buses[j].id, value.real, value.imag)
                )
    return entries


def ybus_nonzeros(ybus):
    """Return the number of nonzero entries in the Y-bus matrix."""
    return sum(1 for row in ybus for value in row if value != 0.0)


def ybus_density(ybus):
    """Return the fraction of Y-bus entries that are nonzero."""
    n = len(ybus)
    if n == 0:
        return 0.0
    return ybus_nonzeros(ybus) / float(n * n)
