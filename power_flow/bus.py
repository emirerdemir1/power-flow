"""Bus models and per-unit helpers for power-flow analysis.

A power-flow study describes a network as a set of buses.  Each bus carries a
generator injection (``Pg``, ``Qg``) and a load (``Pl``, ``Ql``) and belongs to
one of three classifications:

``slack``
    The reference bus.  Its voltage magnitude ``Vm`` and angle ``Va`` are fixed
    and it absorbs whatever mismatch the rest of the system leaves behind.

``PV``
    A generator bus.  Its real injection ``Pg - Pl`` and voltage magnitude
    ``Vm`` are fixed; the reactive injection and the voltage angle are solved.

``PQ``
    A load bus.  Both the real and the reactive injections are fixed; the
    voltage magnitude and angle are solved.

All powers are in per unit on the system base and all angles are radians.
Only the Python standard library (``math``, ``cmath`` and ``dataclasses``) is
used.
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass

__all__ = [
    "SLACK",
    "PV",
    "PQ",
    "BUS_TYPES",
    "Bus",
    "PowerFlowResult",
    "base_impedance",
    "ohms_to_per_unit",
    "per_unit_to_ohms",
    "admittance_from_impedance",
    "mw_to_per_unit",
    "per_unit_to_mw",
    "polar_to_rect",
    "rect_to_polar",
    "complex_power",
]

#: Slack (reference) bus classification.
SLACK = "slack"
#: Voltage-controlled generator bus classification.
PV = "PV"
#: Load bus classification.
PQ = "PQ"

#: The three bus classifications accepted by :class:`Bus`.
BUS_TYPES = (SLACK, PV, PQ)


@dataclass
class Bus:
    """A single network bus.

    ``id`` is the integer identifier used to index the network (``1 .. n``).
    ``type`` is one of ``"slack"``, ``"PV"`` or ``"PQ"``.  ``Pg``/``Qg`` are
    the generator real/reactive injections and ``Pl``/``Ql`` the load demand,
    all in per unit.  ``Vm`` is the voltage magnitude setpoint (used by slack
    and PV buses) and ``Va`` the angle setpoint in radians (used by the slack
    bus).
    """

    id: int
    type: str = PQ
    Pg: float = 0.0
    Qg: float = 0.0
    Pl: float = 0.0
    Ql: float = 0.0
    Vm: float = 1.0
    Va: float = 0.0

    def __post_init__(self):
        if self.type not in BUS_TYPES:
            raise ValueError(
                "unknown bus type %r (choose from: %s)"
                % (self.type, ", ".join(BUS_TYPES))
            )

    @property
    def p_injection(self):
        """Return the net real power injection ``Pg - Pl`` in per unit."""
        return self.Pg - self.Pl

    @property
    def q_injection(self):
        """Return the net reactive power injection ``Qg - Ql`` in per unit."""
        return self.Qg - self.Ql


@dataclass
class PowerFlowResult:
    """The outcome of a power-flow solution.

    ``Vm`` and ``Va`` are the solved voltage magnitudes and angles (radians).
    ``iterations`` counts the updates performed and ``history`` records the
    maximum mismatch after each update.  ``max_mismatch`` is the final
    infinity-norm of the mismatch vector.
    """

    solver: str
    Vm: list
    Va: list
    iterations: int
    converged: bool
    tolerance: float
    max_mismatch: float
    history: list


def base_impedance(v_base_kv, s_base_mva):
    """Return the base impedance ``V_base**2 / S_base`` in ohms."""
    if s_base_mva <= 0.0:
        raise ValueError("s_base_mva must be > 0, got %r" % s_base_mva)
    return (v_base_kv * v_base_kv) / s_base_mva


def ohms_to_per_unit(z_ohm, v_base_kv, s_base_mva):
    """Convert an impedance in ohms to per unit on the given base."""
    return z_ohm / base_impedance(v_base_kv, s_base_mva)


def per_unit_to_ohms(z_pu, v_base_kv, s_base_mva):
    """Convert an impedance in per unit to ohms on the given base."""
    return z_pu * base_impedance(v_base_kv, s_base_mva)


def admittance_from_impedance(z):
    """Return the admittance ``1 / z`` for a (complex) impedance ``z``."""
    if z == 0:
        raise ValueError("impedance must be nonzero")
    return 1.0 / z


def mw_to_per_unit(power_mw, s_base_mva):
    """Convert a power in MW (or Mvar) to per unit."""
    if s_base_mva <= 0.0:
        raise ValueError("s_base_mva must be > 0, got %r" % s_base_mva)
    return power_mw / s_base_mva


def per_unit_to_mw(power_pu, s_base_mva):
    """Convert a power in per unit to MW (or Mvar)."""
    return power_pu * s_base_mva


def polar_to_rect(Vm, Va):
    """Return the complex voltage ``Vm * exp(j*Va)`` from polar form."""
    return cmath.rect(Vm, Va)


def rect_to_polar(value):
    """Return ``(magnitude, angle)`` of the complex number ``value``."""
    return (abs(value), cmath.phase(value))


def complex_power(voltage, current):
    """Return the complex power ``S = V * conj(I)``."""
    return voltage * current.conjugate()
