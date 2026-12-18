"""Quantum communication primitives, as Qiskit circuits.

Two devices that share a Bell pair can use it, with local gates and classical
messages, to either

- move a qubit's state to the other device (teledata), or
- run a controlled gate across the two devices (telegate).

Each costs one Bell pair and two classical bits. `teledata` and `telegate` are
the standalone circuits. The helpers they are made of also build the circuits
returned by `hdh.converters.to_distributed_qiskit`.
"""

from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, XGate

# Label of the only gate that acts across devices, so Bell pairs can be found
# (to count them, or to attach network noise).
BELL_LABEL = "bell"


def _bell_pair(qc: QuantumCircuit, a, b) -> None:
    """Share a Bell pair between `a` and `b`, both in state 0."""
    qc.h(a)
    qc.append(CXGate(label=BELL_LABEL), [a, b])


def _teleport(qc: QuantumCircuit, source, bell_source, bell_target, bits) -> None:
    """Move `source`'s state onto `bell_target`, using the Bell pair."""
    qc.cx(source, bell_source)
    qc.h(source)
    qc.measure(source, bits[0])
    qc.measure(bell_source, bits[1])
    with qc.if_test((bits[1], 1)):
        qc.x(bell_target)
    with qc.if_test((bits[0], 1)):
        qc.z(bell_target)


# Gates that turn each basis into the computational one, Z, and back.
_TO_Z = {"Z": (), "X": ("h",), "Y": ("sdg", "h")}
_FROM_Z = {"Z": (), "X": ("h",), "Y": ("h", "s")}


def _apply_each(qc: QuantumCircuit, gates, qubit) -> None:
    for gate in gates:
        getattr(qc, gate)(qubit)


def _cat_entangle(
    qc: QuantumCircuit, control, bell_control, bell_target, bit, basis: str = "Z"
) -> None:
    """Make `bell_target` a copy of `control` in `basis`.

    The copy can stand in for `control` in any gate that is diagonal on it in
    that basis: a control for ``"Z"``, or e.g. a qubit of RXX for ``"X"``.
    """
    _apply_each(qc, _TO_Z[basis], control)
    qc.cx(control, bell_control)
    qc.measure(bell_control, bit)
    with qc.if_test((bit, 1)):
        qc.x(bell_target)
    for qubit in (control, bell_target):
        _apply_each(qc, _FROM_Z[basis], qubit)


def _cat_disentangle(qc: QuantumCircuit, control, bell_target, bit, basis: str = "Z") -> None:
    """Undo `_cat_entangle`, leaving `control` as if it had acted directly."""
    for qubit in (control, bell_target):
        _apply_each(qc, _TO_Z[basis], qubit)
    qc.h(bell_target)
    qc.measure(bell_target, bit)
    with qc.if_test((bit, 1)):
        qc.z(control)
    _apply_each(qc, _FROM_Z[basis], control)


def teledata() -> QuantumCircuit:
    """Quantum teleportation of one qubit between two devices.

    Qubits:
        - ``q[0]``: the state to send (sender)
        - ``q[1]``: Bell pair half (sender)
        - ``q[2]``: Bell pair half (receiver), which ends up holding the state

    ``c[0]`` and ``c[1]`` hold the measurements of ``q[0]`` and ``q[1]``, which
    the sender transmits to the receiver.

    Examples:
        >>> qc = teledata()
        >>> qc.num_qubits, qc.num_clbits
        (3, 2)
    """
    qc = QuantumCircuit(3, 2, name="teledata")
    _bell_pair(qc, 1, 2)
    _teleport(qc, 0, 1, 2, qc.clbits)
    return qc


def telegate(gate: Gate = XGate()) -> QuantumCircuit:
    """Controlled `gate` whose control and target sit on different devices.

    Args:
        gate: The single-qubit gate to control. The default, X, gives a remote
            CNOT.

    Qubits:
        - ``q[0]``: control (first device)
        - ``q[1]``: target (second device)
        - ``q[2]``: Bell pair half (first device)
        - ``q[3]``: Bell pair half (second device)

    ``c[0]`` is sent from the first device to the second, ``c[1]`` back.

    Examples:
        >>> qc = telegate()
        >>> qc.num_qubits, qc.num_clbits
        (4, 2)
    """
    qc = QuantumCircuit(4, 2, name="telegate")
    _bell_pair(qc, 2, 3)
    _cat_entangle(qc, 0, 2, 3, qc.clbits[0])
    qc.append(gate.control(), [3, 1])
    _cat_disentangle(qc, 0, 3, qc.clbits[1])
    return qc


DEFAULT_PRIMITIVES = {
    "tp": teledata,
    "cat": telegate,
}
