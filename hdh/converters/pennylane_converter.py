from typing import Dict, List, Any, Optional, Sequence, Tuple, Union
import inspect

import pennylane as qml
from pennylane.operation import Operation
from pennylane.tape import QuantumScript, OperationRecorder
from pennylane.ops.op_math import Conditional
from pennylane.measurements import MidMeasureMP,ProbabilityMP, ExpectationMP, SampleMP
from qiskit.circuit import ControlledGate
from qiskit.quantum_info import Operator

from hdh.converters._gates import (
    angles_for, cannot_rebuild, fixed_gate, general_gate, is_standard, qiskit_name, standard_gate,
)
from hdh.converters.qiskit_converter import _check_is_circuit, _ordered_operations
from hdh.hdh import HDH
from hdh.models.circuit import Circuit


# ---------- wire helpers ----------

def _wire_index_map(qs: QuantumScript) -> Dict[Any, int]:
    """Map each of `qs`'s wire labels (arbitrary, per PennyLane) to a
    contiguous 0..n-1 qubit index, in wire-declaration order."""
    return {w: i for i, w in enumerate(qs.wires)}

def _own_gates() -> Dict[str, type]:
    """PennyLane's gates by lower-case name: those on a fixed number of wires that only take
    angles."""
    gates = {}
    for _, cls in inspect.getmembers(qml, inspect.isclass):
        if (
            issubclass(cls, Operation)
            and isinstance(cls.num_wires, int)
            and isinstance(cls.num_params, int)
            and (cls.num_params == 0 or cls.ndim_params == (0,) * cls.num_params)
        ):
            gates[cls.__name__.lower()] = cls
    return gates


_OWN_GATES = _own_gates()

# PennyLane's version of Qiskit's gates, where the name differs.
_FROM_QISKIT = {
    "id": qml.Identity,
    "h": qml.Hadamard,
    "x": qml.PauliX,
    "y": qml.PauliY,
    "z": qml.PauliZ,
    "sdg": lambda wires: qml.adjoint(qml.S(wires)),
    "tdg": lambda wires: qml.adjoint(qml.T(wires)),
    "sxdg": lambda wires: qml.adjoint(qml.SX(wires)),
    "p": qml.PhaseShift,
    "u": qml.U3,
    "cx": qml.CNOT,
    "cp": qml.ControlledPhaseShift,
    "cu1": qml.ControlledPhaseShift,
    "rxx": qml.IsingXX,
    "ryy": qml.IsingYY,
    "rzz": qml.IsingZZ,
    "ccx": qml.Toffoli,
}
_ANGLES = {"p": 1, "u": 3, "cp": 1, "cu1": 1, "rxx": 1, "ryy": 1, "rzz": 1}


def _mk_op(name: str, params: Optional[Sequence[float]], wires: List[int]):
    """Build a PennyLane operation from a gate's name in an HDH, whichever SDK it is from.

    Constructing the returned op enqueues it on whatever queuing context is
    currently active (e.g. inside a `qml.tape.make_qscript`-wrapped function),
    which is how `to_pennylane` uses this.

    Raises:
        NotImplementedError: If PennyLane has no such gate.
        ValueError: If the HDH has the wrong number of angles or qubits for it.
    """
    common = qiskit_name(name)
    if common in _FROM_QISKIT:
        return _FROM_QISKIT[common](*angles_for(name, params, _ANGLES.get(common, 0)), wires=wires)
    gate = _OWN_GATES.get(name) or _OWN_GATES.get(common)
    if gate is not None:
        return gate(*angles_for(name, params, gate.num_params), wires=wires)

    # PennyLane has no gate of its own for the rest of Qiskit's.
    gate = standard_gate(name, params, len(wires))
    if gate is None or common == "reset":
        raise cannot_rebuild(name, len(wires), "PennyLane")
    # A `cu` has one more angle than the `u` it controls, so it is built from its matrix below.
    if isinstance(gate, ControlledGate) and len(gate.params) == len(gate.base_gate.params):
        count = gate.num_ctrl_qubits
        values = [bool(gate.ctrl_state >> i & 1) for i in range(count)]
        base = _mk_op(gate.base_gate.name, gate.base_gate.params, wires[count:])
        return qml.ctrl(base, control=wires[:count], control_values=values)
    return qml.QubitUnitary(Operator(gate).reverse_qargs().data, wires=wires)


def _name_and_angles(op) -> Tuple[str, Optional[List[float]]]:
    """The name and angles of a PennyLane operation.

    PennyLane's own name is kept if a converter can rebuild the gate from it. Others, such as
    ``qml.ctrl(qml.S(1), control=0)``, get the name of the gate they are equal to, if there is one.
    """
    name = op.name.lower()
    try:
        angles = [float(p) for p in op.parameters] or None
    except (TypeError, ValueError):  # a matrix, or an angle without a value
        angles = None
    if is_standard(name) or name in _OWN_GATES or len(op.wires) > 3 or not op.has_matrix:
        return name, angles
    matrix = qml.matrix(op, wire_order=op.wires)
    fixed = fixed_gate(matrix)
    return (fixed, None) if fixed else general_gate(matrix) or (name, angles)


def _condition_measurement(condition) -> MidMeasureMP:
    """The measurement that has to give 1 for a conditional operation to happen.

    Raises:
        NotImplementedError: For any other condition, because an HDH can't store it.
    """
    measurements = getattr(condition, "measurements", None) or []
    if len(measurements) != 1 or [bool(condition.processing_fn(b)) for b in (0, 1)] != [False, True]:
        raise NotImplementedError(
            "An HDH can only store the condition that one measurement gives 1. Conditions such as "
            "`m == 0` or `m1 & m2`, and the `else` function of `qml.cond`, aren't supported."
        )
    return measurements[0]

# ---------- from_pennylane ----------

def from_pennylane(circ_like: Union[QuantumScript, OperationRecorder]) -> HDH:
    """Convert a PennyLane `QuantumScript` (or recorded operations) to an HDH.

    Supports gates, mid-circuit measurements, and `qml.cond` if the condition
    is that one measurement gives 1. Barriers are left out. Wire labels are
    renumbered ``0..n-1`` in declaration order.

    Raises:
        NotImplementedError: For any other `qml.cond` condition, including an
            ``else`` function, and for a measurement with ``postselect``.

    Examples:
        >>> import pennylane as qml
        >>> script = qml.tape.QuantumScript(
        ...     [qml.Hadamard(0), qml.CNOT([0, 1])], [qml.probs(wires=1)])
        >>> from_pennylane(script).get_num_qubits()
        2
    """
    qs = circ_like
    wire2idx = _wire_index_map(qs)

    circuit = Circuit()

    # Track which mid-measure maps to which classical bit index
    meas_mp_to_cbit: Dict[MidMeasureMP, int] = {}
    next_cbit = 0

    for op in qs.operations:
        # mid-circuit measure -> explicit "measure" instruction
        if isinstance(op, (MidMeasureMP,ProbabilityMP, ExpectationMP, SampleMP)):
            if getattr(op, "postselect", None) is not None:
                raise NotImplementedError("An HDH can't store the `postselect` of a measurement.")
            w = op.wires[0]
            cbit = meas_mp_to_cbit.setdefault(op, next_cbit)
            if cbit == next_cbit:
                next_cbit += 1
            circuit.add_instruction("measure", [wire2idx[w]], [cbit])
            if getattr(op, "reset", False):
                circuit.add_instruction("reset", [wire2idx[w]])
            continue

        # conditional op (qml.cond -> Conditional container)
        if isinstance(op, Conditional):
            then = op.base
            mp = _condition_measurement(op.meas_val)
            cbit = meas_mp_to_cbit.setdefault(mp, next_cbit)
            if cbit == next_cbit:
                next_cbit += 1

            qidxs = [wire2idx[w] for w in then.wires]
            name, params = _name_and_angles(then)
            circuit.add_instruction(name, qidxs, bits=[cbit], cond_flag="p", params=params)
            continue

        # plain operation
        if isinstance(op, qml.Barrier):
            continue
        qidxs = [wire2idx[w] for w in op.wires]
        if isinstance(op, qml.Identity):
            for q in qidxs:  # separately, because it doesn't link the qubits
                circuit.add_instruction("identity", [q])
            continue
        name, params = _name_and_angles(op)
        circuit.add_instruction(name, qidxs, params=params)

    return circuit.build_hdh()


# ---------- to_pennylane ----------

def to_pennylane(hdh: HDH) -> QuantumScript:
    """Convert an HDH back into a PennyLane `QuantumScript`.

    Each multi-qubit gate is rebuilt from its ``_stage2`` hyperedge, as in
    `to_qiskit`. Measurements and conditional gates are replayed through
    `qml.measure` and `qml.cond`.

    Raises:
        NotImplementedError: If the HDH isn't of a circuit, e.g. a measurement
            pattern or a quantum walk, if PennyLane doesn't have one of its
            gates, or if a gate depends on a bit that isn't measured before it.
        ValueError: If the angles of a gate are missing, or it has the wrong
            number of angles or qubits.

    Examples:
        >>> import pennylane as qml
        >>> script = qml.tape.QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1])])
        >>> [op.name for op in to_pennylane(from_pennylane(script)).operations]
        ['Hadamard', 'CNOT']
    """
    _check_is_circuit(hdh, "converted to PennyLane")
    operations = _ordered_operations(hdh)
    qubit_map = {q: i for i, q in enumerate(sorted({q for op in operations for q in op.qubits}))}

    def _replay():
        measured: Dict[int, MidMeasureMP] = {}
        for op in operations:
            wires = [qubit_map[q] for q in op.qubits]
            if op.name == "measure":
                measured[op.bits[0]] = qml.measure(wires[0])
            elif op.conditional:
                if op.bits[0] not in measured:
                    raise NotImplementedError(
                        f"Gate '{op.name}' depends on classical bit {op.bits[0]}, which isn't "
                        f"measured before it. A condition in PennyLane needs a measurement."
                    )
                qml.cond(measured[op.bits[0]], _mk_op)(op.name, op.params, wires)
            elif op.name == "reset":
                qml.measure(wires[0], reset=True)  # PennyLane resets by measuring
            else:
                _mk_op(op.name, op.params, wires)

    return qml.tape.make_qscript(_replay)()
