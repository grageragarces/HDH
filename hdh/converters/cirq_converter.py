from typing import Dict, List, Optional, Set, Tuple, Union
import math
import sys
import os
import cirq

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from hdh.converters._gates import fixed_gate, general_gate
from hdh.hdh import HDH
from hdh.models.circuit import Circuit

# -------- helpers --------

def _qubit_index_map(c: cirq.Circuit) -> Dict[cirq.Qid, int]:
    """Assign each qubit in `c` a stable integer index, in sorted order.

    Cirq qubits (`GridQubit`, `LineQubit`, `NamedQubit`, ...) don't share a
    common ordering, so this sorts by whichever positional attributes a given
    qubit type has (grid row/col, line x, etc.), falling back to `repr` —
    giving a deterministic index assignment regardless of qubit type.
    """
    def _key(q):
        return (
            getattr(q, "row", None),
            getattr(q, "col", None),
            getattr(q, "x", None),
            getattr(q, "y", None),
            getattr(q, "qubit_index", None),
            repr(q),
        )
    ordered = sorted(c.all_qubits(), key=_key)
    return {q: i for i, q in enumerate(ordered)}

# Cirq writes rotations as powers of a gate. Each one is a rotation by pi times the power, up to a
# global phase.
_ROTATIONS = {
    cirq.XPowGate: "rx",
    cirq.YPowGate: "ry",
    cirq.ZPowGate: "rz",
    cirq.CZPowGate: "cp",
    cirq.XXPowGate: "rxx",
    cirq.YYPowGate: "ryy",
    cirq.ZZPowGate: "rzz",
    cirq.ISwapPowGate: "xx_plus_yy",
}


def _name_and_angles(gate: Union[cirq.Gate, cirq.Operation]) -> Tuple[str, Optional[List[float]]]:
    """Qiskit's name for a Cirq gate, and its angles.

    A gate that Qiskit doesn't have keeps the name of its class, such as ``"fsimgate"``.
    """
    own_name = type(gate).__name__.lower()
    if not own_name.endswith(("gate", "channel")):
        own_name += "gate"  # so that a custom gate isn't taken for a standard one
    rotation = next((name for cls, name in _ROTATIONS.items() if isinstance(gate, cls)), None)

    if isinstance(gate, cirq.ResetChannel):
        return "reset", None
    if cirq.is_parameterized(gate):
        return rotation or own_name, None
    shape = cirq.qid_shape(gate)
    matrix = cirq.unitary(gate, None) if len(shape) <= 3 and set(shape) == {2} else None
    if matrix is None:
        return own_name, None

    name = fixed_gate(matrix)
    if name:
        return name, None
    if rotation:
        angle = math.pi * gate.exponent
        return rotation, [-angle, 0.0] if rotation == "xx_plus_yy" else [angle]
    return general_gate(matrix) or (own_name, None)

# -------- main --------

def from_cirq(c: cirq.Circuit) -> HDH:
    """Convert a Cirq circuit to an HDH.

    Gates get Qiskit's names, e.g. ``"t"`` for ``cirq.Z**0.25``. Sub-circuits
    (`cirq.CircuitOperation`) are expanded. The result of a qubit's first
    measurement goes to the classical bit with the same number as the qubit,
    and those of later measurements to new bits after the last qubit's.

    Raises:
        NotImplementedError: If a gate depends on a measurement, or a
            measurement changes its result (``invert_mask`` or
            ``confusion_map``).

    Examples:
        >>> import cirq
        >>> a, b = cirq.LineQubit.range(2)
        >>> circuit = cirq.Circuit([cirq.H(a), cirq.CNOT(a, b), cirq.measure(b)])
        >>> from_cirq(circuit).get_num_qubits()
        2
    """
    c = cirq.unroll_circuit_op(c, deep=True, tags_to_check=None)
    circuit = Circuit()
    qmap = _qubit_index_map(c)
    used_bits: Set[int] = set()
    next_bit = len(qmap)

    for op in c.all_operations():
        if cirq.control_keys(op):
            raise NotImplementedError(
                f"'{op}' depends on a measurement, which from_cirq doesn't support yet."
            )
        qubits = [qmap[q] for q in op.qubits]
        gate = op.untagged if op.gate is None else op.gate

        if isinstance(gate, cirq.MeasurementGate):
            if any(gate.invert_mask) or gate.confusion_map:
                raise NotImplementedError(
                    f"Measurement '{gate.key}' changes its result with invert_mask or "
                    f"confusion_map, which an HDH can't store."
                )
            bits = []
            for q in qubits:
                if q in used_bits:
                    bits.append(next_bit)
                    next_bit += 1
                else:
                    bits.append(q)
                    used_bits.add(q)
            circuit.add_instruction("measure", qubits, bits)
        elif isinstance(gate, (cirq.IdentityGate, cirq.WaitGate)):
            for q in qubits:  # separately, because they don't link the qubits
                circuit.add_instruction("id", [q])
        else:
            name, angles = _name_and_angles(gate)
            circuit.add_instruction(name, qubits, params=angles)

    return circuit.build_hdh()
