from typing import Any, Dict, List, Optional, Tuple
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from hdh.converters._gates import fixed_gate, general_gate, is_standard
from hdh.hdh import HDH
from hdh.models.circuit import Circuit

import braket._sdk as braket
from braket.circuits import Circuit as BraketCircuit
from braket.circuits import Gate as BraketGate
from braket.circuits import Instruction as BraketInstruction

# ----- helpers -----

def _collect_qubits(bk: BraketCircuit) -> List[Any]:
    """Return a stable, sorted list of qubit labels used by the circuit."""
    qs = set()
    for instr in bk.instructions:
        qs.update(instr.control, instr.target)
    # Braket qubits are usually ints; sort by repr to be safe with Qubit objects
    return sorted(qs, key=lambda x: (str(type(x)), int(x) if isinstance(x, int) else str(x)))

def _qindex_map(bk: BraketCircuit) -> Dict[Any, int]:
    """Map Braket qubit labels to contiguous indices 0..n-1."""
    ordered = _collect_qubits(bk)
    return {q: i for i, q in enumerate(ordered)}

def _name_of(instr: BraketInstruction) -> str:
    """Lowercase operator name (e.g., 'x', 'cx', 'measure')."""
    op = instr.operator
    # gates.Gate has .name; noise.Noise has .name; Measure is a gate too
    n = getattr(op, "name", None)
    if n is None:
        # fallback to class name
        n = op.__class__.__name__
    return n.lower()

def _matrix_of(instr: BraketInstruction) -> Optional[Any]:
    """The matrix of a gate with its controls and power, if it has one and isn't too large."""
    controls, count = len(instr.control), len(instr.control) + len(instr.target)
    if count > 3:
        return None
    # Braket sorts the qubits of a matrix by number, so number them in the order of the gate.
    renumbered = BraketInstruction(
        instr.operator, range(controls, count), control=range(controls),
        control_state=instr.control_state, power=instr.power,
    )
    try:
        return BraketCircuit([renumbered]).to_unitary()
    except (NotImplementedError, TypeError):  # a pulse, or an angle without a value
        return None

def _name_and_angles(instr: BraketInstruction) -> Tuple[str, Optional[List[float]]]:
    """The name and angles of an operation.

    Braket's own name is kept if Qiskit has the same gate. Others, and gates with the `control` or
    `power` option, get the name of the gate they are equal to, if there is one.
    """
    name = _name_of(instr)
    if not isinstance(instr.operator, BraketGate):
        return name, None
    try:
        angles = [float(angle) for angle in getattr(instr.operator, "parameters", [])] or None
    except TypeError:  # a FreeParameter without a value
        angles = None
    if not instr.control and instr.power == 1 and is_standard(name):
        return name, angles

    matrix = _matrix_of(instr)
    if matrix is not None:
        fixed = fixed_gate(matrix)
        found = (fixed, None) if fixed else general_gate(matrix)
        if found:
            return found
    power = "" if instr.power == 1 else f"**{instr.power}"
    return "c" * len(instr.control) + name + power, angles

def _is_measure(instr: BraketInstruction) -> bool:
    """Return whether `instr` is a measurement operation."""
    return _name_of(instr) in {"measure", "m"}

def _is_ignorable(instr: BraketInstruction) -> bool:
    """Return whether `instr` should be skipped entirely (e.g. a barrier).

    Always `False` currently — Braket has no explicit barrier instruction —
    kept as an extension point for future instruction types that should be
    silently skipped rather than converted.
    """
    return False

# ----- main -----

def from_braket(bk: BraketCircuit) -> HDH:
    """Convert an Amazon Braket `Circuit` to an HDH.

    Gates keep Braket's names and their angles. Gates with the ``control`` or
    ``power`` option get the name of the gate they are equal to, e.g. ``"ccx"``
    for ``x(2, control=[0, 1])``. Measurements are supported, and noise
    operations are kept by name only. Classical control flow raises
    `NotImplementedError`.

    Examples:
        >>> from braket.circuits import Circuit as BraketCircuit
        >>> from_braket(BraketCircuit().h(0).cnot(0, 1)).get_num_qubits()
        2
    """
    qmap = _qindex_map(bk)
    circuit = Circuit()

    for instr in bk.instructions:
        if _is_ignorable(instr):
            continue

        q_indices = [qmap[q] for q in [*instr.control, *instr.target]]

        # Basic check for classical control (Braket may wrap ops with conditions in newer APIs)
        if hasattr(instr, "condition") and instr.condition is not None:
            # Only implement if you have a bit-index mapping. Braket conditions are not 1-bit Clbits.
            raise NotImplementedError("Classical conditionals in Braket are not supported yet.")

        if _is_measure(instr):
            # Measurement is per qubit target
            circuit.add_instruction("measure", q_indices, None)
            continue

        # Treat any other op (gate or noise) as a modifying quantum op
        name, angles = _name_and_angles(instr)
        circuit.add_instruction(name, q_indices, params=angles)

    return circuit.build_hdh()
