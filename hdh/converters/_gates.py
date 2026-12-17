"""Gate names and angles, shared by the circuit converters.

An HDH keeps the gate names of the SDK it came from. Here they are translated to Qiskit's, so that
a circuit can come from one SDK and go to another. A gate without a name of its own, such as a
power of another gate, is recognised by its matrix.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from qiskit.circuit import ControlledGate, Instruction
from qiskit.circuit.library import get_standard_gate_name_mapping
from qiskit.quantum_info import Operator
from qiskit.synthesis import OneQubitEulerDecomposer

# Other names for gates in Qiskit's standard library. Only gates that are exactly the same, with
# the same angles in the same order, belong here.
_QISKIT_NAMES = {
    "i": "id",
    "identity": "id",
    "hadamard": "h",
    "paulix": "x",
    "pauliy": "y",
    "pauliz": "z",
    "adjoint(s)": "sdg",
    "si": "sdg",
    "adjoint(t)": "tdg",
    "ti": "tdg",
    "v": "sx",
    "adjoint(sx)": "sxdg",
    "vi": "sxdg",
    "phase": "p",
    "phaseshift": "p",
    "cnot": "cx",
    "cv": "csx",
    "toffoli": "ccx",
    "ccnot": "ccx",
    "fredkin": "cswap",
    "cphase": "cp",
    "controlledphaseshift": "cp",
    "cphaseshift": "cp",
    "cphaseshift01": "cp_o0",  # "_o0": triggered by the control being 0
    "isingxx": "rxx",
    "xx": "rxx",
    "isingyy": "ryy",
    "yy": "ryy",
    "isingzz": "rzz",
    "zz": "rzz",
}

# Qiskit's standard gates by name, and reset. A delay and a global phase act on no state, and a
# measurement is converted separately.
_STANDARD_GATES = {
    name: gate for name, gate in get_standard_gate_name_mapping().items()
    if name not in {"measure", "delay", "global_phase"}
}


def qiskit_name(name: str) -> str:
    """Qiskit's name for a gate, or the name itself if it isn't a known alternative."""
    return _QISKIT_NAMES.get(name, name)


def is_standard(name: str) -> bool:
    """Whether Qiskit's standard library has the gate, under any SDK's name."""
    return qiskit_name(name).partition("_o")[0] in _STANDARD_GATES


def standard_gate(
    name: str, params: Optional[Sequence[float]], n_qubits: int
) -> Optional[Instruction]:
    """The Qiskit gate with this name, or None if Qiskit's standard library doesn't have it.

    Raises:
        ValueError: If the angles of the gate are missing, or there are too many or too few.
    """
    if name == "rot":  # PennyLane's: a `u` with its angles in another order, and a global phase
        phi, theta, omega = angles_for(name, params, 3)
        name, params = "u", [theta, omega, phi]
    gate = _STANDARD_GATES.get(qiskit_name(name))
    options = {}
    if gate is None:
        # Qiskit adds e.g. "_o0" to the name of a gate triggered by a control being 0.
        base, _, state = qiskit_name(name).rpartition("_o")
        gate = _STANDARD_GATES.get(base)
        if not isinstance(gate, ControlledGate) or not state.isdigit():
            return None
        options["ctrl_state"] = int(state)
    if gate.num_qubits != n_qubits:
        return None
    angles = angles_for(name, params, len(gate.params))
    return gate.base_class(*angles, **options) if angles or options else gate


def angles_for(name: str, params: Optional[Sequence[float]], count: int) -> List[float]:
    """The `count` angles of a gate.

    Raises:
        ValueError: If the HDH doesn't have them, or has a different number of them.
    """
    if not count:
        return []
    if not params:
        raise ValueError(
            f"The HDH doesn't have the angles of gate '{name}'. Give every angle a value before "
            f"building the HDH."
        )
    if len(params) != count:
        raise ValueError(f"Gate '{name}' takes {count} angles, but the HDH has {len(params)}.")
    return list(params)


def cannot_rebuild(name: str, n_qubits: int, sdk: str) -> NotImplementedError:
    """The error for a gate that an SDK's converter doesn't know."""
    return NotImplementedError(
        f"Gate '{name}' on {n_qubits} qubit(s) can't be rebuilt in {sdk}. Decompose it into "
        f"standard gates before building the HDH."
    )


# --- Recognising a gate by its matrix ---
#
# The first qubit is the most significant one, as in every SDK but Qiskit.


def _key(matrix: np.ndarray) -> bytes:
    return (np.round(np.asarray(matrix, dtype=complex), 8) + 0).tobytes()  # + 0 turns -0.0 into 0.0


@lru_cache(maxsize=None)
def _fixed_gates() -> Dict[bytes, str]:
    """Qiskit's standard gates without angles, by their matrix."""
    found = {}
    for name, gate in _STANDARD_GATES.items():
        if gate.params or gate.num_qubits > 3 or name == "reset":
            continue
        versions = [gate]
        if isinstance(gate, ControlledGate):
            versions += [gate.base_class(ctrl_state=k) for k in range(2**gate.num_ctrl_qubits - 1)]
        for version in versions:
            found[_key(Operator(version).reverse_qargs().data)] = version.name
    return found


def fixed_gate(matrix: np.ndarray) -> Optional[str]:
    """Qiskit's name for the gate without angles that has this matrix, e.g. ``"t"``, if any."""
    return _fixed_gates().get(_key(matrix))


def general_gate(matrix: np.ndarray) -> Optional[Tuple[str, List[float]]]:
    """Any gate on one qubit as Qiskit's ``u``, or with one control as ``cu``, and its angles.

    Its matrix can differ by a global phase, which can't be measured.
    """
    if len(matrix) == 2:
        return "u", list(OneQubitEulerDecomposer("U").angles(matrix))
    if len(matrix) != 4 or not np.allclose([matrix[:2, 2:], matrix[2:, :2]], 0, atol=1e-8):
        return None
    if_0, if_1 = matrix[:2, :2], matrix[2:, 2:]
    for name, idle, active in (("cu", if_0, if_1), ("cu_o0", if_1, if_0)):
        phase = idle[0, 0]
        if np.allclose(idle, phase * np.eye(2), atol=1e-8):
            return name, list(OneQubitEulerDecomposer("U").angles_and_phase(active / phase))
    return None
