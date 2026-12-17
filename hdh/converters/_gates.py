"""Gate names and angles, as the converters that rebuild a circuit read them.

An HDH keeps the gate names of the SDK it came from. Here they are translated to Qiskit's, so that
a circuit can come from one SDK and go to another.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence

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
    "adjoint(t)": "tdg",
    "adjoint(sx)": "sxdg",
    "phase": "p",
    "phaseshift": "p",
    "cnot": "cx",
    "toffoli": "ccx",
    "fredkin": "cswap",
    "cphase": "cp",
    "controlledphaseshift": "cp",
    "isingxx": "rxx",
    "isingyy": "ryy",
    "isingzz": "rzz",
}


def qiskit_name(name: str) -> str:
    """Qiskit's name for a gate, or the name itself if it isn't a known alternative."""
    return _QISKIT_NAMES.get(name, name)


def angles_for(name: str, params: Optional[Sequence[float]], count: int) -> List[float]:
    """The `count` angles of a gate. They are 0, with a warning, if the HDH doesn't have them.

    Raises:
        ValueError: If the HDH has a different number of them.
    """
    if not count:
        return []
    if not params:
        warnings.warn(
            f"The HDH doesn't have the angles of gate '{name}', so each angle is set to 0.",
            stacklevel=2,
        )
        return [0.0] * count
    if len(params) != count:
        raise ValueError(f"Gate '{name}' takes {count} angles, but the HDH has {len(params)}.")
    return list(params)


def cannot_rebuild(name: str, n_qubits: int, sdk: str) -> NotImplementedError:
    """The error for a gate that an SDK's converter doesn't know."""
    return NotImplementedError(
        f"Gate '{name}' on {n_qubits} qubit(s) can't be rebuilt in {sdk}. Decompose it into "
        f"standard gates before building the HDH."
    )
