from typing import Dict, List, Any, Optional, Sequence, Set, Union
import inspect
import re

import pennylane as qml
from pennylane.operation import Operation
from pennylane.tape import QuantumScript, OperationRecorder
from pennylane.ops.op_math import Conditional
from pennylane.measurements import MidMeasureMP,ProbabilityMP, ExpectationMP, SampleMP

from hdh.converters._gates import angles_for, cannot_rebuild, qiskit_name
from hdh.converters.qiskit_converter import _check_is_circuit
from hdh.hdh import HDH
from hdh.models.circuit import Circuit


# ---------- wire helpers ----------

def _wire_index_map(qs: QuantumScript) -> Dict[Any, int]:
    """Map each of `qs`'s wire labels (arbitrary, per PennyLane) to a
    contiguous 0..n-1 qubit index, in wire-declaration order."""
    return {w: i for i, w in enumerate(qs.wires)}

# These converters target the circuit model only, whose HDHs name every
# state q<index>_t<time> / c<index>_t<time>, so parsing the index is safe
# here. Model-agnostic code should read `hdh.wire_of` instead.
_Q_RE = re.compile(r'^q(\d+)_t\d+$')
_C_RE = re.compile(r'^c(\d+)_t\d+$')

def _parse_qubit(node_id: str) -> Optional[int]:
    """Return the qubit index encoded in a node id like ``q3_t7``, else None."""
    m = _Q_RE.match(node_id)
    return int(m.group(1)) if m else None

def _parse_cbit(node_id: str) -> Optional[int]:
    """Return the classical bit index encoded in a node id like ``c3_t7``, else None."""
    m = _C_RE.match(node_id)
    return int(m.group(1)) if m else None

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
    if gate is None:
        raise cannot_rebuild(name, len(wires), "PennyLane")
    return gate(*angles_for(name, params, gate.num_params), wires=wires)

# ---------- from_pennylane ----------

def from_pennylane(circ_like: Union[QuantumScript, OperationRecorder]) -> HDH:
    """Convert a PennyLane `QuantumScript` (or recorded operations) to an HDH.

    Supports standard gates, mid-circuit and terminal measurements, and
    `qml.cond` on a single measurement. Wire labels are renumbered
    ``0..n-1`` in declaration order.

    Raises:
        NotImplementedError: If a `qml.cond` condition is not a measurement.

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
            mval = op.meas_val
            mps = getattr(mval, "measurements", None)
            if not mps:
                raise NotImplementedError("Only MeasurementValue-based conditions are supported.")
            mp = mps[0]  # single-bit condition
            cbit = meas_mp_to_cbit.setdefault(mp, next_cbit)
            if cbit == next_cbit:
                next_cbit += 1

            qidxs = [wire2idx[w] for w in then.wires]
            then_params = [float(p) for p in then.parameters] if then.parameters else None
            circuit.add_instruction(
                then.name.lower(),
                qidxs,
                bits=[cbit],
                modifies_flags=[True] * len(qidxs),
                cond_flag="p",
                params=then_params,
            )
            continue

        # plain operation
        name = op.name.lower()
        qidxs = [wire2idx[w] for w in op.wires]
        params = [float(p) for p in op.parameters] if op.parameters else None
        circuit.add_instruction(name, qidxs, bits=[], params=params)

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
    qubit_indices: Set[int] = set()
    for node_id in hdh.nodes:
        q = _parse_qubit(node_id)
        if q is not None:
            qubit_indices.add(q)

    qubit_map = {q: i for i, q in enumerate(sorted(qubit_indices))}

    if not qubit_map:
        return qml.tape.make_qscript(lambda: None)()

    # (sort_time, name, wires, cbit, is_cond, params)
    records: List[tuple] = []

    for edge in hdh.hyperedges:
        raw_name = hdh.gate_name.get(edge, "")
        edge_type = hdh.hyperedge_types.get(edge, "q")

        if raw_name == "measure":
            q_nodes = sorted(
                (n for n in edge if hdh.node_types.get(n) == "q"),
                key=lambda n: hdh.time_map.get(n, 0),
            )
            c_nodes = sorted(
                (n for n in edge if hdh.node_types.get(n) == "c"),
                key=lambda n: hdh.time_map.get(n, 0),
            )
            if not q_nodes or not c_nodes:
                continue
            q_idx = _parse_qubit(q_nodes[0])
            c_idx = _parse_cbit(c_nodes[0])
            if q_idx is None or c_idx is None or q_idx not in qubit_map:
                continue
            sort_time = hdh.time_map.get(c_nodes[0], 0)
            records.append((sort_time, "measure", [qubit_map[q_idx]], c_idx, False, None))
            continue

        # Stages 1 and 3 only carry wire continuity; stage 2 holds the real gate.
        if raw_name.endswith("_stage1") or raw_name.endswith("_stage3"):
            continue

        # Classical edges of a conditional gate duplicate its quantum edge.
        if edge_type == "c":
            continue

        args = hdh.edge_args.get(edge)
        if args is None:
            continue

        q_with_time, c_with_time, _ = args
        actual_name = raw_name[:-7] if raw_name.endswith("_stage2") else raw_name
        wires = [qubit_map[q] for q, _ in q_with_time if q in qubit_map]
        sort_time = min((t for _, t in q_with_time), default=0)
        is_cond = hdh.hyperedge_realisation.get(edge) == "p"
        cbit = c_with_time[0][0] if (is_cond and c_with_time) else None

        records.append((sort_time, actual_name, wires, cbit, is_cond, hdh.gate_params.get(edge)))

    records.sort(key=lambda r: r[0])

    # A multi-qubit gate contributes one record per qubit wire; keep one.
    seen: Set[tuple] = set()
    unique_records: List[tuple] = []
    for rec in records:
        sort_time, name, wires, cbit, is_cond, params = rec
        dedup_key = (sort_time, name, tuple(wires))
        if dedup_key not in seen:
            seen.add(dedup_key)
            unique_records.append(rec)

    def _replay():
        cbit_to_mp: Dict[int, Any] = {}
        for sort_time, name, wires, cbit, is_cond, params in unique_records:
            if name == "measure":
                cbit_to_mp[cbit] = qml.measure(wires[0])
                continue
            if name == "reset" and not is_cond:
                qml.measure(wires[0], reset=True)  # PennyLane resets by measuring
                continue

            if not is_cond:
                _mk_op(name, params, wires)
                continue
            if cbit not in cbit_to_mp:
                raise NotImplementedError(
                    f"Gate '{name}' depends on classical bit {cbit}, which isn't measured before "
                    f"it. A condition in PennyLane needs a measurement."
                )
            qml.cond(cbit_to_mp[cbit], lambda n=name, p=params, w=wires: _mk_op(n, p, w))()

    return qml.tape.make_qscript(_replay)()
