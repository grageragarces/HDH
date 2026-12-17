from __future__ import annotations

from qiskit import QuantumCircuit, ClassicalRegister
import heapq
import sys
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from hdh.hdh import HDH, Hyperedge, NodeID
from qiskit.circuit import Clbit, ControlledGate, Instruction
from qiskit.circuit.controlflow import ControlFlowOp, IfElseOp
from qiskit.circuit.library import get_standard_gate_name_mapping
import re

from hdh.converters._gates import angles_for, cannot_rebuild, qiskit_name
from hdh.models.circuit import Circuit

# These converters target the circuit model only, whose HDHs name every
# state q<index>_t<time> / c<index>_t<time>, so parsing the index is safe
# here. Model-agnostic code should read `hdh.wire_of` instead.
_Q_RE = re.compile(r'^q(\d+)_t\d+$')
_C_RE = re.compile(r'^c(\d+)_t\d+$')

# Instructions with no effect on the computation, skipped on import.
_METADATA_OPS = {"barrier", "snapshot", "delay", "label"}


def _parse_qubit(node_id: str) -> Optional[int]:
    """Return the qubit index encoded in a node id like ``q3_t7``, else None."""
    m = _Q_RE.match(node_id)
    return int(m.group(1)) if m else None


def _parse_cbit(node_id: str) -> Optional[int]:
    """Return the classical bit index encoded in a node id like ``c3_t7``, else None."""
    m = _C_RE.match(node_id)
    return int(m.group(1)) if m else None

def _bit_index_from_cond_target(qc, target):
    """
    Extract the classical bit index from a condition target.
    
    Args:
        qc: QuantumCircuit
        target: Can be Clbit or ClassicalRegister
        
    Returns:
        int: Index of the classical bit
        
    Raises:
        NotImplementedError: If target type is unsupported or register has multiple bits
    """
    if isinstance(target, Clbit):
        return qc.clbits.index(target)
    if isinstance(target, ClassicalRegister):
        if len(target) != 1:
            raise NotImplementedError("Only 1-bit ClassicalRegister conditions are supported.")
        return qc.clbits.index(target[0])
    raise NotImplementedError(f"Unsupported condition target type: {type(target)}")

def _process_if_else_op(qc, instr, circuit):
    """
    Process an IfElseOp instruction and add it to the HDH circuit.

    An HDH conditional gate only fires when its bit is 1 and has no negated
    form, so only the true branch of a single-bit ``== 1`` test can be
    represented.

    Args:
        qc: QuantumCircuit
        instr: IfElseOp instance
        circuit: HDH Circuit object

    Raises:
        NotImplementedError: For an ``else`` branch, an unsupported condition,
            or a body holding anything other than gates.
    """
    # Extract condition - can be tuple or expr.Expr
    cond = instr.condition

    # Handle tuple condition: (Clbit|ClassicalRegister, int)
    if isinstance(cond, tuple):
        target, val = cond

        # Only support condition value == 1 for now
        if int(val) != 1:
            raise NotImplementedError(
                f"Only IfElseOp conditions == 1 are supported, got {val}"
            )

        bit_index = _bit_index_from_cond_target(qc, target)

        # An empty (or barrier-only) else is a no-op and safe to drop.
        false_body = instr.blocks[1] if len(instr.blocks) > 1 else None
        if false_body is not None and any(
            item.operation.name not in _METADATA_OPS for item in false_body.data
        ):
            raise NotImplementedError(
                "IfElseOp else branches are not supported: HDH conditional "
                "gates only fire when their bit is 1."
            )

        # Process true_body (blocks[0]) - executes when condition == 1
        if len(instr.blocks) > 0:
            true_body = instr.blocks[0]
            for inner_item in true_body.data:
                inner_instr, inner_qargs = inner_item.operation, inner_item.qubits
                # Skip metadata instructions
                if inner_instr.name in _METADATA_OPS:
                    continue

                # Each body instruction becomes a gate conditioned on bit_index;
                # one that reads or writes bits of its own would be rewired
                # onto that bit instead.
                if isinstance(inner_instr, ControlFlowOp) or inner_item.clbits:
                    raise NotImplementedError(
                        f"IfElseOp bodies may only contain gates, got '{inner_instr.name}'"
                    )

                inner_qidx = [qc.qubits.index(q) for q in inner_qargs]
                inner_params = getattr(inner_instr, "params", None) or []
                try:
                    inner_params = [float(p) for p in inner_params] or None
                except (TypeError, ValueError):
                    inner_params = None

                # Use add_conditional_gate for cleaner code
                if len(inner_qidx) == 1:
                    # Single-qubit gate
                    circuit.add_conditional_gate(
                        classical_bit=bit_index,
                        target_qubit=inner_qidx[0],
                        gate_name=inner_instr.name,
                        params=inner_params,
                    )
                else:
                    # Multi-qubit gate
                    circuit.add_conditional_gate(
                        classical_bit=bit_index,
                        target_qubit=inner_qidx[0],
                        gate_name=inner_instr.name,
                        additional_qubits=inner_qidx[1:],
                        params=inner_params,
                    )
    else:
        # For expr.Expr conditions, would need additional handling
        raise NotImplementedError(
            f"Expression-based conditions are not yet supported: {type(cond)}"
        )

def from_qiskit(qc: QuantumCircuit) -> HDH:
    """Convert a Qiskit `QuantumCircuit` to an HDH.

    Supports standard gates, measurement, and `if_test` blocks of gates
    conditioned on a single classical bit equal to 1, without an ``else``.

    Raises:
        NotImplementedError: For unsupported operations or conditions.

    Examples:
        >>> from qiskit import QuantumCircuit
        >>> qc = QuantumCircuit(2, 1)
        >>> _ = qc.h(0); _ = qc.cx(0, 1); _ = qc.measure(1, 0)
        >>> from_qiskit(qc).get_num_qubits()
        2
    """
    circuit = Circuit()

    for item in qc.data:
        instr, qargs, cargs = item.operation, item.qubits, item.clbits
        # Skip metadata instructions
        if instr.name in _METADATA_OPS:
            continue

        # Get indices
        q_indices = [qc.qubits.index(q) for q in qargs]
        c_indices = [qc.clbits.index(c) for c in cargs]

        # Handle IfElseOp
        if isinstance(instr, IfElseOp):
            _process_if_else_op(qc, instr, circuit)
            continue

        # Handle standard instructions
        if instr.name == "measure":
            circuit.add_instruction("measure", q_indices, c_indices)
        else:
            modifies_flags = [True] * len(q_indices)
            raw_params = getattr(instr, "params", None) or []
            try:
                params = [float(p) for p in raw_params] or None
            except (TypeError, ValueError):
                # Unbound symbolic Parameter objects can't be stored as floats.
                params = None
            circuit.add_instruction(instr.name, q_indices, c_indices, modifies_flags, params=params)

    return circuit.build_hdh()

@dataclass(frozen=True)
class _Operation:
    """One circuit instruction recovered from an HDH, in the HDH's own indices.

    ``qubit_times`` holds, per qubit, the time of the state the operation
    produces (for a measurement, of the state it measures). ``bit_times`` holds
    the time of the classical state written by a measurement, or read by a
    conditional gate.
    """
    name: str
    qubits: Tuple[int, ...]
    qubit_times: Tuple[int, ...]
    bits: Tuple[int, ...] = ()
    bit_times: Tuple[int, ...] = ()
    conditional: bool = False
    params: Optional[Tuple[float, ...]] = None

    @property
    def sort_key(self) -> tuple:
        time = self.bit_times[0] if self.name == "measure" else min(self.qubit_times, default=0)
        return (time, self.name, self.qubits, self.bits)

    def accesses(self) -> List[Tuple[Tuple[str, int], float]]:
        """The wires used, each with its position along that wire.

        Reading a state (measuring it, or conditioning on a bit) comes after the
        operation that produced it and before the next one, hence the half step.
        """
        reads_qubit = 0.5 if self.name == "measure" else 0
        reads_bit = 0.5 if self.conditional else 0
        return (
            [(("q", q), t + reads_qubit) for q, t in zip(self.qubits, self.qubit_times)]
            + [(("c", b), t + reads_bit) for b, t in zip(self.bits, self.bit_times)]
        )


# Qiskit's standard gates by name, and reset. A barrier-like delay and a global phase act on no
# state, and a measurement is converted separately.
_STANDARD_GATES = {
    name: gate for name, gate in get_standard_gate_name_mapping().items()
    if name not in {"measure", "delay", "global_phase"}
}


def _rebuild_gate(op: _Operation) -> Instruction:
    """The Qiskit gate for an operation of an HDH.

    Raises:
        NotImplementedError: If it isn't one of Qiskit's standard gates, under any SDK's name.
        ValueError: If the HDH has the wrong number of angles for it.
    """
    name = qiskit_name(op.name)
    gate = _STANDARD_GATES.get(name)
    options = {}
    if gate is None:
        # Qiskit adds e.g. "_o0" to the name of a gate triggered by a control being 0.
        name, _, state = name.rpartition("_o")
        gate = _STANDARD_GATES.get(name)
        if isinstance(gate, ControlledGate) and state.isdigit():
            options["ctrl_state"] = int(state)
        else:
            gate = None
    if gate is None or gate.num_qubits != len(op.qubits):
        raise cannot_rebuild(op.name, len(op.qubits), "Qiskit")
    angles = angles_for(op.name, op.params, len(gate.params))
    return gate.base_class(*angles, **options) if angles or options else gate


def _check_is_circuit(hdh: HDH, action: str) -> None:
    """Refuse an HDH that isn't of a circuit, rather than leave out what can't be converted.

    Args:
        action: What was asked for, e.g. ``"converted to Qiskit"``, for the error message.
    """
    problem = None
    for node in sorted(hdh.nodes, key=lambda n: (hdh.time_map[n], n)):
        parse = _parse_qubit if hdh.node_types[node] == "q" else _parse_cbit
        if parse(node) is None:
            problem = f"'{node}' is not a circuit's qubit or bit"
            break
    else:
        unknown = [
            sorted(edge) for edge in hdh.hyperedges
            if hdh.gate_name.get(edge) != "measure" and edge not in hdh.edge_args
        ]
        if unknown:
            edge = min(unknown, key=lambda nodes: (max(hdh.time_map[n] for n in nodes), nodes))
            step = hdh.gate_name.get(frozenset(edge), "unnamed")
            problem = f"step '{step}' ({', '.join(edge)}) is not recorded as a circuit gate"
    if problem:
        raise NotImplementedError(
            f"Only HDHs of circuits can be {action}. In this one, {problem}. Use an HDH from a "
            f"circuit converter such as from_qiskit, or from hdh.models.circuit.Circuit."
        )


def _ordered_operations(hdh: HDH, *, include_circuit_cuts: bool = False) -> List[_Operation]:
    """Recover the instructions of a circuit HDH in an order that can be executed.

    Timesteps alone don't give that order: a measurement shares its timestep
    with the next gate on the same qubit, and a conditional gate can end at a
    different time on each of its qubits. Operations are therefore ordered along
    every wire they touch.

    Raises:
        NotImplementedError: If a classical bit is reused in a way that leaves no
            consistent order.
    """
    operations: Set[_Operation] = set()

    for edge in hdh.hyperedges:
        raw_name = hdh.gate_name.get(edge, "")

        if raw_name == "measure":
            by_time = sorted(edge, key=lambda n: (hdh.time_map.get(n, 0), n))
            q_node = next((n for n in by_time if hdh.node_types.get(n) == "q"), None)
            c_node = next((n for n in by_time if hdh.node_types.get(n) == "c"), None)
            if q_node is None or c_node is None:
                continue
            q_idx, c_idx = _parse_qubit(q_node), _parse_cbit(c_node)
            if q_idx is None or c_idx is None:
                continue
            operations.add(_Operation(
                "measure", (q_idx,), (hdh.time_map[q_node],), (c_idx,), (hdh.time_map[c_node],),
            ))
            continue

        # Stages 1 and 3 only carry wire continuity; stage 2 holds the real gate.
        if raw_name.endswith("_stage1") or raw_name.endswith("_stage3"):
            continue

        # Classical edges of a conditional gate duplicate its quantum edge.
        # Hybrid circuit-cut edges (hybrid_mode == "circuit_cut") are kept when requested.
        if hdh.hyperedge_types.get(edge, "q") == "c":
            is_hybrid_cut_edge = (
                include_circuit_cuts
                and hdh.edge_metadata.get(edge, {}).get("hybrid_mode") == "circuit_cut"
            )
            if not is_hybrid_cut_edge:
                continue

        args = hdh.edge_args.get(edge)
        if args is None:
            continue

        # A gate contributes one edge per qubit wire; the set keeps one copy.
        q_with_time, c_with_time, _ = args
        conditional = hdh.hyperedge_realisation.get(edge) == "p" and bool(c_with_time)
        params = hdh.gate_params.get(edge)
        operations.add(_Operation(
            name=raw_name[:-7] if raw_name.endswith("_stage2") else raw_name,
            qubits=tuple(q for q, _ in q_with_time),
            qubit_times=tuple(t for _, t in q_with_time),
            # edge_args store the tick after the bit's value, not the value's own.
            bits=tuple(c for c, _ in c_with_time) if conditional else (),
            bit_times=tuple(t - 1 for _, t in c_with_time) if conditional else (),
            conditional=conditional,
            params=tuple(params) if params else None,
        ))

    ordered = sorted(operations, key=lambda op: op.sort_key)

    # Each operation waits for the ones just before it on every wire it touches.
    on_wire: Dict[Tuple[str, int], Dict[float, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, op in enumerate(ordered):
        for wire, position in op.accesses():
            on_wire[wire][position].append(i)

    followers: List[Set[int]] = [set() for _ in ordered]
    waiting_for = [0] * len(ordered)
    for positions in on_wire.values():
        groups = [positions[p] for p in sorted(positions)]
        for earlier, later in zip(groups, groups[1:]):
            for i in earlier:
                for j in later:
                    if i != j and j not in followers[i]:
                        followers[i].add(j)
                        waiting_for[j] += 1

    ready = [i for i, n in enumerate(waiting_for) if n == 0]
    heapq.heapify(ready)
    result: List[_Operation] = []
    while ready:
        i = heapq.heappop(ready)
        result.append(ordered[i])
        for j in followers[i]:
            waiting_for[j] -= 1
            if waiting_for[j] == 0:
                heapq.heappush(ready, j)

    if len(result) != len(ordered):
        raise NotImplementedError(
            "The HDH's operations have no consistent order, because a classical bit is "
            "reused by measurements at overlapping times. Measure into separate bits."
        )
    return result


def to_qiskit(hdh: HDH) -> QuantumCircuit:
    """Convert an HDH back into a Qiskit `QuantumCircuit`.

    Each multi-qubit gate is rebuilt from its ``_stage2`` hyperedge. Gate
    angles come from `HDH.gate_params`.

    Raises:
        NotImplementedError: If the HDH isn't of a circuit, e.g. a measurement
            pattern or a quantum walk, or if it has a gate that isn't in
            Qiskit's standard library.
        ValueError: If the angles of a gate are missing, or there are too many
            or too few of them.

    Examples:
        >>> from qiskit import QuantumCircuit
        >>> qc = QuantumCircuit(2)
        >>> _ = qc.h(0); _ = qc.cx(0, 1)
        >>> [inst.operation.name for inst in to_qiskit(from_qiskit(qc)).data]
        ['h', 'cx']
    """
    _check_is_circuit(hdh, "converted to Qiskit")
    qubit_indices: Set[int] = set()
    bit_indices:   Set[int] = set()

    for node_id in hdh.nodes:
        q = _parse_qubit(node_id)
        if q is not None:
            qubit_indices.add(q)
            continue
        c = _parse_cbit(node_id)
        if c is not None:
            bit_indices.add(c)

    # Map global qubit/bit indices to a dense local range so a partition holding
    # e.g. qubits {2, 3} produces a 2-qubit circuit, not a 4-qubit one.
    qubit_map = {q: i for i, q in enumerate(sorted(qubit_indices))}
    bit_map   = {c: i for i, c in enumerate(sorted(bit_indices))}
    n_qubits  = len(qubit_map)
    n_bits    = len(bit_map)

    if n_qubits == 0:
        return QuantumCircuit()

    qc = QuantumCircuit(n_qubits, n_bits) if n_bits > 0 else QuantumCircuit(n_qubits)

    for op in _ordered_operations(hdh):
        qubits = [qubit_map[q] for q in op.qubits]
        bits = [bit_map[c] for c in op.bits]
        if op.name == "measure":
            qc.measure(qubits, bits)
            continue
        gate = _rebuild_gate(op)
        if op.conditional:
            with qc.if_test((qc.clbits[bits[0]], 1)):
                qc.append(gate, qubits)
        else:
            qc.append(gate, qubits)

    return qc


def _condition_bits(hdh: HDH, edge: Hyperedge) -> Set[NodeID]:
    """The classical nodes that decide whether a conditional gate runs.

    They are on a hyperedge of their own, not on the gate's quantum ones.
    """
    if hdh.hyperedge_realisation.get(edge) != "p" or edge not in hdh.edge_args:
        return set()
    # edge_args store the tick after the bit's value, not the value's own.
    return {hdh.node_id(f"c{bit}", time - 1) for bit, time in hdh.edge_args[edge][1]}


def _project_hdh(hdh: HDH, node_set: Set[str]) -> HDH:
    """
    Restrict an HDH to ``node_set``, keeping only hyperedges fully inside it.

    Hyperedges that straddle the boundary are dropped: those are the cut edges
    that a full DQC implementation replaces with teledata/telegate primitives.
    """
    sub = HDH()

    for nid in node_set:
        if nid not in hdh.nodes:
            continue
        sub.add_node(hdh.wire_of[nid], hdh.time_map[nid], hdh.node_types[nid], node_real=hdh.node_realisation.get(nid, "a"))

    for edge in hdh.hyperedges:
        if not edge.issubset(node_set) or not _condition_bits(hdh, edge) <= node_set:
            continue
        sub.add_hyperedge(
            set(edge),
            hdh.hyperedge_types[edge],
            name=hdh.gate_name.get(edge),
            node_real=hdh.hyperedge_realisation.get(edge, "a"),
            role=hdh.edge_role.get(edge),
        )
        if edge in hdh.edge_args:
            sub.edge_args[edge] = hdh.edge_args[edge]
        if edge in hdh.gate_params:
            sub.gate_params[edge] = hdh.gate_params[edge]

    return sub


def partitions_to_qiskit(hdh: HDH, partitions: List[Set[str]]) -> List[QuantumCircuit]:
    """Split a partitioned HDH into one Qiskit circuit per partition.

    Each circuit keeps only the gates entirely inside its partition; gates
    across partitions are the cuts a distributed run must implement with
    communication primitives. That includes a gate that depends on a bit
    measured in another partition.

    Args:
        partitions: Node sets, e.g. from `compute_cut`.

    Raises:
        NotImplementedError: If the HDH isn't of a circuit, or has a gate that
            isn't in Qiskit's standard library.

    Examples:
        >>> from qiskit import QuantumCircuit
        >>> from hdh.passes.cut import compute_cut
        >>> qc = QuantumCircuit(4)
        >>> _ = qc.cx(0, 1); _ = qc.cx(2, 3)
        >>> hdh = from_qiskit(qc)
        >>> partitions, cut_cost = compute_cut(hdh, k=2, cap=2)
        >>> cut_cost, [c.num_qubits for c in partitions_to_qiskit(hdh, partitions)]
        (0, [2, 2])
    """
    _check_is_circuit(hdh, "converted to Qiskit")
    return [to_qiskit(_project_hdh(hdh, node_set)) for node_set in partitions]
