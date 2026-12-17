"""Shared data structures, model-compatibility guards, and interchange helpers
for comparing HDH's internal cutters against external DQC, circuit-cutting, and
hypergraph partitioning libraries.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from hdh.hdh import HDH, NodeID
from hdh.passes.comm_schedule import communication_metrics
from hdh.passes.cut import (
    _attach_classical,
    _normalise_caps,
    _qubit_of,
    cost as hdh_cut_cost,
    partition_logical_qubit_size,
)

_CIRCUIT_Q_NODE_RE = re.compile(r"^q(\d+)_t\d+$")
_CIRCUIT_C_NODE_RE = re.compile(r"^c(\d+)_t\d+$")
_NON_CIRCUIT_GATE_NAMES = frozenset({"n", "e", "m", "c", "k", "r", "update"})


class CutterCategory(str, Enum):
    """High-level classification of a cutter for fair comparison and plotting."""

    HDH_NATIVE = "hdh_native"
    DQC_ENTANGLEMENT = "dqc_entanglement"
    CIRCUIT_CUTTING = "circuit_cutting"


@dataclass
class HardwareSpec:
    """Target multi-QPU hardware specification shared across cutters."""

    k: int
    cap: Union[int, List[int]]
    dist: Optional[List[List[float]]] = None
    seed: int = 0
    timeout_s: float = 120.0

    def normalised_caps(self) -> List[int]:
        """Return per-QPU integer capacities of length ``k``."""
        return _normalise_caps(self.cap, self.k)

    def is_heterogeneous(self) -> bool:
        caps = self.normalised_caps()
        return len(set(caps)) > 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k": int(self.k),
            "cap": self.normalised_caps(),
            "dist": self.dist,
            "seed": int(self.seed),
            "timeout_s": float(self.timeout_s),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareSpec":
        return cls(
            k=int(data["k"]),
            cap=data["cap"],
            dist=data.get("dist"),
            seed=int(data.get("seed", 0)),
            timeout_s=float(data.get("timeout_s", 120.0)),
        )


@dataclass
class ComparisonResult:
    """Normalized output returned by every internal and external cutter."""

    backend: str
    display_name: str
    version: str
    category: str
    ran_on_hdh: bool
    isolated_env: bool
    feasible: bool
    ebits: Optional[float] = None
    primitive_breakdown: Dict[str, float] = field(default_factory=dict)
    n_wire_cuts: Optional[int] = None
    n_gate_cuts: Optional[int] = None
    gamma_sq: Optional[float] = None
    n_subcircuits: Optional[int] = None
    capacities_enforced: bool = True
    max_qpu_qubits_used: List[int] = field(default_factory=list)
    capacity_overflow: int = 0
    heterogeneous_caps_supported: bool = False
    topology_aware: bool = False
    matching_rounds: Optional[int] = None
    hdh_projected_quantum_cost: Optional[float] = None
    hdh_projected_classical_cost: Optional[float] = None
    runtime_s: float = 0.0
    caveats: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ComparisonResult":
        return cls(**data)


def is_circuit_hdh(hdh: HDH) -> Tuple[bool, str]:
    """Check whether ``hdh`` represents a quantum circuit convertible to SDKs.

    External DQC and circuit-cutting libraries operate strictly on quantum
    circuits rather than HDH's general directed hypergraph IR. This guard
    rejects MBQC, QW, QCA, Hamilton, and arbitrary non-circuit HDHs cleanly.
    """
    if not isinstance(hdh, HDH):
        return False, f"Expected an HDH instance, got {type(hdh).__name__}."
    if not hdh.nodes:
        return False, "HDH contains no nodes."

    # Check for non-circuit node naming (e.g., MBQC arbitrary labels, QCA cell labels, QW m0_t3).
    for nid in hdh.nodes:
        ntype = hdh.node_types.get(nid)
        if ntype == "q":
            if not _CIRCUIT_Q_NODE_RE.match(nid):
                return (
                    False,
                    f"Quantum node '{nid}' does not follow circuit wire naming 'q<idx>_t<t>' "
                    "(non-circuit model such as MBQC, QCA, or custom HDH).",
                )
        elif ntype == "c":
            if not _CIRCUIT_C_NODE_RE.match(nid):
                return (
                    False,
                    f"Classical node '{nid}' does not follow circuit wire naming 'c<idx>_t<t>' "
                    "(non-circuit model such as MBQC, QW, or QCA).",
                )

    # Check for non-circuit operation labels (QW uses k/r/m with q0..qN nodes!).
    for edge, gname in hdh.gate_name.items():
        if gname is None:
            continue
        base_name = str(gname).lower().split("_stage")[0]
        if base_name in _NON_CIRCUIT_GATE_NAMES:
            return (
                False,
                f"Hyperedge gate name '{gname}' belongs to a non-circuit model "
                "(MBQC, QW, or QCA) rather than a quantum circuit.",
            )

    # Circuit.build_hdh() populates edge_args for all circuit operations.
    if hdh.hyperedges and not hdh.edge_args:
        return (
            False,
            "HDH has hyperedges without circuit `edge_args` metadata; "
            "it cannot be losslessly translated to a circuit SDK.",
        )

    return True, "ok"


def ensure_circuit_hdh(hdh: HDH, backend_name: str) -> None:
    """Raise ``ValueError`` if ``hdh`` is not compatible with circuit-only cutters."""
    ok, reason = is_circuit_hdh(hdh)
    if not ok:
        raise ValueError(
            f"Backend '{backend_name}' operates on quantum circuits only and cannot "
            f"run on this HDH: {reason}"
        )


def audit_partition_capacity(
    hdh: HDH,
    partitions: Sequence[Set[NodeID]],
    caps: Sequence[int],
) -> Tuple[List[int], int, bool]:
    """Audit actual unique logical qubits per QPU against ``caps``.

    Returns ``(used_per_qpu, total_overflow, all_within_cap)``.
    """
    used = partition_logical_qubit_size(hdh, list(partitions))
    if len(used) < len(caps):
        used = list(used) + [0] * (len(caps) - len(used))
    overflow = sum(max(0, u - int(c)) for u, c in zip(used, caps))
    return [int(u) for u in used], int(overflow), overflow == 0


def audit_wire_bins_capacity(
    wire_bins: Sequence[Iterable[str]],
    caps: Sequence[int],
) -> Tuple[List[int], int, bool]:
    """Audit unique quantum wires per QPU bin against ``caps``."""
    used = [len(set(b)) for b in wire_bins]
    if len(used) < len(caps):
        used = used + [0] * (len(caps) - len(used))
    overflow = sum(max(0, u - int(c)) for u, c in zip(used, caps))
    return used, int(overflow), overflow == 0


def qubit_assignment_to_hdh_partitions(
    hdh: HDH,
    qubit_to_qpu: Dict[Union[int, str], int],
    k: int,
) -> List[Set[NodeID]]:
    """Project a static qubit-to-QPU map onto HDH node-level partitions.

    Keys in ``qubit_to_qpu`` may be integer qubit indices (``0, 1, ...``) or
    wire strings (``"q0", "q1", ...``). Classical nodes are co-located via
    HDH's ``_attach_classical`` helper.
    """
    wire_to_block: Dict[str, int] = {}
    for key, block in qubit_to_qpu.items():
        if isinstance(key, int):
            wire_to_block[f"q{key}"] = int(block)
        else:
            wire_to_block[str(key)] = int(block)

    partitions: List[Set[NodeID]] = [set() for _ in range(k)]
    classical_nodes: List[NodeID] = []

    for nid in hdh.nodes:
        w = _qubit_of(hdh, nid)
        if w is None:
            classical_nodes.append(nid)
            continue
        if w not in wire_to_block:
            raise ValueError(f"Qubit wire '{w}' missing from qubit_to_qpu mapping.")
        blk = wire_to_block[w]
        if not (0 <= blk < k):
            raise ValueError(f"Assigned partition {blk} for wire '{w}' out of range [0, {k}).")
        partitions[blk].add(nid)

    classical_blocks = _attach_classical(hdh, classical_nodes, wire_to_block)
    for nid, blk in classical_blocks.items():
        partitions[blk].add(nid)

    return partitions


def score_hdh_partitions(
    hdh: HDH,
    partitions: List[Set[NodeID]],
) -> Tuple[float, float, int]:
    """Return ``(quantum_cut_cost, classical_cut_cost, matching_rounds)`` on ``hdh``."""
    q_cost, c_cost = hdh_cut_cost(hdh, partitions)
    comm = communication_metrics(hdh, partitions, quantum_only=True)
    return float(q_cost), float(c_cost), int(comm["matching_rounds"])


def extract_qubit_hypergraph(
    hdh: HDH,
    *,
    quantum_only: bool = True,
) -> Tuple[List[str], List[List[int]], List[int]]:
    """Extract a deterministic qubit-level hypergraph from any HDH.

    Works across all HDH models (Circuit, MBQC, QW, QCA, Hamilton) by reading
    ``hdh.wire_of`` rather than parsing node names.

    Returns:
        ``(wires, hyperedges_as_vertex_indices, hyperedge_weights)`` where
        duplicate multi-wire hyperedges are aggregated into integer weights.
    """
    wire_set: Set[str] = set()
    for nid in hdh.nodes:
        w = _qubit_of(hdh, nid)
        if w is not None:
            wire_set.add(w)
    wires = sorted(wire_set)
    wire_idx = {w: i for i, w in enumerate(wires)}

    edge_weights: Dict[Tuple[int, ...], int] = defaultdict(int)
    for edge in hdh.hyperedges:
        if quantum_only and hdh.hyperedge_types.get(edge) != "q":
            continue
        touched = sorted({wire_idx[w] for nid in edge if (w := _qubit_of(hdh, nid)) is not None})
        if len(touched) >= 2:
            edge_weights[tuple(touched)] += 1

    edges: List[List[int]] = []
    weights: List[int] = []
    for verts in sorted(edge_weights.keys()):
        edges.append(list(verts))
        weights.append(int(edge_weights[verts]))

    return wires, edges, weights


def extract_qubit_interaction_graph(
    hdh: HDH,
    *,
    quantum_only: bool = True,
) -> Tuple[List[str], List[Tuple[int, int, int]]]:
    """Extract a weighted undirected qubit interaction graph via clique expansion.

    Returns ``(wires, weighted_edges)`` where each tuple is ``(u, v, weight)``.
    """
    wires, hyperedges, hweights = extract_qubit_hypergraph(hdh, quantum_only=quantum_only)
    pair_weights: Dict[Tuple[int, int], int] = defaultdict(int)
    for verts, w in zip(hyperedges, hweights):
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                u, v = verts[i], verts[j]
                pair_weights[(u, v)] += w
    weighted_edges = [(u, v, w) for (u, v), w in sorted(pair_weights.items())]
    return wires, weighted_edges


def export_hgr(
    hdh: HDH,
    *,
    quantum_only: bool = True,
) -> Tuple[str, List[str]]:
    """Export the qubit-level hypergraph of ``hdh`` in standard hMETIS ``.hgr`` format.

    Uses weighted hyperedges (fmt=1) with 1-indexed vertices, compatible with
    hMETIS, PaToH, Mt-KaHyPar CLI, FREIGHT, HeiCut, and Zoltan converters.
    """
    wires, edges, weights = extract_qubit_hypergraph(hdh, quantum_only=quantum_only)
    lines = [f"{len(edges)} {len(wires)} 1"]
    for verts, w in zip(edges, weights):
        pins = " ".join(str(v + 1) for v in verts)
        lines.append(f"{w} {pins}")
    return "\n".join(lines) + "\n", wires


def export_hdh_dag_dot(hdh: HDH) -> Tuple[str, List[NodeID]]:
    """Export the causal node-level DAG of any ``HDH`` in Graphviz ``.dot`` format.

    Nodes are ordered deterministically by ``(time_map[nid], nid)`` and every
    directed edge strictly respects causal order (guaranteed acyclic), making
    it directly consumable by acyclic DAG partitioners such as ``dagP`` (``rMLGP``).
    Works across all HDH models (Circuit, MBQC, QW, QCA, Hamilton).
    """
    ordered_nodes = sorted(hdh.nodes, key=lambda nid: (hdh.time_map.get(nid, 0), nid))
    idx_of = {nid: i for i, nid in enumerate(ordered_nodes)}

    directed_edges: Set[Tuple[int, int]] = set()
    for edge in hdh.hyperedges:
        pins = sorted(edge, key=lambda nid: (hdh.time_map.get(nid, 0), nid))
        if len(pins) < 2:
            continue
        times = [hdh.time_map.get(nid, 0) for nid in pins]
        max_t = max(times)
        min_t = min(times)
        if min_t < max_t:
            # Connect every earlier pin to every pin at max_t (strictly increasing time).
            earlier = [nid for nid in pins if hdh.time_map.get(nid, 0) < max_t]
            latest = [nid for nid in pins if hdh.time_map.get(nid, 0) == max_t]
            for u in earlier:
                for v in latest:
                    directed_edges.add((idx_of[u], idx_of[v]))
        else:
            # Same-timestep pins: chain in deterministic index order to preserve acyclicity.
            for a, b in zip(pins, pins[1:]):
                directed_edges.add((idx_of[a], idx_of[b]))

    lines = ["digraph G {"]
    for i in range(len(ordered_nodes)):
        lines.append(f"{i};")
    for u, v in sorted(directed_edges):
        lines.append(f"{u}->{v} ;")
    lines.append("}")
    return "\n".join(lines) + "\n", ordered_nodes


def export_hdh_dhgr(hdh: HDH) -> Tuple[str, List[NodeID]]:
    """Export the directed causal hypergraph of any ``HDH`` in ``mlDHGP`` format.

    Format (``DanielSeemaier/kahypar``, ``DHGP`` branch, ``KAHYPAR_ENABLE_DHGP``):
        Header: ``<num_hyperedges> <num_hypernodes> 1 1`` (edge-weighted, directed).
        Each hyperedge line: ``<weight> <num_heads> <head_1> ... <tail_1> ...``
        with 1-indexed vertices, where heads are the output state nodes at the
        edge's maximum timestep and tails are the earlier input state nodes.
        Quantum hyperedges carry weight 10 and classical hyperedges weight 1.
    """
    ordered_nodes = sorted(hdh.nodes, key=lambda nid: (hdh.time_map.get(nid, 0), nid))
    idx_of = {nid: i + 1 for i, nid in enumerate(ordered_nodes)}  # 1-indexed

    edge_lines: List[str] = []
    for edge in sorted(hdh.hyperedges, key=lambda e: tuple(sorted(e))):
        pins = sorted(edge, key=lambda nid: (hdh.time_map.get(nid, 0), nid))
        if len(pins) < 2:
            continue
        times = [hdh.time_map.get(nid, 0) for nid in pins]
        max_t = max(times)
        min_t = min(times)
        if min_t < max_t:
            heads = [idx_of[nid] for nid in pins if hdh.time_map.get(nid, 0) == max_t]
            tails = [idx_of[nid] for nid in pins if hdh.time_map.get(nid, 0) < max_t]
        else:
            # Same-timestep pins: orient last pin as head and earlier pins as tails to stay acyclic.
            heads = [idx_of[pins[-1]]]
            tails = [idx_of[nid] for nid in pins[:-1]]
        if not heads or not tails:
            continue
        weight = 10 if hdh.hyperedge_types.get(edge) == "q" else 1
        pin_str = " ".join(str(v) for v in (heads + tails))
        edge_lines.append(f"{weight} {len(heads)} {pin_str}")

    header = f"{len(edge_lines)} {len(ordered_nodes)} 1 1"
    return "\n".join([header] + edge_lines) + "\n", ordered_nodes


def export_patoh(
    hdh: HDH,
    *,
    quantum_only: bool = True,
) -> Tuple[str, List[str]]:
    """Export the qubit-level hypergraph of ``hdh`` in PaToH format.

    Uses 1-indexed cells and net-weighted scheme ``2``:
    header ``1 <n_cells> <n_nets> <n_pins> 2``, followed by ``<weight> <pins...>``.
    """
    wires, edges, weights = extract_qubit_hypergraph(hdh, quantum_only=quantum_only)
    n_pins = sum(len(e) for e in edges)
    lines = [f"1 {len(wires)} {len(edges)} {n_pins} 2"]
    for verts, w in zip(edges, weights):
        pins = " ".join(str(v + 1) for v in verts)
        lines.append(f"{w} {pins}")
    return "\n".join(lines) + "\n", wires


def export_freight_netl(
    hdh: HDH,
    *,
    quantum_only: bool = True,
) -> Tuple[str, List[str]]:
    """Export the qubit-level hypergraph of ``hdh`` in FREIGHT node-centric netlist format.

    Format (``KaHIP/FREIGHT``):
        Header: ``<n_nodes> <n_nets> 1`` (weighted nets, 1-indexed).
        Line ``i`` (1-indexed vertex): ``net_1 weight_1 net_2 weight_2 ...``.
    Works across all HDH computation models (Circuit, MBQC, QW, QCA, Hamilton).
    """
    wires, edges, weights = extract_qubit_hypergraph(hdh, quantum_only=quantum_only)
    n_nodes = len(wires)
    n_nets = len(edges)
    incident: List[List[Tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for net_idx, (verts, w) in enumerate(zip(edges, weights), start=1):
        w_int = max(1, int(w))
        for v in verts:
            incident[v].append((net_idx, w_int))
    lines = [f"{n_nodes} {n_nets} 1"]
    for nets in incident:
        tokens: List[str] = []
        for net_id, w_int in nets:
            tokens.append(str(net_id))
            tokens.append(str(w_int))
        lines.append(" ".join(tokens))
    return "\n".join(lines) + "\n", wires


def export_scotch_graph(
    hdh: HDH,
    *,
    quantum_only: bool = True,
) -> Tuple[str, List[str]]:
    """Export the qubit interaction graph of ``hdh`` in SCOTCH ``.grf`` format.

    Uses 0-indexed vertices with edge weights (``fmt=010``: ``degree w_1 v_1 ...``).
    Works across all HDH computation models (Circuit, MBQC, QW, QCA, Hamilton).
    """
    wires, weighted_edges = extract_qubit_interaction_graph(hdh, quantum_only=quantum_only)
    n = len(wires)
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in weighted_edges:
        w_int = max(1, int(w))
        adj[u].append((v, w_int))
        adj[v].append((u, w_int))
    n_arcs = sum(len(nbrs) for nbrs in adj)
    lines = [
        "0",
        f"{n} {n_arcs}",
        "0 010",
    ]
    for nbrs in adj:
        parts = [str(len(nbrs))]
        for v, w_int in nbrs:
            parts.append(str(w_int))
            parts.append(str(v))
        lines.append(" ".join(parts))
    return "\n".join(lines) + "\n", wires


def export_scotch_arch(
    caps: Sequence[int],
    dist: Optional[Sequence[Sequence[float]]] = None,
) -> str:
    """Export a SCOTCH target architecture ``.tgt`` file for ``gmap``.

    - When ``dist is None``, emits ``cmpltw <k> <cap_0> ... <cap_{k-1}>``,
      preserving heterogeneous QPU capacities natively.
    - When ``dist`` is provided, emits a raw decomposition architecture
      (``deco 0``) encoding both heterogeneous per-QPU capacities and the
      full pairwise inter-QPU communication distance matrix.
    """
    k = len(caps)
    weights = [max(1, int(c)) for c in caps]
    if dist is None or k <= 1:
        w_str = " ".join(str(w) for w in weights)
        return f"cmpltw {k} {w_str}\n"

    # Assign unique heap indices for a balanced binary decomposition tree of k terminals.
    term_nums = [1] * k

    def _assign_tree(indices: List[int], node_id: int) -> None:
        if len(indices) == 1:
            term_nums[indices[0]] = node_id
            return
        mid = len(indices) // 2
        _assign_tree(indices[:mid], 2 * node_id)
        _assign_tree(indices[mid:], 2 * node_id + 1)

    _assign_tree(list(range(k)), 1)
    max_num = max(term_nums)

    # Scale off-diagonal distances to positive integers >= 1.
    off_diag = [
        float(dist[i][j])
        for i in range(k)
        for j in range(i)
        if float(dist[i][j]) > 0
    ]
    min_pos = min(off_diag) if off_diag else 1.0
    scale = 1.0 if min_pos >= 1.0 else (10.0 / min_pos)

    lines = [
        "deco 0",
        f"{k} {max_num}",
    ]
    for i in range(k):
        lines.append(f"{i} {weights[i]} {term_nums[i]}")

    dist_vals: List[str] = []
    for i in range(1, k):
        for j in range(i):
            d_ij = 0.5 * (float(dist[i][j]) + float(dist[j][i]))
            d_int = max(1, int(round(d_ij * scale)))
            dist_vals.append(str(d_int))
    if dist_vals:
        lines.append(" ".join(dist_vals))
    return "\n".join(lines) + "\n"


def hdh_to_qiskit_circuit(
    hdh: HDH,
    *,
    basis_gates: Optional[Sequence[str]] = None,
    strip_measurements: bool = False,
) -> Tuple[Any, List[str]]:
    """Convert a circuit HDH to a Qiskit ``QuantumCircuit`` with explicit caveats."""
    from qiskit import transpile
    from hdh.converters.qiskit_converter import to_qiskit

    qc = to_qiskit(hdh)
    caveats: List[str] = []

    if strip_measurements and any(inst.operation.name == "measure" for inst in qc.data):
        qc = qc.remove_final_measurements(inplace=False)
        # Drop any mid-circuit measurements if still present for unitary-only tools.
        if any(inst.operation.name == "measure" for inst in qc.data):
            from qiskit import QuantumCircuit

            clean = QuantumCircuit(qc.num_qubits)
            for inst in qc.data:
                if inst.operation.name in {"measure", "barrier", "reset"}:
                    continue
                q_idx = [qc.qubits.index(q) for q in inst.qubits]
                clean.append(inst.operation, q_idx)
            qc = clean
        caveats.append("Stripped measurement/reset instructions for unitary-only backend.")

    if basis_gates is not None:
        qc = transpile(qc, basis_gates=list(basis_gates), optimization_level=0)
        caveats.append(f"Transpiled circuit to basis_gates={list(basis_gates)} (opt_level=0).")

    return qc, caveats


_STANDARD_QASM2_BASIS = (
    "u3",
    "u2",
    "u1",
    "rx",
    "ry",
    "rz",
    "h",
    "x",
    "y",
    "z",
    "s",
    "sdg",
    "t",
    "tdg",
    "cx",
    "cz",
    "swap",
    "ccx",
)


def hdh_to_qasm2(
    hdh: HDH,
    *,
    basis_gates: Optional[Sequence[str]] = None,
    strip_measurements: bool = False,
) -> Tuple[str, List[str]]:
    """Convert a circuit HDH to portable OpenQASM 2.0 text compatible with Qiskit 1.x/2.x and pytket."""
    from qiskit import transpile
    from qiskit.qasm2 import dumps

    qc, caveats = hdh_to_qiskit_circuit(
        hdh,
        basis_gates=basis_gates,
        strip_measurements=strip_measurements,
    )
    if basis_gates is None:
        non_std = {
            inst.operation.name
            for inst in qc.data
            if inst.operation.name not in _STANDARD_QASM2_BASIS
            and inst.operation.name not in {"measure", "barrier", "reset", "id"}
        }
        if non_std:
            qc = transpile(qc, basis_gates=["u3", "cx"], optimization_level=0)
            caveats.append(
                f"Decomposed non-qelib1 gates {sorted(non_std)} to ['u3', 'cx'] for portable OpenQASM 2.0."
            )
    return dumps(qc), caveats
