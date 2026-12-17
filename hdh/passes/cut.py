"""
This code is currently under development and is subject to change.

Partitioning utilities:
- HDH-based (node-level, hypergraph-aware) greedy partititioning
- Telegate-based (qubit graph) METIS partitioning

Parallelism and Participation Metrics:
- participation(): Counts how many partitions have any activity at each timestep
  (useful for temporal participation overview, not true concurrency)
  
- parallelism(): Measures true concurrent work by counting τ-edges (operations)
  executing at each timestep (actual computational parallelism)
  
- fair_parallelism(): Capacity-normalized concurrency following Jean's fairness principle
  (detects imbalances in how partitions utilize their available capacity)
"""

# ------------------------------ Imports ------------------------------
import math
import os
import itertools
import random
import heapq
from typing import List, Set, Tuple, Dict, Optional, Iterable
from collections import defaultdict
import networkx as nx

from hdh.hdh import Hyperedge, NodeID

# node -> [(incident hyperedge, that edge's time), ...]
Incidence = Dict[NodeID, List[Tuple[Hyperedge, int]]]
# hyperedge -> the nodes it connects, in a fixed order
Pins = Dict[Hyperedge, List[NodeID]]
from networkx.algorithms.community import kernighan_lin_bisection

# ------------------------------ Qubit identity ------------------------------

def _qubit_of(hdh, node: NodeID) -> Optional[str]:
    """The quantum wire `node` is a state of, or None for a classical node.

    Read from the HDH (`sigma` and `wire_of`) rather than parsed from the node
    ID, so capacity is charged correctly whatever labels a model uses.
    """
    if hdh.node_types.get(node) != "q":
        return None
    return hdh.wire_of[node]


def _attach_classical(hdh, classical_nodes: Iterable[NodeID],
                      block_of_qubit: Dict[str, int]) -> Dict[NodeID, int]:
    """Place each classical node with a quantum wire it shares a hyperedge
    with (they carry no capacity cost), or in block 0 if it touches none."""
    incident = defaultdict(set)
    for edge in hdh.hyperedges:
        wires = {_qubit_of(hdh, n) for n in edge} - {None}
        for n in edge:
            incident[n] |= wires
    return {
        n: min((block_of_qubit[w] for w in incident[n] if w in block_of_qubit), default=0)
        for n in classical_nodes
    }

# Bundled with the package (not looked up relative to the caller's CWD) so
# kahypar_cutter's default config works regardless of where it's invoked from.
_DEFAULT_KAHYPAR_CONFIG = os.path.join(
    os.path.dirname(__file__), "kahypar_config", "km1_kKaHyPar_sea20.ini"
)

# ------------------------------ KaHyPar cutter (qubit-level -> HDH node-level) ------------------------------

def kahypar_cutter(
    hdh,
    k: int,
    cap,
    *,
    seed: int = 0,
    config_path: Optional[str] = None,
    suppress_output: bool = True,
    hybrid_cut: bool = False,
    max_gamma_sq: float = 100.0,
    cutting_mode: str = "joint_locc",
    bell_fidelity: Optional[float] = None,
    n_shots: Optional[int] = None,
):
    """Partition by qubit with KaHyPar, keeping each qubit on one device.

    Each quantum wire is one KaHyPar vertex, and the balance tolerance is set
    so no block exceeds `cap` qubits. Classical nodes go with a qubit they
    share a hyperedge with. Requires the ``kahypar`` extra.

    Args:
        k: Number of devices.
        cap: Qubits per device: one int for all of them, or one per device.
        seed: Passed to KaHyPar when supported.
        config_path: KaHyPar INI file; defaults to the bundled one.
        suppress_output: Silence KaHyPar's output.

    Returns:
        ``(partitions, cut_cost)``, as in `compute_cut`.

    Raises:
        ImportError: If ``kahypar`` is not installed.
        ValueError: If `k` exceeds the number of qubits, or `cap` is below
            ``ceil(n_qubits / k)``.

    Examples:
        >>> partitions, cut_cost = kahypar_cutter(hdh, k=2, cap=3)  # doctest: +SKIP
    """
    try:
        import kahypar  # type: ignore
    except Exception as e:
        raise ImportError(
            "`kahypar` is not installed. Install it (e.g. `pip install kahypar==1.3.6`) "
            "and ensure you have the build requirements from the PyPI page."
        ) from e

    if hybrid_cut:
        ok, reason = is_hybrid_cut_compatible(hdh)
        if not ok:
            raise ValueError(f"kahypar_cutter(hybrid_cut=True): {reason}")

    if k <= 0:
        raise ValueError("k must be >= 1")

    # --- Build qubit vertex set ---
    qubits: Set[str] = set()
    qubit_nodes = defaultdict(list)  # q -> [node ids]
    classical_nodes: List[str] = []

    for nid in hdh.nodes:
        q = _qubit_of(hdh, nid)
        if q is not None:
            qubits.add(q)
            qubit_nodes[q].append(nid)
        else:
            classical_nodes.append(nid)

    qubit_list = sorted(qubits)
    n = len(qubit_list)
    if n == 0:
        # No qubits: nothing meaningful to partition.
        return [set() for _ in range(k)], 0

    if k > n:
        raise ValueError(f"k={k} cannot exceed number of qubits n={n} for kahypar_cutter")

    caps = _normalise_caps(cap, k)
    heterogeneous = len(set(caps)) > 1
    if min(caps) <= 0:
        raise ValueError("cap must be >= 1 (capacity = max unique qubits per partition)")

    if heterogeneous:
        if sum(caps) < n:
            raise ValueError(f"cap={caps} is too small for n={n}: total capacity is below n.")
    else:
        cap = caps[0]
        # If cap is too small to ever fit an even split, fail early.
        min_required = (n + k - 1) // k
        if cap < min_required:
            raise ValueError(
                f"cap={cap} is too small for n={n}, k={k}. "
                f"Need at least ceil(n/k)={min_required} to be feasible."
            )

    q_to_vid = {q: i for i, q in enumerate(qubit_list)}

    # --- Build undirected hyperedges on qubit-vertices ---
    # KaHyPar expects hyperedges as pins (vertex IDs). We collapse each HDH hyperedge
    # to the set of qubits it touches.
    hedge_pins: List[List[int]] = []
    hedge_weights: List[int] = []

    for e in hdh.hyperedges:
        qs = {_qubit_of(hdh, nid) for nid in e} - {None}
        if len(qs) >= 2:
            hedge_pins.append([q_to_vid[q] for q in sorted(qs)])
            hedge_weights.append(1)

    hedge_pins.sort()  # KaHyPar's result depends on the order of the edges

    # Degenerate case: no multi-qubit couplings
    if not hedge_pins:
        # Purely disconnected qubits: just pack sequentially.
        partitions = [set() for _ in range(k)]
        slots = [b for used in range(int(max(caps))) for b in range(k) if caps[b] > used]
        qubit_block = dict(zip(qubit_list, slots))
        for q, b in qubit_block.items():
            partitions[b].update(qubit_nodes[q])
        for nid, b in _attach_classical(hdh, classical_nodes, qubit_block).items():
            partitions[b].add(nid)
        return partitions, _compute_cut_cost(hdh, {nid: b for b, part in enumerate(partitions) for nid in part})

    # Convert pins list to CSR-style arrays required by KaHyPar.
    # hyperedge_indices: prefix-sum offsets into `hyperedges` array.
    hyperedge_indices = [0]
    hyperedges: List[int] = []
    for pins in hedge_pins:
        hyperedges.extend(pins)
        hyperedge_indices.append(len(hyperedges))

    num_hyperedges = len(hedge_pins)
    vertex_weights = [1] * n  # each qubit counts as 1 capacity unit

    # --- KaHyPar context/config ---
    if config_path is None:
        config_path = _DEFAULT_KAHYPAR_CONFIG
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                "KaHyPar needs an INI configuration file, and the bundled default "
                f"({_DEFAULT_KAHYPAR_CONFIG}) is missing. "
                "Pass `config_path=...` (e.g. a KaHyPar .ini file)."
            )

    context = kahypar.Context()
    context.loadINIconfiguration(str(config_path))
    context.setK(k)
    if heterogeneous:
        # Per-block maximum weights; each qubit has weight 1.
        context.setCustomTargetBlockWeights(list(caps))
        context.setEpsilon(0.0)
    else:
        # Balance: ensure max block size <= cap.
        target = n / float(k)
        context.setEpsilon(max(0.0, (cap / target) - 1.0))

    # Some builds support setting a seed.
    if hasattr(context, "setSeed"):
        try:
            context.setSeed(int(seed))
        except Exception:
            pass

    if suppress_output and hasattr(context, "suppressOutput"):
        try:
            context.suppressOutput(True)
        except Exception:
            pass

    # --- Build and partition hypergraph ---
    # KaHyPar signature differs slightly across versions; try the common one.
    try:
        hg = kahypar.Hypergraph(
            n,
            num_hyperedges,
            hyperedge_indices,
            hyperedges,
            hedge_weights,
            vertex_weights,
        )
    except TypeError:
        # Older signature: Hypergraph(num_vertices, num_hyperedges, hyperedge_indices, hyperedges, k, ...)
        hg = kahypar.Hypergraph(
            n,
            num_hyperedges,
            hyperedge_indices,
            hyperedges,
            k,
            hedge_weights,
            vertex_weights,
        )

    kahypar.partition(hg, context)

    # --- Read partitioning and lift back to HDH nodes ---
    qubit_block = {qubit_list[v]: int(hg.blockID(v)) for v in range(n)}

    partitions: List[Set[str]] = [set() for _ in range(k)]
    for q, nodes in qubit_nodes.items():
        partitions[qubit_block[q]].update(nodes)
    for nid, b in _attach_classical(hdh, classical_nodes, qubit_block).items():
        partitions[b].add(nid)

    node_assignment = {nid: b for b, part in enumerate(partitions) for nid in part}
    cut_cost = _compute_cut_cost(hdh, node_assignment)
    if hybrid_cut:
        hyb = apply_hybrid_cut(
            hdh,
            partitions,
            max_gamma_sq=max_gamma_sq,
            cutting_mode=cutting_mode,
            bell_fidelity=bell_fidelity,
            n_shots=n_shots,
            inplace=True,
        )
        return partitions, hyb
    return partitions, cut_cost


def kahypar_cutter_nodebalanced(
    hdh,
    k: int,
    *,
    seed: int = 0,
    config_path: Optional[str] = None,
    epsilon: float = 0.03,
    suppress_output: bool = True,
    hybrid_cut: bool = False,
    max_gamma_sq: float = 100.0,
    cutting_mode: str = "joint_locc",
    bell_fidelity: Optional[float] = None,
    n_shots: Optional[int] = None,
):
    """Partition nodes with KaHyPar, balancing node counts and ignoring qubit
    capacity.

    A capacity-oblivious baseline: every node is a vertex of weight 1, and
    blocks are balanced within `epsilon` in node count, not qubits. Useful for
    measuring how often such a partitioner violates qubit capacity. Requires
    the ``kahypar`` extra.

    Returns:
        ``(partitions, cut_cost)`` when ``hybrid_cut=False``, or
        ``(partitions, HybridCutResult)`` when ``hybrid_cut=True``.
    """
    try:
        import kahypar  # type: ignore
    except Exception as e:
        raise ImportError(
            "`kahypar` is not installed. Install it (e.g. `pip install kahypar==1.3.6`)."
        ) from e

    if hybrid_cut:
        ok, reason = is_hybrid_cut_compatible(hdh)
        if not ok:
            raise ValueError(f"kahypar_cutter_nodebalanced(hybrid_cut=True): {reason}")

    if k <= 0:
        raise ValueError("k must be >= 1")

    nodes = sorted(list(hdh.nodes))
    n = len(nodes)
    if n == 0:
        return [set() for _ in range(k)], 0
    if k > n:
        raise ValueError(f"k={k} cannot exceed number of HDH nodes n={n} for node-balanced KaHyPar")

    # Build node id -> vertex id
    nid_to_vid = {nid: i for i, nid in enumerate(nodes)}

    # Build undirected hyperedges as pins (vertex IDs)
    hedge_pins: List[List[int]] = []
    hedge_weights: List[int] = []
    for e in hdh.hyperedges:
        pins = [nid_to_vid[nid] for nid in e if nid in nid_to_vid]
        pins = sorted(set(pins))
        if len(pins) >= 2:
            hedge_pins.append(pins)
            hedge_weights.append(1)

    hedge_pins.sort()  # KaHyPar's result depends on the order of the edges

    # Degenerate case: no usable hyperedges
    if not hedge_pins:
        parts = [set() for _ in range(k)]
        for i, nid in enumerate(nodes):
            parts[i % k].add(nid)
        node_assignment = {nid: b for b, part in enumerate(parts) for nid in part}
        return parts, _compute_cut_cost(hdh, node_assignment)

    hyperedge_indices = [0]
    hyperedges: List[int] = []
    for pins in hedge_pins:
        hyperedges.extend(pins)
        hyperedge_indices.append(len(hyperedges))

    num_hyperedges = len(hedge_pins)
    vertex_weights = [1] * n

    if config_path is None:
        config_path = _DEFAULT_KAHYPAR_CONFIG
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                "KaHyPar needs an INI configuration file, and the bundled default "
                f"({_DEFAULT_KAHYPAR_CONFIG}) is missing. "
                "Pass `config_path=...` (e.g. a KaHyPar .ini file)."
            )

    context = kahypar.Context()
    context.loadINIconfiguration(str(config_path))
    context.setK(k)
    context.setEpsilon(float(epsilon))

    if hasattr(context, "setSeed"):
        try:
            context.setSeed(int(seed))
        except Exception:
            pass
    if suppress_output and hasattr(context, "suppressOutput"):
        try:
            context.suppressOutput(True)
        except Exception:
            pass

    try:
        hg = kahypar.Hypergraph(
            n,
            num_hyperedges,
            hyperedge_indices,
            hyperedges,
            hedge_weights,
            vertex_weights,
        )
    except TypeError:
        hg = kahypar.Hypergraph(
            n,
            num_hyperedges,
            hyperedge_indices,
            hyperedges,
            k,
            hedge_weights,
            vertex_weights,
        )

    kahypar.partition(hg, context)

    partitions: List[Set[str]] = [set() for _ in range(k)]
    for vid, nid in enumerate(nodes):
        b = int(hg.blockID(vid))
        partitions[b].add(nid)

    node_assignment = {nid: b for b, part in enumerate(partitions) for nid in part}
    cut_cost = _compute_cut_cost(hdh, node_assignment)
    if hybrid_cut:
        hyb = apply_hybrid_cut(
            hdh,
            partitions,
            max_gamma_sq=max_gamma_sq,
            cutting_mode=cutting_mode,
            bell_fidelity=bell_fidelity,
            n_shots=n_shots,
            inplace=True,
        )
        return partitions, hyb
    return partitions, cut_cost

# ------------------------------- Greedy partitioning on HDH -------------------------------

def _build_temporal_incidence(hdh) -> Tuple[Incidence, Pins]:
    """
    Build temporal incidence structure for HDH.
    
    Everything is listed in sorted order. Sets of strings iterate in a
    different order in every Python process, which would otherwise decide ties.
    
    Returns:
        inc: {node -> [(hyperedge, edge_time), ...]}
        pins: {hyperedge -> [nodes]}
    """
    pins = {e: sorted(e) for e in hdh.hyperedges}
    inc = defaultdict(list)
    
    for edge in sorted(pins, key=pins.get):
        # Compute edge time as max of node times
        edge_times = [hdh.time_map.get(node, 0) for node in edge]
        edge_time = max(edge_times) if edge_times else 0
        
        for node in pins[edge]:
            inc[node].append((edge, edge_time))
    
    return inc, pins


def _push_next_valid_neighbors(hdh, node: str, frontier: List[Tuple[int, int, str]], 
                                unassigned: Set[str], 
                                inc: Incidence,
                                pins: Pins, 
                                counter: List[int]):
    """
    Push unassigned neighbors of node to the frontier priority queue.
    
    Frontier is ordered by earliest valid connection time (temporal greedy).
    The counter provides unique tie-breakers for deterministic ordering.
    """
    node_time = hdh.time_map.get(node, 0)
    
    # Examine all hyperedges incident to this node
    for edge, edge_time in inc.get(node, []):
        # Only consider edges at or after the current node's time (temporal validity)
        if edge_time < node_time:
            continue
            
        # Find all unassigned neighbors in this edge
        for neighbor in pins[edge]:
            if neighbor != node and neighbor in unassigned:
                # Calculate earliest connection time for this neighbor
                # This is the maximum of: edge time, neighbor's own time
                neighbor_time = hdh.time_map.get(neighbor, 0)
                earliest_time = max(edge_time, neighbor_time)
                
                # Push to heap with unique counter for deterministic tie-breaking
                heapq.heappush(frontier, (earliest_time, counter[0], neighbor))
                counter[0] += 1


def _normalise_caps(cap, k: int) -> List[int]:
    """Per-device capacities from one number (shared) or a length-k sequence."""
    cap = getattr(cap, "tolist", lambda: cap)()  # NumPy scalars and arrays
    if isinstance(cap, (int, float)):
        return [cap] * k
    caps = [int(c) for c in cap]
    if len(caps) != k:
        raise ValueError(f"cap has {len(caps)} entries but k={k}")
    return caps


def _device_order(caps: List[int], dist=None) -> List[int]:
    """Order in which bins are opened.

    Bins are filled with temporally contiguous chunks of the computation, so
    most cut hyperedges join consecutive bins. The order therefore follows a
    walk through the network: start at the most peripheral device (largest
    eccentricity; ties: larger capacity, lower index) and always open the
    unused device closest to the last one opened (ties: larger capacity,
    lower index). Without a topology all devices are adjacent, so this
    reduces to largest capacity first; identical devices with no topology
    keep the sequential order 0..k-1, so results for that case are unchanged.
    """
    k = len(caps)
    if dist is None and len(set(caps)) <= 1:
        return list(range(k))
    d = dist if dist is not None else [[0 if a == b else 1 for b in range(k)] for a in range(k)]
    first = min(range(k), key=lambda a: (-max(d[a]), -caps[a], a))
    order, left = [first], set(range(k)) - {first}
    while left:
        nxt = min(left, key=lambda b: (d[order[-1]][b], -caps[b], b))
        order.append(nxt)
        left.discard(nxt)
    return order


def _walk_order(caps: List[int], dist, start: int) -> List[int]:
    """Walk through the network from `start`, always moving to the unused
    device closest to the last one (ties: larger capacity, lower index)."""
    order, left = [start], set(range(len(caps))) - {start}
    while left:
        nxt = min(left, key=lambda b: (dist[order[-1]][b], -caps[b], b))
        order.append(nxt)
        left.discard(nxt)
    return order


def _distance_weighted_cost(hdh, partitions: List[Set[str]], dist) -> float:
    """Sum over hyperedges of weight x sum of pairwise device distances, with
    weight 10 for quantum and 1 for classical hyperedges."""
    where = {v: i for i, part in enumerate(partitions) for v in part}
    terms = []
    for edge in hdh.C:
        devs = {where[v] for v in edge if v in where}
        if len(devs) > 1:
            terms.append((10 if hdh.tau.get(edge, "q") == "q" else 1) * _pair_distance(devs, dist))
    return math.fsum(terms)  # exact, so the order of the edges cannot matter


def _pair_distance(parts: Set[int], dist) -> float:
    """Sum of distances over unordered pairs of the given devices."""
    ps = sorted(parts)
    return sum(dist[a][b] for i, a in enumerate(ps) for b in ps[i + 1:])


def _compute_delta_cost_simple(node: str, 
                                bin_idx: int, 
                                partitions: List[Set[str]],
                                inc: Incidence,
                                pins: Pins,
                                dist=None) -> int:
    """
    Compute delta cost of adding node to bin_idx.
    
    Delta cost measures how many hyperedge cuts would be created (positive)
    or eliminated (negative) by adding this node to this bin.
    
    Returns:
        Negative = reduces cuts (good)
        Positive = increases cuts (bad)
        Zero = neutral
    """
    delta = 0
    
    for edge, _ in inc.get(node, []):
        # Current state: which partitions does this edge touch?
        current_parts = set()
        for n in pins[edge]:
            for p_idx, p_nodes in enumerate(partitions):
                if n in p_nodes:
                    current_parts.add(p_idx)
                    break
        
        # Future state: add node to bin_idx
        future_parts = current_parts.copy()
        future_parts.add(bin_idx)
        
        if dist is not None:
            # Distance-weighted cut: sum over device pairs touched by the edge.
            delta += _pair_distance(future_parts, dist) - _pair_distance(current_parts, dist)
            continue

        was_cut = len(current_parts) > 1
        will_be_cut = len(future_parts) > 1
        
        # If adding this node creates a new cut, that's bad
        if not was_cut and will_be_cut:
            delta += 1
        # If this completes an edge within one partition, that's good
        elif was_cut and not will_be_cut:
            delta -= 1
    
    return delta


def _select_best_from_frontier_with_rejected(frontier: List[Tuple[int, int, str]], 
                                              unassigned: Set[str],
                                              rejected: Set[str],
                                              bin_idx: int,
                                              partitions: List[Set[str]],
                                              inc: Incidence,
                                              pins: Pins,
                                              beam_k: int = 3,
                                              partition_qubits: Optional[List[Set[str]]] = None,
                                              hdh_graph=None,
                                              dist=None) -> Optional[str]:
    """
    Select next node from frontier using delta cost awareness, excluding rejected nodes.
    
    Instead of just taking the earliest node, consider top beam_k candidates
    and pick the one with best (most negative) delta cost.
    
    Tie-breaking order (matching paper):
        1. Minimum incremental communication cost (delta cost)
        2. Prefer nodes whose logical qubit is already in the bin
        3. Earlier temporal order
    
    Args:
        rejected: Set of nodes that have been rejected for this bin (e.g., due to capacity)
        partition_qubits: List of sets tracking unique qubits per partition (for tie-breaking)
        hdh_graph: HDH graph object (for time_map tie-breaking)
    
    Returns:
        Best node to add, or None if frontier is empty
    """
    if not frontier:
        return None
    
    candidates = []
    examined = []
    
    # Extract top beam_k earliest VALID (unassigned and not rejected) nodes
    while frontier and len(candidates) < beam_k:
        item = heapq.heappop(frontier)
        time, counter, node = item
        examined.append(item)
        
        if node in unassigned and node not in rejected:
            candidates.append(node)
    
    if not candidates:
        # Nothing selectable: restore everything we popped and give up.
        for item in examined:
            _, _, node = item
            if node in unassigned and node not in rejected:
                heapq.heappush(frontier, item)
        return None
    
    # Score each candidate by (delta_cost, qubit_not_in_bin, time, node_id)
    # Tie-breaking: prefer same-qubit (already in bin), then earlier time
    scored = []
    for node in candidates:
        delta = _compute_delta_cost_simple(node, bin_idx, partitions, inc, pins, dist)
        node_qubit = _qubit_of(hdh_graph, node) if hdh_graph is not None else None
        # 0 = qubit already in bin (preferred), 1 = new qubit
        qubit_in_bin = 0 if (partition_qubits is not None and node_qubit is not None
                             and node_qubit in partition_qubits[bin_idx]) else 1
        node_time = hdh_graph.time_map.get(node, 0) if hdh_graph is not None else 0
        scored.append((delta, qubit_in_bin, node_time, node))
    
    scored.sort()
    best_node = scored[0][3]
    
    # Put back the candidates we didn't select
    for item in examined:
        _, _, node = item
        if node != best_node and node in unassigned and node not in rejected:
            heapq.heappush(frontier, item)
    
    return best_node


def _compute_cut_cost(hdh, node_assignment: Dict[str, int]) -> int:
    """
    Count hyperedges that span multiple partitions.
    
    A hyperedge is cut if its nodes are assigned to different partitions.
    """
    cut_count = 0
    
    for hyperedge in hdh.hyperedges:
        partitions_in_edge = set()
        for node in hyperedge:
            if node in node_assignment:
                partitions_in_edge.add(node_assignment[node])
        
        # Cut if spans multiple partitions
        if len(partitions_in_edge) > 1:
            cut_count += 1
    
    return cut_count


def compute_cut(hdh_graph, k: int, cap, *,
                dist=None,
                beam_k: int = 3,
                backtrack_window: int = 0,
                polish_1swap_budget: int = 0,
                restarts: int = 1,
                reserve_frac: float = 0.08,
                predictive_reject: bool = True,
                seed: int = 0,
                hybrid_cut: bool = False,
                max_gamma_sq: float = 100.0,
                cutting_mode: str = "joint_locc",
                bell_fidelity: Optional[float] = None,
                n_shots: Optional[int] = None,
                _order: Optional[List[int]] = None):
    """Capacity-aware greedy partitioner: split an HDH across `k` devices of
    `cap` qubits each, minimising cut hyperedges.

    It assigns nodes (timestepped states) rather than whole qubits, so a
    qubit's history may be split between devices when that is cheaper.
    Capacity counts distinct quantum wires per device, and a split qubit uses
    a slot on each device it touches, so splits are only made while enough
    slots remain for every qubit not yet placed. This guarantees a complete
    assignment whenever the devices have enough qubits in total. The remaining keyword
    arguments are accepted for backwards compatibility and ignored.

    Args:
        hdh_graph: The HDH to partition.
        k: Number of devices.
        cap: Qubits per device: one int for all of them, or one per device.
        dist: Optional ``k`` x ``k`` matrix of distances between devices, e.g.
            hops in the network. Cuts between distant devices then cost more:
            several orders of filling the devices are tried, and the partition
            with the lowest distance-weighted cut is kept. Without it, all
            devices count as neighbours.
        beam_k: How many of the earliest frontier nodes to score per step.

    Returns:
        ``(partitions, cost)``: `k` sets of node IDs, and the number of
        hyperedges spanning more than one partition.

    Raises:
        RuntimeError: If no complete assignment exists, i.e. ``k * cap`` is
            smaller than the number of qubits.

    Examples:
        >>> from hdh.models.circuit import Circuit
        >>> c = Circuit()
        >>> for q in range(3):
        ...     c.add_instruction("cx", [q, q + 1])
        >>> partitions, cost = compute_cut(c.build_hdh(), k=2, cap=2)
        >>> cost
        1
    """
    if hybrid_cut and _order is None:
        ok, reason = is_hybrid_cut_compatible(hdh_graph)
        if not ok:
            raise ValueError(f"compute_cut(hybrid_cut=True): {reason}")

    if not hdh_graph.nodes or not hdh_graph.hyperedges:
        empty_parts = [set() for _ in range(k)]
        if hybrid_cut and _order is None:
            return empty_parts, apply_hybrid_cut(
                hdh_graph,
                empty_parts,
                max_gamma_sq=max_gamma_sq,
                cutting_mode=cutting_mode,
                bell_fidelity=bell_fidelity,
                n_shots=n_shots,
                dist=dist,
                inplace=True,
            )
        return empty_parts, 0

    if dist is not None and _order is None:
        # Topology-aware: try several device orders (a walk through the
        # network from each device, and largest capacity first) and keep the
        # mapping with the lowest distance-weighted cost.
        caps = _normalise_caps(cap, k)
        candidates = [_walk_order(caps, dist, start) for start in range(k)]
        candidates.append(sorted(range(k), key=lambda b: (-caps[b], b)))
        best = None
        for order in dict.fromkeys(tuple(o) for o in candidates):
            try:
                parts, n_cut = compute_cut(hdh_graph, k, caps, dist=dist, beam_k=beam_k,
                                           _order=list(order))
            except RuntimeError:
                continue
            score = _distance_weighted_cost(hdh_graph, parts, dist)
            if best is None or score < best[0]:
                best = (score, parts, n_cut)
        if best is None:
            raise RuntimeError(
                f"compute_cut: no device order gave a complete assignment within the "
                f"capacity constraints (k={k}, cap={caps}). Try a larger `cap` and/or `k`.")
        if hybrid_cut:
            hyb = apply_hybrid_cut(
                hdh_graph,
                best[1],
                max_gamma_sq=max_gamma_sq,
                cutting_mode=cutting_mode,
                bell_fidelity=bell_fidelity,
                n_shots=n_shots,
                dist=dist,
                inplace=True,
            )
            return best[1], hyb
        return best[1], best[2]
    
    # Build temporal incidence structure
    inc, pins = _build_temporal_incidence(hdh_graph)
    
    # Initialize partitions and tracking structures
    partitions = [set() for _ in range(k)]
    unassigned = set(hdh_graph.nodes)
    partition_qubits = [set() for _ in range(k)]  # Track unique qubits per partition
    used = [0] * k  # Track number of unique qubits used per partition

    # Capacity is charged per (bin, qubit) pair, so a qubit whose timeline is
    # split across bins occupies a slot in each one. That makes splits a scarce
    # resource: of the k*cap slots, one is needed per still-unplaced qubit and
    # only the surplus can be spent on splitting. Tracking that surplus is what
    # keeps the greedy from splitting itself into a state where some qubit has
    # nowhere left to go.
    all_qubits = {q for q in (_qubit_of(hdh_graph, n) for n in hdh_graph.nodes)
                  if q is not None}
    assigned_qubits: Set[str] = set()   # qubits held by at least one bin
    caps = _normalise_caps(cap, k)
    total_slots = sum(caps)
    slots_used = 0                      # == sum(len(pq) for pq in partition_qubits)

    def _split_is_safe() -> bool:
        """Whether one more split still leaves every unplaced qubit a slot."""
        return (total_slots - slots_used - 1) >= (len(all_qubits) - len(assigned_qubits))

    def _place(node: str, bin_idx: int) -> None:
        """Assign a node to a bin, keeping qubit and slot bookkeeping in step."""
        nonlocal slots_used
        partitions[bin_idx].add(node)
        unassigned.discard(node)
        q = _qubit_of(hdh_graph, node)
        if q is None:
            return
        if q not in partition_qubits[bin_idx]:
            partition_qubits[bin_idx].add(q)
            used[bin_idx] = len(partition_qubits[bin_idx])
            slots_used += 1
        assigned_qubits.add(q)

    # QPU order: sequential for identical, mutually adjacent devices; otherwise
    # largest device first, then nearest unused device (see _device_order).
    qpu_order = _order if _order is not None else _device_order(caps, dist)
    
    # Phase 1 & 2: Greedy bin filling with cost-aware frontier selection
    for i in range(k):
        bin_idx = qpu_order[i]
        
        if not unassigned:
            break
        
        # Seed on a qubit no bin owns yet. Seeding on an already-placed qubit
        # opens the bin with a split, which is what used to strand later qubits
        # when capacity was tight. If only such nodes remain they cost nothing
        # to absorb into the bin that already holds them, so leave them to the
        # residual phase.
        seed_pool = [n for n in unassigned
                     if _qubit_of(hdh_graph, n) not in assigned_qubits]
        if not seed_pool:
            break
        seed_node = min(seed_pool, key=lambda n: (hdh_graph.time_map.get(n, 0), n))

        # Initialize bin with seed - update partitions immediately
        _place(seed_node, bin_idx)

        # Initialize frontier with seed's neighbors
        frontier = []  # Min-heap of (time, counter, node)
        counter = [0]  # Counter for tie-breaking
        rejected = set()  # Nodes rejected due to capacity in this bin
        _push_next_valid_neighbors(hdh_graph, seed_node, frontier, unassigned, inc, pins, counter)
        
        # Greedy temporal expansion with cost-aware selection. Deliberately not
        # bounded by `used[bin_idx] < cap`: a bin holding `cap` qubits can still
        # absorb further nodes of those same qubits at zero capacity cost, and
        # stopping at the cap left exactly those nodes behind to be picked up as
        # the next bin's seed - splitting a qubit that never needed splitting.
        while True:
            # Select best node from frontier using delta cost (excluding rejected)
            next_node = _select_best_from_frontier_with_rejected(frontier, unassigned, rejected,
                                                                  bin_idx, partitions, inc, pins, beam_k,
                                                                  partition_qubits, hdh_graph, dist)
            
            if next_node is None:
                break  # No more valid neighbors
            
            # Check if adding this node would exceed capacity
            next_qubit = _qubit_of(hdh_graph, next_node)
            if next_qubit is not None and next_qubit not in partition_qubits[bin_idx]:
                if used[bin_idx] + 1 > caps[bin_idx]:
                    # Would exceed capacity, reject and try next candidate
                    rejected.add(next_node)
                    continue
                if next_qubit in assigned_qubits and not _split_is_safe():
                    # This split would claim the last slot some unplaced qubit needs
                    rejected.add(next_node)
                    continue

            # Add node to partition immediately (not just to local variable)
            _place(next_node, bin_idx)

            # Push this node's neighbors to frontier
            _push_next_valid_neighbors(hdh_graph, next_node, frontier, unassigned, inc, pins, counter)
    
    # Phase 3: Residual best-fit placement with delta cost
    unplaceable_nodes = set()
    
    while unassigned:
        # Find the next unassigned node
        remaining = unassigned - unplaceable_nodes
        if not remaining:
            break  # All remaining nodes are unplaceable
        
        node = min(remaining, key=lambda n: (hdh_graph.time_map.get(n, 0), n))
        node_qubit = _qubit_of(hdh_graph, node)
        
        # Compute delta cost for each bin and find best fit. Among bins with
        # equal delta, prefer one that already owns the qubit: that placement is
        # free, where any other bin spends a capacity slot on a split.
        best_bin = None
        best_score = None

        for bin_idx in range(k):
            # Check capacity constraint
            is_split = False
            if node_qubit is not None and node_qubit not in partition_qubits[bin_idx]:
                if used[bin_idx] >= caps[bin_idx]:
                    continue
                is_split = node_qubit in assigned_qubits
                if is_split and not _split_is_safe():
                    continue

            delta = _compute_delta_cost_simple(node, bin_idx, partitions, inc, pins, dist)
            score = (delta, 1 if is_split else 0, bin_idx)
            if best_score is None or score < best_score:
                best_score = score
                best_bin = bin_idx

        # Place node in best bin
        if best_bin is not None:
            _place(node, best_bin)
        else:
            # Try teledata fallback: find a bin where this qubit already exists
            placed = False
            if node_qubit is not None:
                for b in range(k):
                    if node_qubit in partition_qubits[b]:
                        _place(node, b)
                        placed = True
                        break
            
            if not placed:
                # Node is truly unplaceable, mark it and try next node
                unplaceable_nodes.add(node)

    if unplaceable_nodes:
        raise RuntimeError(
            f"compute_cut: the greedy heuristic could not place {len(unplaceable_nodes)} "
            f"node(s) within the given capacity constraints (k={k}, cap={caps}). Returning "
            f"a partial partition would silently under-report the cut cost, so this is "
            f"raised instead. Try a larger `cap` and/or `k`."
        )

    # Compute cost (count cut hyperedges)
    node_assignment = {}
    for partition_idx, partition_nodes in enumerate(partitions):
        for node in partition_nodes:
            node_assignment[node] = partition_idx
    
    cost = _compute_cut_cost(hdh_graph, node_assignment)

    if hybrid_cut and _order is None:
        hyb = apply_hybrid_cut(
            hdh_graph,
            partitions,
            max_gamma_sq=max_gamma_sq,
            cutting_mode=cutting_mode,
            bell_fidelity=bell_fidelity,
            n_shots=n_shots,
            dist=dist,
            inplace=True,
        )
        return partitions, hyb

    return partitions, cost

# ------------------------------- Cost Evaluation Functions -------------------------------

def cost(hdh_graph, partitions) -> Tuple[float, float]:
    """Count cut hyperedges, separately for quantum and classical ones.

    A hyperedge is cut when its nodes lie in more than one partition; nodes
    in no partition are ignored.

    Returns:
        ``(quantum_cuts, classical_cuts)``, as floats.

    Examples:
        >>> from hdh.models.circuit import Circuit
        >>> c = Circuit()
        >>> c.add_instruction("cx", [0, 1])
        >>> hdh = c.build_hdh()
        >>> q0 = {n for n in hdh.nodes if hdh.wire_of[n] == "q0"}
        >>> cost(hdh, [q0, hdh.nodes - q0])
        (1.0, 0.0)
    """
    if not partitions or not hasattr(hdh_graph, 'hyperedges'):
        return 0.0, 0.0
    
    # Create mapping from node to partition index
    node_to_partition = {}
    for i, partition in enumerate(partitions):
        for node in partition:
            node_to_partition[node] = i
    
    # Count hyperedges that cross partitions (separated by type)
    cost_q = 0  # Quantum cost
    cost_c = 0  # Classical cost
    
    for edge in hdh_graph.hyperedges:
        # Get partitions of all nodes in this hyperedge
        edge_partitions = set()
        for node in edge:
            if node in node_to_partition:
                edge_partitions.add(node_to_partition[node])
        
        # If hyperedge spans multiple partitions, it contributes to cost
        if len(edge_partitions) > 1:
            # Get edge weight if available
            edge_weight = 1
            if hasattr(hdh_graph, 'edge_weight'):
                edge_weight = hdh_graph.edge_weight.get(edge, 1)
            
            # Determine if edge is quantum or classical
            edge_type = 'q'  # Default to quantum
            if hasattr(hdh_graph, 'hyperedge_types'):
                edge_type = hdh_graph.hyperedge_types.get(edge, 'q')
            
            if edge_type == 'q':
                cost_q += edge_weight
            else:
                cost_c += edge_weight
    
    return float(cost_q), float(cost_c)


def weighted_cost(cost_tuple: Tuple[float, float]) -> float:
    """
    Apply weighting to cost tuple: quantum cuts cost 10x more than classical.
    
    Weighting scheme:
        - Quantum hyperedge cut cost = 10
        - Classical hyperedge cut cost = 1
    
    Args:
        cost_tuple: (cost_q, cost_c) from cost() function
    
    Returns:
        Weighted total cost: 10 * cost_q + 1 * cost_c
    """
    cost_q, cost_c = cost_tuple
    return 10.0 * cost_q + 1.0 * cost_c


def partition_size(partitions) -> List[int]:
    """
    Calculate the sizes (number of nodes) of each partition.
    
    Args:
        partitions: List of sets, where each set contains node IDs in that partition
    
    Returns:
        List[int]: Size of each partition
    """
    if not partitions:
        return []
    
    return [len(partition) for partition in partitions]


def partition_logical_qubit_size(hdh_graph, partitions) -> List[int]:
    """Return the number of *unique logical qubits* used in each partition.

    Notes
    -----
    - HDH node IDs are time-expanded (e.g., ``q7_t16``), so counting nodes vastly
      overestimates resource usage.
    - In this codebase, capacity ``cap`` is defined in *logical qubits*.

    Args:
        hdh_graph: The HDH the partitions were taken from.
        partitions: List[set[str]]; each set contains HDH node IDs.

    Returns:
        List[int]: unique logical-qubit count per partition.
    """
    if not partitions:
        return []

    sizes: List[int] = []
    for part in partitions:
        qubits = {_qubit_of(hdh_graph, nid) for nid in part} - {None}
        sizes.append(len(qubits))
    return sizes


# ------------------------------- METIS telegate -------------------------------

def telegate_hdh(hdh: "HDH") -> nx.Graph:
    """
    Build the telegate graph of an HDH.
    Nodes = quantum wires (e.g. 'q0', or a model's own labels).
    Undirected edges = quantum operations between qubits (co-appearance in a quantum hyperedge).
    Edge attribute 'weight' counts multiplicity.
    """
    G = nx.Graph()

    # Sorted, because METIS and Kernighan-Lin depend on the graph's order.
    G.add_nodes_from(sorted({_qubit_of(hdh, n) for n in hdh.nodes} - {None}))

    for e in sorted(hdh.hyperedges, key=sorted):
        if hasattr(hdh, "tau") and hdh.hyperedge_types.get(e, None) != "q":
            continue
        qs = {_qubit_of(hdh, node) for node in e} - {None}
        for u, v in itertools.combinations(sorted(qs), 2):
            if G.has_edge(u, v):
                G[u][v]["weight"] += 1
            else:
                G.add_edge(u, v, weight=1)
    return G

def _bins_from_parts(parts) -> List[Set[str]]:
    """Normalize a partitioner's raw output (any iterable-of-iterables) into
    a list of `str` sets, as used by `metis_telegate` and its helpers."""
    return [set(map(str, p)) for p in parts]

def _sizes(bins: List[Set[str]]) -> List[int]:
    """Return each bin's element count, in order."""
    return [len(b) for b in bins]

def _over_under(bins: List[Set[str]], cap: int):
    """Split bin indices into those over `cap` and those with room to spare."""
    sizes = _sizes(bins)
    over = [i for i, s in enumerate(sizes) if s > cap]
    under = [i for i, s in enumerate(sizes) if s < cap]
    return over, under

def _best_move_for_node(G: nx.Graph, node: str, src_idx: int, tgt_idx: int,
                        bins: List[Set[str]]) -> float:
    """Heuristic gain if moving `node` src->tgt. Higher is better."""
    to_src = 0
    to_tgt = 0
    for nbr, data in G[node].items():
        w = data.get("weight", 1)
        if nbr in bins[src_idx]:
            to_src += w
        if nbr in bins[tgt_idx]:
            to_tgt += w
    return to_tgt - to_src

def _repair_overflow(G: nx.Graph, bins: List[Set[str]], cap: int) -> List[Set[str]]:
    """Greedy rebalancer to enforce bin capacity."""
    while True:
        over, under = _over_under(bins, cap)
        if not over or not under:
            break
        moved_any = False
        over.sort(key=lambda i: len(bins[i]), reverse=True)
        for src in over:
            under.sort(key=lambda i: len(bins[i]))
            best_gain = None
            best_choice = None
            for node in sorted(bins[src]):
                for tgt in under:
                    if len(bins[tgt]) >= cap:
                        continue
                    gain = _best_move_for_node(G, node, src, tgt, bins)
                    if (best_gain is None) or (gain > best_gain):
                        best_gain = gain
                        best_choice = (node, tgt)
            if best_choice:
                node, tgt = best_choice
                bins[src].remove(node)
                bins[tgt].add(node)
                moved_any = True
                break
        if not moved_any:
            for src in over:
                for tgt in under:
                    if len(bins[tgt]) >= cap:
                        continue
                    node = min(bins[src])
                    bins[src].remove(node)
                    bins[tgt].add(node)
                    moved_any = True
                    break
                if moved_any:
                    break
            if not moved_any:
                break
    return bins

def _cut_edges_unweighted(G: nx.Graph, bins: List[Set[str]]) -> int:
    """Count edges crossing between different bins (unweighted)."""
    where = {}
    for i, b in enumerate(bins):
        for n in b:
            where[n] = i
    cut = 0
    for u, v in G.edges():
        if where.get(u) != where.get(v):
            cut += 1
    return cut

def _kl_fallback_partition(G: nx.Graph, k: int) -> List[Set[str]]:
    """Recursive bisection using Kernighan–Lin; returns list of node sets."""
    parts: List[Set[str]] = [set(G.nodes())]
    while len(parts) < k:
        parts.sort(key=len, reverse=True)
        big = parts.pop(0)
        if len(big) <= 1:
            parts.append(big)
            break
        # Not G.subgraph(big), which can list its nodes in set order.
        nodes = sorted(big)
        H = nx.Graph()
        H.add_nodes_from(nodes)
        H.add_edges_from(e for e in G.edges(data=True) if e[0] in big and e[1] in big)
        try:
            A, B = kernighan_lin_bisection(H, weight="weight", seed=0)
        except Exception:
            mid = len(nodes) // 2
            A, B = set(nodes[:mid]), set(nodes[mid:])
        parts.extend([set(A), set(B)])
    while len(parts) > k:
        parts.sort(key=len)
        a = parts.pop(0); b = parts.pop(0)
        parts.append(a | b)
    return parts

def metis_telegate(
    hdh: "HDH",
    partitions: int,
    capacities: int,
    *,
    hybrid_cut: bool = False,
    max_gamma_sq: float = 100.0,
    cutting_mode: str = "joint_locc",
    bell_fidelity: Optional[float] = None,
    n_shots: Optional[int] = None,
):
    """Partition qubits with METIS on the telegate graph, then repair bins over
    capacity.

    The telegate graph has one vertex per quantum wire and edges weighted by
    how many quantum operations two wires share. Falls back to
    Kernighan-Lin bisection when METIS is unavailable.

    Args:
        partitions: Number of bins.
        capacities: Qubits per bin.

    Returns:
        ``(bins, cut_cost, respects_capacity, method)``: sets of wire labels,
        the number of cut graph edges, whether every bin fits, and
        ``"metis"`` or ``"kl"``.

    Examples:
        >>> from hdh.models.circuit import Circuit
        >>> c = Circuit()
        >>> c.add_instruction("cx", [0, 1])
        >>> c.add_instruction("cx", [2, 3])
        >>> bins, cut_cost, fits, method = metis_telegate(c.build_hdh(), 2, 2)
        >>> sorted(sorted(b) for b in bins), cut_cost, fits
        ([['q0', 'q1'], ['q2', 'q3']], 0, True)
    """
    if hybrid_cut:
        ok, reason = is_hybrid_cut_compatible(hdh)
        if not ok:
            raise ValueError(f"metis_telegate(hybrid_cut=True): {reason}")

    G: nx.Graph = telegate_hdh(hdh)

    used_metis = False
    try:
        import metis  # type: ignore
        node_order = list(G.nodes())
        _, part_ids = metis.part_graph(G, nparts=partitions)
        qubit_parts = [set() for _ in range(partitions)]
        for node, p in zip(node_order, part_ids):
            qubit_parts[p].add(node)
        used_metis = True
    except Exception:
        qubit_parts = _kl_fallback_partition(G, partitions)

    bins = _bins_from_parts(qubit_parts)
    bins = _repair_overflow(G, bins, capacities)

    cut_cost = _cut_edges_unweighted(G, bins)
    sizes = _sizes(bins)
    respects_capacity = all(s <= capacities for s in sizes)
    method = "metis" if used_metis else "kl"
    if hybrid_cut:
        hyb = apply_hybrid_cut(
            hdh,
            bins,
            max_gamma_sq=max_gamma_sq,
            cutting_mode=cutting_mode,
            bell_fidelity=bell_fidelity,
            n_shots=n_shots,
            inplace=True,
        )
        return bins, hyb, respects_capacity, method
    return bins, cut_cost, respects_capacity, method


def participation(hdh_graph, partitions) -> Dict[str, float]:
    """
    Count how many partitions have any activity at each timestep.
    
    This metric measures temporal participation, not true concurrency.
    It answers: "How many QPUs are doing *something* at each timestep?"
    but doesn't measure actual concurrent work.
    
    Args:
        hdh_graph: HDH graph object with temporal structure
        partitions: List of sets, where each set contains node IDs in that partition
    
    Returns:
        Dict[str, float]: Dictionary containing participation metrics
    """
    if not partitions or not hasattr(hdh_graph, 'T') or not hasattr(hdh_graph, 'time_map'):
        return {
            'max_participation': 0.0,
            'average_participation': 0.0,
            'temporal_efficiency': 0.0,
            'partition_utilization': 0.0,
            'timesteps': 0,
            'num_partitions': len(partitions) if partitions else 0
        }
    
    # Create mapping from node to partition
    node_to_partition = {}
    for i, partition in enumerate(partitions):
        for node in partition:
            node_to_partition[node] = i
    
    # Count active partitions per timestep
    timestep_participation = []
    for t in sorted(hdh_graph.timesteps):
        active_partitions = set()
        for node, time in hdh_graph.time_map.items():
            if time == t and node in node_to_partition:
                active_partitions.add(node_to_partition[node])
        timestep_participation.append(len(active_partitions))
    
    # Calculate metrics
    num_timesteps = len(hdh_graph.timesteps) if hdh_graph.timesteps else 1
    max_participation = max(timestep_participation) if timestep_participation else 0
    avg_participation = sum(timestep_participation) / num_timesteps if num_timesteps > 0 else 0
    
    # Temporal efficiency: average participation as fraction of total partitions
    temporal_efficiency = avg_participation / len(partitions) if partitions else 0
    
    # Partition utilization: how many partitions are used at all
    used_partitions = set()
    for node, partition_idx in node_to_partition.items():
        used_partitions.add(partition_idx)
    partition_utilization = len(used_partitions) / len(partitions) if partitions else 0
    
    return {
        'max_participation': float(max_participation),
        'average_participation': float(avg_participation),
        'temporal_efficiency': float(temporal_efficiency),
        'partition_utilization': float(partition_utilization),
        'timesteps': num_timesteps,
        'num_partitions': len(partitions)
    }


def parallelism(hdh_graph, partitions) -> Dict[str, float]:
    """
    Compute true parallelism metrics by counting concurrent τ-edges (operations) per timestep.
    
    Parallelism is defined as the number of τ-edges that can execute simultaneously at a given
    timestep, representing actual concurrent computational work, not just partition activity.
    
    Args:
        hdh_graph: HDH graph object with temporal structure
        partitions: List of sets, where each set contains node IDs in that partition
    
    Returns:
        Dict[str, float]: Dictionary containing parallelism metrics
    """
    if not partitions or not hasattr(hdh_graph, 'T') or not hasattr(hdh_graph, 'time_map'):
        return {
            'max_parallelism': 0.0,
            'average_parallelism': 0.0,
            'total_operations': 0,
            'timesteps': 0,
            'num_partitions': len(partitions) if partitions else 0
        }
    
    # Create mapping from node to partition
    node_to_partition = {}
    for i, partition in enumerate(partitions):
        for node in partition:
            node_to_partition[node] = i
    
    # Map each edge to its timestep based on its constituent nodes
    edge_to_time = {}
    for edge in hdh_graph.hyperedges:
        # Get the timestep(s) of nodes in this edge
        edge_times = set()
        for node in edge:
            if node in hdh_graph.time_map:
                edge_times.add(hdh_graph.time_map[node])
        
        # Assign edge to the maximum timestep of its nodes (operational time)
        if edge_times:
            edge_to_time[edge] = max(edge_times)
    
    # Count operations (τ-edges) per timestep
    timestep_operations = []
    total_operations = 0
    
    for t in sorted(hdh_graph.timesteps):
        # Count τ-edges executing at this timestep
        operations_at_t = 0
        
        for edge, edge_time in edge_to_time.items():
            if edge_time == t:
                # Only count edges with a type defined (operations)
                if hasattr(hdh_graph, 'hyperedge_types') and edge in hdh_graph.hyperedge_types:
                    operations_at_t += 1
        
        timestep_operations.append(operations_at_t)
        total_operations += operations_at_t
    
    # Calculate metrics
    num_timesteps = len(hdh_graph.timesteps) if hdh_graph.timesteps else 1
    max_parallelism = max(timestep_operations) if timestep_operations else 0
    avg_parallelism = sum(timestep_operations) / num_timesteps if num_timesteps > 0 else 0
    
    return {
        'max_parallelism': float(max_parallelism),
        'average_parallelism': float(avg_parallelism),
        'total_operations': int(total_operations),
        'timesteps': num_timesteps,
        'num_partitions': len(partitions)
    }


def fair_parallelism(hdh_graph, partitions, capacities: Optional[List[int]] = None) -> Dict[str, float]:
    """
    Compute fair parallelism following Jean's fairness principle.
    
    Fair parallelism normalizes concurrency by partition capacity, measuring how evenly
    computational work is distributed across partitions relative to their capacity.
    If partitions have equal capacity and each runs the same number of operations,
    fair_parallelism equals parallelism. Imbalances reduce fair_parallelism below raw parallelism.
    
    Args:
        hdh_graph: HDH graph object with temporal structure
        partitions: List of sets, where each set contains node IDs in that partition
        capacities: Optional list of capacity values per partition (default: equal capacities)
    
    Returns:
        Dict[str, float]: Dictionary containing fair parallelism metrics
    """
    if not partitions or not hasattr(hdh_graph, 'T') or not hasattr(hdh_graph, 'time_map'):
        return {
            'max_fair_parallelism': 0.0,
            'average_fair_parallelism': 0.0,
            'fairness_ratio': 0.0,
            'total_operations': 0,
            'timesteps': 0,
            'num_partitions': len(partitions) if partitions else 0
        }
    
    # Use equal capacities if not provided
    if capacities is None:
        capacities = [1.0] * len(partitions)
    elif len(capacities) != len(partitions):
        raise ValueError(f"Number of capacities ({len(capacities)}) must match number of partitions ({len(partitions)})")
    
    # Normalize capacities to sum to 1 for fair distribution
    total_capacity = sum(capacities)
    if total_capacity == 0:
        return {
            'max_fair_parallelism': 0.0,
            'average_fair_parallelism': 0.0,
            'fairness_ratio': 0.0,
            'total_operations': 0,
            'timesteps': 0,
            'num_partitions': len(partitions)
        }
    
    normalized_capacities = [c / total_capacity for c in capacities]
    
    # Create mapping from node to partition
    node_to_partition = {}
    for i, partition in enumerate(partitions):
        for node in partition:
            node_to_partition[node] = i
    
    # Map each edge to its timestep and partition
    edge_to_time = {}
    edge_to_partition = {}
    for edge in hdh_graph.hyperedges:
        # Get the timestep(s) and partition(s) of nodes in this edge
        edge_times = set()
        edge_partitions = set()
        for node in edge:
            if node in hdh_graph.time_map:
                edge_times.add(hdh_graph.time_map[node])
            if node in node_to_partition:
                edge_partitions.add(node_to_partition[node])
        
        # Assign edge to the maximum timestep and primary partition (first one)
        if edge_times:
            edge_to_time[edge] = max(edge_times)
        if edge_partitions:
            edge_to_partition[edge] = min(edge_partitions)  # Use consistent partition assignment
    
    # Count operations per partition per timestep
    timestep_fair_parallelism = []
    total_operations = 0
    total_raw_parallelism = 0
    
    for t in sorted(hdh_graph.timesteps):
        # Count operations per partition at this timestep
        partition_ops = [0] * len(partitions)
        
        for edge, edge_time in edge_to_time.items():
            if edge_time == t:
                # Only count edges with a type defined (operations)
                if hasattr(hdh_graph, 'hyperedge_types') and edge in hdh_graph.hyperedge_types:
                    if edge in edge_to_partition:
                        p = edge_to_partition[edge]
                        partition_ops[p] += 1
                        total_operations += 1
        
        # Calculate fair parallelism for this timestep
        # Fair parallelism = sum of (ops_i / capacity_i) normalized
        raw_ops = sum(partition_ops)
        total_raw_parallelism += raw_ops
        
        if raw_ops > 0:
            # Weighted by capacity: fair contribution from each partition
            fair_contribution = sum(
                (partition_ops[i] / normalized_capacities[i]) if normalized_capacities[i] > 0 else 0
                for i in range(len(partitions))
            )
            # Normalize to get fair parallelism metric
            fair_p = fair_contribution / len(partitions)
        else:
            fair_p = 0.0
        
        timestep_fair_parallelism.append(fair_p)
    
    # Calculate metrics
    num_timesteps = len(hdh_graph.timesteps) if hdh_graph.timesteps else 1
    max_fair_parallelism = max(timestep_fair_parallelism) if timestep_fair_parallelism else 0
    avg_fair_parallelism = sum(timestep_fair_parallelism) / num_timesteps if num_timesteps > 0 else 0
    avg_raw_parallelism = total_raw_parallelism / num_timesteps if num_timesteps > 0 else 0
    
    # Fairness ratio: how fair is the distribution (1.0 = perfectly fair)
    fairness_ratio = avg_fair_parallelism / avg_raw_parallelism if avg_raw_parallelism > 0 else 1.0
    
    return {
        'max_fair_parallelism': float(max_fair_parallelism),
        'average_fair_parallelism': float(avg_fair_parallelism),
        'fairness_ratio': float(fairness_ratio),
        'total_operations': int(total_operations),
        'timesteps': num_timesteps,
        'num_partitions': len(partitions)
    }

# Keeping old name as alias for backward compatibility (deprecated)
def compute_parallelism_by_time(hdh_graph, partitions) -> Dict[str, float]:
    """
    Deprecated: Use `parallelism()` instead.
    
    This function now calls `parallelism()` for backward compatibility.
    """
    return parallelism(hdh_graph, partitions)


# Re-export hybrid entanglement + circuit-cutting utilities at module bottom
# to avoid circular imports with hdh.passes.hybrid_cut.
from .hybrid_cut import (  # noqa: E402,F401
    HybridCutEdgeInfo,
    HybridCutResult,
    apply_hybrid_cut,
    hybrid_knapsack_cutter,
    is_hybrid_cut_compatible,
)
