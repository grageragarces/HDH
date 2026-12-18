"""
Temporal inter-partition communication schedule extraction and traffic-profile metrics.

Extends `hdh.passes.cut` beyond scalar cut counts by exposing *when* and *between which
partitions* cross-device communication occurs across an HDH partition:

- `communication_layers()`: maps each timestep to the multiset of cross-partition pairs
  induced by cut hyperedges (accepting either node-level partitions from `compute_cut` /
  `kahypar_cutter` or wire-level bins from `metis_telegate`).
- `pack_matching_rounds()`: edge-colors a timestep's cross-partition pairs into
  vertex-disjoint simultaneous communication rounds (conflict-free concurrent links).
- `communication_metrics()`: summarizes communication depth, peak/average concurrent
  inter-partition pairs, traffic dynamism (`unique_matchings`, `matching_reuse_ratio`),
  per-pair demand counts, and resource-round requirements under a configurable per-round
  multipartite or switch concurrency capacity.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

Pair = Tuple[int, int]
Matching = Tuple[Pair, ...]


def communication_layers(
    hdh,
    partitions: Sequence[Set[str]],
    *,
    quantum_only: bool = True,
) -> Dict[int, List[Pair]]:
    """Extract the temporal sequence of cross-partition communication pairs.

    Each cut hyperedge is assigned to the maximum timestep of its incident nodes
    (matching `hdh.passes.cut.parallelism`). A cut hyperedge spanning ``k >= 2``
    partitions is decomposed into a star of ``k - 1`` unordered partition pairs
    anchored at the lowest-index touched partition.

    Accepts both node-level partitions (sets of HDH node IDs, e.g. from `compute_cut`
    or `kahypar_cutter`) and wire-level bins (sets of wire labels, e.g. from
    `metis_telegate`).

    Args:
        hdh: An `HDH` instance.
        partitions: Sequence of partition sets (node IDs or wire labels).
        quantum_only: If ``True`` (default), include only quantum (``"q"``) hyperedges.

    Returns:
        Sorted dictionary ``{timestep: [(u, v), ...]}`` with ``u < v`` for every pair.
    """
    if not partitions:
        return {}

    item_to_part: Dict[str, int] = {
        item: idx for idx, part in enumerate(partitions) for item in part
    }
    wire_of = getattr(hdh, "wire_of", {})
    hyperedge_types = getattr(hdh, "hyperedge_types", {})
    time_map = getattr(hdh, "time_map", {})

    layers: Dict[int, List[Pair]] = defaultdict(list)

    for edge in hdh.hyperedges:
        if quantum_only and hyperedge_types.get(edge, "q") != "q":
            continue

        touched_set: Set[int] = set()
        for node in edge:
            if node in item_to_part:
                touched_set.add(item_to_part[node])
            elif node in wire_of and wire_of[node] in item_to_part:
                touched_set.add(item_to_part[wire_of[node]])

        if len(touched_set) < 2:
            continue

        touched = sorted(touched_set)
        edge_times = [time_map[n] for n in edge if n in time_map]
        t_edge = max(edge_times) if edge_times else 0

        anchor = touched[0]
        for other in touched[1:]:
            layers[t_edge].append((anchor, other))

    return {t: sorted(pairs) for t, pairs in sorted(layers.items())}


def pack_matching_rounds(pairs: Sequence[Pair]) -> List[Matching]:
    """Pack a multiset of partition pairs into vertex-disjoint simultaneous matching rounds.

    Each returned matching represents a set of inter-partition links that share no
    endpoint partition and can therefore execute concurrently without endpoint contention.
    Self-loops (``u == v``) are ignored.

    Args:
        pairs: Sequence of ``(u, v)`` partition pairs requested at a timestep.

    Returns:
        List of sorted matchings ``[((u1, v1), ...), ...]`` with ``u_i < v_i``.
    """
    remaining: List[Pair] = [
        (u, v) if u < v else (v, u) for u, v in pairs if u != v
    ]
    rounds: List[Matching] = []

    while remaining:
        used: Set[int] = set()
        current: List[Pair] = []
        deferred: List[Pair] = []
        for u, v in remaining:
            if u not in used and v not in used:
                current.append((u, v))
                used.add(u)
                used.add(v)
            else:
                deferred.append((u, v))
        if current:
            rounds.append(tuple(sorted(current)))
        remaining = deferred

    return rounds


def communication_metrics(
    hdh,
    partitions: Sequence[Set[str]],
    *,
    quantum_only: bool = True,
    round_capacity: Optional[int] = None,
) -> Dict[str, object]:
    """Compute temporal communication-schedule and traffic-profile metrics for an HDH partition.

    Args:
        hdh: An `HDH` instance.
        partitions: Node-level partitions or wire-level bins.
        quantum_only: If ``True`` (default), consider only quantum hyperedges.
        round_capacity: Optional maximum number of simultaneous pairs a single
            network resource round can serve (e.g. a bounded switch or multipartite
            buffer capacity ``c >= 1``). When provided, ``rounds_at_capacity`` reports
            the total resource rounds needed (sum over matchings of ``ceil(|M| / c)``).

    Returns:
        Dictionary with keys:
        - ``total_cut_pairs`` (int): Total pairwise cross-partition demands.
        - ``active_layers`` (int): Number of timesteps with at least one cut hyperedge.
        - ``matching_rounds`` (int): Total vertex-disjoint matching rounds (comm depth).
        - ``max_concurrent_pairs`` (int): Peak simultaneous disjoint pairs in one round.
        - ``avg_concurrent_pairs`` (float): Mean pairs per matching round.
        - ``unique_matchings`` (int): Distinct matching patterns observed across rounds.
        - ``matching_reuse_ratio`` (float): ``1 - unique_matchings / matching_rounds``
          (0.0 when every round is distinct; approaches 1.0 for static/repeating traffic).
        - ``pair_demand`` (dict[tuple[int, int], int]): Total demand count per QPU pair.
        - ``rounds_at_capacity`` (int, optional): Included when ``round_capacity`` is set.
    """
    if round_capacity is not None and round_capacity < 1:
        raise ValueError(f"round_capacity must be >= 1, got {round_capacity}")

    layers = communication_layers(hdh, partitions, quantum_only=quantum_only)
    all_rounds: List[Matching] = []
    pair_demand: Dict[Pair, int] = defaultdict(int)

    for pairs in layers.values():
        for pair in pairs:
            pair_demand[pair] += 1
        all_rounds.extend(pack_matching_rounds(pairs))

    total_pairs = sum(pair_demand.values())
    n_rounds = len(all_rounds)
    max_conc = max((len(m) for m in all_rounds), default=0)
    avg_conc = (total_pairs / n_rounds) if n_rounds else 0.0
    unique_m = len(set(all_rounds))
    reuse = (1.0 - unique_m / n_rounds) if n_rounds else 0.0

    result: Dict[str, object] = {
        "total_cut_pairs": total_pairs,
        "active_layers": len(layers),
        "matching_rounds": n_rounds,
        "max_concurrent_pairs": max_conc,
        "avg_concurrent_pairs": avg_conc,
        "unique_matchings": unique_m,
        "matching_reuse_ratio": reuse,
        "pair_demand": dict(sorted(pair_demand.items())),
    }

    if round_capacity is not None:
        result["rounds_at_capacity"] = sum(
            (len(m) + round_capacity - 1) // round_capacity for m in all_rounds
        )

    return result


# ---------------------------------------------------------------------------
# HDH-native burst communication aggregation (Cat-comm & TP-comm)
# ---------------------------------------------------------------------------

_Z_DIAG_1Q_GATES = frozenset({"rz", "z", "s", "sdg", "t", "tdg", "u1", "p", "id", "i"})
_X_DIAG_1Q_GATES = frozenset({"rx", "x", "id", "i"})
_SYM_Z_2Q_GATES = frozenset({"cz", "rzz", "cp", "cu1", "cphase", "crz", "e"})
_CX_2Q_GATES = frozenset({"cx", "cnot"})


def _wire_axis_for_2q_gate(
    base_gate: str,
    wire: str,
    edge_args: Optional[object],
) -> Optional[str]:
    """Return ``'Z'`` or ``'X'`` if ``wire`` commutes with that Pauli axis in ``base_gate``."""
    if base_gate in _SYM_Z_2Q_GATES:
        return "Z"
    if base_gate in _CX_2Q_GATES:
        if edge_args is not None and isinstance(edge_args, tuple) and len(edge_args) >= 1:
            q_args = edge_args[0]
            if isinstance(q_args, (list, tuple)) and len(q_args) >= 2:
                ctrl_idx = q_args[0][0] if isinstance(q_args[0], (list, tuple)) else q_args[0]
                tgt_idx = q_args[1][0] if isinstance(q_args[1], (list, tuple)) else q_args[1]
                if wire == f"q{ctrl_idx}":
                    return "Z"
                if wire == f"q{tgt_idx}":
                    return "X"
    return None


def _commutes_with_axis_1q(base_gate: str, axis: str) -> bool:
    if axis == "Z":
        return base_gate in _Z_DIAG_1Q_GATES
    if axis == "X":
        return base_gate in _X_DIAG_1Q_GATES
    return False


def aggregate_comm_bursts(
    hdh,
    partitions: Sequence[Set[str]],
    *,
    comm_qubits_per_qpu: int = 2,
    allow_cat_comm: bool = True,
    allow_tp_comm: bool = True,
    quantum_only: bool = True,
) -> Dict[str, object]:
    """Aggregate consecutive cross-partition quantum hyperedges into Cat-comm and TP-comm bursts.

    Operates directly on any ``HDH`` causal hypergraph (Circuit, MBQC, QW, QCA,
    Hamilton) rather than a 1D gate list:

    - **Cat-comm burst (1 e-bit for ``m >= 2`` cut hyperedges):** groups remote
      two-qubit hyperedges sharing a wire ``w`` in QPU ``p_s`` targeting QPU
      ``p_t`` on the same Pauli axis (``Z`` for ``cx``-control / ``cz`` /
      ``crz`` / ``cp`` / MBQC ``e``, or ``X`` for ``cx``-target) when all
      intervening operations on ``w`` commute with that axis.
    - **TP-comm burst (2 e-bits for ``m >= 3`` cut hyperedges):** teleports wire
      ``w`` from ``p_s`` to an auxiliary communication qubit on ``p_t`` (1 e-bit),
      executes the contiguous burst of remote gates and arbitrary intervening
      single-qubit gates on ``w`` locally on ``p_t``, and teleports ``w`` back
      to ``p_s`` (1 e-bit) whenever ``w`` has no intervening multi-qubit gates
      outside ``p_t``.

    Burst scheduling strictly enforces ``comm_qubits_per_qpu`` concurrent active
    bursts per QPU (set ``comm_qubits_per_qpu=0`` to disable aggregation and
    recover raw 1-to-1 ``cost(hdh, partitions)``).
    """
    if comm_qubits_per_qpu < 0:
        raise ValueError(f"comm_qubits_per_qpu must be >= 0, got {comm_qubits_per_qpu}")

    k = len(partitions)
    if k == 0 or not hasattr(hdh, "hyperedges"):
        return {
            "raw_ebits": 0,
            "aggregated_ebits": 0,
            "ebits_saved": 0,
            "teledata_cuts": 0,
            "single_telegates": 0,
            "cat_comm_bursts": 0,
            "tp_comm_bursts": 0,
            "comm_qubits_budget_per_qpu": comm_qubits_per_qpu,
            "peak_comm_qubits_per_qpu": [],
            "bursts": [],
        }

    item_to_part: Dict[str, int] = {
        item: idx for idx, part in enumerate(partitions) for item in part
    }
    wire_of = getattr(hdh, "wire_of", {})
    hyperedge_types = getattr(hdh, "hyperedge_types", {})
    time_map = getattr(hdh, "time_map", {})
    gate_name_map = getattr(hdh, "gate_name", {})
    edge_args_map = getattr(hdh, "edge_args", {})

    def _part_of(node: str) -> Optional[int]:
        if node in item_to_part:
            return item_to_part[node]
        w = wire_of.get(node)
        if w is not None and w in item_to_part:
            return item_to_part[w]
        return None

    # Deterministic edge ordering by causal time.
    sorted_edges = sorted(
        hdh.hyperedges,
        key=lambda e: (
            max((time_map.get(n, 0) for n in e), default=0),
            min((time_map.get(n, 0) for n in e), default=0),
            tuple(sorted(e)),
        ),
    )

    raw_ebits = 0
    teledata_cuts = 0
    multi_qpu_non2w_cuts = 0
    remote_2w_edge_ids: Set[int] = set()

    # Per-wire causal event timeline:
    # each event dict has: edge_id, time, kind ("remote_2w"|"local_1q"|"local_mq"|"other_cut"),
    # home_part, remote_part, axis ("Z"|"X"|None)
    wire_events: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    for eid, edge in enumerate(sorted_edges):
        if quantum_only and hyperedge_types.get(edge, "q") != "q":
            continue

        raw_g = gate_name_map.get(edge) or ""
        g_lower = str(raw_g).lower()
        base_g = g_lower.split("_stage")[0]
        is_bookkeeping_stage = g_lower.endswith("_stage1") or g_lower.endswith("_stage3")

        t_edge = max((time_map.get(n, 0) for n in edge), default=0)
        e_args = edge_args_map.get(edge)

        wire_parts: Dict[str, Set[int]] = defaultdict(set)
        touched_parts: Set[int] = set()
        for n in edge:
            p = _part_of(n)
            if p is not None:
                touched_parts.add(p)
                w = wire_of.get(n)
                if w is not None:
                    wire_parts[w].add(p)

        is_cut = len(touched_parts) >= 2
        if is_cut:
            raw_ebits += 1

        wires = sorted(wire_parts.keys())
        if not wires:
            continue

        if is_cut:
            if len(wires) == 1:
                teledata_cuts += 1
                wire_events[wires[0]].append(
                    {
                        "edge_id": eid,
                        "time": t_edge,
                        "kind": "other_cut",
                        "home_part": None,
                        "remote_part": None,
                        "axis": None,
                    }
                )
            elif len(wires) == 2 and len(touched_parts) == 2 and all(len(wire_parts[w]) == 1 for w in wires):
                remote_2w_edge_ids.add(eid)
                w0, w1 = wires[0], wires[1]
                p0 = next(iter(wire_parts[w0]))
                p1 = next(iter(wire_parts[w1]))
                wire_events[w0].append(
                    {
                        "edge_id": eid,
                        "time": t_edge,
                        "kind": "remote_2w",
                        "home_part": p0,
                        "remote_part": p1,
                        "axis": _wire_axis_for_2q_gate(base_g, w0, e_args),
                    }
                )
                wire_events[w1].append(
                    {
                        "edge_id": eid,
                        "time": t_edge,
                        "kind": "remote_2w",
                        "home_part": p1,
                        "remote_part": p0,
                        "axis": _wire_axis_for_2q_gate(base_g, w1, e_args),
                    }
                )
            else:
                multi_qpu_non2w_cuts += 1
                for w in wires:
                    wire_events[w].append(
                        {
                            "edge_id": eid,
                            "time": t_edge,
                            "kind": "other_cut",
                            "home_part": None,
                            "remote_part": None,
                            "axis": None,
                        }
                    )
        else:
            # Skip internal stage1/stage3 bookkeeping edges for local 2Q/remote 2Q gates.
            if is_bookkeeping_stage:
                continue
            p_loc = next(iter(touched_parts)) if touched_parts else None
            if len(wires) == 1:
                wire_events[wires[0]].append(
                    {
                        "edge_id": eid,
                        "time": t_edge,
                        "kind": "local_1q",
                        "home_part": p_loc,
                        "remote_part": None,
                        "base_gate": base_g,
                        "axis": None,
                    }
                )
            else:
                for w in wires:
                    wire_events[w].append(
                        {
                            "edge_id": eid,
                            "time": t_edge,
                            "kind": "local_mq",
                            "home_part": p_loc,
                            "remote_part": None,
                            "base_gate": base_g,
                            "axis": _wire_axis_for_2q_gate(base_g, w, e_args),
                        }
                    )

    if comm_qubits_per_qpu == 0 or not remote_2w_edge_ids or (not allow_cat_comm and not allow_tp_comm):
        return {
            "raw_ebits": raw_ebits,
            "aggregated_ebits": raw_ebits,
            "ebits_saved": 0,
            "teledata_cuts": teledata_cuts,
            "single_telegates": len(remote_2w_edge_ids) + multi_qpu_non2w_cuts,
            "cat_comm_bursts": 0,
            "tp_comm_bursts": 0,
            "comm_qubits_budget_per_qpu": comm_qubits_per_qpu,
            "peak_comm_qubits_per_qpu": [0] * k,
            "bursts": [],
        }

    # Build candidate bursts along each wire's causal timeline.
    candidates: List[Dict[str, object]] = []

    for wire, evs in sorted(wire_events.items()):
        n_ev = len(evs)

        # 1. Cat-comm bursts (cost = 1 e-bit for m >= 2 remote gates).
        # Emit both (a) strictly contiguous per-target-QPU runs (short intervals, low
        # comm-qubit hold time) and (b) full same-axis spans across commuting remote
        # gates to other QPUs (e.g., QFT/QPE controlled-phase fans), without skipping
        # interleaved remote gates to other target QPUs.
        if allow_cat_comm:
            # (a) Contiguous per-(p_home, p_rem, axis) bursts
            seen_contig: Set[Tuple[int, ...]] = set()
            for start_i, ev in enumerate(evs):
                if ev["kind"] != "remote_2w" or ev["axis"] is None:
                    continue
                p_home = int(ev["home_part"])
                p_rem = int(ev["remote_part"])
                axis = str(ev["axis"])
                # Short contiguous burst (stops if another remote QPU is touched)
                c_eids: List[int] = [int(ev["edge_id"])]
                c_times: List[int] = [int(ev["time"])]
                j = start_i + 1
                while j < n_ev:
                    nxt = evs[j]
                    nkind = nxt["kind"]
                    if nkind == "remote_2w":
                        if (
                            nxt["home_part"] == p_home
                            and nxt["remote_part"] == p_rem
                            and nxt["axis"] == axis
                        ):
                            c_eids.append(int(nxt["edge_id"]))
                            c_times.append(int(nxt["time"]))
                            j += 1
                            continue
                        break
                    if nkind == "local_1q":
                        if nxt["home_part"] == p_home and _commutes_with_axis_1q(str(nxt["base_gate"]), axis):
                            j += 1
                            continue
                        break
                    if nkind == "local_mq":
                        if nxt["home_part"] == p_home and nxt["axis"] == axis:
                            j += 1
                            continue
                        break
                    break
                if len(c_eids) >= 2 and tuple(c_eids) not in seen_contig:
                    seen_contig.add(tuple(c_eids))
                    candidates.append(
                        {
                            "protocol": "cat_comm",
                            "source_wire": wire,
                            "source_qpu": p_home,
                            "target_qpu": p_rem,
                            "axis": axis,
                            "edge_ids": tuple(c_eids),
                            "edge_times": tuple(c_times),
                            "ebits": 1,
                        }
                    )

            # (b) Full same-axis maximal commuting windows (grouped per target QPU)
            visited_full: Set[Tuple[int, int, str]] = set()
            for start_i, ev in enumerate(evs):
                if ev["kind"] != "remote_2w" or ev["axis"] is None:
                    continue
                p_home = int(ev["home_part"])
                p_rem = int(ev["remote_part"])
                axis = str(ev["axis"])
                if (start_i, p_rem, axis) in visited_full:
                    continue
                f_eids: List[int] = [int(ev["edge_id"])]
                f_times: List[int] = [int(ev["time"])]
                visited_full.add((start_i, p_rem, axis))
                j = start_i + 1
                while j < n_ev:
                    nxt = evs[j]
                    nkind = nxt["kind"]
                    if nkind == "remote_2w":
                        if nxt["home_part"] == p_home and nxt["axis"] == axis:
                            if nxt["remote_part"] == p_rem:
                                f_eids.append(int(nxt["edge_id"]))
                                f_times.append(int(nxt["time"]))
                                visited_full.add((j, p_rem, axis))
                            j += 1
                            continue
                        break
                    if nkind == "local_1q":
                        if nxt["home_part"] == p_home and _commutes_with_axis_1q(str(nxt["base_gate"]), axis):
                            j += 1
                            continue
                        break
                    if nkind == "local_mq":
                        if nxt["home_part"] == p_home and nxt["axis"] == axis:
                            j += 1
                            continue
                        break
                    break
                if len(f_eids) >= 2 and tuple(f_eids) not in seen_contig:
                    seen_contig.add(tuple(f_eids))
                    candidates.append(
                        {
                            "protocol": "cat_comm",
                            "source_wire": wire,
                            "source_qpu": p_home,
                            "target_qpu": p_rem,
                            "axis": axis,
                            "edge_ids": tuple(f_eids),
                            "edge_times": tuple(f_times),
                            "ebits": 1,
                        }
                    )

        # 2. TP-comm maximal bursts (cost = 2 e-bits for m >= 3 remote gates)
        if allow_tp_comm:
            i = 0
            while i < n_ev:
                ev = evs[i]
                if ev["kind"] != "remote_2w":
                    i += 1
                    continue
                p_home = ev["home_part"]
                p_rem = ev["remote_part"]
                burst_eids = [int(ev["edge_id"])]
                burst_times = [int(ev["time"])]
                j = i + 1
                while j < n_ev:
                    nxt = evs[j]
                    nkind = nxt["kind"]
                    if nkind == "remote_2w":
                        if nxt["home_part"] == p_home and nxt["remote_part"] == p_rem:
                            burst_eids.append(int(nxt["edge_id"]))
                            burst_times.append(int(nxt["time"]))
                            j += 1
                            continue
                        break
                    if nkind == "local_1q" and nxt["home_part"] == p_home:
                        # Any single-qubit gate on wire executes locally on target QPU while teleported.
                        j += 1
                        continue
                    # Any local 2Q gate on p_home or remote gate to another QPU terminates the TP window.
                    break
                if len(burst_eids) >= 3:
                    candidates.append(
                        {
                            "protocol": "tp_comm",
                            "source_wire": wire,
                            "source_qpu": int(p_home),
                            "target_qpu": int(p_rem),
                            "axis": None,
                            "edge_ids": tuple(burst_eids),
                            "edge_times": tuple(burst_times),
                            "ebits": 2,
                        }
                    )
                i = j

    # Greedily select highest-savings conflict-free bursts respecting comm_qubits_per_qpu.
    covered_edges: Set[int] = set()
    # Active intervals per QPU: list of (t_start, t_end)
    qpu_intervals: List[List[Tuple[int, int]]] = [[] for _ in range(k)]

    def _fits_comm_budget(qpu: int, t0: int, t1: int) -> bool:
        if comm_qubits_per_qpu <= 0:
            return False
        # Check concurrency at all overlap boundaries within [t0, t1].
        check_points = {t0, t1}
        for a, b in qpu_intervals[qpu]:
            if a <= t1 and b >= t0:
                check_points.add(max(t0, a))
                check_points.add(min(t1, b))
        for pt in check_points:
            active = sum(1 for a, b in qpu_intervals[qpu] if a <= pt <= b)
            if active + 1 > comm_qubits_per_qpu:
                return False
        return True

    selected_bursts: List[Dict[str, object]] = []
    remaining = list(candidates)

    while remaining:
        best_idx = -1
        best_key = None
        best_trimmed = None

        for idx, cand in enumerate(remaining):
            # Split into maximal contiguous uncovered sub-slices so a burst never
            # straddles an edge already claimed by another burst.
            best_sub = None
            cur_sub: List[Tuple[int, int]] = []
            for eid, t in zip(cand["edge_ids"], cand["edge_times"]):
                if eid not in covered_edges:
                    cur_sub.append((int(eid), int(t)))
                else:
                    if cur_sub and (best_sub is None or len(cur_sub) > len(best_sub)):
                        best_sub = cur_sub
                    cur_sub = []
            if cur_sub and (best_sub is None or len(cur_sub) > len(best_sub)):
                best_sub = cur_sub
            if not best_sub:
                continue
            uncov = best_sub
            cost_b = int(cand["ebits"])
            savings = len(uncov) - cost_b
            if savings <= 0:
                continue
            t0 = min(t for _, t in uncov)
            t1 = max(t for _, t in uncov)
            pt = int(cand["target_qpu"])
            # In both Cat-comm and TP-comm, the target QPU holds the auxiliary
            # communication/buffer qubit for [t0, t1]; the source QPU's comm
            # qubit is measured and freed immediately at Bell-pair consumption.
            if not _fits_comm_budget(pt, t0, t1):
                continue
            key = (savings, -cost_b, len(uncov), -(t1 - t0), -t0, str(cand["source_wire"]))
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
                best_trimmed = (uncov, t0, t1, savings)

        if best_idx < 0 or best_trimmed is None:
            break

        cand = remaining.pop(best_idx)
        uncov, t0, t1, savings = best_trimmed
        ps = int(cand["source_qpu"])
        pt = int(cand["target_qpu"])
        qpu_intervals[pt].append((t0, t1))
        for eid, _ in uncov:
            covered_edges.add(eid)
        selected_bursts.append(
            {
                "protocol": cand["protocol"],
                "source_wire": cand["source_wire"],
                "source_qpu": ps,
                "target_qpu": pt,
                "n_edges": len(uncov),
                "ebits": int(cand["ebits"]),
                "savings": int(savings),
                "t_start": int(t0),
                "t_end": int(t1),
            }
        )

    peak_comm = []
    for p in range(k):
        if not qpu_intervals[p]:
            peak_comm.append(0)
            continue
        pts = sorted({t for a, b in qpu_intervals[p] for t in (a, b)})
        peak_comm.append(max(sum(1 for a, b in qpu_intervals[p] if a <= pt <= b) for pt in pts))

    ebits_saved = sum(int(b["savings"]) for b in selected_bursts)
    cat_cnt = sum(1 for b in selected_bursts if b["protocol"] == "cat_comm")
    tp_cnt = sum(1 for b in selected_bursts if b["protocol"] == "tp_comm")
    single_telegates = (len(remote_2w_edge_ids) - len(covered_edges)) + multi_qpu_non2w_cuts

    return {
        "raw_ebits": int(raw_ebits),
        "aggregated_ebits": int(raw_ebits - ebits_saved),
        "ebits_saved": int(ebits_saved),
        "teledata_cuts": int(teledata_cuts),
        "single_telegates": int(single_telegates),
        "cat_comm_bursts": int(cat_cnt),
        "tp_comm_bursts": int(tp_cnt),
        "comm_qubits_budget_per_qpu": int(comm_qubits_per_qpu),
        "peak_comm_qubits_per_qpu": peak_comm,
        "bursts": selected_bursts,
    }


# ---------------------------------------------------------------------------
# HDH Phase-Gadget Fusion, Commuting-Block Hypergraph & Exact König MVC
# ---------------------------------------------------------------------------


def extract_fused_hdh_ops(
    hdh,
    *,
    quantum_only: bool = True,
) -> List[Dict[str, object]]:
    """Extract causally ordered quantum operations from any ``HDH`` and fuse
    ``CX(u, v) — Z_1Q(v) — CX(u, v)`` phase gadgets into symmetric ``rzz`` ops.

    Because ``CX(u, v) (I ⊗ D_v) CX(u, v)`` is strictly diagonal in ``Z ⊗ Z``
    for any Z-diagonal single-qubit sequence ``D_v`` (``rz``, ``z``, ``s``, ``t``,
    etc.), fusing it preserves exact unitary equivalence while exposing
    two-sided Z-commutativity to both hypergraph partitioning and König pair
    sharing. Works across all HDH models (Circuit, MBQC, QW, QCA, Hamilton).
    """
    if not hasattr(hdh, "hyperedges"):
        return []

    wire_of = getattr(hdh, "wire_of", {})
    hyperedge_types = getattr(hdh, "hyperedge_types", {})
    time_map = getattr(hdh, "time_map", {})
    gate_name_map = getattr(hdh, "gate_name", {})
    edge_args_map = getattr(hdh, "edge_args", {})

    sorted_edges = sorted(
        hdh.hyperedges,
        key=lambda e: (
            max((time_map.get(nd, 0) for nd in e), default=0),
            min((time_map.get(nd, 0) for nd in e), default=0),
            tuple(sorted(e)),
        ),
    )

    ops: List[Dict[str, object]] = []
    for eid, edge in enumerate(sorted_edges):
        if quantum_only and hyperedge_types.get(edge, "q") != "q":
            continue
        raw_g = gate_name_map.get(edge) or ""
        g_lower = str(raw_g).lower()
        if g_lower.endswith("_stage1") or g_lower.endswith("_stage3"):
            continue
        base_g = g_lower.split("_stage")[0]
        t_edge = max((time_map.get(nd, 0) for nd in edge), default=0)
        ws = sorted({wire_of[nd] for nd in edge if nd in wire_of})
        if not ws:
            continue
        if len(ws) == 1:
            ops.append(
                {
                    "edge_id": eid,
                    "edge": edge,
                    "time": t_edge,
                    "gate": base_g,
                    "wires": (ws[0],),
                }
            )
        elif len(ws) == 2:
            ctrl, tgt = ws[0], ws[1]
            e_args = edge_args_map.get(edge)
            if base_g in _CX_2Q_GATES and isinstance(e_args, tuple) and len(e_args) >= 1:
                q_args = e_args[0]
                if isinstance(q_args, (list, tuple)) and len(q_args) >= 2:
                    c_i = q_args[0][0] if isinstance(q_args[0], (list, tuple)) else q_args[0]
                    t_i = q_args[1][0] if isinstance(q_args[1], (list, tuple)) else q_args[1]
                    c_w, t_w = f"q{c_i}", f"q{t_i}"
                    if {c_w, t_w} == set(ws):
                        ctrl, tgt = c_w, t_w
            ops.append(
                {
                    "edge_id": eid,
                    "edge": edge,
                    "time": t_edge,
                    "gate": base_g,
                    "wires": (ctrl, tgt),
                }
            )
        else:
            ops.append(
                {
                    "edge_id": eid,
                    "edge": edge,
                    "time": t_edge,
                    "gate": base_g,
                    "wires": tuple(ws),
                }
            )

    # Fuse adjacent CX(u, v) — Z_1Q(v)+ — CX(u, v) into symmetric 'rzz' gadgets
    # whenever `u` has only Z-commuting operations between the two CXs.
    wire_ops: Dict[str, List[int]] = defaultdict(list)
    for idx, op in enumerate(ops):
        for w in op["wires"]:
            wire_ops[str(w)].append(idx)
    pos_in_w = {(idx, w): p for w, lst in wire_ops.items() for p, idx in enumerate(lst)}

    consumed: Set[int] = set()
    fused: List[Dict[str, object]] = []

    for idx, op in enumerate(ops):
        if idx in consumed:
            continue
        if op["gate"] in _CX_2Q_GATES and len(op["wires"]) == 2:
            u, v = str(op["wires"][0]), str(op["wires"][1])
            v_lst = wire_ops[v]
            vp = pos_in_w[(idx, v)] + 1
            mids: List[int] = []
            match_idx: Optional[int] = None
            while vp < len(v_lst):
                nxt = v_lst[vp]
                if nxt in consumed:
                    vp += 1
                    continue
                nop = ops[nxt]
                if len(nop["wires"]) == 1 and str(nop["gate"]) in _Z_DIAG_1Q_GATES:
                    mids.append(nxt)
                    vp += 1
                    continue
                if (
                    str(nop["gate"]) in _CX_2Q_GATES
                    and len(nop["wires"]) == 2
                    and nop["wires"] == (u, v)
                ):
                    match_idx = nxt
                break
            if match_idx is not None and mids:
                u_lst = wire_ops[u]
                up = pos_in_w[(idx, u)] + 1
                u_ok = True
                while up < len(u_lst):
                    unxt = u_lst[up]
                    if unxt == match_idx:
                        break
                    if unxt not in consumed:
                        uop = ops[unxt]
                        ug = str(uop["gate"])
                        uws = uop["wires"]
                        if len(uws) == 1 and ug in _Z_DIAG_1Q_GATES:
                            pass
                        elif len(uws) == 2 and (
                            ug in _SYM_Z_2Q_GATES
                            or (ug in _CX_2Q_GATES and str(uws[0]) == u)
                        ):
                            pass
                        else:
                            u_ok = False
                            break
                    up += 1
                if u_ok:
                    consumed.add(idx)
                    consumed.add(match_idx)
                    for m in mids:
                        consumed.add(m)
                    fused.append(
                        {
                            "edge_id": op["edge_id"],
                            "edge": op["edge"],
                            "time": op["time"],
                            "gate": "rzz",
                            "wires": (u, v),
                            "fused_edges": (op["edge"], ops[match_idx]["edge"]),
                        }
                    )
                    continue
        fused.append(op)

    return fused


def extract_commuting_hypergraph(
    hdh,
    *,
    quantum_only: bool = True,
) -> Tuple[List[str], List[List[int]], List[int]]:
    """Build HDH's multi-pin commuting-block hypergraph for Cat-entangler minimization.

    Groups each maximal commuting Z-axis or X-axis fan ``{w} U partners(w)``
    (after fusing ``CX — Z_1Q — CX`` phase gadgets) into a single multi-pin
    hyperedge so that the ``km1`` connectivity objective directly models the
    number of Cat-entangler e-bits needed across QPUs.

    Works across all HDH computation models (Circuit, MBQC, QW, QCA, Hamilton).

    Returns:
        ``(wires, hyperedges_as_vertex_indices, hyperedge_weights)``.
    """
    wire_of = getattr(hdh, "wire_of", {})
    node_types = getattr(hdh, "node_types", {})
    wire_set = {
        wire_of[n]
        for n in getattr(hdh, "nodes", ())
        if n in wire_of and (not quantum_only or node_types.get(n, "q") == "q")
    }
    wires = sorted(wire_set)
    w_idx = {w: i for i, w in enumerate(wires)}

    ops = extract_fused_hdh_ops(hdh, quantum_only=quantum_only)
    z_ver: Dict[str, int] = defaultdict(int)
    x_ver: Dict[str, int] = defaultdict(int)
    z_fans: Dict[Tuple[str, int], Set[int]] = defaultdict(set)
    x_fans: Dict[Tuple[str, int], Set[int]] = defaultdict(set)
    extra_edges: List[Tuple[int, ...]] = []

    for op in ops:
        ws = [str(w) for w in op["wires"] if str(w) in w_idx]
        g = str(op["gate"])
        if len(ws) == 1:
            w = ws[0]
            if g not in _Z_DIAG_1Q_GATES:
                z_ver[w] += 1
            if g not in _X_DIAG_1Q_GATES:
                x_ver[w] += 1
        elif len(ws) == 2:
            u, v = ws
            if g in _SYM_Z_2Q_GATES:
                z_fans[(u, z_ver[u])].update((w_idx[u], w_idx[v]))
                z_fans[(v, z_ver[v])].update((w_idx[u], w_idx[v]))
                x_ver[u] += 1
                x_ver[v] += 1
            elif g in _CX_2Q_GATES:
                z_fans[(u, z_ver[u])].update((w_idx[u], w_idx[v]))
                x_fans[(v, x_ver[v])].update((w_idx[u], w_idx[v]))
                x_ver[u] += 1
                z_ver[v] += 1
            else:
                z_ver[u] += 1
                z_ver[v] += 1
                x_ver[u] += 1
                x_ver[v] += 1
                extra_edges.append(tuple(sorted((w_idx[u], w_idx[v]))))
        elif len(ws) >= 3:
            for w in ws:
                z_ver[w] += 1
                x_ver[w] += 1
            extra_edges.append(tuple(sorted({w_idx[w] for w in ws})))

    edge_w: Dict[Tuple[int, ...], int] = defaultdict(int)
    for fan in list(z_fans.values()) + list(x_fans.values()):
        if len(fan) >= 2:
            edge_w[tuple(sorted(fan))] += 1
    for ext in extra_edges:
        if len(ext) >= 2:
            edge_w[ext] += 1

    edges: List[List[int]] = []
    weights: List[int] = []
    for key in sorted(edge_w.keys()):
        edges.append(list(key))
        weights.append(int(edge_w[key]))
    return wires, edges, weights


def aggregate_koenig_pairs(
    hdh,
    partitions: Sequence[Set[str]],
    *,
    quantum_only: bool = True,
) -> Dict[str, object]:
    """Compute exact optimal Cat-entangler pair sharing via König's bipartite MVC.

    Combines HDH phase-gadget fusion (``CX — Z_1Q — CX`` → symmetric ``rzz``)
    with ``hdh.converters._pair_sharing.choose_options`` (exact minimum vertex
    cover over every pair of QPUs) to select the minimum set of shared Bell-pair
    Cat-copies covering all remote gates. Single-wire teledata cuts and
    multi-qubit (``>= 3``) non-decomposed cuts are preserved at 1 e-bit each.

    Works across all HDH computation models (Circuit, MBQC, QW, QCA, Hamilton).
    """
    from hdh.converters._pair_sharing import Copy, Option, choose_options

    k = len(partitions)
    if k == 0 or not hasattr(hdh, "hyperedges"):
        return {
            "raw_ebits": 0,
            "aggregated_ebits": 0,
            "ebits_saved": 0,
            "shared_copies": 0,
            "teledata_cuts": 0,
            "non_shareable_cuts": 0,
            "fused_phase_gadgets": 0,
        }

    item_to_part: Dict[str, int] = {
        item: idx for idx, part in enumerate(partitions) for item in part
    }
    wire_of = getattr(hdh, "wire_of", {})
    hyperedge_types = getattr(hdh, "hyperedge_types", {})

    def _part_of(node: str) -> Optional[int]:
        if node in item_to_part:
            return item_to_part[node]
        w = wire_of.get(node)
        if w is not None and w in item_to_part:
            return item_to_part[w]
        return None

    # Count baseline 1-to-1 cut quantum hyperedges (matching hdh.passes.cut.cost)
    # and identify single-wire teledata cuts.
    raw_ebits = 0
    teledata_cuts = 0
    for edge in hdh.hyperedges:
        if quantum_only and hyperedge_types.get(edge, "q") != "q":
            continue
        touched = {_part_of(n) for n in edge if _part_of(n) is not None}
        if len(touched) >= 2:
            raw_ebits += 1
            ws = {wire_of[n] for n in edge if n in wire_of}
            if len(ws) == 1:
                teledata_cuts += 1

    # Helper: partition of wire `w` at edge `edge` (supports both static and dynamic partitions).
    def _wire_part_at(edge, w: str) -> Optional[int]:
        for n in edge:
            if wire_of.get(n) == w:
                p = _part_of(n)
                if p is not None:
                    return p
        return item_to_part.get(w)

    ops = extract_fused_hdh_ops(hdh, quantum_only=quantum_only)
    all_wires = sorted({str(w) for op in ops for w in op["wires"]})
    wire_to_id = {w: i for i, w in enumerate(all_wires)}

    z_ver: Dict[str, int] = defaultdict(int)
    x_ver: Dict[str, int] = defaultdict(int)
    last_part: Dict[str, int] = {}
    remote_options: List[Tuple[Option, ...]] = []
    non_shareable_cuts = 0
    fused_gadgets = 0

    for op in ops:
        edge = op["edge"]
        ws = [str(w) for w in op["wires"]]
        g = str(op["gate"])

        # If a wire migrated across QPUs (teledata), increment its version to end old copies.
        for w in ws:
            pw = _wire_part_at(edge, w)
            if pw is not None:
                if w in last_part and last_part[w] != pw:
                    z_ver[w] += 1
                    x_ver[w] += 1
                last_part[w] = pw

        if len(ws) == 1:
            w = ws[0]
            if g not in _Z_DIAG_1Q_GATES:
                z_ver[w] += 1
            if g not in _X_DIAG_1Q_GATES:
                x_ver[w] += 1
        elif len(ws) == 2:
            u, v = ws
            pu = _wire_part_at(edge, u)
            pv = _wire_part_at(edge, v)
            if pu is None or pv is None:
                continue
            if op.get("fused_edges") is not None:
                fused_gadgets += 1
            if g in _SYM_Z_2Q_GATES:
                if pu != pv:
                    cu = Copy(wire_to_id[u], "Z", z_ver[u], pu, pv)
                    cv = Copy(wire_to_id[v], "Z", z_ver[v], pv, pu)
                    remote_options.append(
                        (
                            Option(device=pv, moves=0, copies=frozenset([cu])),
                            Option(device=pu, moves=0, copies=frozenset([cv])),
                        )
                    )
                x_ver[u] += 1
                x_ver[v] += 1
            elif g in _CX_2Q_GATES:
                if pu != pv:
                    cu = Copy(wire_to_id[u], "Z", z_ver[u], pu, pv)
                    cv = Copy(wire_to_id[v], "X", x_ver[v], pv, pu)
                    remote_options.append(
                        (
                            Option(device=pv, moves=0, copies=frozenset([cu])),
                            Option(device=pu, moves=0, copies=frozenset([cv])),
                        )
                    )
                x_ver[u] += 1
                z_ver[v] += 1
            else:
                z_ver[u] += 1
                z_ver[v] += 1
                x_ver[u] += 1
                x_ver[v] += 1
                if pu != pv:
                    non_shareable_cuts += 1
        else:
            touched = {_wire_part_at(edge, w) for w in ws}
            touched.discard(None)
            for w in ws:
                z_ver[w] += 1
                x_ver[w] += 1
            if len(touched) >= 2:
                non_shareable_cuts += 1

    used_copies: Set[Copy] = set()
    if remote_options:
        for opt in choose_options(remote_options):
            used_copies |= opt.copies

    agg_ebits = len(used_copies) + teledata_cuts + non_shareable_cuts
    return {
        "raw_ebits": int(raw_ebits),
        "aggregated_ebits": int(agg_ebits),
        "ebits_saved": int(max(0, raw_ebits - agg_ebits)),
        "shared_copies": int(len(used_copies)),
        "teledata_cuts": int(teledata_cuts),
        "non_shareable_cuts": int(non_shareable_cuts),
        "fused_phase_gadgets": int(fused_gadgets),
    }
