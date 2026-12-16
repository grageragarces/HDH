"""Hamilton-HDH: Order-Free Hybrid Dependency Hypergraph representation and
strict-capacity k-way partitioning for arbitrary k-local Hamiltonians.

Directly bridges:
  - Hamilton (arXiv:2611.08675): unordered parallel composition || of k-local dyadic Pauli terms
  - HDH (arXiv:2611.35078, JOSS 2026): model-agnostic Hybrid Dependency Hypergraphs with
    strict per-QPU qubit capacity constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple
import math
import numpy as np

from .dyadic import Dyadic
from .pauli import HamiltonProc, PauliString
from .distributed import Partition


@dataclass
class Hyperedge:
    """One k-local Pauli interaction hyperedge in a Hamilton-HDH."""

    edge_id: int
    pauli: PauliString
    coeff: Dyadic
    qubits: Tuple[int, ...]
    weight: float  # |coeff| (or 1.0 for unweighted ebit count)


@dataclass
class HamiltonHDH:
    """Order-free Hybrid Dependency Hypergraph extracted from a Hamilton process.

    Unlike circuit-level HDH (where temporal causal edges freeze gate order before partitioning),
    a Hamilton-HDH represents:
      - Vertices: logical qubits 0..n-1
      - Hyperedges: k-local Pauli terms c_j P_j (weight |c_j|, support supp(P_j))
      - Commutation conflict graph: edges between hyperedges that anticommute (carrying
        the symbolic Lie-bracket weight 2|c_i c_j| from Proposition 33)
    so partitioning, simultaneous diagonalization, (R1) scheduling, and multi-rate halving
    can be co-optimized with strict per-QPU capacity guarantees.
    """

    n_qubits: int
    hyperedges: List[Hyperedge] = field(default_factory=list)

    @classmethod
    def from_process(cls, proc: HamiltonProc) -> "HamiltonHDH":
        nf = proc.normal_form_dict()
        edges: List[Hyperedge] = []
        for idx, (p, c) in enumerate(sorted(nf.items(), key=lambda kv: kv[0].paulis)):
            supp = p.support()
            if len(supp) >= 2:  # Only multi-qubit interactions can cross QPU cuts
                edges.append(
                    Hyperedge(
                        edge_id=idx,
                        pauli=p,
                        coeff=c,
                        qubits=supp,
                        weight=abs(c.to_float()),
                    )
                )
        return cls(n_qubits=proc.n_qubits, hyperedges=edges)

    def cut_cost(
        self, assignment: Sequence[int], mode: str = "ebit_connectivity"
    ) -> float:
        """Evaluate hypergraph cut objective for a QPU assignment.

        Modes:
          - 'ebit_connectivity': sum_e (|qpus(e)| - 1), exact Cat-entangler ebits/step
          - 'weighted_connectivity': sum_e (|qpus(e)| - 1) * (1 + alpha * |c_e|),
            jointly minimizing ebit count and cross-cut ||H_cut||_1
          - 'l1_cut': sum_{e crossing} |c_e| (for cutting / multi-rate coupling minimization)
        """
        total = 0.0
        for e in self.hyperedges:
            k = len({assignment[q] for q in e.qubits})
            if k <= 1:
                continue
            if mode == "ebit_connectivity":
                total += float(k - 1)
            elif mode == "weighted_connectivity":
                total += float(k - 1) * (1.0 + 4.0 * e.weight)
            elif mode == "l1_cut":
                total += e.weight
            else:
                raise ValueError(f"Unknown mode: {mode}")
        return total

    def to_hdh_dict(
        self,
        part: Partition,
        capacities: Sequence[int],
        delta_star: int = 0,
    ) -> Dict[str, object]:
        """Export an HDH-compatible JSON-serializable hypergraph representation."""
        qpu_nodes: Dict[int, List[int]] = {qpu: [] for qpu in range(len(capacities))}
        for q, qpu in enumerate(part.assignment):
            qpu_nodes[qpu].append(q)
        return {
            "format": "Hamilton-HDH-v0.1",
            "n_qubits": self.n_qubits,
            "n_qpus": len(capacities),
            "capacities": list(capacities),
            "qpu_loads": {str(k): len(v) for k, v in qpu_nodes.items()},
            "assignment": list(part.assignment),
            "multirate_local_delta": delta_star,
            "hyperedges": [
                {
                    "id": e.edge_id,
                    "pauli": str(e.pauli),
                    "coeff": str(e.coeff),
                    "qubits": list(e.qubits),
                    "spanned_qpus": sorted({part.assignment[q] for q in e.qubits}),
                    "is_cross_cut": len({part.assignment[q] for q in e.qubits}) > 1,
                }
                for e in self.hyperedges
            ],
        }


def partition_hamilton_hdh(
    proc: HamiltonProc,
    capacities: Sequence[int],
    mode: str = "weighted_connectivity",
    n_restarts: int = 12,
    seed: int = 42,
) -> Tuple[Partition, Dict[str, object]]:
    """Strict-capacity k-way hypergraph partitioner for arbitrary k-local Hamiltonians.

    Guarantees:
      - Every QPU q holds at most capacities[q] qubits (hard constraint, matching HDH!).
      - Minimizes hyperedge connectivity (k - 1) and cross-cut ||H_cut||_1 via
        multi-start greedy hypergraph growing + pairwise Kernighan-Lin / FM swap refinement.
    """
    n_qubits = proc.n_qubits
    n_qpus = len(capacities)
    if sum(capacities) < n_qubits:
        raise ValueError(
            f"Total capacity {sum(capacities)} < n_qubits {n_qubits}"
        )

    hdh = HamiltonHDH.from_process(proc)
    # Build qubit -> incident hyperedges adjacency list for fast incremental evaluation
    incident: List[List[Hyperedge]] = [[] for _ in range(n_qubits)]
    for e in hdh.hyperedges:
        for q in e.qubits:
            incident[q].append(e)

    def _edge_cost(e: Hyperedge, assign: List[int]) -> float:
        k = len({assign[q] for q in e.qubits})
        if k <= 1:
            return 0.0
        if mode == "ebit_connectivity":
            return float(k - 1)
        if mode == "weighted_connectivity":
            return float(k - 1) * (1.0 + 4.0 * e.weight)
        return e.weight

    def _local_refine(assign: List[int]) -> Tuple[List[int], float]:
        loads = [0] * n_qpus
        for qpu in assign:
            loads[qpu] += 1
        cur_cost = hdh.cut_cost(assign, mode=mode)

        improved = True
        passes = 0
        while improved and passes < 30:
            improved = False
            passes += 1
            # 1. Single-qubit moves (when destination QPU has spare capacity)
            for q in range(n_qubits):
                src = assign[q]
                inc = incident[q]
                if not inc:
                    continue
                old_inc_cost = sum(_edge_cost(e, assign) for e in inc)
                best_dst = src
                best_gain = 1e-12
                for dst in range(n_qpus):
                    if dst == src or loads[dst] >= capacities[dst]:
                        continue
                    assign[q] = dst
                    new_inc_cost = sum(_edge_cost(e, assign) for e in inc)
                    gain = old_inc_cost - new_inc_cost
                    if gain > best_gain:
                        best_gain = gain
                        best_dst = dst
                assign[q] = best_dst
                if best_dst != src:
                    loads[src] -= 1
                    loads[best_dst] += 1
                    cur_cost -= best_gain
                    improved = True

            # 2. Pairwise cross-QPU qubit swaps (always preserves exact capacities!)
            for q1 in range(n_qubits):
                for q2 in range(q1 + 1, n_qubits):
                    p1, p2 = assign[q1], assign[q2]
                    if p1 == p2:
                        continue
                    affected = list({e.edge_id: e for e in (incident[q1] + incident[q2])}.values())
                    if not affected:
                        continue
                    old_c = sum(_edge_cost(e, assign) for e in affected)
                    assign[q1], assign[q2] = p2, p1
                    new_c = sum(_edge_cost(e, assign) for e in affected)
                    if new_c + 1e-12 < old_c:
                        cur_cost -= old_c - new_c
                        improved = True
                    else:
                        assign[q1], assign[q2] = p1, p2
        return assign, cur_cost

    # Candidate initializations: contiguous block, interleaved, greedy hypergraph growing, + random
    rng = np.random.default_rng(seed)
    init_assignments: List[List[int]] = []

    # (a) Contiguous capacity-respecting assignment
    contig: List[int] = []
    for qpu, cap in enumerate(capacities):
        contig.extend([qpu] * min(cap, n_qubits - len(contig)))
    init_assignments.append(contig)

    # (b) Greedy hypergraph growing (BFS from high-weight qubits)
    qubit_deg = [sum(e.weight for e in incident[q]) for q in range(n_qubits)]
    for start_seed in range(min(4, n_qubits)):
        order_seed = sorted(range(n_qubits), key=lambda q: -qubit_deg[q])
        seed_q = order_seed[start_seed]
        assigned = [-1] * n_qubits
        loads = [0] * n_qpus
        cur_qpu = 0
        # Build pair affinity matrix from hyperedges
        affinity = np.zeros((n_qubits, n_qubits), dtype=np.float64)
        for e in hdh.hyperedges:
            w = (1.0 + 4.0 * e.weight) / max(1, len(e.qubits) - 1)
            for a in e.qubits:
                for b in e.qubits:
                    if a != b:
                        affinity[a, b] += w
        remaining = set(range(n_qubits))
        while remaining:
            while cur_qpu < n_qpus and loads[cur_qpu] >= capacities[cur_qpu]:
                cur_qpu += 1
            if loads[cur_qpu] == 0:
                pick = seed_q if seed_q in remaining else max(remaining, key=lambda q: qubit_deg[q])
            else:
                in_cur = [q for q in range(n_qubits) if assigned[q] == cur_qpu]
                pick = max(remaining, key=lambda q: float(np.sum(affinity[q, in_cur])))
            assigned[pick] = cur_qpu
            loads[cur_qpu] += 1
            remaining.remove(pick)
        init_assignments.append(assigned)

    # (c) Random capacity-respecting restarts
    for _ in range(max(0, n_restarts - len(init_assignments))):
        perm = list(rng.permutation(contig))
        init_assignments.append([int(x) for x in perm])

    best_assign = contig
    best_cost = float("inf")
    for init in init_assignments:
        refined, cost = _local_refine(list(init))
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_assign = refined

    # Verify strict capacity constraints!
    final_loads = [0] * n_qpus
    for qpu in best_assign:
        final_loads[qpu] += 1
    assert all(final_loads[qpu] <= capacities[qpu] for qpu in range(n_qpus))

    part = Partition(tuple(best_assign))
    stats = {
        "n_hyperedges": len(hdh.hyperedges),
        "max_locality_k": max((len(e.qubits) for e in hdh.hyperedges), default=1),
        "qpu_loads": final_loads,
        "capacities": list(capacities),
        "ebit_connectivity": int(round(hdh.cut_cost(best_assign, mode="ebit_connectivity"))),
        "cut_l1_norm": round(hdh.cut_cost(best_assign, mode="l1_cut"), 6),
    }
    return part, stats
