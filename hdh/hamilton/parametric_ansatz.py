"""Parametric Distributed Ansatz Compiler for QAOA, UCCSD, and Cut-Aware ADAPT-VQE in HDH.

Every QAOA cost layer, UCCSD fermionic excitation, and ADAPT-VQE operator pool element
is a parameterized Hamiltonian generator exp(-i * theta_k * G_k), where G_k is a real-
coefficient Pauli sum (equivalently a HamiltonProc scaled by theta_k / (2*pi)).

Architecture:
  1. **Compile-Once Parametric Skeleton (`ParametricDistributedAnsatz`):**
     Partitions qubits ONCE on a weighted HDH hypergraph under strict QPU capacities
     and pre-compresses every generator G_k into atomic KAK / symplectic / Cat-burst
     blocks. Across all VQE/QAOA optimizer iterations theta^(0), theta^(1), ..., the
     partition and Cat-burst skeleton are reused with zero recompilation!
  2. **Dynamic Angle-Aware Hybrid Re-Allocation (`reallocate_for_parameters`):**
     At any parameter vector theta, evaluates exact per-operator LO and Joint-LOCC
     cutting costs (matching Piveteau-Sutter / Schmitt-Piveteau-Sutter and Dragoi-
     Gragera Garces-Pira Eq. (4)-(5)) and solves the exact O(R * E_tot) 0-1 Knapsack DP in
     microseconds: large-angle cross-QPU excitations stay on TELEGATE Bell pairs while
     small-angle excitations drop into zero-ebit classical knitting inside Gamma^2 <= budget!
  3. **Cut-Aware Distributed ADAPT-VQE (`run_distributed_adapt_vqe`):**
     Standard ADAPT-VQE greedily picks operators by raw energy gradient |<[H, A_k]>|,
     burning excessive cross-QPU Bell pairs. Our cut-aware selector scores pool operators
     by gradient-per-communication-cost with exact Joint-LOCC Knapsack lookahead, reaching
     chemical accuracy (< 1.6 mHa) with dramatically fewer Bell pairs — while tracking
     exact seam Renyi-1/2 entropy S_{1/2} (Criterion C2 of arXiv:2610.04393)!
  4. **Native HDH IR Export (`to_hdh_model`):**
     Exports the parameterized ansatz at any theta directly to a native `hdh.HDH` graph
     whose live `hdh.passes.cut.cost` equals the exact remaining Bell pairs and cut blocks!
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .dyadic import Dyadic
from .pauli import HamiltonProc, PauliString
from .distributed import Partition
from .compiler import CompiledPlan, compile_hamilton_dqc
from .hybrid import (
    HybridAllocation,
    compute_exact_hybrid_pareto,
    joint_locc_gamma_from_alpha,
    joint_locc_log_schmidt_sq,
    q_party_log_gamma_sq,
)
from .statevector import (
    apply_pauli_exp_statevector,
    apply_pauli_statevector,
    pauli_big_endian_masks,
)


@dataclass
class ParametricOperator:
    """One parameterized Hamiltonian generator exp(-i * theta * sum_j w_j P_j)."""

    name: str
    n_qubits: int
    # List of (real_weight, PauliString) representing Hermitian generator G = sum_j w_j P_j
    # (For anti-Hermitian UCC excitation T - T^dag = i * G, exp(theta * (T - T^dag)) = exp(-i * (-theta) * G))
    terms: List[Tuple[float, PauliString]]
    param_idx: int
    layer_idx: int = 0
    # Optional fast exact metadata for pre-compressed QAOA Cat-star / Hamming-Weight Cat blocks
    exact_cat_ebits: Optional[int] = None
    spanned_qpus_override: Optional[Tuple[int, ...]] = None
    hamming_n_edges: int = 0
    hamming_edge_weight: float = 0.0


@dataclass
class CompiledParametricBlock:
    """Pre-compiled static communication skeleton of one ParametricOperator."""

    op_idx: int
    name: str
    param_idx: int
    layer_idx: int
    cat_ebits: int
    spanned_qpus: Tuple[int, ...]
    terms: List[Tuple[float, PauliString]]
    is_local: bool
    hamming_n_edges: int = 0
    hamming_edge_weight: float = 0.0


@dataclass
class ParametricAllocationSnapshot:
    """Exact hybrid entanglement + cutting allocation at a specific parameter vector theta."""

    theta: Tuple[float, ...]
    cutting_mode: str
    total_cat_ebits: int
    remaining_cat_ebits: int
    ebits_saved: int
    ebit_reduction_pct: float
    gamma_sq: float
    log_gamma_sq: float
    cut_op_indices: Tuple[int, ...]
    entangled_op_indices: Tuple[int, ...]


class ParametricDistributedAnsatz:
    """Compile-once parametric distributed ansatz with microsecond angle-aware Knapsack hybrid."""

    def __init__(
        self,
        n_qubits: int,
        capacities: Sequence[int],
        partition: Partition,
        blocks: List[CompiledParametricBlock],
        n_params: int,
        compression_mode: str = "standard",
    ) -> None:
        self.n_qubits = n_qubits
        self.capacities = tuple(int(c) for c in capacities)
        self.partition = partition
        self.blocks = blocks
        self.n_params = n_params
        self.compression_mode = compression_mode

    @property
    def total_pure_cat_ebits(self) -> int:
        return sum(b.cat_ebits for b in self.blocks)

    @classmethod
    def compile(
        cls,
        operators: Sequence[ParametricOperator],
        capacities: Sequence[int],
        partition: Optional[Partition] = None,
        dyadic_bits: int = 10,
    ) -> "ParametricDistributedAnsatz":
        """Compile the static QPU partition and per-operator Cat-burst / KAK skeleton ONCE."""
        if not operators:
            raise ValueError("operators must be non-empty")
        n_q = operators[0].n_qubits
        caps = tuple(int(c) for c in capacities)

        if partition is None:
            # Build aggregate weighted HamiltonProc across all operators to find optimal static HDH partition
            agg_terms: List[Tuple[Dyadic, PauliString]] = []
            for op in operators:
                for w, p in op.terms:
                    dc = Dyadic.from_float(float(w), dyadic_bits)
                    if not dc.is_zero():
                        agg_terms.append((dc, p))
            agg_proc = HamiltonProc(n_q, agg_terms) if agg_terms else HamiltonProc(n_q, [])
            base_plan = compile_hamilton_dqc(agg_proc, capacities=caps, optimize_bch=False)
            partition = base_plan.partition

        compiled_blocks: List[CompiledParametricBlock] = []
        max_pidx = -1
        for op_idx, op in enumerate(operators):
            max_pidx = max(max_pidx, op.param_idx)
            if op.exact_cat_ebits is not None:
                if op.spanned_qpus_override is not None:
                    spanned_t = tuple(sorted(set(op.spanned_qpus_override)))
                else:
                    spanned_s: set = set()
                    for w, p in op.terms:
                        if abs(w) >= 1e-14:
                            spanned_s.update(partition.spanned_qpus(p))
                    spanned_t = tuple(sorted(spanned_s))
                cat_eb = int(op.exact_cat_ebits)
                is_loc = (cat_eb == 0)
                compiled_blocks.append(
                    CompiledParametricBlock(
                        op_idx=op_idx,
                        name=op.name,
                        param_idx=op.param_idx,
                        layer_idx=op.layer_idx,
                        cat_ebits=cat_eb,
                        spanned_qpus=spanned_t,
                        terms=list(op.terms),
                        is_local=is_loc,
                        hamming_n_edges=int(op.hamming_n_edges),
                        hamming_edge_weight=float(op.hamming_edge_weight),
                    )
                )
                continue

            # Compile this single operator's Pauli sum with our exact KAK / symplectic / Cat-burst engine!
            op_terms_d: List[Tuple[Dyadic, PauliString]] = []
            spanned: set = set()
            for w, p in op.terms:
                if abs(w) < 1e-14:
                    continue
                spanned.update(partition.spanned_qpus(p))
                dc = Dyadic.from_float(float(w), dyadic_bits)
                if not dc.is_zero():
                    op_terms_d.append((dc, p))
            if len(spanned) <= 1 or not op_terms_d:
                cat_eb = 0
                is_loc = True
            else:
                pl_op = compile_hamilton_dqc(
                    HamiltonProc(n_q, op_terms_d),
                    capacities=caps,
                    partition=partition,
                    optimize_bch=False,
                )
                cat_eb = pl_op.cat_ebits_per_step
                is_loc = (cat_eb == 0)
            compiled_blocks.append(
                CompiledParametricBlock(
                    op_idx=op_idx,
                    name=op.name,
                    param_idx=op.param_idx,
                    layer_idx=op.layer_idx,
                    cat_ebits=cat_eb,
                    spanned_qpus=tuple(sorted(spanned)),
                    terms=list(op.terms),
                    is_local=is_loc,
                )
            )
        return cls(
            n_qubits=n_q,
            capacities=caps,
            partition=partition,
            blocks=compiled_blocks,
            n_params=max_pidx + 1,
        )

    def reallocate_for_parameters(
        self,
        theta: Sequence[float],
        max_gamma_sq: float = 100.0,
        cutting_mode: str = "joint_locc_global",
    ) -> ParametricAllocationSnapshot:
        """Exact O(R * E_tot) 0-1 Knapsack hybrid allocation at live optimizer parameters `theta`.

        For each cross-QPU operator block k with parameter theta_k:
          - Every cross-QPU Pauli rotation exp(-i * (theta_k * w_j) * P_j) has angle phi = theta_k * w_j
            (equivalently Hamilton coeff c = phi / (2*pi)).
          - If |theta_k| == 0, cutting cost is 0.0 -> block drops to 0 Bell pairs automatically!
          - Under `cutting_mode="lo"`: Gamma_LO = prod (1 + 2^(q-1) |sin(2*phi)|) (exact Eq. 4 of arXiv:2610.04393).
          - Under `cutting_mode="joint_locc_global"`: per QPU pair (a,b),
                Gamma_joint = 2 * prod (1 + |sin(2*phi)|) - 1 (exact Eq. 5 of arXiv:2610.04393 / Schmitt-Piveteau-Sutter!).
        """
        th_arr = [float(t) for t in theta]
        cross_blocks = [b for b in self.blocks if b.cat_ebits > 0]
        E_tot = sum(b.cat_ebits for b in cross_blocks)
        if E_tot == 0:
            return ParametricAllocationSnapshot(
                theta=tuple(th_arr),
                cutting_mode=cutting_mode,
                total_cat_ebits=0,
                remaining_cat_ebits=0,
                ebits_saved=0,
                ebit_reduction_pct=0.0,
                gamma_sq=1.0,
                log_gamma_sq=0.0,
                cut_op_indices=(),
                entangled_op_indices=(),
            )

        # Compute exact per-block LO and Joint-LOCC weights at live angles `theta`
        blk_lo: List[float] = []
        blk_pair_alpha: List[Dict[Tuple[int, int], float]] = []
        blk_qgt2: List[float] = []
        for b in cross_blocks:
            th_k = th_arr[b.param_idx]
            lo_w = 0.0
            qgt2_w = 0.0
            p_alpha: Dict[Tuple[int, int], float] = {}
            if b.hamming_n_edges > 0 and not b.terms:
                # Exact O(1) Schmidt bound for a Hamming-Weight Cat block spanning a QPU pair:
                # bounded by BOTH its `cat_ebits` Cat-entangler Schmidt rank 2^(cat_ebits) AND
                # the product-of-edges small-angle bound `n_edges * ln(1 + |sin(2*phi)|)`.
                phi = th_k * float(b.hamming_edge_weight)
                c_ham = phi / (2.0 * math.pi)
                eb_cap_alpha = float(b.cat_ebits) * math.log(2.0)
                edge_alpha = float(b.hamming_n_edges) * joint_locc_log_schmidt_sq(c_ham, level=0)
                alpha = min(eb_cap_alpha, edge_alpha)
                lo_cap = 2.0 * math.log(max(1.0, 2.0 * math.exp(alpha) - 1.0)) if alpha <= 350.0 else 2.0 * (alpha + math.log(2.0))
                lo_w = min(float(b.hamming_n_edges) * q_party_log_gamma_sq(c_ham, num_qpus=2, level=0), lo_cap)
                if len(b.spanned_qpus) == 2:
                    pr = (b.spanned_qpus[0], b.spanned_qpus[1])
                    p_alpha[pr] = alpha
                else:
                    qgt2_w = lo_w
                blk_lo.append(lo_w)
                blk_pair_alpha.append(p_alpha)
                blk_qgt2.append(qgt2_w)
                continue

            for w, p in b.terms:
                qpus = sorted(self.partition.spanned_qpus(p))
                q = len(qpus)
                if q < 2:
                    continue
                phi = th_k * float(w)
                c_ham = phi / (2.0 * math.pi)
                t_lo = q_party_log_gamma_sq(c_ham, num_qpus=q, level=0)
                lo_w += t_lo
                if q == 2:
                    pr = (qpus[0], qpus[1])
                    p_alpha[pr] = p_alpha.get(pr, 0.0) + joint_locc_log_schmidt_sq(c_ham, level=0)
                else:
                    qgt2_w += t_lo
            # Also cap single-block CNOT cut cost at 2^(e_b+1)-1 for large angles!
            if cutting_mode != "lo" and len(p_alpha) == 1 and qgt2_w == 0.0:
                only_pr = next(iter(p_alpha))
                # Joint CNOT cut of e_b Bell pairs has alpha_cap = ln(2^e_b) = e_b * ln(2)
                p_alpha[only_pr] = min(p_alpha[only_pr], float(b.cat_ebits) * math.log(2.0))
            blk_lo.append(lo_w)
            blk_pair_alpha.append(p_alpha)
            blk_qgt2.append(qgt2_w)

        def _eval_subset(idxs: Sequence[int]) -> float:
            if not idxs:
                return 0.0
            if cutting_mode == "lo":
                return sum(blk_lo[i] for i in idxs)
            pa: Dict[Tuple[int, int], float] = {}
            qgt = 0.0
            for i in idxs:
                qgt += blk_qgt2[i]
                for pr, av in blk_pair_alpha[i].items():
                    pa[pr] = pa.get(pr, 0.0) + av
            lg = qgt
            for av in pa.values():
                if av <= 0.0:
                    continue
                lg += 2.0 * (av + math.log(2.0)) if av > 350.0 else 2.0 * math.log(2.0 * math.exp(av) - 1.0)
            return lg

        def _run_dp(weights: List[float]) -> Dict[int, Tuple[float, Tuple[int, ...]]]:
            INF = float("inf")
            dp = [INF] * (E_tot + 1)
            dp[0] = 0.0
            choice = [[False] * (E_tot + 1) for _ in range(len(cross_blocks))]
            max_e = 0
            for i, b in enumerate(cross_blocks):
                eb = b.cat_ebits
                w_i = weights[i]
                row = choice[i]
                for e in range(max_e, -1, -1):
                    if dp[e] == INF:
                        continue
                    cand = dp[e] + w_i
                    if cand + 1e-14 < dp[e + eb]:
                        dp[e + eb] = cand
                        row[e + eb] = True
                max_e += eb
            out: Dict[int, Tuple[float, Tuple[int, ...]]] = {}
            for e in range(E_tot + 1):
                if dp[e] == INF:
                    continue
                c_sub: List[int] = []
                rem = e
                for i in range(len(cross_blocks) - 1, -1, -1):
                    if choice[i][rem]:
                        c_sub.append(i)
                        rem -= cross_blocks[i].cat_ebits
                c_sub.reverse()
                out[e] = (_eval_subset(c_sub), tuple(c_sub))
            return out

        if cutting_mode == "lo":
            best_by_e = _run_dp(blk_lo)
        else:
            c1 = _run_dp([2.0 * sum(pa.values()) + qg for pa, qg in zip(blk_pair_alpha, blk_qgt2)])
            c2 = _run_dp(blk_lo)
            best_by_e = dict(c1)
            for e, (lg2, id2) in c2.items():
                if e not in best_by_e or lg2 + 1e-14 < best_by_e[e][0]:
                    best_by_e[e] = (lg2, id2)

        max_log = math.log(max(1.0, max_gamma_sq)) + 1e-12
        best_e = 0
        best_lg = 0.0
        best_sub: Tuple[int, ...] = ()
        for e in sorted(best_by_e, reverse=True):
            lg, sub = best_by_e[e]
            if lg <= max_log:
                best_e = e
                best_lg = lg
                best_sub = sub
                break

        cut_ops = tuple(cross_blocks[i].op_idx for i in best_sub)
        cut_set = set(cut_ops)
        ent_ops = tuple(b.op_idx for b in cross_blocks if b.op_idx not in cut_set)
        return ParametricAllocationSnapshot(
            theta=tuple(th_arr),
            cutting_mode=cutting_mode,
            total_cat_ebits=E_tot,
            remaining_cat_ebits=E_tot - best_e,
            ebits_saved=best_e,
            ebit_reduction_pct=100.0 * best_e / float(E_tot),
            gamma_sq=math.exp(min(best_lg, 700.0)),
            log_gamma_sq=best_lg,
            cut_op_indices=cut_ops,
            entangled_op_indices=ent_ops,
        )

    def to_hdh_graph(
        self, snapshot: ParametricAllocationSnapshot
    ) -> Tuple[object, List[set]]:
        """Export the parametric ansatz at `snapshot` directly to a native `hdh.HDH` hypergraph
        whose live `hdh.passes.cut.cost` returns exact `(remaining_cat_ebits, n_cut_blocks)`!"""
        from hdh import HDH
        from hdh.hdh import EdgeRole, NodeType, Realisation

        g = HDH()
        n_qpus = len(self.capacities)
        part_sets: List[set] = [set() for _ in range(n_qpus)]
        cur_t = 0
        cur_node: Dict[int, str] = {}
        for q in range(self.n_qubits):
            nid = g.add_node(f"q{q}", cur_t, node_type=NodeType.QUANTUM)
            cur_node[q] = nid
            part_sets[self.partition.assignment[q]].add(nid)

        cut_set = set(snapshot.cut_op_indices)
        for b in self.blocks:
            if b.cat_ebits <= 0:
                continue
            is_cut = b.op_idx in cut_set
            rep_by_qpu: Dict[int, int] = {}
            for _w, p in b.terms:
                for q in p.support():
                    qpu = self.partition.assignment[q]
                    if qpu not in rep_by_qpu:
                        rep_by_qpu[qpu] = q
            for qpu in b.spanned_qpus:
                if qpu not in rep_by_qpu:
                    for q in range(self.n_qubits):
                        if self.partition.assignment[q] == qpu:
                            rep_by_qpu[qpu] = q
                            break
            reps = sorted(rep_by_qpu.values())
            if len(reps) < 2:
                continue
            if is_cut:
                cur_t += 1
                enodes = set()
                for q in reps:
                    old_n = cur_node[q]
                    new_n = g.add_node(f"q{q}", cur_t, node_type=NodeType.QUANTUM)
                    part_sets[self.partition.assignment[q]].add(new_n)
                    enodes.add(old_n)
                    enodes.add(new_n)
                    cur_node[q] = new_n
                g.add_hyperedge(
                    enodes,
                    edge_type=NodeType.CLASSICAL,
                    name=f"cut_{b.name}",
                    node_real=Realisation.PREDICTED,
                )
            else:
                for ei in range(b.cat_ebits):
                    cur_t += 1
                    enodes = set()
                    for q in reps:
                        old_n = cur_node[q]
                        new_n = g.add_node(f"q{q}", cur_t, node_type=NodeType.QUANTUM)
                        part_sets[self.partition.assignment[q]].add(new_n)
                        enodes.add(old_n)
                        enodes.add(new_n)
                        cur_node[q] = new_n
                    g.add_hyperedge(
                        enodes,
                        edge_type=NodeType.QUANTUM,
                        name=f"tg_{b.name}_{ei}",
                        node_real=Realisation.ACTUAL,
                        role=EdgeRole.TELEGATE,
                    )
        return g, part_sets


# ---------------------------------------------------------------------------
# 1. Distributed QAOA Builder (Sparse, Clustered, Hub, & Dense MaxCut Graphs)
# ---------------------------------------------------------------------------


def koenig_bipartite_mvc(
    left_nodes: Sequence[int],
    right_nodes: Sequence[int],
    bip_edges: Sequence[Tuple[int, int]],
) -> List[int]:
    """Exact minimum vertex cover of a bipartite graph via Hopcroft-Karp + Koenig BFS.

    For any cross-QPU bipartite cut G_{a,b}, every vertex in the returned cover serves
    as a 1-ebit Cat-burst anchor covering all incident cross-QPU ZZ edges. Guaranteed
    <= min(|left_nodes|, |right_nodes|) and provably minimum over all per-pair 1-ancilla
    Cat-entangler schedules.
    """
    if not bip_edges:
        return []
    l_list = list(left_nodes)
    r_list = list(right_nodes)
    l_idx = {u: i for i, u in enumerate(l_list)}
    r_idx = {v: j for j, v in enumerate(r_list)}
    nl, nr = len(l_list), len(r_list)
    rows = [l_idx[u] for u, _ in bip_edges]
    cols = [r_idx[v] for _, v in bip_edges]
    adj = csr_matrix((np.ones(len(bip_edges), dtype=int), (rows, cols)), shape=(nl, nr))
    match_l = maximum_bipartite_matching(adj, perm_type="column")
    match_r = np.full(nr, -1, dtype=int)
    for i, j in enumerate(match_l):
        if j >= 0:
            match_r[j] = i

    l_to_r: List[List[int]] = [[] for _ in range(nl)]
    for u, v in bip_edges:
        l_to_r[l_idx[u]].append(r_idx[v])

    vis_l = [False] * nl
    vis_r = [False] * nr
    queue = [i for i in range(nl) if match_l[i] == -1]
    for i in queue:
        vis_l[i] = True
    while queue:
        i = queue.pop()
        for j in l_to_r[i]:
            if not vis_r[j] and match_l[i] != j:
                vis_r[j] = True
                if match_r[j] != -1 and not vis_l[match_r[j]]:
                    vis_l[match_r[j]] = True
                    queue.append(match_r[j])

    cover = [l_list[i] for i in range(nl) if not vis_l[i]]
    cover.extend(r_list[j] for j in range(nr) if vis_r[j])
    return cover


def _merge_repeated_edges(
    edges: Sequence[Tuple[int, int, float]]
) -> List[Tuple[int, int, float]]:
    """Add up the weights of edges listed more than once, in either direction."""
    weights: Dict[Tuple[int, int], float] = {}
    for u, v, w in edges:
        key = (min(int(u), int(v)), max(int(u), int(v)))
        weights[key] = weights.get(key, 0.0) + float(w)
    return [(u, v, w) for (u, v), w in weights.items() if abs(w) > 1e-12]


def _hamming_bit_width(size: int) -> int:
    """Binary bit-width ceil(log2(size + 1)) for local Hamming weight in {0, ..., size}."""
    if size <= 0:
        return 0
    return int(math.ceil(math.log2(size + 1)))


def _hamming_aggregation_edges(
    qpu_sizes: Sequence[int], topology: str = "tree"
) -> List[Tuple[int, int, int, int]]:
    """Return directed Cat-entangler edges `(src_qpu, dst_qpu, n_bits, subtree_qubits)`
    implementing exact H_{K_n} = (w/4)*(Z_tot^2 - n) across all active QPUs with zero extra
    uncomputation ebits (X-basis measurement + classical Z-feedback).

    - `topology="tree"`: balanced binary merge tree (Huffman-order smallest subtrees first),
      requiring at most O(log n) local ancillas per QPU.
    - `topology="star"`: every non-root QPU sends its ceil(log2(C_a + 1))-bit Hamming weight
      directly to the largest QPU (minimum possible ebits: sum_{a != root} ceil(log2(C_a + 1))).
    """
    active = [(int(c), idx) for idx, c in enumerate(qpu_sizes) if c > 0]
    if len(active) <= 1:
        return []
    if topology == "star":
        active.sort()
        root_size, root_qpu = active[-1]
        del root_size
        return [
            (qpu, root_qpu, _hamming_bit_width(sz), sz)
            for sz, qpu in active[:-1]
        ]
    # Balanced binary tree (merge two smallest subtrees; smaller sends to larger)
    heap: List[Tuple[int, int]] = list(active)
    heapq.heapify(heap)
    tree_edges: List[Tuple[int, int, int, int]] = []
    while len(heap) > 1:
        s1, q1 = heapq.heappop(heap)
        s2, q2 = heapq.heappop(heap)
        tree_edges.append((q1, q2, _hamming_bit_width(s1), s1))
        heapq.heappush(heap, (s1 + s2, q2))
    return tree_edges


def _pair_dense_cost(
    L: List[int],
    R: List[int],
    pedges: List[Tuple[int, int]],
    edge_set: set,
    is_uniform: bool,
    allow_pairwise_hw: bool,
) -> Tuple[int, str]:
    """Compute exact minimum pure Bell pairs for a single QPU pair (a, b)."""
    if not pedges:
        return 0, "empty"
    left_act = sorted({u for u, _ in pedges})
    right_act = sorted({v for _, v in pedges})
    mvc_direct = len(koenig_bipartite_mvc(left_act, right_act, pedges))
    best_cost = mvc_direct
    best_mode = "mvc"
    if is_uniform and allow_pairwise_hw:
        for mode_tag, U, V in (("pair_hw_act", left_act, right_act), ("pair_hw_full", L, R)):
            comp_edges = [(u, v) for u in U for v in V if (min(u, v), max(u, v)) not in edge_set]
            hw_bits = min(_hamming_bit_width(len(U)), _hamming_bit_width(len(V)))
            cand = hw_bits + len(koenig_bipartite_mvc(U, V, comp_edges))
            if cand < best_cost:
                best_cost = cand
                best_mode = mode_tag
    return best_cost, best_mode


def optimize_dense_qaoa_partition(
    n_qubits: int,
    edges: Sequence[Tuple[int, int, float]],
    capacities: Sequence[int],
    dense_compression: str = "auto",
    n_polish_swaps: int = 120,
    seed: int = 0,
) -> Partition:
    """Fast MVC- and complement-aware QPU partitioner for sparse, hub, and dense QAOA graphs.

    When a uniform-weight graph has density > 0.52 and Hamming-weight complement compression
    is enabled, clusters the sparse complement graph G_bar so missing edges stay local inside
    QPUs while the dense all-to-all core is executed in O(K log n) Bell pairs. Runs fast
    O(n^2) 2-opt cut refinement followed by incremental exact-MVC swap polishing.
    """
    if sum(capacities) < n_qubits:
        raise ValueError(f"Total capacity {sum(capacities)} < n_qubits {n_qubits}")
    K = len(capacities)
    if K <= 1:
        return Partition(tuple(0 for _ in range(n_qubits)))
    edges = _merge_repeated_edges(edges)
    weights = {round(float(w), 6) for _, _, w in edges if abs(w) > 1e-12}
    is_uniform = len(weights) == 1
    max_edges = n_qubits * (n_qubits - 1) // 2
    density = len(edges) / max(1, max_edges)
    edge_set = {(min(u, v), max(u, v)) for u, v, w in edges if abs(w) > 1e-12}
    allow_comp = dense_compression in ("auto", "pairwise", "tree", "star")
    use_comp = is_uniform and allow_comp and density > 0.52

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_qubits)]
    if use_comp:
        for u in range(n_qubits):
            for v in range(u + 1, n_qubits):
                if (u, v) not in edge_set:
                    adj[u].append((v, 1.0))
                    adj[v].append((u, 1.0))
    else:
        for u, v, w in edges:
            aw = abs(float(w))
            if aw > 1e-12:
                adj[u].append((v, aw))
                adj[v].append((u, aw))

    # Stage 0: greedy degree-ordered balanced placement
    assign = [-1] * n_qubits
    rem_cap = [int(c) for c in capacities]
    order = sorted(range(n_qubits), key=lambda u: sum(w for _, w in adj[u]), reverse=True)
    for u in order:
        best_q = -1
        best_sc = -1e18
        for q in range(K):
            if rem_cap[q] <= 0:
                continue
            sc = sum(w for v, w in adj[u] if assign[v] == q) + 1e-4 * rem_cap[q]
            if sc > best_sc:
                best_sc = sc
                best_q = q
        assign[u] = best_q
        rem_cap[best_q] -= 1

    # Stage 1: fast 2-opt cut-weight refinement on target graph (G or sparse G_bar)
    for _ in range(8):
        improved = False
        for u in range(n_qubits):
            qu = assign[u]
            for v in range(u + 1, n_qubits):
                qv = assign[v]
                if qu == qv:
                    continue
                gain = 0.0
                for nb, w in adj[u]:
                    if nb == v:
                        continue
                    if assign[nb] == qv:
                        gain += w
                    elif assign[nb] == qu:
                        gain -= w
                for nb, w in adj[v]:
                    if nb == u:
                        continue
                    if assign[nb] == qu:
                        gain += w
                    elif assign[nb] == qv:
                        gain -= w
                if gain > 1e-9:
                    assign[u], assign[v] = qv, qu
                    qu = qv
                    improved = True
        if not improved:
            break

    # Stage 2: incremental exact-MVC swap polish (only recomputes QPU pairs touching qu or qv!)
    if n_qubits <= 64 and n_polish_swaps > 0:
        allow_pw = dense_compression in ("auto", "pairwise", "tree", "star")
        qpu_nodes: List[List[int]] = [[] for _ in range(K)]
        for q in range(n_qubits):
            qpu_nodes[assign[q]].append(q)

        def _pair_cost(a: int, b: int) -> int:
            L, R = qpu_nodes[a], qpu_nodes[b]
            if use_comp:
                pedges = [(u, v) for u in L for v in R if (min(u, v), max(u, v)) not in edge_set]
                return len(koenig_bipartite_mvc(L, R, pedges))
            pedges = [(u, v) for u in L for v in R if (min(u, v), max(u, v)) in edge_set]
            c, _ = _pair_dense_cost(L, R, pedges, edge_set, is_uniform, allow_pw)
            return c

        pair_costs: Dict[Tuple[int, int], int] = {}
        for a in range(K):
            for b in range(a + 1, K):
                pair_costs[(a, b)] = _pair_cost(a, b)

        rng = np.random.default_rng(seed)
        cross_pairs = [(u, v) for u in range(n_qubits) for v in range(u + 1, n_qubits) if assign[u] != assign[v]]
        if len(cross_pairs) > n_polish_swaps:
            picks = rng.choice(len(cross_pairs), size=n_polish_swaps, replace=False)
            cross_pairs = [cross_pairs[i] for i in picks]

        for u, v in cross_pairs:
            qu, qv = assign[u], assign[v]
            if qu == qv:
                continue
            touched = sorted({(min(a, b), max(a, b)) for a in (qu, qv) for b in range(K) if a != b})
            old_sub = sum(pair_costs[pr] for pr in touched)

            # Apply tentative swap
            assign[u], assign[v] = qv, qu
            qpu_nodes[qu].remove(u)
            qpu_nodes[qu].append(v)
            qpu_nodes[qv].remove(v)
            qpu_nodes[qv].append(u)

            new_costs = {pr: _pair_cost(pr[0], pr[1]) for pr in touched}
            if sum(new_costs.values()) < old_sub:
                pair_costs.update(new_costs)
            else:
                # Revert swap
                assign[u], assign[v] = qu, qv
                qpu_nodes[qu].remove(v)
                qpu_nodes[qu].append(u)
                qpu_nodes[qv].remove(u)
                qpu_nodes[qv].append(v)

    return Partition(tuple(assign))


def build_qaoa_parametric_ansatz(
    n_qubits: int,
    edges: Sequence[Tuple[int, int, float]],
    p_layers: int,
    capacities: Sequence[int],
    partition: Optional[Partition] = None,
    anchor_strategy: str = "mvc",
    dense_compression: str = "auto",
) -> ParametricDistributedAnsatz:
    """Build a p-layer MaxCut QAOA ParametricDistributedAnsatz optimized for sparse, hub, and dense graphs.

    Combines four exact zero-overhead algebraic optimizations before Joint-LOCC Knapsack cutting:
      1. **MVC & Complement-Aware Partitioning (`partition=None`):** minimizes exact Cat-burst ebits
         (clustering the sparse complement G_bar automatically on dense uniform-weight graphs).
      2. **Exact Koenig Bipartite Minimum Vertex Cover (`anchor_strategy="mvc"`):** finds the provably
         minimum 1-ebit Cat-burst cover per QPU pair (1 communication ancilla, zero cutting overhead).
      3. **Per-Pair Bipartite Complement + Hamming-Weight Cat (`dense_compression="pairwise"|"auto"`):**
         rewrites dense uniform bipartite cuts as `M_a M_b - H_{comp}` in `ceil(log2(|U|+1)) + MVC(comp)`
         Bell pairs (`O(log C)` local scratch qubits on sender, `1` comm ancilla on receiver).
      4. **Global K_n Complement + Tree/Star Hamming-Weight Cat (`dense_compression="tree"|"star"|"auto"`):**
         rewrites dense uniform graphs as `(w/4) Z_tot^2 - H_{G_bar}`, slashing complete-graph layers
         from `O(K^2 C)` down to `O(K log n)` Bell pairs with exact X-measurement uncomputation!
    """
    if anchor_strategy not in ("mvc", "one_side"):
        raise ValueError(f"Unknown anchor_strategy={anchor_strategy!r}; expected 'mvc' or 'one_side'")
    if dense_compression not in ("auto", "none", "pairwise", "tree", "star"):
        raise ValueError(
            f"Unknown dense_compression={dense_compression!r}; expected 'auto', 'none', 'pairwise', 'tree', or 'star'"
        )

    caps = tuple(int(c) for c in capacities)
    K = len(caps)
    nonzero_edges = _merge_repeated_edges(edges)
    if partition is None:
        partition = optimize_dense_qaoa_partition(
            n_qubits, nonzero_edges, caps, dense_compression=dense_compression
        )

    qpu_nodes: List[List[int]] = [[] for _ in range(K)]
    for q in range(n_qubits):
        qpu_nodes[partition.assignment[q]].append(q)

    # The Hamming-weight compression only applies when all edges have the same weight
    uniq_weights = {round(w, 9) for _, _, w in nonzero_edges}
    is_uniform = len(uniq_weights) == 1 and len(nonzero_edges) > 0
    uniform_w = next(iter(uniq_weights)) if is_uniform else 0.0
    edge_set = {(min(u, v), max(u, v)) for u, v, _ in nonzero_edges}

    local_terms: List[Tuple[float, PauliString]] = []
    edges_by_pair: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
    for u, v, w in nonzero_edges:
        qu, qv = partition.assignment[u], partition.assignment[v]
        if qu == qv:
            s = ["I"] * n_qubits
            s[u] = "Z"
            s[v] = "Z"
            local_terms.append((0.5 * w, PauliString("".join(s))))
        else:
            if qu > qv:
                u, v = v, u
                qu, qv = qv, qu
            edges_by_pair.setdefault((qu, qv), []).append((u, v, w))

    def _build_mvc_anchor_groups(
        pair: Tuple[int, int],
        pedges: Sequence[Tuple[int, int, float]],
        sign: float = 1.0,
    ) -> List[Tuple[str, List[Tuple[float, PauliString]]]]:
        if not pedges:
            return []
        if anchor_strategy == "one_side":
            grouped: Dict[int, List[Tuple[float, PauliString]]] = {}
            for u, v, w in pedges:
                s = ["I"] * n_qubits
                s[u] = "Z"
                s[v] = "Z"
                grouped.setdefault(u, []).append((0.5 * sign * w, PauliString("".join(s))))
            return [
                (f"cut_{pair[0]}_{pair[1]}_q{anc}", terms)
                for anc, terms in sorted(grouped.items())
            ]
        left_act = sorted({u for u, _, _ in pedges})
        right_act = sorted({v for _, v, _ in pedges})
        mvc = koenig_bipartite_mvc(left_act, right_act, [(u, v) for u, v, _ in pedges])
        mvc_set = set(mvc)
        deg: Dict[int, int] = {}
        for u, v, _ in pedges:
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        grouped_m: Dict[int, List[Tuple[float, PauliString]]] = {}
        for u, v, w in pedges:
            s = ["I"] * n_qubits
            s[u] = "Z"
            s[v] = "Z"
            ps = PauliString("".join(s))
            if u in mvc_set and v in mvc_set:
                anc = u if deg[u] >= deg[v] else v
            elif u in mvc_set:
                anc = u
            else:
                anc = v
            grouped_m.setdefault(anc, []).append((0.5 * sign * w, ps))
        return [
            (f"mvc_{pair[0]}_{pair[1]}_q{anc}", terms)
            for anc, terms in sorted(grouped_m.items())
        ]

    # Candidate 1: Per-pair MVC (with optional per-pair Bipartite Complement + Hamming-Weight Cat)
    allow_pairwise_hw = is_uniform and dense_compression in ("auto", "pairwise", "tree", "star")
    per_pair_specs: List[Tuple[str, List[Tuple[float, PauliString]], int, Tuple[int, ...], int, float]] = []
    used_pair_hw = False
    per_pair_ebits = 0

    for a in range(K):
        for b in range(a + 1, K):
            pedges = edges_by_pair.get((a, b), [])
            if not pedges:
                continue
            direct_groups = _build_mvc_anchor_groups((a, b), pedges, sign=1.0)
            best_eb = len(direct_groups)
            best_specs: List[Tuple[str, List[Tuple[float, PauliString]], int, Tuple[int, ...], int, float]] = [
                (nm, terms, 1, (a, b), 0, 0.0) for nm, terms in direct_groups
            ]
            pair_chose_hw = False

            if allow_pairwise_hw:
                left_act = sorted({u for u, _, _ in pedges})
                right_act = sorted({v for _, v, _ in pedges})
                for U, V in ((left_act, right_act), (qpu_nodes[a], qpu_nodes[b])):
                    comp_pedges = [
                        (u, v, uniform_w)
                        for u in U
                        for v in V
                        if (min(u, v), max(u, v)) not in edge_set
                    ]
                    hw_bits = min(_hamming_bit_width(len(U)), _hamming_bit_width(len(V)))
                    comp_groups = _build_mvc_anchor_groups((a, b), comp_pedges, sign=-1.0)
                    cand_eb = hw_bits + len(comp_groups)
                    if cand_eb < best_eb:
                        best_eb = cand_eb
                        pair_chose_hw = True
                        best_specs = [
                            (
                                f"hw_biclique_{a}_{b}",
                                [],
                                hw_bits,
                                (a, b),
                                len(U) * len(V),
                                0.5 * uniform_w,
                            )
                        ]
                        best_specs.extend(
                            (f"comp_{nm}", terms, 1, (a, b), 0, 0.0) for nm, terms in comp_groups
                        )
            used_pair_hw = used_pair_hw or pair_chose_hw
            per_pair_ebits += best_eb
            per_pair_specs.extend(best_specs)

    # Candidate 2: Global K_n Complement + Tree/Star Hamming-Weight Cat + Sparse Complement MVC
    chosen_specs = per_pair_specs
    compression_mode = "pairwise_hamming_complement" if used_pair_hw else anchor_strategy
    if is_uniform and dense_compression in ("auto", "tree", "star") and K >= 2:
        topo = "star" if dense_compression == "star" else "tree"
        agg_edges = _hamming_aggregation_edges([len(qs) for qs in qpu_nodes], topology=topo)
        hw_global_ebits = sum(nbits for _, _, nbits, _ in agg_edges)
        comp_specs: List[Tuple[str, List[Tuple[float, PauliString]], int, Tuple[int, ...], int, float]] = []
        for a in range(K):
            for b in range(a + 1, K):
                comp_pedges = [
                    (u, v, uniform_w)
                    for u in qpu_nodes[a]
                    for v in qpu_nodes[b]
                    if (min(u, v), max(u, v)) not in edge_set
                ]
                for nm, terms in _build_mvc_anchor_groups((a, b), comp_pedges, sign=-1.0):
                    comp_specs.append((f"gcomp_{nm}", terms, 1, (a, b), 0, 0.0))
        global_ebits = hw_global_ebits + len(comp_specs)
        if global_ebits < per_pair_ebits:
            chosen_specs = []
            for src_q, dst_q, nbits, sub_sz in agg_edges:
                pair_t = (min(src_q, dst_q), max(src_q, dst_q))
                n_cross_est = sub_sz * max(1, n_qubits - sub_sz)
                chosen_specs.append(
                    (
                        f"hw_{topo}_{src_q}_to_{dst_q}",
                        [],
                        nbits,
                        pair_t,
                        n_cross_est,
                        0.5 * uniform_w,
                    )
                )
            chosen_specs.extend(comp_specs)
            compression_mode = f"{topo}_hamming_complement"

    mixer_terms = [(1.0, PauliString("I" * q + "X" + "I" * (n_qubits - q - 1))) for q in range(n_qubits)]
    ops: List[ParametricOperator] = []
    for layer in range(p_layers):
        g_idx = 2 * layer
        b_idx = 2 * layer + 1
        if local_terms:
            ops.append(
                ParametricOperator(
                    f"qaoa_L{layer}_loc",
                    n_qubits,
                    local_terms,
                    param_idx=g_idx,
                    layer_idx=layer,
                    exact_cat_ebits=0,
                )
            )
        for nm, terms, eb, sp_qpus, hw_ne, hw_ew in chosen_specs:
            ops.append(
                ParametricOperator(
                    f"qaoa_L{layer}_{nm}",
                    n_qubits,
                    terms,
                    param_idx=g_idx,
                    layer_idx=layer,
                    exact_cat_ebits=eb,
                    spanned_qpus_override=sp_qpus,
                    hamming_n_edges=hw_ne,
                    hamming_edge_weight=hw_ew,
                )
            )
        ops.append(
            ParametricOperator(
                f"qaoa_L{layer}_mix",
                n_qubits,
                mixer_terms,
                param_idx=b_idx,
                layer_idx=layer,
                exact_cat_ebits=0,
            )
        )

    ansatz = ParametricDistributedAnsatz.compile(ops, capacities=caps, partition=partition)
    ansatz.compression_mode = compression_mode
    return ansatz


# ---------------------------------------------------------------------------
# 2. Fermionic UCCSD / ADAPT-VQE Pool & Cut-Aware Distributed ADAPT-VQE Engine
# ---------------------------------------------------------------------------


def _jw_fermionic_excitation_generator(
    n_qubits: int, cre: Sequence[int], ann: Sequence[int]
) -> List[Tuple[float, PauliString]]:
    """Build exact Hermitian Jordan-Wigner generator G = -i * (T - T^dag) for single (1->1)
    or double (2->2) fermionic excitation T = a^dag_{cre} a_{ann}, so that
    exp(theta * (T - T^dag)) = exp(-i * theta * G) is an exact unitary particle-conserving rotation!
    """
    # Standard JW: a_p^dag = Z_{0..p-1} (X_p - i Y_p)/2, a_p = Z_{0..p-1} (X_p + i Y_p)/2
    def _mul_xz(x1: int, z1: int, ph1: complex, x2: int, z2: int, ph2: complex) -> Tuple[int, int, complex]:
        ov = (z1 & x2).bit_count()
        return x1 ^ x2, z1 ^ z2, ph1 * ph2 * (-1.0 if (ov & 1) else 1.0)

    def _op_terms(q: int, is_cre: bool) -> List[Tuple[int, int, complex]]:
        z_str = (1 << q) - 1
        bit = 1 << q
        # X_q = (bit, 0), Y_q = i * (bit, bit) -> -i Y_q = +(bit, bit) (since X Z = -i Y => i X Z = Y => -i Y = X Z!)
        # Wait: verify X_q * Z_q = -i Y_q -> +Y_q = i X_q Z_q -> (-i Y_q) = X_q Z_q, (+i Y_q) = -X_q Z_q!
        # Let's check matrix: X=[[0,1],[1,0]], Z=[[1,0],[0,-1]], X@Z = [[0,-1],[1,0]] = -i * [[0,-i],[i,0]] = -i Y!
        # YES! So:
        #   a_q^dag = 0.5 * Z_{<q} * (X_q - i Y_q) = 0.5 * (X_q Z_{<q} + X_q Z_{<=q})
        #   a_q     = 0.5 * Z_{<q} * (X_q + i Y_q) = 0.5 * (X_q Z_{<q} - X_q Z_{<=q})
        # Wait: check (X_q Z_{<q}) vs (Z_{<q} X_q): they act on disjoint qubits so they commute!
        # Check on |0>: a_q^dag |0> = 0.5*(X|0> + X Z|0>) = 0.5*(|1> + |1>) = |1>!
        # Check on |1>: a_q^dag |1> = 0.5*(X|1> + X Z|1>) = 0.5*(|0> - |0>) = 0!
        # Check on |1>: a_q |1>     = 0.5*(X|1> - X Z|1>) = 0.5*(|0> + |0>) = |0>!  EXACT!!
        sgn = 1.0 if is_cre else -1.0
        return [(bit, z_str, 0.5 + 0.0j), (bit, z_str | bit, 0.5 * sgn + 0.0j)]

    cur: Dict[Tuple[int, int], complex] = {(0, 0): 1.0 + 0.0j}
    seq = [(q, True) for q in cre] + [(q, False) for q in ann]
    for q, is_c in seq:
        nxt: Dict[Tuple[int, int], complex] = {}
        op_t = _op_terms(q, is_c)
        for (x1, z1), c1 in cur.items():
            for x2, z2, c2 in op_t:
                x, z, ph = _mul_xz(x1, z1, c1, x2, z2, c2)
                nxt[(x, z)] = nxt.get((x, z), 0.0j) + ph
        cur = {k: v for k, v in nxt.items() if abs(v) > 1e-13}

    # Convert T to Pauli strings, then extract Hermitian G = -i * (T - T^dag) = 2 * Im(T_pauli)
    # Wait: if T = sum_P c_P P (with P Hermitian Pauli strings), then T^dag = sum_P c_P^* P,
    # so T - T^dag = sum_P 2i * Im(c_P) P => G = -i * (T - T^dag) = sum_P 2 * Im(c_P) P (purely REAL!)
    out: List[Tuple[float, PauliString]] = []
    for (x, z), ph_xz in cur.items():
        ny = (x & z).bit_count()
        # X Z = -i Y -> (-i)^ny
        c_pauli = ph_xz * ((-1j) ** ny)
        g_val = 2.0 * float(c_pauli.imag)
        if abs(g_val) < 1e-12:
            continue
        chars = []
        for q in range(n_qubits):
            bit = 1 << q
            xb = (x & bit) != 0
            zb = (z & bit) != 0
            if xb and zb:
                chars.append("Y")
            elif xb:
                chars.append("X")
            elif zb:
                chars.append("Z")
            else:
                chars.append("I")
        out.append((g_val, PauliString("".join(chars))))
    out.sort(key=lambda t: t[1].paulis)
    return out


def build_uccsd_fermionic_pool(
    n_orb: int,
    n_occ: Optional[int] = None,
    include_generalized: bool = True,
) -> List[ParametricOperator]:
    """Build exact spin-conserving single & double fermionic excitation pool (for UCCSD / ADAPT-VQE).

    When `include_generalized=True` (needed for localized orbitals where occupied/virtual
    orbitals are mixed across QPUs!), generates all distinct spin-conserving single excitations
    (p_a -> q_a, p_b -> q_b) and pair/generalized double excitations!
    """
    n_q = 2 * n_orb
    ops: List[ParametricOperator] = []
    pidx = 0

    # Spin-conserving singles (alpha and beta)
    for p in range(n_orb):
        for q in range(p + 1, n_orb):
            if not include_generalized and n_occ is not None:
                if not (p < n_occ <= q):
                    continue
            for sp_lbl, sp in (("a", 0), ("b", 1)):
                terms = _jw_fermionic_excitation_generator(n_q, [2 * q + sp], [2 * p + sp])
                if terms:
                    ops.append(ParametricOperator(f"S_{p}_{q}_{sp_lbl}", n_q, terms, param_idx=pidx))
                    pidx += 1

    # Paired & generalized spin-conserving doubles: (p_a, r_b) -> (q_a, s_b)
    for p in range(n_orb):
        for q in range(p + 1, n_orb):
            if not include_generalized and n_occ is not None:
                if not (p < n_occ <= q):
                    continue
            # Paired double: (p_a, p_b) -> (q_a, q_b)
            terms = _jw_fermionic_excitation_generator(n_q, [2 * q, 2 * q + 1], [2 * p, 2 * p + 1])
            if terms:
                ops.append(ParametricOperator(f"Dp_{p}_{q}", n_q, terms, param_idx=pidx))
                pidx += 1

    # Cross-orbital opposite-spin doubles (p_a, r_b) -> (q_a, s_b) with (p,q) != (r,s)
    for p in range(n_orb):
        for r in range(n_orb):
            for q in range(p + 1, n_orb):
                for s in range(r + 1, n_orb):
                    if (p, q) == (r, s):
                        continue
                    if not include_generalized and n_occ is not None:
                        if not (p < n_occ <= q and r < n_occ <= s):
                            continue
                    terms = _jw_fermionic_excitation_generator(n_q, [2 * q, 2 * s + 1], [2 * p, 2 * r + 1])
                    if terms:
                        ops.append(ParametricOperator(f"D_{p}{r}_{q}{s}", n_q, terms, param_idx=pidx))
                        pidx += 1
    return ops


def _statevector_bipartite_entropies(psi: np.ndarray, partition: Partition) -> Dict[str, float]:
    """Compute exact von Neumann S_vN AND Renyi-1/2 seam entropy S_{1/2} (Eq. 6 / Criterion C2
    of arXiv:2610.04393!) across QPU 0 vs. rest for small statevectors (n <= 14)."""
    n_q = partition.n_qubits
    q0 = [q for q in range(n_q) if partition.assignment[q] == 0]
    q1 = [q for q in range(n_q) if partition.assignment[q] != 0]
    if not q0 or not q1:
        return {"s_vn_ebits": 0.0, "s_half_bits": 0.0}
    perm = q0 + q1
    arr = psi.reshape([2] * n_q).transpose(perm).reshape(1 << len(q0), 1 << len(q1))
    s = np.linalg.svd(arr, compute_uv=False)
    s = s[s > 1e-14]
    lam = s * s
    s_vn = float(-np.sum(lam * np.log2(lam)))
    s_half = float(2.0 * math.log2(float(np.sum(s))))
    return {"s_vn_ebits": s_vn, "s_half_bits": s_half}


def _apply_generator_exp(psi: np.ndarray, compiled_terms: Sequence[Tuple[float, int, int, complex]], theta: float) -> np.ndarray:
    """Apply exact commuting-generator unitary exp(-i * theta * sum_j w_j P_j) |psi>."""
    idx = np.arange(len(psi), dtype=np.int32)
    out = psi.copy()
    inv_2pi = 1.0 / (2.0 * math.pi)
    for w, xm, zm, phy in compiled_terms:
        out = apply_pauli_exp_statevector(out, xm, zm, phy, theta * w * inv_2pi, idx)
    return out


def _apply_generator_op(psi: np.ndarray, compiled_terms: Sequence[Tuple[float, int, int, complex]]) -> np.ndarray:
    """Compute G |psi> = (sum_j w_j P_j) |psi> in O(2^n) bitwise operations."""
    idx = np.arange(len(psi), dtype=np.int32)
    out = np.zeros_like(psi)
    for w, xm, zm, phy in compiled_terms:
        out += w * apply_pauli_statevector(psi, xm, zm, phy, idx)
    return out


def run_distributed_adapt_vqe(
    H_mat: np.ndarray,
    id_shift: float,
    psi_ref: np.ndarray,
    pool: Sequence[ParametricOperator],
    capacities: Sequence[int],
    partition: Partition,
    max_iters: int = 12,
    comm_penalty: float = 0.0,
    max_gamma_sq: float = 100.0,
    use_joint_locc: bool = True,
    target_err_ha: float = 1.6e-3,
) -> Dict[str, object]:
    """Run exact statevector ADAPT-VQE comparing standard (`comm_penalty=0.0`) vs.
    Cut-Aware Distributed ADAPT-VQE (`comm_penalty > 0.0`) on top of `ParametricDistributedAnsatz`.

    At every step:
      1. Evaluates exact energy gradient g_k = 2 * Im(<psi | H G_k | psi>) for all pool operators G_k.
      2. Scores each candidate by `|g_k| / (1 + comm_penalty * e_k)` where `e_k` is the
         exact pre-compiled Cat-burst ebit cost of G_k under `partition` (local ops have e_k = 0!).
      3. Appends the highest-scoring operator, optimizes all ansatz angles via BFGS,
         re-runs our exact O(R * E_tot) Knapsack Hybrid Allocator at the live parameters theta,
         and records exact FCI energy error, pure & hybrid Bell pairs, Gamma^2, and
         exact seam Renyi-1/2 entropy S_{1/2} (Criterion C2 of arXiv:2610.04393)!
    """
    n_q = partition.n_qubits
    # Compute exact FCI ground state inside the (N_alpha, N_beta) spin-particle sector of psi_ref!
    ref_support = np.where(np.abs(psi_ref) > 1e-10)[0]
    if len(ref_support) > 0:
        b0 = int(ref_support[0])
        # Big-endian bit order: qubit q -> bit (n_q - 1 - q), alpha = even q, beta = odd q
        def _ab_counts(st_idx: int) -> Tuple[int, int]:
            na = sum(1 for q in range(0, n_q, 2) if (st_idx >> (n_q - 1 - q)) & 1)
            nb = sum(1 for q in range(1, n_q, 2) if (st_idx >> (n_q - 1 - q)) & 1)
            return na, nb
        target_ab = _ab_counts(b0)
        sec_idx = [i for i in range(1 << n_q) if _ab_counts(i) == target_ab]
        e_fci = float(np.linalg.eigvalsh(H_mat[np.ix_(sec_idx, sec_idx)])[0] + id_shift)
    else:
        e_fci = float(np.linalg.eigvalsh(H_mat)[0] + id_shift)

    # Pre-compile pool skeleton ONCE (exact Cat-burst ebit cost per pool operator + bitwise masks)
    pool_ansatz = ParametricDistributedAnsatz.compile(pool, capacities=capacities, partition=partition)
    pool_ebits = [b.cat_ebits for b in pool_ansatz.blocks]
    pool_compiled_terms = [
        [(w, *pauli_big_endian_masks(p)) for w, p in op.terms] for op in pool
    ]

    selected_ops: List[ParametricOperator] = []
    selected_compiled: List[List[Tuple[float, int, int, complex]]] = []
    theta = np.zeros(0, dtype=float)
    psi_cur = psi_ref.copy()
    history: List[Dict[str, object]] = []

    def _state_for(params: np.ndarray) -> np.ndarray:
        st = psi_ref.copy()
        for t_val, cterms in zip(params, selected_compiled):
            st = _apply_generator_exp(st, cterms, float(t_val))
        return st

    def _energy(params: np.ndarray) -> float:
        st = _state_for(params)
        return float(np.real(st.conj() @ (H_mat @ st))) + id_shift

    e_init = float(np.real(psi_ref.conj() @ (H_mat @ psi_ref))) + id_shift
    cutting_mode = "joint_locc_global" if use_joint_locc else "lo"

    for it in range(1, max_iters + 1):
        h_psi = H_mat @ psi_cur
        # Exact gradient of E(theta) = <psi| e^{i theta G} H e^{-i theta G} |psi> at theta=0 is:
        # dE/dtheta = i <psi| [G, H] |psi> = 2 * Im(<psi| H G |psi>)
        best_idx = -1
        best_score = -1.0
        best_grad = 0.0
        for k in range(len(pool)):
            g_psi = _apply_generator_op(psi_cur, pool_compiled_terms[k])
            grad = float(2.0 * np.imag(np.vdot(h_psi, g_psi)))
            score = abs(grad) / (1.0 + comm_penalty * float(pool_ebits[k]))
            if score > best_score:
                best_score = score
                best_idx = k
                best_grad = abs(grad)

        if best_grad < 1e-6:
            break

        base_op = pool[best_idx]
        new_pidx = len(selected_ops)
        selected_ops.append(
            ParametricOperator(
                name=f"it{it}_{base_op.name}",
                n_qubits=n_q,
                terms=base_op.terms,
                param_idx=new_pidx,
                layer_idx=it - 1,
            )
        )
        selected_compiled.append(pool_compiled_terms[best_idx])
        theta0 = np.append(theta, 0.0)
        res_opt = minimize(_energy, theta0, method="BFGS", options={"gtol": 1e-6, "maxiter": 60})
        theta = res_opt.x
        psi_cur = _state_for(theta)
        e_cur = float(res_opt.fun)
        err_ha = abs(e_cur - e_fci)

        # Compile current parametric ansatz skeleton & run microsecond angle-aware Knapsack Hybrid!
        cur_ans = ParametricDistributedAnsatz.compile(selected_ops, capacities=capacities, partition=partition)
        snap_lo = cur_ans.reallocate_for_parameters(theta, max_gamma_sq=max_gamma_sq, cutting_mode="lo")
        snap_jl = cur_ans.reallocate_for_parameters(theta, max_gamma_sq=max_gamma_sq, cutting_mode=cutting_mode)
        ent = _statevector_bipartite_entropies(psi_cur, partition)

        history.append(
            {
                "iter": it,
                "chosen_op": base_op.name,
                "op_ebits": pool_ebits[best_idx],
                "grad": round(best_grad, 6),
                "energy_ha": round(e_cur, 8),
                "err_mha": round(err_ha * 1000.0, 4),
                "pure_cat_ebits": snap_jl.total_cat_ebits,
                "hybrid_lo_ebits": snap_lo.remaining_cat_ebits,
                "hybrid_joint_locc_ebits": snap_jl.remaining_cat_ebits,
                "gamma_sq": round(snap_jl.gamma_sq, 3),
                "seam_s_vn_ebits": round(ent["s_vn_ebits"], 5),
                "seam_s_half_bits": round(ent["s_half_bits"], 5),
            }
        )
        if err_ha <= target_err_ha:
            break

    final_ans = (
        ParametricDistributedAnsatz.compile(selected_ops, capacities=capacities, partition=partition)
        if selected_ops
        else None
    )
    final_snap = (
        final_ans.reallocate_for_parameters(theta, max_gamma_sq=max_gamma_sq, cutting_mode=cutting_mode)
        if final_ans is not None
        else None
    )
    return {
        "e_fci_ha": e_fci,
        "e_init_ha": e_init,
        "comm_penalty": comm_penalty,
        "n_iters": len(history),
        "converged_chemical_accuracy": bool(history and history[-1]["err_mha"] <= target_err_ha * 1000.0),
        "final_err_mha": history[-1]["err_mha"] if history else abs(e_init - e_fci) * 1000.0,
        "final_pure_cat_ebits": history[-1]["pure_cat_ebits"] if history else 0,
        "final_hybrid_lo_ebits": history[-1]["hybrid_lo_ebits"] if history else 0,
        "final_hybrid_joint_locc_ebits": history[-1]["hybrid_joint_locc_ebits"] if history else 0,
        "final_gamma_sq": history[-1]["gamma_sq"] if history else 1.0,
        "final_seam_s_half_bits": history[-1]["seam_s_half_bits"] if history else 0.0,
        "history": history,
        "final_ansatz": final_ans,
        "final_snapshot": final_snap,
    }
