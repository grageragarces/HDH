"""Certified Hybrid Compiler Pipeline for Distributed Hamiltonian Simulation in HDH.

Four-stage certified compilation pipeline:
  Stage 1: Exact Hamilton normal-form reduction & cross-cut cancellation (Theorem 32)
  Stage 2: Strict-capacity k-local HDH hypergraph partitioning
  Stage 3: Bell-basis simultaneous diagonalization + (R1) joint (ebits, symbolic BCH error)
           Pareto scheduling (matrix-free, scales to 64+ qubits)
  Stage 4: Symbolic Lie-bracket [H_loc, H_cut] automatic multi-rate halving (Delta*)
           + End-to-end symbolic equivalence certification + HDH export
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import time
import numpy as np

from .dyadic import Dyadic
from .pauli import HamiltonProc, PauliString, frobenius_distance_up_to_phase
from .distributed import Partition, classify_terms, ebit_cost_schedule, _side_signature
from .bch import (
    coherent_frechet_bch_error,
    coherent_frechet_bch_o2_error,
    pauli_l2_norm,
    select_multirate_delta,
    symbolic_bch_first_order_error_op,
    symbolic_bch_trotter_error,
)
from .hypergraph import HamiltonHDH, partition_hamilton_hdh
from .symplectic import DiagonalizedClique, find_beneficial_commuting_cliques


@dataclass
class CompiledBlock:
    """An atomic scheduled block in the compiled distributed Hamilton program."""

    kind: str  # "local", "bell_merged", "symplectic_clique", "cat_burst", "multi_qpu"
    terms: List[Tuple[Dyadic, PauliString]]
    cat_ebits: int
    cnot_ebits: int
    bipartite_cut_rank: int = 0


@dataclass
class CompiledPlan:
    """Output of the HamiltonDQCCompiler with formal certification and cost metrics."""

    original_terms: int
    normalized_terms: int
    partition: Partition
    capacities: Tuple[int, ...]
    blocks: List[CompiledBlock]
    scheduled_proc: HamiltonProc
    h_loc: HamiltonProc
    h_cut: HamiltonProc
    # Cost & accuracy metrics (all computed matrix-free!)
    cat_ebits_per_step: int
    cnot_ebits_per_step: int
    bell_merged_bonds: int
    symplectic_cliques: int
    cat_bursts: int
    total_bipartite_cut_rank: int
    bch_norm_error_m0: float
    frechet_bch_error_m0: float
    # Multi-rate halving recommendation from symbolic [H_loc, H_cut]
    multirate_o1: Dict[str, object]
    multirate_o2: Dict[str, object]
    # Formal certification via Hamilton's complete equational theory (Theorem 32)
    certified_equiv: bool
    compile_time_ms: float
    hdh_export: Dict[str, object]


def _extract_compressed_blocks(
    proc: HamiltonProc, part: Partition, enable_symplectic_cliques: bool = True
) -> Tuple[List[CompiledBlock], int, int, int]:
    """Group cross-cut terms into:
      1. Bell-merged 2-qubit Heisenberg bonds (XX+YY or XX+YY+ZZ on the same cross-cut pair)
         -> 0 internal Trotter error, 50% fewer CNOT-ebits, 0% symmetry leak!
      2. General k-qubit F2 symplectic commuting cliques (e.g. H2's 8-term cross-cut clique
         including 4-local XXYY/YYXX/XYYX/YXXY!) -> 0 internal Trotter error + reduced Cat/CNOT ebits!
      3. Anchor-sharing Cat-entangler bursts on remaining 2-QPU pairs (1 ebit per burst!)
      4. Remaining multi-QPU (k >= 3) hyperedge terms ((k - 1) Cat-ebits each)
    and keep local terms grouped per bond/support for clean BCH ordering.
    """
    local_terms: List[Tuple[Dyadic, PauliString]] = []
    cross_terms: List[Tuple[Dyadic, PauliString]] = []
    for c, p in proc.terms:
        if c.is_zero():
            continue
        if part.is_local_pauli(p):
            local_terms.append((c, p))
        else:
            cross_terms.append((c, p))

    blocks: List[CompiledBlock] = []
    used = [False] * len(cross_terms)
    bell_merged_count = 0
    symplectic_count = 0
    cat_burst_count = 0

    # 1. Detect 2-qubit Bell-mergeable cross-cut bonds: {XX, YY} or {XX, YY, ZZ} on same edge (a,b)
    by_2q_edge: Dict[Tuple[int, int], List[int]] = {}
    for idx, (_, p) in enumerate(cross_terms):
        supp = p.support()
        if len(supp) == 2 and p.paulis[supp[0]] == p.paulis[supp[1]]:
            by_2q_edge.setdefault((supp[0], supp[1]), []).append(idx)

    for edge, idxs in sorted(by_2q_edge.items()):
        pchars = {cross_terms[i][1].paulis[edge[0]]: i for i in idxs}
        if "X" in pchars and "Y" in pchars:
            chosen = [pchars["X"], pchars["Y"]]
            if "Z" in pchars:
                chosen.append(pchars["Z"])
            for i in chosen:
                used[i] = True
            b_terms = [cross_terms[i] for i in chosen]
            # Exact KAK / Vidal-Dawson Bell-diagonalization cost:
            #   {XX, YY}: 2 TeleGate CNOTs (2 ebits, diagonal {Z_a, Z_b} purely local!)
            #   {XX, YY, ZZ}: 3 TeleGate CNOTs (3 ebits: 1 CX for U, 1 for -Z_a Z_b, 1 CX for U^dag)
            cnot_eb = 2 if len(chosen) == 2 else 3
            cat_eb = 2 if len(chosen) == 2 else 3
            blocks.append(
                CompiledBlock(
                    kind="bell_merged",
                    terms=b_terms,
                    cat_ebits=cat_eb,
                    cnot_ebits=cnot_eb,
                    bipartite_cut_rank=2,
                )
            )
            bell_merged_count += 1

    # 2. General k-qubit F2 symplectic simultaneous diagonalization on remaining cross-cut terms
    rem_cross = [cross_terms[i] for i in range(len(cross_terms)) if not used[i]]
    if enable_symplectic_cliques and len(rem_cross) >= 2:
        cliques, rem_cross = find_beneficial_commuting_cliques(rem_cross, part)
        for cl in cliques:
            blocks.append(
                CompiledBlock(
                    kind="symplectic_clique",
                    terms=cl.original_terms,
                    cat_ebits=cl.total_cat_ebits,
                    cnot_ebits=cl.total_cnot_ebits,
                    bipartite_cut_rank=cl.bipartite_cut_rank,
                )
            )
            symplectic_count += 1

    # 3. Greedy maximum-cardinality anchor-sharing Cat-entangler bursts on remaining 2-QPU terms
    cross_terms = rem_cross
    used = [False] * len(cross_terms)
    rem_2q = [
        i
        for i, (_, p) in enumerate(cross_terms)
        if not used[i] and len(part.spanned_qpus(p)) == 2
    ]
    rem_set = set(rem_2q)
    while rem_set:
        buckets: Dict[Tuple[int, int, int, str], List[int]] = {}
        for i in rem_set:
            p = cross_terms[i][1]
            qa, qb = part.spanned_qpus(p)
            sa = _side_signature(p, part, qa)
            sb = _side_signature(p, part, qb)
            buckets.setdefault((qa, qb, qa, sa), []).append(i)
            buckets.setdefault((qa, qb, qb, sb), []).append(i)
        best_key, best_idxs = max(
            buckets.items(),
            key=lambda kv: (len(kv[1]), -min(kv[1])),
        )
        b_terms = [cross_terms[i] for i in sorted(best_idxs)]
        for i in best_idxs:
            used[i] = True
            rem_set.remove(i)
        blocks.append(
            CompiledBlock(
                kind="cat_burst",
                terms=b_terms,
                cat_ebits=1,
                cnot_ebits=2,
                bipartite_cut_rank=1,
            )
        )
        cat_burst_count += 1

    # 4. Remaining k >= 3 QPU hyperedge terms
    for idx, (c, p) in enumerate(cross_terms):
        if used[idx]:
            continue
        k = len(part.spanned_qpus(p))
        blocks.append(
            CompiledBlock(
                kind="multi_qpu",
                terms=[(c, p)],
                cat_ebits=k - 1,
                cnot_ebits=2 * (k - 1),
                bipartite_cut_rank=k - 1,
            )
        )

    # 5. Group local terms by bond/support (preserving Owicki-Gries invariants like XX+YY!)
    local_by_supp: Dict[Tuple[int, ...], List[Tuple[Dyadic, PauliString]]] = {}
    for c, p in local_terms:
        local_by_supp.setdefault(p.support(), []).append((c, p))
    for supp in sorted(local_by_supp.keys()):
        blocks.append(
            CompiledBlock(
                kind="local",
                terms=local_by_supp[supp],
                cat_ebits=0,
                cnot_ebits=0,
                bipartite_cut_rank=0,
            )
        )

    return blocks, bell_merged_count, symplectic_count, cat_burst_count


def _block_bch_score(
    n_qubits: int, blocks: Sequence[CompiledBlock]
) -> float:
    """Fast matrix-free first-order BCH normalized Frobenius error for a block sequence."""
    flat: List[Tuple[Dyadic, PauliString]] = []
    for b in blocks:
        flat.extend(b.terms)
    return symbolic_bch_trotter_error(HamiltonProc(n_qubits, flat), level=0)


def _optimize_block_order_bch(
    n_qubits: int,
    blocks: List[CompiledBlock],
    norm_proc: HamiltonProc,
    use_frechet: bool = True,
    max_rounds: int = 4,
    n_restarts: int = 8,
    seed: int = 7,
) -> List[CompiledBlock]:
    """(R1)-certified block-level Pareto schedule optimizer minimizing Coherent X-Mask
    Frechet BCH error (or raw BCH when no diagonal Z-terms exist) while KEEPING EVERY
    EBIT-OPTIMAL BLOCK INTACT (zero increase in Cat/Bell/symplectic ebits!).

    Precomputes per-Pauli Frechet-weighted bitstring vectors once before local search so
    every permutation evaluation uses only sparse scalar/vector additions (milliseconds
    even on 14q H2O / 64q spin chains!).
    """
    import math

    if len(blocks) <= 1:
        return list(blocks)

    B = len(blocks)
    # Fast path for very dense Hamiltonians (e.g., 500-1000 term molecules with B > 45 blocks):
    # evaluate structured (R1) permutations directly with coherent_frechet_bch_error in O(1) passes
    # rather than building an O(B^2) dense pairwise commutator table!
    if B > 45:
        cross_ids = [i for i, b in enumerate(blocks) if b.kind != "local"]
        local_ids = [i for i, b in enumerate(blocks) if b.kind == "local"]
        interleaved: List[int] = []
        ci = li = 0
        while ci < len(cross_ids) or li < len(local_ids):
            if li < len(local_ids):
                interleaved.append(local_ids[li])
                li += 1
            if ci < len(cross_ids):
                interleaved.append(cross_ids[ci])
                ci += 1
        norm_sorted = sorted(
            range(B),
            key=lambda i: -sum(abs(c.to_float()) for c, _ in blocks[i].terms),
        )
        cands = [
            list(range(B)),
            cross_ids + local_ids,
            local_ids + cross_ids,
            interleaved,
            norm_sorted,
        ]
        best_perm = cands[0]
        best_sc = float("inf")
        for perm in cands:
            flat = [t for idx in perm for t in blocks[idx].terms]
            p_cand = HamiltonProc(n_qubits, flat)
            sc = (
                coherent_frechet_bch_error(p_cand, level=0, n_samples=64)
                if use_frechet
                else symbolic_bch_trotter_error(p_cand, level=0)
            )
            if sc < best_sc:
                best_sc = sc
                best_perm = perm
        return [blocks[i] for i in best_perm]
    # Precompute internal block BCH commutators (invariant to block order)
    internal_acc: Dict[PauliString, Dyadic] = {}
    for b in blocks:
        b_map = symbolic_bch_first_order_error_op(HamiltonProc(n_qubits, b.terms))
        for p, c in b_map.items():
            internal_acc[p] = internal_acc.get(p, Dyadic(0)) + c

    # Precompute sparse pairwise block commutators C[i][j] = -i [H_bi, H_bj]
    pair_comm: Dict[Tuple[int, int], Dict[PauliString, float]] = {}
    all_comm_paulis: set[PauliString] = set(p for p, c in internal_acc.items() if not c.is_zero())
    block_procs = [HamiltonProc(n_qubits, b.terms) for b in blocks]
    for i in range(B):
        for j in range(i + 1, B):
            br = block_procs[i].bracket(block_procs[j]).normal_form_dict()
            if br:
                fmap = {p: c.to_float() for p, c in br.items()}
                pair_comm[(i, j)] = fmap
                pair_comm[(j, i)] = {p: -v for p, v in fmap.items()}
                all_comm_paulis.update(fmap.keys())

    if not all_comm_paulis:
        return list(blocks)

    internal_float = {p: c.to_float() for p, c in internal_acc.items() if not c.is_zero()}

    # Precompute Coherent X-Mask Frechet basis vectors for every Pauli appearing in any commutator!
    nf = norm_proc.normal_form_dict()
    diag_terms = [
        (p, c.to_float())
        for p, c in nf.items()
        if all(ch in "IZ" for ch in p.paulis) and any(ch == "Z" for ch in p.paulis)
    ]

    pauli_xmask: Dict[PauliString, Tuple[int, ...]] = {}
    pauli_fvec: Dict[PauliString, np.ndarray] = {}
    active_frechet = use_frechet and len(diag_terms) > 0

    if active_frechet:
        # Exact bitstrings for n <= 8; deterministic Monte Carlo sample (S=128) for n > 8
        if n_qubits <= 8:
            xs = ((np.arange(1 << n_qubits)[:, None] >> np.arange(n_qubits - 1, -1, -1)) & 1).astype(np.int8)
        else:
            xs = np.random.default_rng(42).integers(0, 2, size=(128, n_qubits), dtype=np.int8)

        zmasks = np.array(
            [[1 if ch == "Z" else 0 for ch in zp.paulis] for zp, _ in diag_terms],
            dtype=np.int8,
        )
        alphas = np.array([a for _, a in diag_terms], dtype=np.float64)
        par_x = (xs @ zmasks.T) & 1

        sinc_by_mask: Dict[Tuple[int, ...], np.ndarray] = {}
        for p in all_comm_paulis:
            xm_tuple = tuple(1 if ch in "XY" else 0 for ch in p.paulis)
            pauli_xmask[p] = xm_tuple
            if xm_tuple not in sinc_by_mask:
                xm = np.array(xm_tuple, dtype=np.int8)
                d_flip = (zmasks @ xm) & 1
                anti_idx = np.nonzero(d_flip)[0]
                if len(anti_idx) == 0:
                    sinc_by_mask[xm_tuple] = np.ones(len(xs), dtype=np.float64)
                else:
                    dE = -2.0 * ((1.0 - 2.0 * par_x[:, anti_idx]) @ alphas[anti_idx])
                    sinc_by_mask[xm_tuple] = np.sinc(dE)
            zy_mask = np.array([1 if ch in "ZY" else 0 for ch in p.paulis], dtype=np.int8)
            n_y = sum(1 for ch in p.paulis if ch == "Y")
            sp = (xs @ zy_mask) & 1
            # Pre-multiply by sinc(dE) so coherent norm is just mean(|sum beta_P * fvec_P|^2)!
            pauli_fvec[p] = sinc_by_mask[xm_tuple] * (1j**n_y) * (1.0 - 2.0 * sp)

        inv_s = 1.0 / float(len(xs))

    def eval_perm(perm: Sequence[int]) -> float:
        acc = dict(internal_float)
        for idx_a in range(B):
            ba = perm[idx_a]
            for idx_b in range(idx_a + 1, B):
                bb = perm[idx_b]
                cm = pair_comm.get((ba, bb))
                if cm is not None:
                    for p, v in cm.items():
                        acc[p] = acc.get(p, 0.0) + v
        if not active_frechet:
            return math.sqrt(sum(v * v for v in acc.values()))
        # Group by X-mask and sum precomputed Frechet amplitude vectors!
        mask_amps: Dict[Tuple[int, ...], np.ndarray] = {}
        for p, v in acc.items():
            if abs(v) < 1e-15:
                continue
            xm = pauli_xmask[p]
            vec = v * pauli_fvec[p]
            if xm in mask_amps:
                mask_amps[xm] = mask_amps[xm] + vec
            else:
                mask_amps[xm] = vec
        total_sq = 0.0
        for amp in mask_amps.values():
            total_sq += float(np.vdot(amp, amp).real) * inv_s
        return math.sqrt(total_sq)

    cross_ids = [i for i, b in enumerate(blocks) if b.kind != "local"]
    local_ids = [i for i, b in enumerate(blocks) if b.kind == "local"]
    interleaved: List[int] = []
    ci, li = 0, 0
    while ci < len(cross_ids) or li < len(local_ids):
        if li < len(local_ids):
            interleaved.append(local_ids[li])
            li += 1
        if ci < len(cross_ids):
            interleaved.append(cross_ids[ci])
            ci += 1

    norm_sorted = sorted(
        range(B),
        key=lambda i: -sum(abs(c.to_float()) for c, _ in blocks[i].terms),
    )

    candidates: List[List[int]] = [
        list(range(B)),
        list(reversed(range(B))),
        cross_ids + local_ids,
        local_ids + cross_ids,
        interleaved,
        norm_sorted,
    ]
    rng = np.random.default_rng(seed)
    for _ in range(max(0, n_restarts - len(candidates))):
        candidates.append([int(x) for x in rng.permutation(B)])

    best_perm = candidates[0]
    best_score = eval_perm(best_perm)

    scored_inits = sorted(
        [(eval_perm(c), c) for c in candidates], key=lambda x: x[0]
    )
    top_k = min(3, len(scored_inits))
    for init_score, init_perm in scored_inits[:top_k]:
        cur = list(init_perm)
        cur_score = init_score
        for _r in range(max_rounds):
            improved = False
            for i in range(B - 1):
                if (cur[i], cur[i + 1]) not in pair_comm:
                    continue
                cur[i], cur[i + 1] = cur[i + 1], cur[i]
                sc = eval_perm(cur)
                if sc + 1e-12 < cur_score:
                    cur_score = sc
                    improved = True
                else:
                    cur[i], cur[i + 1] = cur[i + 1], cur[i]
            if not improved:
                break
        if cur_score < best_score:
            best_score = cur_score
            best_perm = cur

    return [blocks[i] for i in best_perm]


def _optimize_block_order_bch_o2(
    n_qubits: int,
    blocks: List[CompiledBlock],
    norm_proc: HamiltonProc,
    n_restarts: int = 16,
    max_polish_swaps: int = 24,
    seed: int = 42,
) -> List[CompiledBlock]:
    """(R1)-certified block-ordering optimizer targeting 2nd-order symmetric Strang error
    via the exact O(B) block-level nested-commutator Coherent X-Mask Frechet BCH surrogate.

    Precomputes diagonal-gap Duhamel/Frechet vectors once, then scores structured
    (norm-ascending, norm-descending, diagonal-outer/inner, interleaved, cross/local) and
    randomized candidates followed by adjacent-swap refinement.
    """
    import math

    B = len(blocks)
    if B <= 2 or B > 120:
        return blocks

    # Encode every Pauli as bitwise integer pair (xm, zm) for O(1) commutation & multiplication
    def pauli_to_bits(p: PauliString) -> Tuple[int, int]:
        xm = 0
        zm = 0
        for q, ch in enumerate(p.paulis):
            bit = 1 << (n_qubits - 1 - q)
            if ch == "X":
                xm |= bit
            elif ch == "Z":
                zm |= bit
            elif ch == "Y":
                xm |= bit
                zm |= bit
        return xm, zm

    block_maps: List[Dict[Tuple[int, int], float]] = []
    for blk in blocks:
        m: Dict[Tuple[int, int], float] = {}
        for c, p in blk.terms:
            if not c.is_zero():
                key = pauli_to_bits(p)
                m[key] = m.get(key, 0.0) + c.to_float()
        block_maps.append({k: v for k, v in m.items() if abs(v) > 1e-13})

    nf = norm_proc.normal_form_dict()
    diag_terms = [
        (p, c.to_float())
        for p, c in nf.items()
        if all(ch in "IZ" for ch in p.paulis) and any(ch == "Z" for ch in p.paulis)
    ]
    if diag_terms:
        if n_qubits <= 8:
            xs = ((np.arange(1 << n_qubits)[:, None] >> np.arange(n_qubits - 1, -1, -1)) & 1).astype(np.int8)
        else:
            xs = np.random.default_rng(42).integers(0, 2, size=(128, n_qubits), dtype=np.int8)
        zmasks = np.array(
            [[1 if ch == "Z" else 0 for ch in zp.paulis] for zp, _ in diag_terms],
            dtype=np.int8,
        )
        alphas = np.array([a for _, a in diag_terms], dtype=np.float64)
        par_x = (xs @ zmasks.T) & 1
        inv_s = 1.0 / float(len(xs))
        bit_shifts = np.arange(n_qubits - 1, -1, -1)
    else:
        xs = zmasks = alphas = par_x = bit_shifts = None
        inv_s = 1.0

    fvec_cache: Dict[Tuple[int, int], np.ndarray] = {}
    sinc_cache: Dict[int, np.ndarray] = {}

    def get_fvec(key: Tuple[int, int]) -> np.ndarray:
        vec = fvec_cache.get(key)
        if vec is not None:
            return vec
        xm, zm = key
        sinc_vec = sinc_cache.get(xm)
        if sinc_vec is None:
            xm_arr = ((xm >> bit_shifts) & 1).astype(np.int8)
            anti_idx = np.nonzero((zmasks @ xm_arr) & 1)[0]
            if len(anti_idx) == 0:
                sinc_vec = np.ones(len(xs), dtype=np.float64)
            else:
                dE = -2.0 * ((1.0 - 2.0 * par_x[:, anti_idx]) @ alphas[anti_idx])
                sinc_vec = np.sinc(dE)
            sinc_cache[xm] = sinc_vec
        zy_arr = ((zm >> bit_shifts) & 1).astype(np.int8)
        n_y = (xm & zm).bit_count()
        sp = (xs @ zy_arr) & 1
        vec = sinc_vec * (1j**n_y) * (1.0 - 2.0 * sp)
        fvec_cache[key] = vec
        return vec

    def eval_perm_o2(perm: Sequence[int]) -> float:
        suffix: Dict[Tuple[int, int], float] = dict(block_maps[perm[-1]])
        acc: Dict[Tuple[int, int], float] = {}
        for idx in range(B - 2, -1, -1):
            hj = block_maps[perm[idx]]
            if not hj:
                continue
            cj_map: Dict[Tuple[int, int], float] = {}
            for (xj, zj), cj in hj.items():
                yj = xj & zj
                xoj = xj & ~zj
                zoj = zj & ~xj
                for (xq, zq), cq in suffix.items():
                    if (((xq & zj) ^ (zq & xj)).bit_count() & 1) == 0:
                        continue
                    yq = xq & zq
                    xoq = xq & ~zq
                    zoq = zq & ~xq
                    plus = (xoq & yj) | (yq & zoj) | (zoq & xoj)
                    minus = (yq & xoj) | (zoq & yj) | (xoq & zoj)
                    sign = 1.0 if ((plus.bit_count() - minus.bit_count()) & 3) == 1 else -1.0
                    rk = (xq ^ xj, zq ^ zj)
                    cj_map[rk] = cj_map.get(rk, 0.0) + 2.0 * sign * cq * cj
            if cj_map:
                cj_items = [(xr, zr, cr) for (xr, zr), cr in cj_map.items() if abs(cr) > 1e-13]
                for (xq, zq), cq in suffix.items():
                    yq = xq & zq
                    xoq = xq & ~zq
                    zoq = zq & ~xq
                    for xr, zr, cr in cj_items:
                        if (((xq & zr) ^ (zq & xr)).bit_count() & 1) == 0:
                            continue
                        yr = xr & zr
                        xor = xr & ~zr
                        zor = zr & ~xr
                        plus = (xoq & yr) | (yq & zor) | (zoq & xor)
                        minus = (yq & xor) | (zoq & yr) | (xoq & zor)
                        sign = 1.0 if ((plus.bit_count() - minus.bit_count()) & 3) == 1 else -1.0
                        ok = (xq ^ xr, zq ^ zr)
                        acc[ok] = acc.get(ok, 0.0) + (sign / 6.0) * cq * cr
                for (xj, zj), cj in hj.items():
                    yj = xj & zj
                    xoj = xj & ~zj
                    zoj = zj & ~xj
                    for xr, zr, cr in cj_items:
                        if (((xj & zr) ^ (zj & xr)).bit_count() & 1) == 0:
                            continue
                        yr = xr & zr
                        xor = xr & ~zr
                        zor = zr & ~xr
                        plus = (xoj & yr) | (yj & zor) | (zoj & xor)
                        minus = (yj & xor) | (zoj & yr) | (xoj & zor)
                        sign = 1.0 if ((plus.bit_count() - minus.bit_count()) & 3) == 1 else -1.0
                        ok = (xj ^ xr, zj ^ zr)
                        acc[ok] = acc.get(ok, 0.0) + (sign / 12.0) * cj * cr
            for k_j, cj in hj.items():
                nv = suffix.get(k_j, 0.0) + cj
                if abs(nv) < 1e-13:
                    suffix.pop(k_j, None)
                else:
                    suffix[k_j] = nv

        if not acc:
            return 0.0
        if not diag_terms:
            return math.sqrt(sum(v * v for v in acc.values()))
        mask_amps: Dict[int, np.ndarray] = {}
        for key, v in acc.items():
            if abs(v) < 1e-13:
                continue
            xm = key[0]
            vec = v * get_fvec(key)
            if xm in mask_amps:
                mask_amps[xm] = mask_amps[xm] + vec
            else:
                mask_amps[xm] = vec
        total_sq = 0.0
        for amp in mask_amps.values():
            total_sq += float(np.vdot(amp, amp).real) * inv_s
        return math.sqrt(total_sq)

    cross_ids = [i for i, b in enumerate(blocks) if b.kind != "local"]
    local_ids = [i for i, b in enumerate(blocks) if b.kind == "local"]
    norm_desc = sorted(range(B), key=lambda i: -sum(abs(c.to_float()) for c, _ in blocks[i].terms))
    norm_asc = list(reversed(norm_desc))
    interleaved: List[int] = []
    ci, li = 0, 0
    while ci < len(cross_ids) or li < len(local_ids):
        if li < len(local_ids):
            interleaved.append(local_ids[li])
            li += 1
        if ci < len(cross_ids):
            interleaved.append(cross_ids[ci])
            ci += 1

    diag_ids = [i for i, b in enumerate(blocks) if all(all(ch in "IZ" for ch in p.paulis) for _, p in b.terms)]
    off_ids = [i for i in range(B) if i not in set(diag_ids)]

    candidates: List[List[int]] = [
        list(range(B)),
        list(reversed(range(B))),
        norm_desc,
        norm_asc,
        diag_ids + off_ids,
        off_ids + diag_ids,
        cross_ids + local_ids,
        local_ids + cross_ids,
        interleaved,
    ]
    rng = np.random.default_rng(seed)
    for _ in range(max(0, n_restarts - len(candidates))):
        candidates.append([int(x) for x in rng.permutation(B)])

    scored = sorted([(eval_perm_o2(c), c) for c in candidates], key=lambda x: x[0])
    best_score, best_perm = scored[0][0], list(scored[0][1])

    swaps_checked = 0
    for i in range(B - 1):
        if swaps_checked >= max_polish_swaps:
            break
        swaps_checked += 1
        best_perm[i], best_perm[i + 1] = best_perm[i + 1], best_perm[i]
        sc = eval_perm_o2(best_perm)
        if sc + 1e-12 < best_score:
            best_score = sc
        else:
            best_perm[i], best_perm[i + 1] = best_perm[i + 1], best_perm[i]

    return [blocks[i] for i in best_perm]


def compile_hamilton_dqc(
    proc: HamiltonProc,
    capacities: Sequence[int],
    partition: Partition | None = None,
    optimize_bch: bool = True,
    bch_order: int = 1,
    enable_symplectic_cliques: bool = True,
    max_delta: int = 4,
    seed: int = 42,
) -> CompiledPlan:
    """Run the full certified distributed Hamiltonian compiler pipeline."""
    t0 = time.perf_counter()
    orig_count = len(proc.terms)

    # Stage 1: Exact Hamilton normalization & cross-cut cancellation (Theorem 32)
    norm_proc = proc.normalize()
    norm_count = len(norm_proc.terms)

    # Stage 2: Strict-capacity k-local HDH partitioning (if not pre-specified)
    if partition is None:
        part, _pstats = partition_hamilton_hdh(
            norm_proc, capacities=capacities, mode="weighted_connectivity", seed=seed
        )
    else:
        part = partition

    # Stage 3: Cross-cut Bell-basis + general k-qubit symplectic simultaneous diagonalization
    #          + Cat-entangler burst extraction (globally monotonic in Cat-ebits!)
    blocks_no_symp, bell_ns, symp_ns, burst_ns = _extract_compressed_blocks(
        norm_proc, part, enable_symplectic_cliques=False
    )
    if enable_symplectic_cliques:
        blocks_symp, bell_s, symp_s, burst_s = _extract_compressed_blocks(
            norm_proc, part, enable_symplectic_cliques=True
        )
        cat_ns = sum(b.cat_ebits for b in blocks_no_symp)
        cnot_ns = sum(b.cnot_ebits for b in blocks_no_symp)
        cat_s = sum(b.cat_ebits for b in blocks_symp)
        cnot_s = sum(b.cnot_ebits for b in blocks_symp)
        if (cat_s, cnot_s) <= (cat_ns, cnot_ns):
            blocks, bell_cnt, symp_cnt, burst_cnt = blocks_symp, bell_s, symp_s, burst_s
        else:
            blocks, bell_cnt, symp_cnt, burst_cnt = blocks_no_symp, bell_ns, symp_ns, burst_ns
    else:
        blocks, bell_cnt, symp_cnt, burst_cnt = blocks_no_symp, bell_ns, symp_ns, burst_ns

    # Stage 3b: (R1)-certified joint (ebits, Coherent Frechet BCH error) Pareto ordering
    if optimize_bch:
        if bch_order == 2:
            blocks = _optimize_block_order_bch_o2(
                proc.n_qubits, blocks, norm_proc=norm_proc, seed=seed
            )
        else:
            blocks = _optimize_block_order_bch(
                proc.n_qubits, blocks, norm_proc=norm_proc, use_frechet=True, seed=seed
            )

    flat_terms: List[Tuple[Dyadic, PauliString]] = []
    for b in blocks:
        flat_terms.extend(b.terms)
    scheduled = HamiltonProc(proc.n_qubits, flat_terms)

    cat_ebits = sum(b.cat_ebits for b in blocks)
    cnot_ebits = sum(b.cnot_ebits for b in blocks)
    total_cut_rank = sum(b.bipartite_cut_rank for b in blocks)
    bch_err = symbolic_bch_trotter_error(scheduled, level=0)
    frechet_err = coherent_frechet_bch_error(scheduled, level=0)

    # Stage 4: Symbolic Lie-bracket [H_loc, H_cut] automatic multi-rate halving (Prop. 33)
    h_loc, h_cut = classify_terms(scheduled, part)
    mr_o1 = select_multirate_delta(h_loc, h_cut, order=1, max_delta=max_delta)
    mr_o2 = select_multirate_delta(h_loc, h_cut, order=2, max_delta=max_delta)

    # End-to-end formal certification via Hamilton's symbolic normal form (Theorem 32)
    certified = scheduled.equiv(proc)
    assert certified, "Compiler soundness violation: compiled process not equivalent to input!"

    hdh = HamiltonHDH.from_process(norm_proc)
    hdh_export = hdh.to_hdh_dict(part, capacities, delta_star=int(mr_o2["delta_star"]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return CompiledPlan(
        original_terms=orig_count,
        normalized_terms=norm_count,
        partition=part,
        capacities=tuple(capacities),
        blocks=blocks,
        scheduled_proc=scheduled,
        h_loc=h_loc,
        h_cut=h_cut,
        cat_ebits_per_step=cat_ebits,
        cnot_ebits_per_step=cnot_ebits,
        bell_merged_bonds=bell_cnt,
        symplectic_cliques=symp_cnt,
        cat_bursts=burst_cnt,
        total_bipartite_cut_rank=total_cut_rank,
        bch_norm_error_m0=round(bch_err, 6),
        frechet_bch_error_m0=round(frechet_err, 6),
        multirate_o1=mr_o1,
        multirate_o2=mr_o2,
        certified_equiv=certified,
        compile_time_ms=round(elapsed_ms, 2),
        hdh_export=hdh_export,
    )


def exact_multirate_unitary(
    h_loc: HamiltonProc,
    h_cut: HamiltonProc,
    m_cut: int,
    delta: int,
    order: int = 1,
) -> np.ndarray:
    """Exact matrix evaluation of asymmetric multi-rate halving (m_loc = m_cut + delta, m_cut)
    for ground-truth validation on small-to-medium systems (n <= 10).
    """
    m_loc = m_cut + delta
    reps_cut = 1 << m_cut
    sub_reps = 1 << delta
    if order == 1:
        u_loc = np.linalg.matrix_power(h_loc.trotter_step_unitary(m_loc, order=1), sub_reps)
        u_cut = h_cut.trotter_step_unitary(m_cut, order=1)
        return np.linalg.matrix_power(u_loc @ u_cut, reps_cut)
    if order == 2:
        u_cut_half = h_cut.trotter_step_unitary(m_cut + 1, order=2)
        u_loc = np.linalg.matrix_power(h_loc.trotter_step_unitary(m_loc, order=2), sub_reps)
        return np.linalg.matrix_power(u_cut_half @ u_loc @ u_cut_half, reps_cut)
    raise ValueError(order)
