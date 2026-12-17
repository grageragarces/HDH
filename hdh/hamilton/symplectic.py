"""General k-qubit F2 symplectic simultaneous diagonalization & cut-rank analysis.

Capabilities:
  1. Exact binary symplectic representation of Pauli strings over F2^{2n}.
  2. Exact bipartite F2 cut-rank (Quantum Hamlets / stabilizer entanglement bound)
     for any commuting Pauli clique across a QPU partition.
  3. Locality-first Clifford synthesis U such that U^dagger P_j U is purely diagonal
     (I, Z only) for every P_j in a mutually commuting k-local clique, minimizing
     cross-cut CX gates (ebits) and symbolically verified via Hamilton's Theorem 32!
  4. Automatic greedy maximum-commuting cross-cut clique extraction for Hamilton-DQC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .dyadic import Dyadic
from .pauli import CliffordGate, HamiltonProc, PauliString
from .distributed import Partition


def pauli_to_symplectic(p: PauliString) -> Tuple[np.ndarray, np.ndarray]:
    """Encode PauliString as binary vectors (x, z) in F2^n: I=(0,0), X=(1,0), Z=(0,1), Y=(1,1)."""
    n = p.n_qubits
    x = np.zeros(n, dtype=np.uint8)
    z = np.zeros(n, dtype=np.uint8)
    for i, ch in enumerate(p.paulis):
        if ch in ("X", "Y"):
            x[i] = 1
        if ch in ("Z", "Y"):
            z[i] = 1
    return x, z


def gf2_rank(mat: np.ndarray) -> int:
    """Exact rank of a binary matrix over F2 via Gaussian elimination."""
    if mat.size == 0:
        return 0
    m = (mat.copy() % 2).astype(np.uint8)
    rows, cols = m.shape
    r = 0
    for c in range(cols):
        pivot = None
        for i in range(r, rows):
            if m[i, c]:
                pivot = i
                break
        if pivot is None:
            continue
        if pivot != r:
            m[[r, pivot]] = m[[pivot, r]]
        for i in range(rows):
            if i != r and m[i, c]:
                m[i] ^= m[r]
        r += 1
        if r == rows:
            break
    return r


def symplectic_cut_rank(
    paulis: Sequence[PauliString], part: Partition, qpu_a: int = 0
) -> int:
    """Compute exact bipartite F2 stabilizer cut-rank across (QPU qpu_a | rest).

    For a commuting Pauli set with binary check matrix M = [M_A | M_B] of rank r:
      E(A : B) = rank_F2(M_A) + rank_F2(M_B) - rank_F2(M)
    Notice:
      - Product operators {ZI, IZ}: 1 + 1 - 2 = 0
      - Bell pair {XX, ZZ}: 2 + 2 - 2 = 2 (i.e., 1 ebit = E / 2 for full stabilizer states)
      - 4-qubit GHZ {XXXX, ZZII, IZZI, IIZZ} on (0,1|2,3): 3 + 3 - 4 = 2 (1 ebit)
    Returns cut_rank = rank(M_A) + rank(M_B) - rank(M), and ebit_lower_bound = ceil(cut_rank / 2).
    """
    if not paulis:
        return 0
    n = paulis[0].n_qubits
    rows = []
    for p in paulis:
        x, z = pauli_to_symplectic(p)
        rows.append(np.concatenate([x, z]))
    M = np.vstack(rows)
    cols_a = [q for q in range(n) if part.assignment[q] == qpu_a]
    cols_b = [q for q in range(n) if part.assignment[q] != qpu_a]
    idx_a = cols_a + [n + q for q in cols_a]
    idx_b = cols_b + [n + q for q in cols_b]
    r_all = gf2_rank(M)
    r_a = gf2_rank(M[:, idx_a]) if idx_a else 0
    r_b = gf2_rank(M[:, idx_b]) if idx_b else 0
    return int(r_a + r_b - r_all)


@dataclass
class DiagonalizedClique:
    """Result of simultaneously diagonalizing a mutually commuting Pauli clique."""

    original_terms: List[Tuple[Dyadic, PauliString]]
    # Circuit U such that U * diag * U^\dagger == sum(original_terms)
    # Equivalently, U^\dagger * original * U == diag_terms (purely I/Z!).
    u_circuit: List[CliffordGate]
    diag_terms: List[Tuple[Dyadic, PauliString]]
    u_cross_cut_cnots: int
    diag_cat_ebits: int
    diag_cnot_ebits: int
    total_cat_ebits: int
    total_cnot_ebits: int
    naive_cat_ebits: int
    naive_cnot_ebits: int
    bipartite_cut_rank: int
    verified_equiv: bool


def _apply_gate_to_tableau(
    X: np.ndarray, Z: np.ndarray, g: CliffordGate
) -> None:
    """In-place update of binary symplectic tableau (X, Z) under U P U^dagger."""
    if g.kind == "H":
        q = g.qubits[0]
        tmp = X[:, q].copy()
        X[:, q] = Z[:, q]
        Z[:, q] = tmp
    elif g.kind == "S" or g.kind == "SDG":
        # Both S and S^\dagger map X <-> Y (so z_q ^= x_q) and leave Z unchanged
        q = g.qubits[0]
        Z[:, q] ^= X[:, q]
    elif g.kind == "CX":
        c, t = g.qubits
        # CX(c,t): X_c -> X_c X_t (x_t ^= x_c); Z_t -> Z_c Z_t (z_c ^= z_t)
        X[:, t] ^= X[:, c]
        Z[:, c] ^= Z[:, t]
    elif g.kind == "SWAP":
        a, b = g.qubits
        X[:, [a, b]] = X[:, [b, a]]
        Z[:, [a, b]] = Z[:, [b, a]]
    else:
        raise ValueError(g)


def _find_independent_rows(paulis: Sequence[PauliString]) -> List[int]:
    """Select a maximal F2-linearly-independent subset of commuting Pauli strings."""
    if not paulis:
        return []
    n = paulis[0].n_qubits
    basis: List[np.ndarray] = []
    chosen: List[int] = []
    for idx, p in enumerate(paulis):
        x, z = pauli_to_symplectic(p)
        v = np.concatenate([x, z])
        if not basis:
            if np.any(v):
                basis.append(v)
                chosen.append(idx)
        else:
            cand = np.vstack(basis + [v])
            if gf2_rank(cand) > len(basis):
                basis.append(v)
                chosen.append(idx)
    return chosen


def _diagonal_cat_bursts(
    diag_terms: Sequence[Tuple[Dyadic, PauliString]], part: Partition
) -> Tuple[List[List[int]], List[int]]:
    """Group the cross-cut terms of a diagonal set into Cat-entangler bursts.

    Returns `(bursts, rest)` as indices into `diag_terms`. The terms of one burst span the
    same two QPUs and act identically on one of them, so a single Bell pair serves them all.
    `rest` holds the terms on three or more QPUs. Local and zero terms are in neither.

    The emitter and the cost model both use this grouping, so the Bell pairs a circuit uses
    are the ones that were counted.
    """
    from .distributed import _side_signature

    rem_2q = set()
    rest: List[int] = []
    for idx, (c, p) in enumerate(diag_terms):
        if c.is_zero() or part.is_local_pauli(p):
            continue
        if len(part.spanned_qpus(p)) == 2:
            rem_2q.add(idx)
        else:
            rest.append(idx)

    bursts: List[List[int]] = []
    while rem_2q:
        buckets: Dict[Tuple[int, int, int, str], List[int]] = {}
        for idx in sorted(rem_2q):
            p = diag_terms[idx][1]
            qa, qb = part.spanned_qpus(p)
            # The QPU pair is part of the key: one Bell pair reaches only one other QPU.
            buckets.setdefault((qa, qb, qa, _side_signature(p, part, qa)), []).append(idx)
            buckets.setdefault((qa, qb, qb, _side_signature(p, part, qb)), []).append(idx)
        _, best_idxs = max(buckets.items(), key=lambda kv: (len(kv[1]), -min(kv[1])))
        bursts.append(best_idxs)
        rem_2q.difference_update(best_idxs)
    return bursts, rest


def _batched_diagonal_cat_ebits(
    diag_terms: Sequence[Tuple[Dyadic, PauliString]], part: Partition
) -> int:
    """Minimum Cat-entangler ebits for a purely diagonal (mutually commuting!) set of terms.

    Because all terms are diagonal (I, Z only), they can be freely reordered with ZERO
    Trotter error to maximize anchor-sharing Cat-entangler bursts across 2-QPU cuts!
    """
    bursts, rest = _diagonal_cat_bursts(diag_terms, part)
    return len(bursts) + sum(len(part.spanned_qpus(diag_terms[i][1])) - 1 for i in rest)


def synthesize_diagonalizing_clifford(
    terms: Sequence[Tuple[Dyadic, PauliString]],
    part: Partition,
) -> DiagonalizedClique:
    r"""Synthesize a locality-first Clifford circuit U such that:
        U^dagger (sum_j c_j P_j) U = sum_j c'_j D_j
    where every D_j is purely diagonal (I and Z only), minimizing cross-cut CX gates!

    Algorithm (Locality-First Symplectic Diagonalization):
      1. Extract F2-independent commuting generators of `terms`.
      2. Eliminate the X-block to zero using row operations + Clifford conjugations:
         - First use intra-QPU CX gates to reduce each pivot row's X-support to at most
           one qubit per QPU (0 ebits!).
         - Then use minimal cross-cut CX gates to reduce X-support to a single pivot qubit.
         - Clear Z-diagonal conflicts with local S gates and swap pivot X -> Z with local H.
      3. Since the original rows are F2-combinations of the generators, every P_j in `terms`
         becomes purely diagonal (I, Z) under U_dag = g_{k-1} ... g_0!
      4. Symbolically verify BOTH exact diagonality AND U * diag * U^\dagger ≈ original (Theorem 32).
    """
    if not terms:
        raise ValueError("Empty clique")
    n = terms[0][1].n_qubits
    paulis = [p for _, p in terms]
    # Check pairwise commutation
    for i in range(len(paulis)):
        for j in range(i + 1, len(paulis)):
            if not paulis[i].commutes_with(paulis[j]):
                raise ValueError(f"Non-commuting pair in clique: {paulis[i]}, {paulis[j]}")

    indep_idxs = _find_independent_rows(paulis)
    r = len(indep_idxs)
    X = np.zeros((r, n), dtype=np.uint8)
    Z = np.zeros((r, n), dtype=np.uint8)
    for row_i, p_idx in enumerate(indep_idxs):
        X[row_i], Z[row_i] = pauli_to_symplectic(paulis[p_idx])

    # Gates in u_dag_circuit are applied sequentially: u_dag * P * u_dag^\dagger = D
    u_dag_gates: List[CliffordGate] = []

    def emit(g: CliffordGate) -> None:
        _apply_gate_to_tableau(X, Z, g)
        u_dag_gates.append(g)

    # Standard symplectic diagonalization of a commuting tableau (X | Z) -> (0 | Z'):
    # Track pivot columns we have already diagonalized (X-column becomes 0 after H).
    # At each step:
    #   (a) Perform row-echelon reduction on X over F2 (purely classical basis change of the
    #       generator set — costs 0 gates and preserves the linear span!).
    #   (b) Pick a pivot row with minimal number of spanned QPUs in its X-support.
    #   (c) Compress X-support inside each QPU via local CX(pivot_qpu, other_in_qpu) (0 ebits!).
    #   (d) Compress remaining cross-QPU X-support via cross-cut CX(pivot, other_qpu) (1 ebit each!).
    #   (e) Now row `row_i` has X-weight 1 at column `piv`!
    #       Also eliminate any other rows' X-bit in column `piv` via row XOR (0 gates!).
    #   (f) If Z[row_i, piv] == 1, emit local S(piv) so Z[row_i, piv] becomes 0 (X_piv instead of Y_piv).
    #       WAIT: What if Z[row_i, q] == 1 on OTHER qubits q != piv?
    #       Because all rows commute and row `row_i` has X ONLY at `piv`, for any other row `k`:
    #       0 = X[row_i]·Z[k] + Z[row_i]·X[k] = Z[k, piv] + sum_{q != piv} Z[row_i, q] X[k, q].
    #       Wait: if we apply H(piv) RIGHT NOW, X[row_i, piv] becomes 0, Z[row_i, piv] becomes 1,
    #       AND for any other row k with Z[k, piv] == 1, H(piv) would turn Z[k, piv] into X[k, piv]!
    #       To prevent creating new X entries in column `piv`, we first clear Z[row_i, q] for all
    #       q != piv? No! Better: clear ALL X-rows simultaneously using standard Aaronson-Gottesman
    #       Theorem 1 / Van den Nest / Crawford et al. (2021) CZ-graph diagonalization:
    #         Step 1: Put X into row-echelon form of rank k (row XORs only, 0 gates!).
    #                 Let pivot columns be P = {p_0, ..., p_{k-1}} (k <= r).
    #         Step 2: Use CX gates (locality-first!) to zero out ALL non-pivot columns of X!
    #                 Specifically, for each pivot p_i and each non-pivot col c where X[i, c] == 1:
    #                 emit CX(p_i, c) -> X[:, c] ^= X[:, p_i]. Since X[:, P] = I_k, this ONLY
    #                 touches row i's entry in col c (sets X[i, c] = 0) and NEVER alters X[:, P]!
    #                 Prefer choosing pivot column p_i in the SAME QPU as c whenever possible!
    #         Step 3: Now X[:, P] = I_k and X[:, not P] = 0!
    #                 Because rows 0..k-1 commute, the k x k submatrix Z[0..k-1, P] is SYMMETRIC!
    #                 - For diagonal entries Z[i, p_i] == 1: emit local S(p_i) (0 ebits!).
    #                 - For off-diagonal entries Z[i, p_j] == 1 (i < j): emit CZ(p_i, p_j)
    #                   = H(p_j) CX(p_i, p_j) H(p_j)! Wait: does CZ touch X?
    #                   CZ(a, b): X_a -> X_a Z_b, X_b -> Z_a X_b, Z_a -> Z_a, Z_b -> Z_b!
    #                   So CZ(p_i, p_j) sets Z[i, p_j] ^= 1 AND Z[j, p_i] ^= 1 WITHOUT changing X!
    #                 - Wait: what about Z[i, q] for non-pivot q not in P?
    #                   Since X[0..k-1, q] == 0 and X[k..r-1, :] == 0, applying H(p_i) for all
    #                   p_i in P leaves all rows k..r-1 diagonal ONLY IF Z[k..r-1, P] == 0!
    #                   Check commutation of row m (m >= k, X[m] == 0) with row i (i < k, X[i] = e_{p_i}):
    #                   0 = X[i]·Z[m] + Z[i]·X[m] = Z[m, p_i] + 0 => Z[m, p_i] == 0 AUTOMATICALLY!!
    #                 - Finally, emit local H(p_i) for every p_i in P (0 ebits!) -> X becomes ALL ZERO!!
    #
    # OH!! THAT ALGORITHM IS 100% MATHEMATICALLY GUARANTEED TO DIAGONALIZE *ANY* COMMUTING CLIQUE
    # IN ONE PASS, AND EVERY NON-LOCAL GATE IS ONLY EVER EMITTED IN STEP 2 (NON-PIVOT X ELIMINATION)
    # OR STEP 3 (OFF-DIAGONAL SYMMETRIC Z[i, p_j] CZ GATES)!!

    # --- Step 1: Row-echelon form on X with locality-aware pivot column selection ---
    # Prefer columns that maximize intra-QPU pairings!
    pivot_cols: List[int] = []
    cur_row = 0
    for _ in range(r):
        # Find best (row >= cur_row, col not in pivot_cols) with X[row, col] == 1
        best = None
        for row_i in range(cur_row, r):
            ones = [c for c in range(n) if X[row_i, c] and c not in pivot_cols]
            if not ones:
                continue
            # Prefer rows with smallest QPU span, and within that row a column in the QPU
            # holding the MOST active X-bits of that row (minimizes cross-cut CX in Step 2!)
            qpu_counts: Dict[int, int] = {}
            for c in ones:
                qpu = part.assignment[c]
                qpu_counts[qpu] = qpu_counts.get(qpu, 0) + 1
            best_col = max(ones, key=lambda c: (qpu_counts[part.assignment[c]], -c))
            score = (len(qpu_counts), len(ones), row_i)
            if best is None or score < best[0]:
                best = (score, row_i, best_col)
        if best is None:
            break
        _, piv_row, piv_col = best
        if piv_row != cur_row:
            X[[cur_row, piv_row]] = X[[piv_row, cur_row]]
            Z[[cur_row, piv_row]] = Z[[piv_row, cur_row]]
        # Eliminate column piv_col from ALL other rows (row XOR preserves commuting span!)
        for row_j in range(r):
            if row_j != cur_row and X[row_j, piv_col]:
                X[row_j] ^= X[cur_row]
                Z[row_j] ^= Z[cur_row]
        pivot_cols.append(piv_col)
        cur_row += 1

    k = len(pivot_cols)

    # --- Step 2: Zero out non-pivot X columns using locality-first CX(p_i, c) ---
    # Notice: for each row i < k, X[i, p_i] = 1 and X[i, p_j] = 0 (j != i).
    # First compress intra-QPU non-pivot columns: if row i has non-pivot c1, c2 on the SAME QPU qpu != QPU(p_i),
    # emit local CX(c1, c2) (0 ebits!) before a single cross-cut CX(p_i, c1) (1 ebit!)!
    # Careful: CX(c1, c2) affects ALL rows j where X[j, c1] == 1, so only use local CX(c1, c2)
    # when c1 is in row i's non-pivot set and c2 is in row i's non-pivot set on the same QPU
    # AND no earlier pivot column is touched (neither c1 nor c2 is in pivot_cols!).
    for i in range(k):
        p_i = pivot_cols[i]
        p_qpu = part.assignment[p_i]
        non_piv = [c for c in range(n) if X[i, c] and c not in pivot_cols]
        # Group non-pivot columns by QPU
        by_qpu: Dict[int, List[int]] = {}
        for c in non_piv:
            by_qpu.setdefault(part.assignment[c], []).append(c)
        # Same QPU as pivot: all local CX(p_i, c) (0 ebits!)
        for c in by_qpu.get(p_qpu, []):
            emit(CliffordGate("CX", (p_i, c)))
        # Remote QPUs: compress within each remote QPU ONLY if CX(leader, other) doesn't
        # increase cross-cut count, otherwise emit CX(p_i, c).
        for qpu, cols in sorted(by_qpu.items()):
            if qpu == p_qpu:
                continue
            if len(cols) >= 2:
                leader = cols[0]
                for other in cols[1:]:
                    # Local CX(leader, other): 0 ebits! Clears X[i, other] immediately.
                    emit(CliffordGate("CX", (leader, other)))
                # Now only `leader` remains active in row i on this remote QPU -> 1 cross-cut CX!
                if X[i, leader]:
                    emit(CliffordGate("CX", (p_i, leader)))
            else:
                if X[i, cols[0]]:
                    emit(CliffordGate("CX", (p_i, cols[0])))

    # Re-check: if any local CX(leader, other) in Step 2 flipped a non-pivot bit in an earlier row,
    # clean up remaining non-pivot X entries cleanly with CX(p_i, c) (guaranteed to terminate because
    # X[:, pivot_cols] == I_k was never touched!).
    for i in range(k):
        p_i = pivot_cols[i]
        for c in range(n):
            if c not in pivot_cols and X[i, c]:
                emit(CliffordGate("CX", (p_i, c)))

    assert np.all(X[k:, :] == 0)
    for i in range(k):
        for c in range(n):
            assert X[i, c] == (1 if c == pivot_cols[i] else 0)

    # --- Step 3: Clear symmetric Z[0..k-1, pivot_cols] using local S and CZ (= H CX H) ---
    for i in range(k):
        p_i = pivot_cols[i]
        if Z[i, p_i]:
            emit(CliffordGate("S", (p_i,)))
        for j in range(i + 1, k):
            p_j = pivot_cols[j]
            if Z[i, p_j]:
                # CZ(p_i, p_j) = H(p_j) · CX(p_i, p_j) · H(p_j)
                emit(CliffordGate("H", (p_j,)))
                emit(CliffordGate("CX", (p_i, p_j)))
                emit(CliffordGate("H", (p_j,)))

    # --- Step 4: Local H on every pivot column turns X -> Z, making entire tableau diagonal! ---
    for p_i in pivot_cols:
        emit(CliffordGate("H", (p_i,)))

    assert np.all(X == 0), "Symplectic diagonalization failed to zero X block!"

    # Now u_dag_gates maps every original P_j to a purely diagonal Pauli string D_j!
    # So U = (u_dag_gates)^\dagger satisfies U * D_j * U^\dagger = P_j.
    u_circuit = [g.dagger() for g in reversed(u_dag_gates)]

    proc_orig = HamiltonProc(n, terms)
    proc_diag = proc_orig.conjugate_by_clifford(u_dag_gates).normalize()

    # Exact verification: every term in proc_diag MUST be diagonal (only I and Z)!
    for _, dp in proc_diag.terms:
        assert all(ch in "IZ" for ch in dp.paulis), f"Non-diagonal term remained: {dp}"

    # Symbolic Theorem 32 round-trip verification: U * diag * U^\dagger ≈ orig
    verified = proc_diag.conjugate_by_clifford(u_circuit).equiv(proc_orig)
    assert verified, "Symbolic round-trip verification failed for symplectic clique!"

    u_cross_cnots = part.circuit_ebit_cost(u_circuit)
    diag_cat = _batched_diagonal_cat_ebits(proc_diag.terms, part)
    diag_cnot = sum(part.pauli_gadget_cnot_ebits(p) for _, p in proc_diag.terms)
    naive_cat = sum(part.pauli_gadget_ebits_naive(p) for _, p in terms)
    naive_cnot = sum(part.pauli_gadget_cnot_ebits(p) for _, p in terms)

    # Executing U * exp(-2*pi*i * diag) * U^\dagger costs:
    #   2 * u_cross_cnots (for U and U^\dagger) + batched diagonal ebits (often 0 if diag is local!)
    total_cnot = 2 * u_cross_cnots + diag_cnot
    total_cat = 2 * u_cross_cnots + diag_cat
    cut_rank = symplectic_cut_rank(paulis, part, qpu_a=0)

    return DiagonalizedClique(
        original_terms=list(terms),
        u_circuit=u_circuit,
        diag_terms=list(proc_diag.terms),
        u_cross_cut_cnots=u_cross_cnots,
        diag_cat_ebits=diag_cat,
        diag_cnot_ebits=diag_cnot,
        total_cat_ebits=total_cat,
        total_cnot_ebits=total_cnot,
        naive_cat_ebits=naive_cat,
        naive_cnot_ebits=naive_cnot,
        bipartite_cut_rank=cut_rank,
        verified_equiv=verified,
    )


def find_beneficial_commuting_cliques(
    cross_terms: Sequence[Tuple[Dyadic, PauliString]],
    part: Partition,
) -> Tuple[List[DiagonalizedClique], List[Tuple[Dyadic, PauliString]]]:
    """Greedily extract mutually commuting cross-cut cliques where symplectic simultaneous
    diagonalization strictly reduces ebit cost (either CNOT-ebits or Cat-ebits) with ZERO
    internal Trotter error!

    Handles BOTH:
      - 2-qubit Heisenberg bonds {XX, YY, ZZ} (6 -> 3 CNOTs / 2 Bell ebits)
      - 4-local chemistry cliques like H2's {XXYY, YYXX, XYYX, YXXY} (8 -> 2 CNOTs!! 75% savings!)
      - General k-local commuting cliques across arbitrary QPU cuts!
    """
    remaining = list(range(len(cross_terms)))
    cliques: List[DiagonalizedClique] = []
    used = set()

    # Sort indices by descending Pauli weight so large k-local chemistry cliques (like XXYY)
    # are grouped first; cap candidate pool on huge (>120-term) dense molecules for O(1s) compile!
    ordered = sorted(remaining, key=lambda i: (-cross_terms[i][1].weight(), str(cross_terms[i][1])))
    if len(ordered) > 120:
        ordered = ordered[:120]

    for seed_i in ordered:
        if seed_i in used:
            continue
        # Grow a maximal commuting clique sharing overlapping QPU/qubit support with seed
        seed_p = cross_terms[seed_i][1]
        seed_qpus = set(part.spanned_qpus(seed_p))
        clique_idxs = [seed_i]
        for cand_i in ordered:
            if len(clique_idxs) >= 16:
                break
            if cand_i in used or cand_i == seed_i:
                continue
            cand_p = cross_terms[cand_i][1]
            # Restrict to cliques spanning the same QPU subset (so U stays localized to those QPUs)
            if set(part.spanned_qpus(cand_p)) != seed_qpus:
                continue
            if all(cand_p.commutes_with(cross_terms[m][1]) for m in clique_idxs):
                clique_idxs.append(cand_i)

        if len(clique_idxs) < 2:
            continue

        # Also check if pure-diagonal subset should be separated (diagonal terms already need no U!)
        non_diag = [i for i in clique_idxs if any(ch in "XY" for ch in cross_terms[i][1].paulis)]
        if not non_diag:
            continue

        # Try both (a) non_diag only, and (b) full clique_idxs, and pick whichever saves more ebits!
        candidates = []
        if len(non_diag) >= 2:
            candidates.append((non_diag, synthesize_diagonalizing_clifford([cross_terms[i] for i in non_diag], part)))
        candidates.append((clique_idxs, synthesize_diagonalizing_clifford([cross_terms[i] for i in clique_idxs], part)))

        # Pick candidate that strictly beats BOTH naive CNOT ebits AND batched Cat-entangler ebits
        # (ensuring symplectic diagonalization is monotonically non-worsening vs. anchor batching!)
        best_choice = None
        for idxs, diag_res in candidates:
            clique_terms = [cross_terms[i] for i in idxs]
            batched_baseline_cat = _batched_diagonal_cat_ebits(clique_terms, part)
            cnot_saved = diag_res.naive_cnot_ebits - diag_res.total_cnot_ebits
            cat_saved = batched_baseline_cat - diag_res.total_cat_ebits
            if cat_saved > 0 or (cat_saved == 0 and cnot_saved > 0):
                score = (cat_saved, cnot_saved, len(idxs))
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, idxs, diag_res)

        if best_choice is not None:
            _, chosen_idxs, chosen_res = best_choice
            cliques.append(chosen_res)
            used.update(chosen_idxs)

    leftovers = [cross_terms[i] for i in range(len(cross_terms)) if i not in used]
    return cliques, leftovers
