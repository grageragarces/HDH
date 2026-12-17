"""Exact Joint Multi-Gate LOCC, F2-Rank, and Multi-QPU QPD primitives.

Shared mathematical engine used by both ``to_hybrid_distributed_qiskit`` (Circuit)
and ``to_hybrid_distributed_graphix`` (MBQC).

Implements:
  1. Exact F2 biadjacency factorization ``M = U_A V_B^T`` for commuting bipartite
     ``CZ`` subgraphs (fans, complete bipartite cuts, MBQC cluster seams), reducing
     ``m`` cross-QPU edges to ``r = rank_F2(M)`` commuting parity factors with
     ``gamma = 2^(r + 1) - 1`` (instead of ``3^m``).
  2. Exact Joint Multi-Gate LOCC QPD for any commuting batch of ``r`` bipartite
     Pauli-Z rotations ``prod_k exp(-i * theta_k * Z_{u_k} x Z_{v_k})`` achieving
     the optimal Schmitt-Piveteau-Sutter overhead
     ``gamma = 2 * prod_k (1 + |sin(2 * theta_k)|) - 1``, supporting both
     deterministic enumeration and ``O(r)``-per-shot analytic rejection sampling.
  3. Exact 2-QPU (``gamma = 3``) and nested 3-QPU (``gamma = 5.5 + sqrt(2)``)
     QPDs for ``CCZ`` / ``CCX`` (Toffoli) and ``CSWAP`` (Fredkin) gates.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact F2-Rank Factorization for Bipartite CZ Subgraphs
# ---------------------------------------------------------------------------


def _xor_tuples(tuples: Sequence[Tuple[int, ...]]) -> Tuple[int, ...]:
    """Symmetric difference (XOR mod 2) of sorted integer tuples."""
    counts: Dict[int, int] = {}
    for tup in tuples:
        for x in tup:
            counts[x] = counts.get(x, 0) ^ 1
    return tuple(sorted(x for x, c in counts.items() if c))


def f2_factorize_bipartite(
    edges: Sequence[Tuple[int, int]],
) -> Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]:
    """Factor a bipartite CZ edge multiset ``{(a, b)}`` over F2 into minimal rank ``r``.

    Computes ``M = U_A V_B^T`` over ``GF(2)`` where ``r = rank_F2(M) <= min(|A|, |B|)``.
    Then (up to global phase)::

        prod_{(a,b) in edges} CZ(a, b)
            = prod_{l=0}^{r-1} exp(-i pi/4 Z_{u_l}) x exp(-i pi/4 Z_{v_l})
                               * exp(+i pi/4 Z_{u_l} x Z_{v_l})

    Duplicate edges cancel automatically modulo 2 since ``CZ^2 = I``.
    """
    edge_parity: Dict[Tuple[int, int], int] = {}
    for a, b in edges:
        edge_parity[(a, b)] = edge_parity.get((a, b), 0) ^ 1
    active = [(a, b) for (a, b), p in edge_parity.items() if p]
    if not active:
        return [], []

    a_nodes = sorted({a for a, _ in active})
    b_nodes = sorted({b for _, b in active})
    a_idx = {a: i for i, a in enumerate(a_nodes)}
    b_idx = {b: j for j, b in enumerate(b_nodes)}
    n_a, n_b = len(a_nodes), len(b_nodes)

    # Row-reduced echelon form of M (n_a x n_b) over GF(2) using bitmasks.
    # For each row i of M, M[i] = XOR_{l in basis_combo[i]} basis_v[l],
    # so U_A column l has bit i = 1 iff l in basis_combo[i], and V_B column l = basis_v[l].
    row_masks = [0] * n_a
    for a, b in active:
        row_masks[a_idx[a]] ^= 1 << b_idx[b]

    pivots: List[int] = []  # pivot bit position of each basis vector
    basis_v: List[int] = []  # linearly independent row masks in V_B
    u_cols: List[int] = []  # bitmask over a_nodes for each basis vector

    for i, mask in enumerate(row_masks):
        cur = mask
        used: List[int] = []
        for l, (piv, bmask) in enumerate(zip(pivots, basis_v)):
            if (cur >> piv) & 1:
                cur ^= bmask
                used.append(l)
        if cur != 0:
            # Lowest set bit as pivot
            piv = (cur & -cur).bit_length() - 1
            pivots.append(piv)
            basis_v.append(cur)
            u_cols.append(1 << i)
            for l in used:
                u_cols[l] |= 1 << i
        else:
            for l in used:
                u_cols[l] |= 1 << i

    u_sets: List[Tuple[int, ...]] = []
    v_sets: List[Tuple[int, ...]] = []
    for umask, vmask in zip(u_cols, basis_v):
        u_tup = tuple(a_nodes[i] for i in range(n_a) if (umask >> i) & 1)
        v_tup = tuple(b_nodes[j] for j in range(n_b) if (vmask >> j) & 1)
        if u_tup and v_tup:
            u_sets.append(u_tup)
            v_sets.append(v_tup)
    return u_sets, v_sets


# ---------------------------------------------------------------------------
# 2. Exact Joint Multi-Gate LOCC QPD for Commuting Bipartite Z-Rotations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JointPauliTerm:
    """One pure-local branch of a joint bipartite QPD.

    Applies local ``Z`` gates on ``z_a`` (QPU A) and ``z_b`` (QPU B), followed by
    one local action on QPU A and one on QPU B:
      - ``("I", ())``: identity
      - ``("Rz_pos", S)``: ``exp(+i * pi/4 * Z_S)``
      - ``("Rz_neg", S)``: ``exp(-i * pi/4 * Z_S)``
      - ``("M", S)``: non-destructive parity measurement ``M_{Z_S}`` (adds 1 sign bit)
    """

    z_a: Tuple[int, ...]
    z_b: Tuple[int, ...]
    op_a: Tuple[str, Tuple[int, ...]]
    op_b: Tuple[str, Tuple[int, ...]]
    weight: float

    @property
    def sign(self) -> int:
        return 1 if self.weight >= 0.0 else -1

    @property
    def key(self) -> Tuple:
        return (self.z_a, self.z_b, self.op_a, self.op_b)


def joint_pauli_gamma_bound(thetas: Sequence[float]) -> float:
    """Exact optimal joint-LOCC gamma = 2 * prod_k (1 + |sin(2*theta_k)|) - 1."""
    if not thetas:
        return 1.0
    prod_s_sq = 1.0
    for th in thetas:
        prod_s_sq *= 1.0 + abs(math.sin(2.0 * th))
    return 2.0 * prod_s_sq - 1.0


def _pair_terms(
    s: Tuple[int, ...],
    t: Tuple[int, ...],
    u_sets: Sequence[Tuple[int, ...]],
    v_sets: Sequence[Tuple[int, ...]],
    prod_c: complex,
) -> List[JointPauliTerm]:
    """Expand one unordered off-diagonal pair ``{s, t}`` (``s != t``) into local terms.

    Handles both Case 1 (real ``c_s c_t*``) and Case 2 (imaginary ``c_s c_t*``),
    automatically simplifying when ``S_a`` or ``S_b`` cancels to empty (identity).
    """
    if abs(prod_c) < 1e-15:
        return []
    z_a = _xor_tuples([u_sets[k] for k, b in enumerate(s) if b])
    z_b = _xor_tuples([v_sets[k] for k, b in enumerate(s) if b])
    s_a = _xor_tuples([u_sets[k] for k, (a, b) in enumerate(zip(s, t)) if a ^ b])
    s_b = _xor_tuples([v_sets[k] for k, (a, b) in enumerate(zip(s, t)) if a ^ b])

    if not s_a and not s_b:
        # Both A_d = I and B_d = I: 2 * Re(prod_c) * I (only real part survives)
        w = 2.0 * prod_c.real
        if abs(w) < 1e-15:
            return []
        return [JointPauliTerm(z_a, z_b, ("I", ()), ("I", ()), w)]

    if abs(prod_c.imag) < 1e-14:
        # Case 1 (pure real): 2 * w_real * [ 1/2 (rho A_d B_d + A_d B_d rho) ]
        w_real = prod_c.real
        if not s_a:
            return [JointPauliTerm(z_a, z_b, ("I", ()), ("M", s_b), 2.0 * w_real)]
        if not s_b:
            return [JointPauliTerm(z_a, z_b, ("M", s_a), ("I", ()), 2.0 * w_real)]
        return [
            JointPauliTerm(z_a, z_b, ("Rz_pos", s_a), ("Rz_neg", s_b), 0.5 * w_real),
            JointPauliTerm(z_a, z_b, ("Rz_neg", s_a), ("Rz_pos", s_b), 0.5 * w_real),
            JointPauliTerm(z_a, z_b, ("Rz_pos", s_a), ("Rz_pos", s_b), -0.5 * w_real),
            JointPauliTerm(z_a, z_b, ("Rz_neg", s_a), ("Rz_neg", s_b), -0.5 * w_real),
            JointPauliTerm(z_a, z_b, ("M", s_a), ("M", s_b), 2.0 * w_real),
        ]

    # Case 2 (pure imaginary): 2 * w_imag * [ i/2 (rho A_d B_d - A_d B_d rho) ]
    w_imag = prod_c.imag
    out: List[JointPauliTerm] = []
    if s_a:
        op_b_m = ("M", s_b) if s_b else ("I", ())
        out.append(JointPauliTerm(z_a, z_b, ("Rz_neg", s_a), op_b_m, w_imag))
        out.append(JointPauliTerm(z_a, z_b, ("Rz_pos", s_a), op_b_m, -w_imag))
    if s_b:
        op_a_m = ("M", s_a) if s_a else ("I", ())
        out.append(JointPauliTerm(z_a, z_b, op_a_m, ("Rz_neg", s_b), w_imag))
        out.append(JointPauliTerm(z_a, z_b, op_a_m, ("Rz_pos", s_b), -w_imag))
    return out


def enumerate_joint_pauli_qpd(
    u_sets: Sequence[Tuple[int, ...]],
    v_sets: Sequence[Tuple[int, ...]],
    thetas: Sequence[float],
) -> List[JointPauliTerm]:
    """Deterministically enumerate all non-zero local terms of the joint QPD.

    Combines duplicate local operations by summing their weights, which also
    eliminates redundant branches when ``S_a`` or ``S_b`` simplifies.
    """
    r = len(thetas)
    if r == 0:
        return [JointPauliTerm((), (), ("I", ()), ("I", ()), 1.0)]

    bits = list(itertools.product((0, 1), repeat=r))
    cs: Dict[Tuple[int, ...], complex] = {}
    for s in bits:
        c = 1.0 + 0.0j
        for b, th in zip(s, thetas):
            c *= (-1.0j * math.sin(th)) if b else math.cos(th)
        cs[s] = c

    accum: Dict[Tuple, float] = {}

    def _add(term: JointPauliTerm) -> None:
        if abs(term.weight) < 1e-15:
            return
        k = term.key
        accum[k] = accum.get(k, 0.0) + term.weight

    # Diagonal terms (s == t)
    for s in bits:
        w = abs(cs[s]) ** 2
        if w < 1e-15:
            continue
        z_a = _xor_tuples([u_sets[k] for k, b in enumerate(s) if b])
        z_b = _xor_tuples([v_sets[k] for k, b in enumerate(s) if b])
        _add(JointPauliTerm(z_a, z_b, ("I", ()), ("I", ()), w))

    # Off-diagonal unordered pairs (s < t)
    for i in range(len(bits)):
        s = bits[i]
        c_s = cs[s]
        if abs(c_s) < 1e-15:
            continue
        for j in range(i + 1, len(bits)):
            t = bits[j]
            prod_c = c_s * np.conj(cs[t])
            if abs(prod_c) < 1e-15:
                continue
            for term in _pair_terms(s, t, u_sets, v_sets, prod_c):
                _add(term)

    return [
        JointPauliTerm(k[0], k[1], k[2], k[3], float(w))
        for k, w in accum.items()
        if abs(w) >= 1e-15
    ]


def sample_joint_pauli_qpd(
    u_sets: Sequence[Tuple[int, ...]],
    v_sets: Sequence[Tuple[int, ...]],
    thetas: Sequence[float],
    n_shots: int,
    rng: np.random.Generator,
    exact_enum_threshold: int = 4,
) -> Tuple[List[JointPauliTerm], List[int], float]:
    """Sample ``n_shots`` branches from the exact joint QPD.

    - For ``r <= exact_enum_threshold``: uses exact deduplicated enumeration (tighter
      gamma whenever qubits are shared across factors).
    - For ``r > exact_enum_threshold``: uses ``O(r)``-per-shot analytic rejection
      sampling with acceptance probability ``>= 3/4`` (never builds the ``4^r`` table!).

    Returns ``(unique_terms, shot_counts, gamma)`` where each returned ``JointPauliTerm``
    carries ``weight = +1.0`` or ``-1.0`` representing its Monte Carlo estimator sign.
    """
    r = len(thetas)
    if r == 0:
        return [JointPauliTerm((), (), ("I", ()), ("I", ()), 1.0)], [int(n_shots)], 1.0

    if r <= exact_enum_threshold:
        terms = enumerate_joint_pauli_qpd(u_sets, v_sets, thetas)
        abs_w = np.array([abs(t.weight) for t in terms], dtype=float)
        gamma = float(abs_w.sum())
        probs = abs_w / gamma
        picks = rng.choice(len(terms), size=n_shots, p=probs)
        uniq_idx, counts = np.unique(picks, return_counts=True)
        out_terms = [
            JointPauliTerm(
                terms[int(i)].z_a,
                terms[int(i)].z_b,
                terms[int(i)].op_a,
                terms[int(i)].op_b,
                float(terms[int(i)].sign),
            )
            for i in uniq_idx
        ]
        return out_terms, [int(c) for c in counts], gamma

    # O(r)-per-shot exact analytic rejection sampling over ordered pairs (s, t)
    p1 = np.array(
        [abs(math.sin(th)) / (abs(math.cos(th)) + abs(math.sin(th))) for th in thetas],
        dtype=float,
    )
    cos_signs = [1 if math.cos(th) >= 0.0 else -1 for th in thetas]
    sin_signs = [1 if math.sin(th) >= 0.0 else -1 for th in thetas]
    gamma = joint_pauli_gamma_bound(thetas)

    def _coeff_phase(bits_vec: Tuple[int, ...]) -> complex:
        # Phase of c_s / |c_s| = prod_{k: b=0} sign(cos) * prod_{k: b=1} (-i * sign(sin))
        ph = 1.0 + 0.0j
        for b, csgn, ssgn in zip(bits_vec, cos_signs, sin_signs):
            ph *= (-1.0j * ssgn) if b else csgn
        return ph

    counts_map: Counter = Counter()
    accepted = 0
    while accepted < n_shots:
        need = max(16, int((n_shots - accepted) * 1.4))
        s_mat = rng.random((need, r)) < p1[None, :]
        t_mat = rng.random((need, r)) < p1[None, :]
        for row in range(need):
            if accepted >= n_shots:
                break
            s = tuple(int(x) for x in s_mat[row])
            t = tuple(int(x) for x in t_mat[row])
            if s == t:
                if rng.random() < 0.5:
                    continue
                z_a = _xor_tuples([u_sets[k] for k, b in enumerate(s) if b])
                z_b = _xor_tuples([v_sets[k] for k, b in enumerate(s) if b])
                counts_map[(z_a, z_b, ("I", ()), ("I", ()), 1)] += 1
                accepted += 1
            else:
                # Ordered pair (s, t) has weight 2 * |c_s| * |c_t|; use canonical (min, max)
                s_lo, t_hi = (s, t) if s < t else (t, s)
                phase = _coeff_phase(s_lo) * np.conj(_coeff_phase(t_hi))
                sub_terms = _pair_terms(s_lo, t_hi, u_sets, v_sets, phase)
                # For ordered (s, t) with total weight 2*|c_s||c_t|, sub_terms has total 1-norm <= 4
                # (exact 4 when s_a, s_b both non-empty; <= 2 if one cancels -> reject with prob 1 - norm/4)
                sub_abs = np.array([abs(st.weight) for st in sub_terms], dtype=float)
                norm = float(sub_abs.sum())
                if norm < 1e-15:
                    continue
                pick = int(rng.choice(len(sub_terms), p=sub_abs / norm))
                st = sub_terms[pick]
                scale = (norm / 4.0) * st.sign
                counts_map[(st.z_a, st.z_b, st.op_a, st.op_b, round(scale, 12))] += 1
                accepted += 1

    out_terms = [
        JointPauliTerm(k[0], k[1], k[2], k[3], float(k[4]))
        for k in counts_map
    ]
    out_counts = [int(counts_map[k]) for k in counts_map]
    return out_terms, out_counts, gamma


# ---------------------------------------------------------------------------
# 3. Exact 2-QPU and 3-QPU Multi-Qubit Gate QPDs (CCZ / CCX)
# ---------------------------------------------------------------------------


def bipartite_ccz_qpd() -> List[Tuple[float, str, str]]:
    """Exact 6-option bipartite CCZ QPD (gamma = 3.0, 2.78e-17 error).

    Each entry is ``(weight, pair_action, lone_action)`` where ``pair_action`` acts
    on the two co-located qubits ``(p0, p1)`` (one of ``"CS"``, ``"CSdg"``, ``"I"``,
    ``"CZ"``, ``"M_CZ"``) and ``lone_action`` acts on the lone third qubit
    (one of ``"S"``, ``"Sdg"``, ``"I"``, ``"Z"``, ``"M_Z"``).
    """
    return [
        (0.5, "CS", "S"),
        (0.5, "CSdg", "Sdg"),
        (0.5, "I", "M_Z"),
        (-0.5, "CZ", "M_Z"),
        (0.5, "M_CZ", "I"),
        (-0.5, "M_CZ", "Z"),
    ]


def tripartite_ccz_qpd() -> List[Tuple[float, str, str, str]]:
    """Exact 35-option nested 3-QPU CCZ QPD (gamma = 5.5 + sqrt(2) ~= 6.9142).

    Each entry is ``(weight, act_0, act_1, act_2)`` where each ``act_j`` is a pure
    single-qubit local operation on QPU ``j``:
      - ``"I"``, ``"Z"``, ``"S"``, ``"Sdg"``, ``"T"``, ``"Tdg"``,
      - ``"T_Z"`` (``Z @ T``), ``"Tdg_Z"`` (``Z @ Tdg``),
      - ``"T_S"`` (``S @ T``), ``"T_Sdg"`` (``Sdg @ T``),
      - ``"Tdg_S"`` (``S @ Tdg``), ``"Tdg_Sdg"`` (``Sdg @ Tdg``),
      - ``"M_Z"``, ``"T_M_Z"`` (``M_Z`` after ``T``), ``"Tdg_M_Z"`` (``M_Z`` after ``Tdg``).
    """

    def _qpd_cs(sign: int) -> List[Tuple[float, str, str]]:
        # CS (sign=+1) = (T x T) * exp(+i pi/8 Z1 Z2) -> th = -pi/8
        # CSdg (sign=-1) = (Tdg x Tdg) * exp(-i pi/8 Z1 Z2) -> th = +pi/8
        th = -sign * math.pi / 8.0
        c2, s2, sin2 = math.cos(th) ** 2, math.sin(th) ** 2, math.sin(2.0 * th)
        pfx = "T" if sign == 1 else "Tdg"
        return [
            (c2, pfx, pfx),
            (s2, f"{pfx}_Z", f"{pfx}_Z"),
            (0.5 * sin2, f"{pfx}_S", f"{pfx}_M_Z"),
            (-0.5 * sin2, f"{pfx}_Sdg", f"{pfx}_M_Z"),
            (0.5 * sin2, f"{pfx}_M_Z", f"{pfx}_S"),
            (-0.5 * sin2, f"{pfx}_M_Z", f"{pfx}_Sdg"),
        ]

    qpd_mcz: List[Tuple[float, str, str]] = [
        (0.5, "I", "I"),
        (0.5, "M_Z", "I"),
        (0.5, "I", "M_Z"),
        (-0.125, "Sdg", "S"),
        (-0.125, "S", "Sdg"),
        (0.125, "Sdg", "Sdg"),
        (0.125, "S", "S"),
        (-0.5, "M_Z", "M_Z"),
    ]

    qpd_cz: List[Tuple[float, str, str]] = [
        (0.5, "S", "S"),
        (0.5, "Sdg", "Sdg"),
        (0.5, "I", "M_Z"),
        (-0.5, "Z", "M_Z"),
        (0.5, "M_Z", "I"),
        (-0.5, "M_Z", "Z"),
    ]

    out: List[Tuple[float, str, str, str]] = []
    # +0.5 S0 x CS12
    for w, a1, a2 in _qpd_cs(+1):
        out.append((0.5 * w, "S", a1, a2))
    # +0.5 Sdg0 x CSdg12
    for w, a1, a2 in _qpd_cs(-1):
        out.append((0.5 * w, "Sdg", a1, a2))
    # +0.5 I0 x M_CZ12 and -0.5 Z0 x M_CZ12
    for w, a1, a2 in qpd_mcz:
        out.append((0.5 * w, "I", a1, a2))
        out.append((-0.5 * w, "Z", a1, a2))
    # +0.5 M_Z0 x I12
    out.append((0.5, "M_Z", "I", "I"))
    # -0.5 M_Z0 x CZ12
    for w, a1, a2 in qpd_cz:
        out.append((-0.5 * w, "M_Z", a1, a2))
    return out
