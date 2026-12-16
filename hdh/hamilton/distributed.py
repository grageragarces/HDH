"""Distributed Quantum Computing (DQC) cost models, optimization passes, cutting, and noisy links."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np

from .dyadic import Dyadic
from .pauli import (
    CliffordGate,
    HamiltonProc,
    PauliString,
    frobenius_distance_up_to_phase,
)


@dataclass(frozen=True)
class Partition:
    """Mapping from qubit index -> QPU node ID."""

    assignment: Tuple[int, ...]

    @property
    def n_qubits(self) -> int:
        return len(self.assignment)

    @property
    def n_qpus(self) -> int:
        return len(set(self.assignment))

    @classmethod
    def equal_split(cls, n_qubits: int, n_qpus: int = 2) -> "Partition":
        per = (n_qubits + n_qpus - 1) // n_qpus
        return cls(tuple(min(q // per, n_qpus - 1) for q in range(n_qubits)))

    def spanned_qpus(self, p: PauliString) -> Tuple[int, ...]:
        return tuple(sorted({self.assignment[q] for q in p.support()}))

    def is_local_pauli(self, p: PauliString) -> bool:
        return len(self.spanned_qpus(p)) <= 1

    def is_local_gate(self, g: CliffordGate) -> bool:
        return len({self.assignment[q] for q in g.qubits}) <= 1

    def gate_ebit_cost(self, g: CliffordGate) -> int:
        """Ebit cost of executing an elementary Clifford gate across QPUs."""
        if self.is_local_gate(g):
            return 0
        if g.kind == "CX":
            return 1  # TeleGate CNOT costs 1 ebit
        if g.kind == "SWAP":
            return 2  # Two-way TeleData SWAP costs 2 ebits (vs 3 for 3 CNOTs)
        return 0

    def circuit_ebit_cost(self, circuit: Sequence[CliffordGate]) -> int:
        return sum(self.gate_ebit_cost(g) for g in circuit)

    def pauli_gadget_ebits_naive(self, p: PauliString) -> int:
        """Ebit cost of executing exp(-i theta P) as a standalone Pauli gadget across QPUs.

        A Pauli string spanning k >= 2 QPUs requires:
        - With Cat-entangler / parity-tree (compute parity locally on each QPU, link k QPUs):
          2 * (k - 1) non-local CNOTs (or (k - 1) ebits using Cat-entangler + uncompute via local measurement!).
        We track BOTH:
          - naive_cnot_ebits: 2 * (k - 1) (standard CNOT-ladder Pauli gadget: compute + uncompute)
          - cat_ebits: (k - 1) (Cat-entangler / TeleGate parity gadget with measurement uncomputation)
        Here returns cat_ebits = max(0, k - 1).
        """
        k = len(self.spanned_qpus(p))
        return max(0, k - 1)

    def pauli_gadget_cnot_ebits(self, p: PauliString) -> int:
        """Standard CNOT-ladder Pauli gadget across k QPUs: 2*(k-1) remote CNOTs = 2*(k-1) ebits."""
        k = len(self.spanned_qpus(p))
        return 2 * max(0, k - 1)


@dataclass(frozen=True)
class DistributedCost:
    """Communication cost breakdown for one Trotter step of a Hamilton schedule."""

    local_terms: int
    cross_cut_terms: int
    naive_cnot_ebits_per_step: int
    cat_ebits_per_step: int
    batched_cat_ebits_per_step: int


def classify_terms(
    proc: HamiltonProc, part: Partition
) -> Tuple[HamiltonProc, HamiltonProc]:
    """Split a Hamilton process into (H_loc, H_cut) relative to a QPU partition."""
    loc, cut = [], []
    for c, p in proc.terms:
        if c.is_zero():
            continue
        if part.is_local_pauli(p):
            loc.append((c, p))
        else:
            cut.append((c, p))
    return HamiltonProc(proc.n_qubits, loc), HamiltonProc(proc.n_qubits, cut)


def _side_signature(p: PauliString, part: Partition, qpu: int) -> str:
    """Substring of Pauli operators acting on qubits belonging to `qpu`."""
    return "".join(
        p.paulis[q] for q in range(part.n_qubits) if part.assignment[q] == qpu
    )


def ebit_cost_schedule(proc: HamiltonProc, part: Partition) -> DistributedCost:
    """Compute ebit cost of a schedule under three DQC lowering models:
    1. Naive CNOT-ladder Pauli gadgets: 2*(k-1) ebits per cross-cut term.
    2. Cat-entangler Pauli gadgets: (k-1) ebits per cross-cut term.
    3. Batched Cat-entangler (AutoComm-style burst / commuting-block amortization):
       Consecutive cross-cut actions on the same pair of QPUs (A, B) that share an
       identical non-trivial Pauli factor on one side (e.g., Z_A ⊗ P_{B,1}, Z_A ⊗ P_{B,2}, ...)
       can reuse a SINGLE Cat-entangled parity qubit on side A (1 ebit for the entire contiguous burst!).
       Also consecutive 2-qubit Bell-commuting triples (X_a X_b, Y_a Y_b, Z_a Z_b) on the same
       cross-cut edge (a, b) can be merged into a single Bell-diagonalized action (2 ebits for XX+YY,
       3 ebits for XX+YY+ZZ in CNOTs or 2 ebits with Bell basis).
    """
    local_terms = 0
    cross_cut_terms = 0
    naive_cnot = 0
    cat_ebits = 0

    cross_seq: List[PauliString] = []
    for c, p in proc.terms:
        if c.is_zero():
            continue
        if part.is_local_pauli(p):
            local_terms += 1
        else:
            cross_cut_terms += 1
            naive_cnot += part.pauli_gadget_cnot_ebits(p)
            cat_ebits += part.pauli_gadget_ebits_naive(p)
            cross_seq.append(p)

    # Batched Cat-entangler cost along the schedule (only contiguous bursts without intervening
    # non-commuting local operations can share an open cat-entangled parity qubit).
    # We track active shared-factor bursts respecting commutation with intervening terms!
    batched = 0
    i = 0
    active_terms = [(c, p) for c, p in proc.terms if not c.is_zero()]
    while i < len(active_terms):
        _, p = active_terms[i]
        qpus = part.spanned_qpus(p)
        if len(qpus) <= 1:
            i += 1
            continue
        if len(qpus) == 2:
            qa, qb = qpus
            sig_a = _side_signature(p, part, qa)
            sig_b = _side_signature(p, part, qb)
            # Extend burst as long as next cross-cut term on (qa, qb) shares sig_a OR sig_b
            # (skipping local terms that commute with the shared anchor!)
            # Check how far anchor_a vs anchor_b extends
            def burst_len(anchor_qpu: int, anchor_sig: str) -> int:
                j = i + 1
                matched = 1
                # Anchor Pauli string (only on anchor_qpu)
                anchor_full = PauliString(
                    "".join(
                        p.paulis[q] if part.assignment[q] == anchor_qpu else "I"
                        for q in range(part.n_qubits)
                    )
                )
                while j < len(active_terms):
                    _, pj = active_terms[j]
                    qj = part.spanned_qpus(pj)
                    if len(qj) <= 1:
                        # Local term: allowed inside open cat-entangler iff it commutes with anchor!
                        if not anchor_full.commutes_with(pj):
                            break
                        j += 1
                        continue
                    if qj == (qa, qb) and _side_signature(pj, part, anchor_qpu) == anchor_sig:
                        matched += 1
                        j += 1
                        continue
                    break
                return j - i, matched

            span_a, m_a = burst_len(qa, sig_a)
            span_b, m_b = burst_len(qb, sig_b)
            # Pay 1 ebit for the entire contiguous burst!
            batched += 1
            i += span_a if m_a >= m_b else span_b
        else:
            batched += len(qpus) - 1
            i += 1

    return DistributedCost(
        local_terms=local_terms,
        cross_cut_terms=cross_cut_terms,
        naive_cnot_ebits_per_step=naive_cnot,
        cat_ebits_per_step=cat_ebits,
        batched_cat_ebits_per_step=batched,
    )


def simultaneous_diag_xx_yy_zz_cost(
    has_xx: bool, has_yy: bool, has_zz: bool
) -> Dict[str, int]:
    """Compare cross-cut ebit/CNOT costs for a 2-qubit Heisenberg bond (a in QPU A, b in QPU B).

    Recall Hamilton Section 6:
      XX + YY = u (diag) u^dagger with u = CX(a,b) (H_a ⊗ I_b)
      where diag = a (Z_a ⊗ I_b) - b (I_a ⊗ Z_b) is COMPLETELY LOCAL!
      -> Only u (1 CNOT) and u^dagger (1 CNOT) cross the cut = 2 ebits total (0 internal Trotter error!).
      Adding ZZ adds a Z_a ⊗ Z_b term in the Bell basis, which equals KAK = 3 CNOTs total (3 ebits),
      still with 0 internal Trotter error!
    """
    n_terms = int(has_xx) + int(has_yy) + int(has_zz)
    naive_cnots = 2 * n_terms
    cat_ebits = n_terms
    if has_xx and has_yy and not has_zz:
        merged_cnots = 2  # u (1 CX) + local Rz + u^dagger (1 CX)
    elif has_xx and has_yy and has_zz:
        merged_cnots = 3  # Bell-basis / KAK optimal (3 CX)
    else:
        merged_cnots = naive_cnots
    return {
        "naive_cnot_ebits": naive_cnots,
        "cat_ebits": cat_ebits,
        "bell_merged_cnot_ebits": merged_cnots,
    }


def optimize_clifford_frame(
    proc: HamiltonProc,
    part: Partition,
    trotter_level: int,
    candidate_circuits: Sequence[Tuple[str, List[CliffordGate]]],
) -> List[Dict[str, object]]:
    """Evaluate Avenue 5: global Clifford conjugation U p U^dagger.

    Total ebits = 2 * ebits(U) + 2^m * ebits_per_step(U p U^dagger),
    verified symbolically via U^dagger (U p U^dagger) U ≈ p (Theorem 32).
    """
    reps = 1 << trotter_level
    results = []
    for name, circ in candidate_circuits:
        transformed = proc.conjugate_by_clifford(circ).normalize()
        # Symbolic verification: conjugate back by U^\dagger and check exact equivalence!
        inv_circ = [g.dagger() for g in reversed(circ)]
        verified = transformed.conjugate_by_clifford(inv_circ).equiv(proc)
        assert verified, f"Symbolic round-trip verification failed for {name}!"

        u_ebits = part.circuit_ebit_cost(circ)
        step_cost = ebit_cost_schedule(transformed, part)
        total_cat_ebits = 2 * u_ebits + reps * step_cost.cat_ebits_per_step
        total_cnot_ebits = 2 * u_ebits + reps * step_cost.naive_cnot_ebits_per_step
        results.append(
            {
                "frame": name,
                "verified_equiv": verified,
                "boundary_ebits_2U": 2 * u_ebits,
                "cross_cut_terms": step_cost.cross_cut_terms,
                "cat_ebits_per_step": step_cost.cat_ebits_per_step,
                "total_cat_ebits": total_cat_ebits,
                "total_cnot_ebits": total_cnot_ebits,
                "cut_l1_norm": classify_terms(transformed, part)[1].l1_norm(),
            }
        )
    results.sort(key=lambda r: (r["total_cat_ebits"], r["cut_l1_norm"]))
    return results


def _apply_two_qubit_depolarizing(
    rho: np.ndarray, n_qubits: int, q1: int, q2: int, p_err: float
) -> np.ndarray:
    """Apply 2-qubit depolarizing channel with error probability p_err on qubits (q1, q2).

    Exact identity:
      (1 - p) rho + (p / 15) sum_{P != II} P rho P
      = (1 - 16p/15) rho + (16p/15) * (I_4 / 4) ⊗ Tr_{q1, q2}(rho),
    implemented via O(4^n) tensor trace without allocating 15 full Pauli matrices.
    """
    if p_err <= 0.0:
        return rho
    a, b = (q1, q2) if q1 < q2 else (q2, q1)
    dim = 1 << n_qubits
    # Reshape rho to (2,)*n_qubits x (2,)*n_qubits and trace over (a, b)
    rho_t = rho.reshape((2,) * (2 * n_qubits))
    # Sum diagonal over ket/bra axes (a, n+a) and (b, n+b)
    # Using einsum with explicit axis indices for n_qubits <= 12
    ket_axes = list(range(n_qubits))
    bra_axes = list(range(n_qubits, 2 * n_qubits))
    tr_axes = list(ket_axes) + list(bra_axes)
    # Contract ket a with bra a, ket b with bra b
    tr_axes[n_qubits + a] = a
    tr_axes[n_qubits + b] = b
    out_axes = [i for i in range(2 * n_qubits) if i not in (a, b, n_qubits + a, n_qubits + b)]
    reduced = np.einsum(rho_t, tr_axes, out_axes)

    # Expand back with (I_2 / 2) on (a, n+a) and (I_2 / 2) on (b, n+b)
    eye2 = 0.5 * np.eye(2, dtype=complex)
    # Build replacement tensor on the 2n axes
    depol_t = np.einsum(
        reduced,
        out_axes,
        eye2,
        [a, n_qubits + a],
        eye2,
        [b, n_qubits + b],
        list(range(2 * n_qubits)),
    ).reshape((dim, dim))

    alpha = (16.0 / 15.0) * p_err
    return (1.0 - alpha) * rho + alpha * depol_t


def simulate_noisy_schedule(
    proc: HamiltonProc,
    part: Partition,
    level: int,
    bell_fidelity: float,
    psi0: np.ndarray,
    ebit_multiplier: float = 1.0,
) -> Dict[str, float]:
    """Density-matrix simulation of [[p]]_{S_m} with noisy Bell pairs on cross-cut actions.

    Each cross-cut Pauli action consumes ebits_per_action = (k - 1) * ebit_multiplier Bell pairs,
    each injecting a 2-qubit depolarizing error p_err = (4/3)*(1 - F) on a boundary qubit pair
    bridging the cut.
    """
    dim = 1 << proc.n_qubits
    rho = np.outer(psi0, psi0.conj())
    psi_ideal = proc.exact_unitary() @ psi0

    scale = 1.0 / float(1 << level)
    reps = 1 << level
    # For Werner state F = 1 - 3p/4 => depolarizing probability p = 4/3 * (1 - F)
    p_depol_per_ebit = min(1.0, (4.0 / 3.0) * (1.0 - bell_fidelity))

    total_ebits = 0
    for _ in range(reps):
        for c, p in reversed(proc.terms):
            if c.is_zero():
                continue
            u = p.exp_unitary(c.to_float() * scale)
            rho = u @ rho @ u.conj().T
            if not part.is_local_pauli(p):
                supp = p.support()
                # Pick first cross-cut pair (q1, q2) in support
                q1 = supp[0]
                q2 = next(q for q in supp[1:] if part.assignment[q] != part.assignment[q1])
                n_ebits = int(round(part.pauli_gadget_ebits_naive(p) * ebit_multiplier))
                total_ebits += n_ebits
                for _e in range(n_ebits):
                    rho = _apply_two_qubit_depolarizing(
                        rho, proc.n_qubits, q1, q2, p_depol_per_ebit
                    )

    fidelity = float(np.real(psi_ideal.conj() @ rho @ psi_ideal))
    # Also compute noiseless Trotter state fidelity for comparison
    psi_trotter = proc.trotter_unitary(level) @ psi0
    trotter_fidelity = float(abs(np.vdot(psi_ideal, psi_trotter)) ** 2)
    return {
        "level": level,
        "total_ebits": total_ebits,
        "noisy_fidelity": fidelity,
        "noiseless_trotter_fidelity": trotter_fidelity,
        "infidelity_total": 1.0 - fidelity,
        "infidelity_trotter": 1.0 - trotter_fidelity,
    }


def pauli_rotation_cut_gamma(theta: float) -> float:
    """Exact LO quasiprobability 1-norm gamma for cutting exp(-i * theta * P_A ⊗ P_B).

    Exact 6-channel decomposition:
      U_theta(rho) = cos^2(theta) (I⊗I)(rho) + sin^2(theta) (P_A⊗P_B)(rho)
                   + cos(theta)sin(theta) [ (S+ - S-)_A ⊗ M_B + M_A ⊗ (S+ - S-)_B ](rho)
    giving gamma(theta) = 1 + 2 * |sin(2 * theta)|.
    At theta = pi/4 (CNOT-equivalent), gamma = 3 (sampling overhead gamma^2 = 9).
    As theta -> 0 (deep halving), gamma(theta/2^m)^(2^m) -> exp(4 * |theta|).
    """
    return 1.0 + 2.0 * abs(np.sin(2.0 * theta))


def cnot_cut_gamma(n_cnots: int) -> float:
    """LO cutting 1-norm for n_cnots remote CNOTs: 3^n_cnots."""
    return 3.0**n_cnots
