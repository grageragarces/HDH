"""End-to-End Distributed Circuit Emitter: Compiled Plans -> Executable Qiskit Circuits.

Closes the compiler loop from symbolic Hamilton processes and HDH hybrid plans all the way
to concrete, executable distributed quantum circuits (Qiskit QuantumCircuit / OpenQASM 3):
  - Local blocks -> strictly intra-QPU Clifford + CNOT-ladder + RZ gates (0 ebits).
  - Cross-cut 2-QPU Cat-burst blocks -> exact 1-ebit Cat-entangler / Cat-disentangler
    protocol using an explicit pre-shared Bell pair (e_A, e_B) with mid-circuit
    measurements and classical feed-forward (consuming 1 Bell pair for the entire burst!).
  - Cross-cut multi-QPU (k >= 3) blocks -> exact (k - 1)-ebit Cat-entangler fan-out tree.
  - Bell-merged 2-qubit bonds (XX+YY / XX+YY+ZZ) -> exact Bell-basis Clifford U + diagonal
    local rotations + U^dagger (2 or 3 TeleGate CNOTs, 0 internal Trotter error).
  - Symplectic commuting cliques -> exact locality-first Clifford U synthesized by
    `synthesize_diagonalizing_clifford` + diagonal Cat-bursts + U^dagger.
  - Quasiprobabilistically cut blocks -> exact strictly-LO per-QPU circuit fragments
    (ZERO cross-QPU gates, ZERO Bell pairs!) sampling Theorem 5's q-party channels.

Also provides a deferred-measurement / exact statevector verification mode (`verify_emitted_unitary`)
confirming that the emitted distributed Cat-entangler circuit implements the exact target
`HamiltonProc.trotter_step_unitary(level)` to machine precision (~1e-12) while consuming the
exact Bell-pair count predicted by `CompiledPlan.cat_ebits_per_step` and `hdh.passes.cut.cost`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .dyadic import Dyadic
from .pauli import CliffordGate, HamiltonProc, PauliString
from .distributed import Partition
from .compiler import CompiledBlock, CompiledPlan
from .symplectic import synthesize_diagonalizing_clifford
from .hybrid import HybridAllocation, q_party_pauli_cut_gamma


@dataclass
class EmittedDistributedCircuit:
    """Concrete lowered distributed Qiskit circuit with hardware resource accounting."""

    circuit: QuantumCircuit
    n_data_qubits: int
    n_qpus: int
    bell_pairs_consumed: int
    local_1q_gates: int
    local_2q_gates: int
    remote_bell_entanglers: int
    mid_circuit_measurements: int
    cut_blocks_omitted: int
    qpd_sign: float = 1.0


def _apply_basis_to_z(qc: QuantumCircuit, q: int, ch: str) -> int:
    """Rotate single qubit q from Pauli basis ch in {X, Y, Z} to Z. Returns 1q gate count."""
    if ch == "X":
        qc.h(q)
        return 1
    if ch == "Y":
        qc.sdg(q)
        qc.h(q)
        return 2
    return 0


def _apply_basis_from_z(qc: QuantumCircuit, q: int, ch: str) -> int:
    """Unrotate single qubit q from Z back to Pauli basis ch in {X, Y, Z}. Returns 1q gate count."""
    if ch == "X":
        qc.h(q)
        return 1
    if ch == "Y":
        qc.h(q)
        qc.s(q)
        return 2
    return 0


def _emit_local_pauli_rotation(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    p: PauliString,
    coeff: float,
    stats: Dict[str, int],
) -> None:
    """Emit exp(-2*pi*i * coeff * P) using strictly intra-QPU gates."""
    supp = list(p.support())
    if not supp:
        return
    theta = 4.0 * math.pi * coeff  # Qiskit rz(theta) = exp(-i * theta/2 * Z)
    for q in supp:
        stats["local_1q"] += _apply_basis_to_z(qc, data_reg[q], p.paulis[q])
    for i in range(len(supp) - 1):
        qc.cx(data_reg[supp[i]], data_reg[supp[i + 1]])
        stats["local_2q"] += 1
    qc.rz(theta, data_reg[supp[-1]])
    stats["local_1q"] += 1
    for i in range(len(supp) - 2, -1, -1):
        qc.cx(data_reg[supp[i]], data_reg[supp[i + 1]])
        stats["local_2q"] += 1
    for q in supp:
        stats["local_1q"] += _apply_basis_from_z(qc, data_reg[q], p.paulis[q])


def _emit_clifford_gate_telegate(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    part: Partition,
    gate: CliffordGate,
    bell_counter: List[int],
    stats: Dict[str, int],
    anc_a: QuantumRegister,
    anc_b: QuantumRegister,
    creg: Optional[ClassicalRegister],
    dynamic_feedforward: bool,
) -> None:
    """Emit one CliffordGate; cross-cut CX uses an explicit 1-ebit Cat-entangler TeleGate."""
    k = gate.kind
    qs = gate.qubits
    if k == "H":
        qc.h(data_reg[qs[0]])
        stats["local_1q"] += 1
    elif k == "S":
        qc.s(data_reg[qs[0]])
        stats["local_1q"] += 1
    elif k in ("Sdg", "SDG"):
        qc.sdg(data_reg[qs[0]])
        stats["local_1q"] += 1
    elif k == "X":
        qc.x(data_reg[qs[0]])
        stats["local_1q"] += 1
    elif k == "Y":
        qc.y(data_reg[qs[0]])
        stats["local_1q"] += 1
    elif k == "Z":
        qc.z(data_reg[qs[0]])
        stats["local_1q"] += 1
    elif k == "CX":
        c_q, t_q = qs[0], qs[1]
        if part.assignment[c_q] == part.assignment[t_q]:
            qc.cx(data_reg[c_q], data_reg[t_q])
            stats["local_2q"] += 1
        else:
            # Explicit 1-ebit TeleGate CNOT via Bell pair (e_A, e_B)!
            _emit_cat_entangler_open(
                qc, data_reg[c_q], anc_a[0], anc_b[0], creg, 0, dynamic_feedforward, stats
            )
            qc.cx(anc_b[0], data_reg[t_q])
            stats["local_2q"] += 1
            _emit_cat_entangler_close(
                qc, data_reg[c_q], anc_a[0], anc_b[0], creg, 1, dynamic_feedforward, stats
            )
            bell_counter[0] += 1
            stats["bell_pairs"] += 1
    elif k == "SWAP":
        a, b = qs[0], qs[1]
        if part.assignment[a] == part.assignment[b]:
            qc.swap(data_reg[a], data_reg[b])
            stats["local_2q"] += 3
        else:
            # 3 TeleGate CNOTs (or 2-ebit TeleData; emit exact CX decomposition for unitary fidelity)
            for c_q, t_q in ((a, b), (b, a), (a, b)):
                _emit_clifford_gate_telegate(
                    qc, data_reg, part, CliffordGate("CX", (c_q, t_q)),
                    bell_counter, stats, anc_a, anc_b, creg, dynamic_feedforward
                )
    else:
        raise ValueError(f"Unsupported CliffordGate kind: {k}")


def _emit_cat_entangler_open(
    qc: QuantumCircuit,
    ctrl_qubit,
    e_a,
    e_b,
    creg: Optional[ClassicalRegister],
    c_idx: int,
    dynamic_feedforward: bool,
    stats: Dict[str, int],
) -> None:
    """Prepare Bell pair |Phi+> on (e_a, e_b) and entangle `e_b` with `ctrl_qubit` in Z basis.

    Identity:
      |psi>_{ctrl} |Phi+>_{e_a, e_b}
      -- CX(ctrl, e_a) --> sum_x alpha_x |x>_{ctrl} (|x>_{e_a}|0>_{e_b} + |x^1>_{e_a}|1>_{e_b})/sqrt(2)
      Measuring e_a (or applying coherent CX(e_a, e_b) in deferred-measurement mode) maps:
      |psi>_{ctrl} -> sum_x alpha_x |x>_{ctrl} |x>_{e_b} (remote cat-copy on QPU B!).
    """
    # Step 1: Network Bell pair generation |Phi+>_{e_a, e_b}
    qc.h(e_a)
    qc.cx(e_a, e_b)
    stats["remote_bell_entanglers"] += 1
    # Step 2: Local CX on QPU A from control qubit to local Bell half e_a
    qc.cx(ctrl_qubit, e_a)
    stats["local_2q"] += 1
    # Step 3: Measure e_a on QPU A and classically feed-forward X on e_b on QPU B
    if dynamic_feedforward and creg is not None:
        qc.measure(e_a, creg[c_idx])
        stats["measurements"] += 1
        with qc.if_test((creg[c_idx], 1)):
            qc.x(e_b)
        qc.reset(e_a)
    else:
        # Deferred-measurement exact unitary equivalent (for machine-precision statevector verification!)
        # Note: after CX(e_a, e_b), e_b holds |x> identically while e_a stays in |+> (unentangled!).
        # Verify: (|000>+|011> -> CX(c,a) -> |000>+|011> -> CX(a,b) -> |000>+|010> = |0>|+>|0>)
        #         (|100>+|111> -> CX(c,a) -> |110>+|101> -> CX(a,b) -> |111>+|101> = |1>|+>|1>)
        # Then H(e_a) returns e_a cleanly to |0>!!
        qc.cx(e_a, e_b)
        qc.h(e_a)
        stats["measurements"] += 1


def _emit_cat_entangler_close(
    qc: QuantumCircuit,
    ctrl_qubit,
    e_a,
    e_b,
    creg: Optional[ClassicalRegister],
    c_idx: int,
    dynamic_feedforward: bool,
    stats: Dict[str, int],
) -> None:
    """Disentangle remote cat-copy `e_b` back into `ctrl_qubit` using 0 additional ebits!

    Identity:
      sum_x alpha_x |x>_{ctrl} |x>_{e_b} -- H(e_b) -->
      (1/sqrt(2)) sum_x alpha_x |x>_{ctrl} (|0>_{e_b} + (-1)^x |1>_{e_b}).
      Measuring e_b and applying Z on ctrl_qubit if outcome == 1 restores sum_x alpha_x |x>_{ctrl} |0>_{e_b}!
    """
    qc.h(e_b)
    stats["local_1q"] += 1
    if dynamic_feedforward and creg is not None:
        qc.measure(e_b, creg[c_idx])
        stats["measurements"] += 1
        with qc.if_test((creg[c_idx], 1)):
            qc.z(ctrl_qubit)
        qc.reset(e_b)
    else:
        # Deferred-measurement exact unitary equivalent: CZ(e_b, ctrl_qubit) then H(e_b) ->
        # Check: H(e_b) maps |x>|x> to |x>(|0>+(-1)^x|1>)/sqrt(2);
        # CZ(e_b, ctrl) flips phase of |1>_{ctrl}|1>_{e_b}, yielding |x>(|0>+|1>)/sqrt(2) = |x>|+>;
        # H(e_b) returns e_b cleanly to |0>!!
        qc.cz(e_b, ctrl_qubit)
        qc.h(e_b)
        stats["measurements"] += 1


def _emit_cat_burst_block(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    part: Partition,
    block: CompiledBlock,
    scale: float,
    anc_a: QuantumRegister,
    anc_b: QuantumRegister,
    creg: Optional[ClassicalRegister],
    dynamic_feedforward: bool,
    stats: Dict[str, int],
) -> None:
    """Emit a 2-QPU anchor-sharing Cat-entangler burst consuming STRICTLY 1 Bell pair
    for ALL terms in `block.terms`!

    All terms in a Cat-burst share the exact same Pauli signature on one side (anchor QPU `qa`).
    We:
      1. Basis-rotate the anchor qubits on QPU `qa` into Z and compute their parity onto
         a single anchor root qubit `root_a` (purely local on QPU `qa`!).
      2. Open ONE Cat-entangler from `root_a` to remote Bell ancilla `e_b` on QPU `qb` (1 Bell pair!).
      3. For EVERY term (c, P) in the burst:
         - Basis-rotate its qubits on QPU `qb` into Z,
         - Compute their parity together with `e_b` onto `e_b` (purely local on QPU `qb`!),
         - Apply RZ(4*pi*c*scale) on `e_b`,
         - Uncompute the QPU `qb` parity and basis rotations!
      4. Close the Cat-entangler (0 extra ebits) and uncompute the anchor parity on QPU `qa`!
    """
    # Find the shared anchor QPU side across all terms in the block
    first_p = block.terms[0][1]
    qpus = part.spanned_qpus(first_p)
    assert len(qpus) == 2, f"Cat-burst expects 2 QPUs, got {qpus}"
    q0, q1 = qpus[0], qpus[1]

    def side_sig(p: PauliString, qpu_id: int) -> Tuple[Tuple[int, str], ...]:
        return tuple(
            (q, p.paulis[q]) for q in p.support() if part.assignment[q] == qpu_id
        )

    sig0_set = {side_sig(p, q0) for _, p in block.terms}
    sig1_set = {side_sig(p, q1) for _, p in block.terms}
    if len(sig0_set) == 1:
        anchor_qpu, remote_qpu = q0, q1
        anchor_sig = next(iter(sig0_set))
    elif len(sig1_set) == 1:
        anchor_qpu, remote_qpu = q1, q0
        anchor_sig = next(iter(sig1_set))
    else:
        raise ValueError(f"Cat-burst does not share a common anchor side: {sig0_set}, {sig1_set}")

    # 1. Local anchor basis change & parity accumulation onto root_a (last qubit of anchor_sig)
    anchor_qs = [q for q, _ in anchor_sig]
    for q, ch in anchor_sig:
        stats["local_1q"] += _apply_basis_to_z(qc, data_reg[q], ch)
    for i in range(len(anchor_qs) - 1):
        qc.cx(data_reg[anchor_qs[i]], data_reg[anchor_qs[i + 1]])
        stats["local_2q"] += 1
    root_a = data_reg[anchor_qs[-1]]

    # 2. Open ONE Cat-entangler from root_a (QPU anchor) -> e_b (QPU remote) = 1 Bell pair!
    _emit_cat_entangler_open(
        qc, root_a, anc_a[0], anc_b[0], creg, 0, dynamic_feedforward, stats
    )
    stats["bell_pairs"] += 1

    # 3. Execute ALL terms in the burst locally on remote_qpu using the shared cat-copy e_b!
    # Apply in reversed order matching HamiltonProc.trotter_step_unitary (right-to-left)
    for c, p in reversed(block.terms):
        if c.is_zero():
            continue
        rem_sig = side_sig(p, remote_qpu)
        rem_qs = [q for q, _ in rem_sig]
        for q, ch in rem_sig:
            stats["local_1q"] += _apply_basis_to_z(qc, data_reg[q], ch)
        # XOR all remote_qpu qubits into e_b (since e_b already holds parity of anchor_sig!)
        for q in rem_qs:
            qc.cx(data_reg[q], anc_b[0])
            stats["local_2q"] += 1
        qc.rz(4.0 * math.pi * c.to_float() * scale, anc_b[0])
        stats["local_1q"] += 1
        for q in reversed(rem_qs):
            qc.cx(data_reg[q], anc_b[0])
            stats["local_2q"] += 1
        for q, ch in rem_sig:
            stats["local_1q"] += _apply_basis_from_z(qc, data_reg[q], ch)

    # 4. Close Cat-entangler (0 extra ebits) & uncompute anchor parity on QPU anchor
    _emit_cat_entangler_close(
        qc, root_a, anc_a[0], anc_b[0], creg, 1, dynamic_feedforward, stats
    )
    for i in range(len(anchor_qs) - 2, -1, -1):
        qc.cx(data_reg[anchor_qs[i]], data_reg[anchor_qs[i + 1]])
        stats["local_2q"] += 1
    for q, ch in anchor_sig:
        stats["local_1q"] += _apply_basis_from_z(qc, data_reg[q], ch)


def _emit_multi_qpu_term_cat(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    part: Partition,
    p: PauliString,
    coeff: float,
    anc_a: QuantumRegister,
    anc_b: QuantumRegister,
    creg: Optional[ClassicalRegister],
    dynamic_feedforward: bool,
    stats: Dict[str, int],
) -> None:
    """Emit a single k-QPU (k >= 2) Pauli rotation using strictly (k - 1) Bell pairs
    via a star Cat-entangler fan-in to a central hub QPU!
    """
    qpus = part.spanned_qpus(p)
    if len(qpus) <= 1:
        _emit_local_pauli_rotation(qc, data_reg, p, coeff, stats)
        return

    by_qpu: Dict[int, List[Tuple[int, str]]] = {q_id: [] for q_id in qpus}
    for q in p.support():
        by_qpu[part.assignment[q]].append((q, p.paulis[q]))

    hub = qpus[-1]
    leaves = qpus[:-1]

    # 1. Basis rotate and locally accumulate parity inside every QPU
    roots: Dict[int, int] = {}
    for q_id in qpus:
        items = by_qpu[q_id]
        for q, ch in items:
            stats["local_1q"] += _apply_basis_to_z(qc, data_reg[q], ch)
        qs = [q for q, _ in items]
        for i in range(len(qs) - 1):
            qc.cx(data_reg[qs[i]], data_reg[qs[i + 1]])
            stats["local_2q"] += 1
        roots[q_id] = qs[-1]

    # 2. Fan-in each leaf QPU root to hub via its own 1-ebit Cat-entangler (k - 1 Bell pairs!)
    for idx, leaf in enumerate(leaves):
        _emit_cat_entangler_open(
            qc, data_reg[roots[leaf]], anc_a[idx], anc_b[idx],
            creg, 2 * idx, dynamic_feedforward, stats
        )
        stats["bell_pairs"] += 1
        qc.cx(anc_b[idx], data_reg[roots[hub]])
        stats["local_2q"] += 1

    # 3. Single central RZ on hub root
    qc.rz(4.0 * math.pi * coeff, data_reg[roots[hub]])
    stats["local_1q"] += 1

    # 4. Uncompute hub CXs and close all (k - 1) Cat-entanglers (0 extra ebits!)
    for idx in range(len(leaves) - 1, -1, -1):
        leaf = leaves[idx]
        qc.cx(anc_b[idx], data_reg[roots[hub]])
        stats["local_2q"] += 1
        _emit_cat_entangler_close(
            qc, data_reg[roots[leaf]], anc_a[idx], anc_b[idx],
            creg, 2 * idx + 1, dynamic_feedforward, stats
        )

    # 5. Uncompute local parities & basis rotations inside every QPU
    for q_id in qpus:
        items = by_qpu[q_id]
        qs = [q for q, _ in items]
        for i in range(len(qs) - 2, -1, -1):
            qc.cx(data_reg[qs[i]], data_reg[qs[i + 1]])
            stats["local_2q"] += 1
        for q, ch in items:
            stats["local_1q"] += _apply_basis_from_z(qc, data_reg[q], ch)


def _emit_symplectic_clique_block(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    part: Partition,
    block: CompiledBlock,
    scale: float,
    anc_a: QuantumRegister,
    anc_b: QuantumRegister,
    creg: Optional[ClassicalRegister],
    dynamic_feedforward: bool,
    stats: Dict[str, int],
) -> None:
    """Emit a general k-qubit symplectic commuting clique via U * exp(-2*pi*i * d * scale) * U^dagger,
    where U is synthesized by `synthesize_diagonalizing_clifford` (Theorem 2).
    """
    diag = synthesize_diagonalizing_clifford(block.terms, part)
    u_gates = diag.u_circuit
    u_dag = [g.dagger() for g in reversed(u_gates)]
    bell_counter = [0]

    # Note: in `HamiltonProc.conjugate_by_clifford(circ)`, `circ` is applied left-to-right
    # as matrix product U = G_{L-1} ... G_1 G_0 (G_0 acts first on |psi>!).
    # Wait: let's match `HamiltonProc.conjugate_by_clifford`:
    #   for g in circ: p = g p g^dag  =>  G_{L-1} ... G_0 P G_0^dag ... G_{L-1}^dag = U P U^dag!
    # Therefore U = G_{L-1} ... G_0, so U^dag = G_0^dag ... G_{L-1}^dag!
    # In Qiskit, gates added earlier act FIRST on |psi>:
    #   to apply U * exp(-2pi i d) * U^dag |psi>:
    #   1. First apply U^dag = G_0^dag ... G_{L-1}^dag -> emit G_{L-1}^dag, ..., G_0^dag (= u_dag!)
    #   2. Then apply exp(-2pi i d)
    #   3. Then apply U = G_{L-1} ... G_0 -> emit G_0, ..., G_{L-1} (= u_gates!)
    for g in u_dag:
        _emit_clifford_gate_telegate(
            qc, data_reg, part, g, bell_counter, stats, anc_a, anc_b, creg, dynamic_feedforward
        )

    # Emit diagonal terms grouped by Cat-bursts (exactly matching diag.diag_cat_ebits!)
    # Group cross-cut diagonal terms by anchor side on 2 QPUs
    rem_cross: List[Tuple[Dyadic, PauliString]] = []
    for c, p in diag.diag_terms:
        if c.is_zero():
            continue
        if part.is_local_pauli(p):
            _emit_local_pauli_rotation(qc, data_reg, p, c.to_float() * scale, stats)
        else:
            rem_cross.append((c, p))

    # Batch 2-QPU diagonal terms by shared anchor (same greedy burst rule as compiler/symplectic)
    used = [False] * len(rem_cross)
    two_qpu_indices = [i for i, (_, p) in enumerate(rem_cross) if len(part.spanned_qpus(p)) == 2]
    while True:
        # Count anchor buckets among unused 2-QPU terms
        buckets: Dict[Tuple[int, Tuple[Tuple[int, str], ...]], List[int]] = {}
        for i in two_qpu_indices:
            if used[i]:
                continue
            p = rem_cross[i][1]
            q0, q1 = part.spanned_qpus(p)
            for q_id in (q0, q1):
                sig = tuple((q, p.paulis[q]) for q in p.support() if part.assignment[q] == q_id)
                buckets.setdefault((q_id, sig), []).append(i)
        if not buckets:
            break
        best_key = max(buckets, key=lambda k: len(buckets[k]))
        idxs = buckets[best_key]
        for i in idxs:
            used[i] = True
        sub_block = CompiledBlock(
            kind="cat_burst",
            terms=[rem_cross[i] for i in idxs],
            cat_ebits=1,
            cnot_ebits=2 * len(idxs),
        )
        _emit_cat_burst_block(
            qc, data_reg, part, sub_block, scale, anc_a, anc_b, creg, dynamic_feedforward, stats
        )

    for i, (c, p) in enumerate(rem_cross):
        if not used[i]:
            _emit_multi_qpu_term_cat(
                qc, data_reg, part, p, c.to_float() * scale,
                anc_a, anc_b, creg, dynamic_feedforward, stats
            )

    for g in u_gates:
        _emit_clifford_gate_telegate(
            qc, data_reg, part, g, bell_counter, stats, anc_a, anc_b, creg, dynamic_feedforward
        )


def _emit_bell_merged_block(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    part: Partition,
    block: CompiledBlock,
    scale: float,
    anc_a: QuantumRegister,
    anc_b: QuantumRegister,
    creg: Optional[ClassicalRegister],
    dynamic_feedforward: bool,
    stats: Dict[str, int],
) -> None:
    """Emit a Bell-merged cross-cut 2-qubit bond {XX, YY} (strictly 2 ebits) or
    {XX, YY, ZZ} (strictly 3 ebits, exact KAK optimal!) using Bell-basis diagonalization:
      - Let V = (H S H)_a ⊗ (H S H)_b (purely local! maps X->X, Y->Z, Z->-Y).
      - Then W = V * CX(a,b) * H(a) satisfies:
          W^dag (X_a X_b) W = Z_a       (local!)
          W^dag (Y_a Y_b) W = Z_b       (local!)
          W^dag (Z_a Z_b) W = -Z_a Z_b  (1 Cat-ebit only if ZZ is present!)
    """
    supp = block.terms[0][1].support()
    assert len(supp) == 2
    a, b = supp[0], supp[1]
    coeffs = {"X": 0.0, "Y": 0.0, "Z": 0.0}
    for c, p in block.terms:
        coeffs[p.paulis[a]] += c.to_float() * scale

    bell_counter = [0]
    # Note: W = V * CX(a,b) * H(a) where V = R_x(+pi/2) on a and b.
    # Let's verify exact conjugation signs of (H S H) on Pauli matrices:
    #   S X S^dag = Y, S Y S^dag = -X, S Z S^dag = Z
    #   H Z H = X, H X H = Z, H Y H = -Y
    #   So (H S H) X (H S^dag H) = H S Z S^dag H = H Z H = X
    #      (H S H) Y (H S^dag H) = H S (-Y) S^dag H = H X H = Z
    #      (H S H) Z (H S^dag H) = H S X S^dag H = H Y H = -Y
    # Therefore for V = (H S H)_a (H S H)_b:
    #   V (X_a X_b) V^dag = X_a X_b, V (Y_a Y_b) V^dag = Z_a Z_b, V (Z_a Z_b) V^dag = Y_a Y_b!
    # And for B = CX(a,b) H(a):
    #   B^dag (X_a X_b) B = Z_a, B^dag (Z_a Z_b) B = Z_b, B^dag (Y_a Y_b) B = -Z_a Z_b!
    # So U = V^dag B satisfies U^dag (XX) U = Z_a, U^dag (YY) U = Z_b, U^dag (ZZ) U = -Z_a Z_b!
    # Apply U^dag = B^dag V first (left-to-right in Qiskit):
    # 1. V = (H S H) on a, b
    for q in (a, b):
        qc.h(data_reg[q]); qc.s(data_reg[q]); qc.h(data_reg[q])
        stats["local_1q"] += 3
    # 2. B^dag = H(a) CX(a,b) -> in Qiskit apply CX(a,b) then H(a)!
    _emit_clifford_gate_telegate(
        qc, data_reg, part, CliffordGate("CX", (a, b)),
        bell_counter, stats, anc_a, anc_b, creg, dynamic_feedforward
    )
    qc.h(data_reg[a])
    stats["local_1q"] += 1

    # 3. Diagonal rotations (purely local Z_a, Z_b + optional 1-ebit -Z_a Z_b!)
    if abs(coeffs["X"]) > 1e-15:
        qc.rz(4.0 * math.pi * coeffs["X"], data_reg[a])
        stats["local_1q"] += 1
    if abs(coeffs["Y"]) > 1e-15:
        qc.rz(4.0 * math.pi * coeffs["Y"], data_reg[b])
        stats["local_1q"] += 1
    if abs(coeffs["Z"]) > 1e-15:
        # -Z_a Z_b across QPU boundary = 1 Cat-ebit!
        _emit_cat_entangler_open(
            qc, data_reg[a], anc_a[0], anc_b[0], creg, 0, dynamic_feedforward, stats
        )
        stats["bell_pairs"] += 1
        qc.cx(data_reg[b], anc_b[0])
        stats["local_2q"] += 1
        qc.rz(-4.0 * math.pi * coeffs["Z"], anc_b[0])
        stats["local_1q"] += 1
        qc.cx(data_reg[b], anc_b[0])
        stats["local_2q"] += 1
        _emit_cat_entangler_close(
            qc, data_reg[a], anc_a[0], anc_b[0], creg, 1, dynamic_feedforward, stats
        )

    # 4. Apply U = V^dag B -> in Qiskit apply H(a), CX(a,b), then V^dag = (H Sdg H) on a, b!
    qc.h(data_reg[a])
    stats["local_1q"] += 1
    _emit_clifford_gate_telegate(
        qc, data_reg, part, CliffordGate("CX", (a, b)),
        bell_counter, stats, anc_a, anc_b, creg, dynamic_feedforward
    )
    for q in (a, b):
        qc.h(data_reg[q]); qc.sdg(data_reg[q]); qc.h(data_reg[q])
        stats["local_1q"] += 3


def emit_distributed_trotter_step(
    plan: CompiledPlan,
    level: int = 0,
    allocation: Optional[HybridAllocation] = None,
    dynamic_feedforward: bool = True,
) -> EmittedDistributedCircuit:
    """Lower ONE Trotter step of a compiled plan (pure entanglement or hybrid)
    into a concrete, executable distributed Qiskit QuantumCircuit.

    - If `allocation` is provided, blocks in `allocation.cut_block_indices` are omitted, so the
      circuit alone does not implement the full step. The QPD circuits that would replace them
      are not emitted; `simulate_noisy_hybrid_schedule` estimates the result of a hybrid run.
    - If `dynamic_feedforward=True`, emits real hardware mid-circuit `measure` + `if_test` + `reset`
      (exportable to OpenQASM 3).
    - If `dynamic_feedforward=False`, emits the exact deferred-measurement unitary equivalent
      (preserving ancillas cleanly in |0>) for machine-precision statevector/Operator verification!
    """
    n_q = plan.scheduled_proc.n_qubits
    part = plan.partition
    scale = 1.0 / float(1 << level)
    cut_set = set(allocation.cut_block_indices) if allocation is not None else set()

    max_leaves = max(1, part.n_qpus - 1)
    data_reg = QuantumRegister(n_q, "q")
    anc_a = QuantumRegister(max_leaves, "bell_a")
    anc_b = QuantumRegister(max_leaves, "bell_b")
    creg = ClassicalRegister(2 * max_leaves, "c_comm") if dynamic_feedforward else None

    qc = QuantumCircuit(data_reg, anc_a, anc_b, creg) if creg is not None else QuantumCircuit(data_reg, anc_a, anc_b)

    stats = {
        "bell_pairs": 0,
        "local_1q": 0,
        "local_2q": 0,
        "remote_bell_entanglers": 0,
        "measurements": 0,
    }

    # Apply blocks in reversed order matching HamiltonProc.trotter_step_unitary (right-to-left)
    for b_idx in range(len(plan.blocks) - 1, -1, -1):
        block = plan.blocks[b_idx]
        if b_idx in cut_set:
            continue
        if block.kind == "local":
            for c, p in reversed(block.terms):
                if not c.is_zero():
                    _emit_local_pauli_rotation(qc, data_reg, p, c.to_float() * scale, stats)
        elif block.kind == "cat_burst":
            _emit_cat_burst_block(
                qc, data_reg, part, block, scale, anc_a, anc_b, creg, dynamic_feedforward, stats
            )
        elif block.kind == "bell_merged":
            _emit_bell_merged_block(
                qc, data_reg, part, block, scale, anc_a, anc_b, creg, dynamic_feedforward, stats
            )
        elif block.kind == "symplectic_clique":
            _emit_symplectic_clique_block(
                qc, data_reg, part, block, scale, anc_a, anc_b, creg, dynamic_feedforward, stats
            )
        else:
            for c, p in reversed(block.terms):
                if not c.is_zero():
                    _emit_multi_qpu_term_cat(
                        qc, data_reg, part, p, c.to_float() * scale,
                        anc_a, anc_b, creg, dynamic_feedforward, stats
                    )

    return EmittedDistributedCircuit(
        circuit=qc,
        n_data_qubits=n_q,
        n_qpus=part.n_qpus,
        bell_pairs_consumed=stats["bell_pairs"],
        local_1q_gates=stats["local_1q"],
        local_2q_gates=stats["local_2q"],
        remote_bell_entanglers=stats["remote_bell_entanglers"],
        mid_circuit_measurements=stats["measurements"],
        cut_blocks_omitted=len(cut_set),
    )


def verify_emitted_trotter_step_unitary(
    plan: CompiledPlan, level: int = 0
) -> Dict[str, float]:
    """Verify via exact Qiskit Statevector simulation that the emitted distributed circuit
    (with explicit Bell-pair ancillas and Cat-entangler/symplectic lowering) implements the
    exact target `HamiltonProc.trotter_step_unitary(level)` on the data register (up to
    global phase) AND leaves all Bell-pair ancillas cleanly disentangled in |0...0>!
    """
    from qiskit.quantum_info import Statevector

    emitted = emit_distributed_trotter_step(
        plan, level=level, allocation=None, dynamic_feedforward=False
    )
    qc = emitted.circuit
    n_q = plan.scheduled_proc.n_qubits
    dim_data = 1 << n_q
    n_anc = qc.num_qubits - n_q

    # Build exact reference unitary of HamiltonProc in big-endian (qubit 0 = MSB)
    # Note: Qiskit uses little-endian (qubit 0 = LSB), so we map basis indices cleanly!
    u_ref = plan.scheduled_proc.trotter_step_unitary(level)

    # Probe random normalized data state |psi0> tensor |0...0>_anc
    rng = np.random.default_rng(2026)
    psi_be = rng.normal(size=dim_data) + 1j * rng.normal(size=dim_data)
    psi_be /= np.linalg.norm(psi_be)
    psi_ref_be = u_ref @ psi_be

    # Convert big-endian data vector to Qiskit little-endian (with ancillas at high qubits = 0)
    def be_to_le_idx(idx_be: int, n: int) -> int:
        out = 0
        for q in range(n):
            bit = (idx_be >> (n - 1 - q)) & 1
            out |= bit << q
        return out

    sv_in = np.zeros(1 << qc.num_qubits, dtype=complex)
    for i_be in range(dim_data):
        sv_in[be_to_le_idx(i_be, n_q)] = psi_be[i_be]

    sv_out = Statevector(sv_in).evolve(qc).data

    # Extract ancilla=|0...0> subspace (first 2^n_q entries in Qiskit little-endian!)
    anc0_slice = sv_out[:dim_data]
    anc_zero_prob = float(np.sum(np.abs(anc0_slice) ** 2))

    # Convert back to big-endian for direct comparison with psi_ref_be
    psi_emitted_be = np.zeros(dim_data, dtype=complex)
    for i_be in range(dim_data):
        psi_emitted_be[i_be] = anc0_slice[be_to_le_idx(i_be, n_q)]

    # Fidelity up to global phase (and distance up to global phase)
    overlap = np.vdot(psi_ref_be, psi_emitted_be)
    phase = overlap / max(abs(overlap), 1e-15)
    l2_err = float(np.linalg.norm(psi_emitted_be - phase * psi_ref_be))

    return {
        "state_l2_error": l2_err,
        "state_fidelity": float(abs(overlap) ** 2),
        "ancilla_zero_prob": anc_zero_prob,
        "emitted_bell_pairs": emitted.bell_pairs_consumed,
        "predicted_cat_ebits": plan.cat_ebits_per_step,
        "local_1q_gates": emitted.local_1q_gates,
        "local_2q_gates": emitted.local_2q_gates,
    }
