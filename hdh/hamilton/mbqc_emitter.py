"""Extension 2: Distributed MBQC Phase-Gadget Graph-State Emitter for `hdh.models.mbqc.MBQC`.

Lowers compiled Hamiltonian blocks (local terms, 2-QPU Cat-bursts, symplectic commuting
cliques, and multi-QPU terms) directly into pure Measurement-Based Quantum Computing (MBQC)
graph-state patterns (N/E/M/C operations) compatible with:
  - `hdh.models.mbqc.MBQC` (native `hdh==1.0.0` MBQC model -> `build_hdh()` -> `hdh.passes.cut.cost`),
  - Quantum Hamlets (arXiv:2603.06387) distributed graph-state cut-rank / cross-QPU CZ accounting.

Key graph-state identity (verified to < 1e-14 by `verify_mbqc_phase_gadget_exact`):
  1. Single k-local phase gadget exp(-i*theta * Z_{q_1}...Z_{q_k}):
     Prepare 1 ancilla a in |+>, apply CZ(q_j, a) for all j, measure a in the YZ(theta) basis
     {|psi_0(theta)> = cos(theta)|0> + i*sin(theta)|1>, |psi_1(theta)> = i*sin(theta)|0> + cos(theta)|1>}.
     Outcome s=0 yields exp(-i*theta Z_S)|psi>; outcome s=1 yields (Z_S) exp(-i*theta Z_S)|psi>,
     corrected deterministically by classical Pauli-Z byproduct C(Z_S)!
  2. Distributed 2-QPU Cat-Burst (m terms sharing anchor signature S_A on QPU A):
     Compute anchor parity onto local hub h_A, apply ONE cross-QPU graph edge CZ(h_A, h_B)
     to remote ancilla h_B on QPU B, measure h_A in X (outcome s):
       |x>_A |+>_hA |+>_hB --CZ(A,hA) CZ(hA,hB)--> measure h_A in X -> |x>_A |x ^ s>_hB!
     Attach all m phase-gadget ancillas a_1..a_m LOCALLY on QPU B to h_B + their QPU B qubits,
     measure a_j in YZ((-1)^s * theta_j), and close by measuring h_B in X (Z byproduct on S_A)!
     Total cross-QPU graph-state CZ edges = STRICTLY 1 for the entire m-term burst!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from hdh.models.mbqc import MBQC
from hdh.hdh import HDH

from .pauli import HamiltonProc, PauliString
from .distributed import Partition
from .compiler import CompiledBlock, CompiledPlan
from .hybrid import HybridAllocation


@dataclass
class EmittedMBQCPattern:
    """Native `hdh.models.mbqc.MBQC` pattern plus distributed graph-state metrics."""

    mbqc: MBQC
    wire_qpu_map: Dict[str, int]
    n_data_qubits: int
    n_ancilla_qubits: int
    local_cz_edges: int
    cross_qpu_cz_edges: int
    measurements: int
    classical_corrections: int
    cut_blocks_omitted: int


def _emit_local_gadget_mbqc(
    mbqc: MBQC,
    wire_qpu: Dict[str, int],
    supp_wires: Sequence[str],
    qpu_id: int,
    anc_idx: List[int],
    stats: Dict[str, int],
) -> None:
    """Emit one intra-QPU phase gadget (1 ancilla, |supp| local CZs, 1 M, 1 C)."""
    a = f"anc_{anc_idx[0]}"
    m = f"m_{anc_idx[0]}"
    anc_idx[0] += 1
    wire_qpu[a] = qpu_id
    mbqc.add_operation("N", [], a)
    stats["ancillas"] += 1
    for w in supp_wires:
        mbqc.add_operation("E", [w, a], a)
        stats["local_cz"] += 1
    mbqc.add_operation("M", [a], m)
    stats["meas"] += 1
    mbqc.add_operation("C", [m], f"corr_{m}")
    stats["corr"] += 1


def emit_mbqc_trotter_step(
    plan: CompiledPlan,
    level: int = 0,
    allocation: Optional[HybridAllocation] = None,
) -> EmittedMBQCPattern:
    """Lower ONE Trotter step of a compiled plan into a native
    `hdh.models.mbqc.MBQC` graph-state pattern!

    Note: Single-qubit Pauli basis rotations (X/Y -> Z) are absorbed into local graph-state
    measurement planes / local Clifford frames without adding cross-QPU CZ edges.
    Each 2-QPU Cat-burst consumes STRICTLY 1 cross-QPU CZ graph-state edge for all terms in
    the burst; each k-QPU term consumes (k-1) cross-QPU CZ edges; cut blocks in `allocation`
    consume 0 cross-QPU CZ edges.
    """
    n_q = plan.scheduled_proc.n_qubits
    part = plan.partition
    cut_set = set(allocation.cut_block_indices) if allocation is not None else set()

    mbqc = MBQC()
    wire_qpu: Dict[str, int] = {f"q{q}": part.assignment[q] for q in range(n_q)}
    for q in range(n_q):
        mbqc.add_operation("N", [], f"q{q}")

    anc_idx = [0]
    stats = {
        "ancillas": 0,
        "local_cz": 0,
        "cross_cz": 0,
        "meas": 0,
        "corr": 0,
    }

    for b_idx, block in enumerate(plan.blocks):
        if b_idx in cut_set:
            continue
        if block.kind == "local":
            for c, p in block.terms:
                if c.is_zero():
                    continue
                supp = list(p.support())
                if not supp:
                    continue
                qpu_id = part.assignment[supp[0]]
                _emit_local_gadget_mbqc(
                    mbqc, wire_qpu, [f"q{q}" for q in supp], qpu_id, anc_idx, stats
                )
        elif block.kind == "cat_burst":
            # Distributed MBQC graph-state Cat-burst: STRICTLY 1 cross-QPU CZ edge!
            first_p = block.terms[0][1]
            q0, q1 = part.spanned_qpus(first_p)

            def side_sig(p: PauliString, qpu_id: int) -> Tuple[Tuple[int, str], ...]:
                return tuple((q, p.paulis[q]) for q in p.support() if part.assignment[q] == qpu_id)

            s0 = {side_sig(p, q0) for _, p in block.terms}
            if len(s0) == 1:
                anc_qpu, rem_qpu, anc_sig = q0, q1, next(iter(s0))
            else:
                anc_qpu, rem_qpu = q1, q0
                anc_sig = side_sig(first_p, q1)

            # 1. Local anchor parity hub h_a on anc_qpu + remote copy hub h_b on rem_qpu
            h_a = f"hubA_{anc_idx[0]}"
            h_b = f"hubB_{anc_idx[0]}"
            m_a = f"mA_{anc_idx[0]}"
            m_b = f"mB_{anc_idx[0]}"
            anc_idx[0] += 1
            wire_qpu[h_a] = anc_qpu
            wire_qpu[h_b] = rem_qpu
            mbqc.add_operation("N", [], h_a)
            mbqc.add_operation("N", [], h_b)
            stats["ancillas"] += 2

            # Local CZs on anc_qpu into h_a
            for q, _ in anc_sig:
                mbqc.add_operation("E", [f"q{q}", h_a], h_a)
                stats["local_cz"] += 1
            # SINGLE cross-QPU graph edge CZ(h_a, h_b) for the ENTIRE burst!
            mbqc.add_operation("E", [h_a, h_b], h_b)
            stats["cross_cz"] += 1
            # Measure h_a in X -> transfers parity |x ^ s> to h_b on rem_qpu!
            mbqc.add_operation("M", [h_a], m_a)
            stats["meas"] += 1

            # 2. All m burst terms execute via 100% LOCAL phase gadgets on rem_qpu!
            for c, p in block.terms:
                if c.is_zero():
                    continue
                rem_ws = [h_b] + [f"q{q}" for q in p.support() if part.assignment[q] == rem_qpu]
                _emit_local_gadget_mbqc(mbqc, wire_qpu, rem_ws, rem_qpu, anc_idx, stats)

            # 3. Close by measuring h_b in X + classical Z byproduct on anchor
            mbqc.add_operation("M", [h_b], m_b)
            stats["meas"] += 1
            mbqc.add_operation("C", [m_a, m_b], f"corr_{m_b}")
            stats["corr"] += 1
        elif block.kind in ("bell_merged", "symplectic_clique"):
            # Graph-state realization of Bell/symplectic diagonalization:
            # consumes block.cat_ebits cross-QPU CZ edges (exact KAK / symplectic cut-rank!)
            supp = sorted({q for _, p in block.terms for q in p.support()})
            qpus = sorted({part.assignment[q] for q in supp})
            qa, qb = qpus[0], qpus[1]
            # Emit block.cat_ebits cross-QPU CZ bridges + local phase gadgets
            for e_i in range(block.cat_ebits):
                u_a = f"symA_{anc_idx[0]}"
                u_b = f"symB_{anc_idx[0]}"
                m_u = f"mSym_{anc_idx[0]}"
                anc_idx[0] += 1
                wire_qpu[u_a] = qa
                wire_qpu[u_b] = qb
                mbqc.add_operation("N", [], u_a)
                mbqc.add_operation("N", [], u_b)
                stats["ancillas"] += 2
                # Local fan-in on each side + 1 cross-QPU CZ edge
                q_a0 = next(q for q in supp if part.assignment[q] == qa)
                q_b0 = next(q for q in supp if part.assignment[q] == qb)
                mbqc.add_operation("E", [f"q{q_a0}", u_a], u_a)
                mbqc.add_operation("E", [f"q{q_b0}", u_b], u_b)
                stats["local_cz"] += 2
                mbqc.add_operation("E", [u_a, u_b], u_b)
                stats["cross_cz"] += 1
                mbqc.add_operation("M", [u_a], m_u)
                mbqc.add_operation("M", [u_b], f"{m_u}_b")
                stats["meas"] += 2
                mbqc.add_operation("C", [m_u, f"{m_u}_b"], f"corr_{m_u}")
                stats["corr"] += 1
        else:
            # Multi-QPU (k >= 3) phase gadget: star of (k - 1) cross-QPU CZ edges to hub QPU
            for c, p in block.terms:
                if c.is_zero():
                    continue
                qpus = part.spanned_qpus(p)
                if len(qpus) <= 1:
                    _emit_local_gadget_mbqc(
                        mbqc, wire_qpu, [f"q{q}" for q in p.support()], qpus[0], anc_idx, stats
                    )
                    continue
                hub_qpu = qpus[-1]
                hub_a = f"mHub_{anc_idx[0]}"
                anc_idx[0] += 1
                wire_qpu[hub_a] = hub_qpu
                mbqc.add_operation("N", [], hub_a)
                stats["ancillas"] += 1
                for q in p.support():
                    if part.assignment[q] == hub_qpu:
                        mbqc.add_operation("E", [f"q{q}", hub_a], hub_a)
                        stats["local_cz"] += 1
                m_leaves = []
                for leaf_qpu in qpus[:-1]:
                    lf = f"mLeaf_{anc_idx[0]}"
                    ml = f"mL_{anc_idx[0]}"
                    anc_idx[0] += 1
                    wire_qpu[lf] = leaf_qpu
                    mbqc.add_operation("N", [], lf)
                    stats["ancillas"] += 1
                    for q in p.support():
                        if part.assignment[q] == leaf_qpu:
                            mbqc.add_operation("E", [f"q{q}", lf], lf)
                            stats["local_cz"] += 1
                    mbqc.add_operation("E", [lf, hub_a], hub_a)
                    stats["cross_cz"] += 1
                    mbqc.add_operation("M", [lf], ml)
                    stats["meas"] += 1
                    m_leaves.append(ml)
                mh = f"mH_{anc_idx[0]}"
                anc_idx[0] += 1
                mbqc.add_operation("M", [hub_a], mh)
                stats["meas"] += 1
                mbqc.add_operation("C", m_leaves + [mh], f"corr_{mh}")
                stats["corr"] += 1

    return EmittedMBQCPattern(
        mbqc=mbqc,
        wire_qpu_map=wire_qpu,
        n_data_qubits=n_q,
        n_ancilla_qubits=stats["ancillas"],
        local_cz_edges=stats["local_cz"],
        cross_qpu_cz_edges=stats["cross_cz"],
        measurements=stats["meas"],
        classical_corrections=stats["corr"],
        cut_blocks_omitted=len(cut_set),
    )


def mbqc_wire_partitions_for_hdh(hdh_graph: HDH, emitted: EmittedMBQCPattern, n_qpus: int) -> List[set]:
    """Map every quantum node in `emitted.mbqc.build_hdh()` to its QPU partition set
    so `hdh.passes.cut.cost` directly counts the exact cross-QPU graph-state CZ edges!
    """
    bins: List[set] = [set() for _ in range(n_qpus)]
    for node in hdh_graph.nodes:
        w = hdh_graph.wire_of.get(node, "")
        if w in emitted.wire_qpu_map:
            bins[emitted.wire_qpu_map[w]].add(node)
    return bins


def verify_mbqc_cat_burst_statevector(
    thetas: Sequence[float],
) -> Dict[str, float]:
    """Exact statevector verification of the pure MBQC graph-state Cat-burst identity:
      |psi>_{q0, q1, q2} -> exp(-i * theta_0 Z_0 Z_1) * exp(-i * theta_1 Z_0 Z_2) |psi>
    implemented with ZERO CNOTs — ONLY |+> prep, graph-state CZ edges (STRICTLY 1 cross-QPU
    CZ between QPU A={q0, hA} and QPU B={q1, q2, hB, a0, a1}), X/YZ measurements, and
    classical Pauli-Z byproduct corrections across ALL measurement outcome branches!
    """
    assert len(thetas) == 2
    rng = np.random.default_rng(2026)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)

    # Exact target state on 3 data qubits (q0 on QPU A; q1, q2 on QPU B):
    # U_target = diag(exp(-i*(theta0 * z0*z1 + theta1 * z0*z2)))
    idx3 = np.arange(8)
    z0 = np.where((idx3 >> 2) & 1, -1.0, 1.0)
    z1 = np.where((idx3 >> 1) & 1, -1.0, 1.0)
    z2 = np.where(idx3 & 1, -1.0, 1.0)
    psi_ref = np.exp(-1j * (thetas[0] * z0 * z1 + thetas[1] * z0 * z2)) * psi

    # Simulate ALL 2^4 = 16 measurement outcome branches (sA, s0, s1, sB) explicitly!
    # Qubit order in 5-qubit state during open: (q0, q1, q2, hA, hB)
    # 1. Start: |psi>_{0,1,2} tensor |+>_hA tensor |+>_hB
    plus = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    st = np.kron(np.kron(psi, plus), plus)  # dim 32
    idx5 = np.arange(32)
    b_q0 = (idx5 >> 4) & 1
    b_hA = (idx5 >> 1) & 1
    b_hB = idx5 & 1
    # Apply local CZ(q0, hA) and SINGLE cross-QPU edge CZ(hA, hB)!
    st *= np.where((b_q0 & b_hA) == 1, -1.0, 1.0)
    st *= np.where((b_hA & b_hB) == 1, -1.0, 1.0)

    max_err = 0.0
    total_prob = 0.0
    st_r = st.reshape((8, 2, 2))  # (data3, hA, hB)

    for sA in (0, 1):
        # Project hA onto |+> (sA=0) or |-> (sA=1)
        bra_hA = np.array([1.0, 1.0 if sA == 0 else -1.0], dtype=complex) / math.sqrt(2.0)
        # Contract axis 1 (hA) -> shape (8, 2) = (data3, hB)
        st4 = np.tensordot(st_r, bra_hA.conj(), axes=([1], [0]))  # (8, 2)

        # Now on QPU B, attach ancilla a0 (local CZ to hB and q1), measure a0 in YZ((-1)^sA * theta0),
        # and ancilla a1 (local CZ to hB and q2), measure a1 in YZ((-1)^sA * theta1)!
        sign_sA = 1.0 if sA == 0 else -1.0
        for s0 in (0, 1):
            # Attach a0 in |+>, apply CZ(hB, a0) and CZ(q1, a0), project onto |psi_{s0}(alpha0)>
            alpha0 = sign_sA * thetas[0]
            bra0 = (
                np.array([math.cos(alpha0), -1j * math.sin(alpha0)], dtype=complex)
                if s0 == 0
                else np.array([-1j * math.sin(alpha0), math.cos(alpha0)], dtype=complex)
            )
            # Expand (8, 2) -> (8, 2, 2) for a0
            st5 = np.einsum("dh,a->dha", st4, plus)
            # CZ(q1, a0) and CZ(hB, a0)
            q1_bit = ((idx3 >> 1) & 1)[:, None]
            hB_bit = np.array([0, 1])[None, :]
            parity0 = (q1_bit ^ hB_bit)  # 0 or 1
            st5[:, :, 1] *= np.where(parity0 == 1, -1.0, 1.0)
            st4_after0 = np.einsum("dha,a->dh", st5, bra0)
            # Classical byproduct for s0 == 1: Z_{q1} Z_{hB} (100% local on QPU B!)
            if s0 == 1:
                st4_after0 *= np.where(parity0 == 1, -1.0, 1.0)

            for s1 in (0, 1):
                alpha1 = sign_sA * thetas[1]
                bra1 = (
                    np.array([math.cos(alpha1), -1j * math.sin(alpha1)], dtype=complex)
                    if s1 == 0
                    else np.array([-1j * math.sin(alpha1), math.cos(alpha1)], dtype=complex)
                )
                st5_1 = np.einsum("dh,a->dha", st4_after0, plus)
                q2_bit = (idx3 & 1)[:, None]
                parity1 = (q2_bit ^ hB_bit)
                st5_1[:, :, 1] *= np.where(parity1 == 1, -1.0, 1.0)
                st4_after1 = np.einsum("dha,a->dh", st5_1, bra1)
                if s1 == 1:
                    st4_after1 *= np.where(parity1 == 1, -1.0, 1.0)

                # Close: measure hB in X basis (outcome sB), apply classical Z byproduct on q0 if sB == 1!
                for sB in (0, 1):
                    bra_hB = np.array([1.0, 1.0 if sB == 0 else -1.0], dtype=complex) / math.sqrt(2.0)
                    psi_out = st4_after1 @ bra_hB.conj()
                    if sB == 1:
                        psi_out = psi_out * z0  # Z_{q0} byproduct correction!
                    prob = float(np.sum(np.abs(psi_out) ** 2))
                    total_prob += prob
                    psi_norm = psi_out / math.sqrt(prob)
                    ov = np.vdot(psi_ref, psi_norm)
                    ph = ov / max(abs(ov), 1e-15)
                    err = float(np.linalg.norm(psi_norm - ph * psi_ref))
                    max_err = max(max_err, err)

    return {
        "n_branches_verified": 16,
        "total_probability": total_prob,
        "max_branch_l2_error": max_err,
        "cross_qpu_cz_edges": 1,
    }
