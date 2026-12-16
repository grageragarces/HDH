"""Tests for exact q-party LO cutting, 0-1 Knapsack hybrid allocation, and noisy simulation."""

from __future__ import annotations

import math
import numpy as np
import pytest

from hdh.hdh import NodeType, Realisation
from hdh.models.hamilton import HamiltonModel, partition_to_hdh_sets
from hdh.passes.cut import cost as hdh_cut_cost
from hdh.hamilton import (
    Dyadic,
    HamiltonProc,
    Partition,
    PauliString,
    classify_dqc_primitive,
    cnot_cut_gamma,
    compile_hamilton_dqc,
    compute_dqc_phase_diagram,
    compute_exact_hybrid_pareto,
    pauli_rotation_cut_gamma,
    profile_crosscut_blocks,
    q_party_log_gamma_sq,
    q_party_pauli_cut_gamma,
    select_noisy_optimal_allocation,
    simulate_noisy_hybrid_schedule,
    simulate_noisy_schedule,
)
from hdh.hamilton.distributed import _apply_two_qubit_depolarizing


def _random_density_matrix(n_qubits: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dim = 1 << n_qubits
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


class TestQPartyLocalOperationsCutting:
    def test_3party_lo_channel_identity_exact(self):
        """Verify Theorem 3 exact 3-party strictly-LO Pauli rotation decomposition to < 1e-14."""
        theta = 0.27
        P = PauliString("XYZ").to_matrix()
        U = math.cos(theta) * np.eye(8) - 1j * math.sin(theta) * P
        rho = _random_density_matrix(3, seed=42)
        target = U @ rho @ U.conj().T

        # Single-qubit Pauli factors P_1 = X, P_2 = Y, P_3 = Z
        mats = [
            PauliString("X").to_matrix(),
            PauliString("Y").to_matrix(),
            PauliString("Z").to_matrix(),
        ]

        def kron3(a, b, c):
            return np.kron(np.kron(a, b), c)

        # Build the exact 3-party decomposition via local superoperators M_k, K_k
        # M_k(X) = 0.5 (P_k X + X P_k), K_k(X) = -0.5i (P_k X - X P_k)
        # Apply on basis of 8x8 operators by acting on each tensor factor
        I2 = np.eye(2, dtype=complex)
        ops = []
        for k in range(3):
            Pk = mats[k]
            # Represent superoperator on 2x2 matrix as 4x4 Choi/Liouville matrix
            M_mat = 0.5 * (np.kron(Pk, I2) + np.kron(I2, Pk.T))
            K_mat = -0.5j * (np.kron(Pk, I2) - np.kron(I2, Pk.T))
            P_mat = np.kron(Pk, Pk.T)
            I_mat = np.eye(4, dtype=complex)
            ops.append((I_mat, P_mat, M_mat, K_mat))

        # Vectorize rho in matching tensor order (row-major per qubit)
        rho_t = rho.reshape(2, 2, 2, 2, 2, 2).transpose(0, 3, 1, 4, 2, 5).reshape(64)

        def apply_tensor3(s0, s1, s2, vec):
            return np.kron(np.kron(s0, s1), s2) @ vec

        res_vec = (
            (math.cos(theta) ** 2) * apply_tensor3(ops[0][0], ops[1][0], ops[2][0], rho_t)
            + (math.sin(theta) ** 2) * apply_tensor3(ops[0][1], ops[1][1], ops[2][1], rho_t)
        )
        # Odd subsets S of {0, 1, 2}: {0}, {1}, {2} (sign +1) and {0,1,2} (sign -1)
        for subset in ((0,), (1,), (2,), (0, 1, 2)):
            sign = 1.0 if len(subset) == 1 else -1.0
            s_list = [ops[k][3] if k in subset else ops[k][2] for k in range(3)]
            res_vec += math.sin(2.0 * theta) * sign * apply_tensor3(*s_list, rho_t)

        reconstructed = res_vec.reshape(2, 2, 2, 2, 2, 2).transpose(0, 2, 4, 1, 3, 5).reshape(8, 8)
        assert np.linalg.norm(reconstructed - target) < 1e-14

    def test_m_independent_gamma_bound_vs_cnot_cutting(self):
        c = 0.03
        for q in (2, 3, 4):
            asymp_log = q_party_log_gamma_sq(c, num_qpus=q, level=None)
            assert math.isclose(asymp_log, (2 ** (q + 2)) * math.pi * abs(c), rel_tol=1e-12)
            for m in (0, 2, 4, 8):
                finite_log = q_party_log_gamma_sq(c, num_qpus=q, level=m)
                assert finite_log <= asymp_log + 1e-12
                g_step = q_party_pauli_cut_gamma(2.0 * math.pi * c / (1 << m), num_qpus=q)
                assert math.isclose(g_step, 1.0 + (2 ** (q - 1)) * abs(math.sin(4.0 * math.pi * c / (1 << m))))

        # Halving-aware Pauli cutting stays bounded while CNOT cutting diverges exponentially
        assert (pauli_rotation_cut_gamma(2.0 * math.pi * c / (1 << 6)) ** (1 << 6)) ** 2 < 20.0
        assert cnot_cut_gamma(2 * (1 << 6)) ** 2 > 1e100


class TestExactKnapsackHybridAndHDHExport:
    def _sample_6q_proc(self) -> HamiltonProc:
        return HamiltonProc(
            6,
            [
                (Dyadic(1, 2), "XXIIII"),
                (Dyadic(1, 2), "IIIYYI"),
                (Dyadic(1, 3), "IIXXII"),  # strong cut
                (Dyadic(1, 3), "IIYYII"),  # strong cut
                (Dyadic(1, 7), "ZIIZII"),  # weak cut
                (Dyadic(1, 8), "IZIIZI"),  # very weak cut
                (Dyadic(1, 7), "XIIIIX"),  # weak cut
                (Dyadic(1, 8), "YIIIIY"),  # very weak cut
            ],
        )

    def test_knapsack_dp_matches_bruteforce_and_live_hdh_cut_cost(self):
        proc = self._sample_6q_proc()
        part = Partition((0, 0, 0, 1, 1, 1))
        plan = compile_hamilton_dqc(proc, capacities=(3, 3), partition=part, optimize_bch=False)
        frontier = compute_exact_hybrid_pareto(plan, level=None)

        # Brute-force verify every saved-ebit budget E
        profs = profile_crosscut_blocks(plan, level=None)
        R = len(profs)
        assert R >= 3
        bf_best = {}
        for mask in range(1 << R):
            eb = sum(profs[i].cat_ebits for i in range(R) if (mask >> i) & 1)
            lg = sum(profs[i].log_gamma_sq_asymptotic for i in range(R) if (mask >> i) & 1)
            if eb not in bf_best or lg < bf_best[eb]:
                bf_best[eb] = lg

        for alloc in frontier.points:
            assert math.isclose(alloc.log_gamma_sq, bf_best[alloc.ebits_saved], rel_tol=1e-9, abs_tol=1e-9)
            # Live HDH Model export matches (remaining_cat_ebits, n_cut_blocks) exactly!
            hm = HamiltonModel.from_hybrid_plan(plan, alloc)
            g = hm.build_hdh()
            q_cut, c_cut = hdh_cut_cost(g, partition_to_hdh_sets(g, part))
            assert q_cut == alloc.remaining_cat_ebits
            assert c_cut == len(alloc.cut_block_indices)
            # Every classical cut hyperedge has Realisation.PREDICTED
            pred_edges = [e for e in g.hyperedges if g.hyperedge_types[e] == NodeType.CLASSICAL]
            assert len(pred_edges) == len(alloc.cut_block_indices)
            assert all(g.hyperedge_realisation[e] == Realisation.PREDICTED for e in pred_edges)

    def test_vectorized_depolarizing_and_noisy_hybrid_dominates_pure(self):
        # Verify vectorized 2-qubit depolarizing channel against explicit 15-Pauli sum
        rho = _random_density_matrix(4, seed=9)
        fast = _apply_two_qubit_depolarizing(rho, 4, 0, 2, p_err=0.12)
        ref = (1.0 - 0.12) * rho
        for a in "IXYZ":
            for b in "IXYZ":
                if a == "I" and b == "I":
                    continue
                s = ["I"] * 4
                s[0], s[2] = a, b
                P = PauliString("".join(s)).to_matrix()
                ref += (0.12 / 15.0) * (P @ rho @ P)
        assert np.linalg.norm(fast - ref) < 1e-14

        # Noiseless (F=1.0) simulator matches exact Trotter unitary
        proc4 = HamiltonProc(
            4,
            [
                (Dyadic(1, 3), "XXII"),
                (Dyadic(1, 3), "IIZZ"),
                (Dyadic(1, 4), "IXXI"),
                (Dyadic(1, 7), "ZIIZ"),
                (Dyadic(1, 7), "YIIY"),
            ],
        )
        part4 = Partition((0, 0, 1, 1))
        psi0 = np.zeros(16, dtype=complex)
        psi0[0] = 1.0
        sim_clean = simulate_noisy_schedule(proc4, part4, level=1, bell_fidelity=1.0, psi0=psi0)
        assert abs(sim_clean["noisy_fidelity"] - sim_clean["noiseless_trotter_fidelity"]) < 1e-12

        # Under noisy links (F=0.95), hybrid allocation lifts state fidelity over pure entanglement
        plan4 = compile_hamilton_dqc(proc4, capacities=(2, 2), partition=part4, optimize_bch=False)
        frontier4 = compute_exact_hybrid_pareto(plan4, level=1)
        pure_alloc = frontier4.pure_entanglement()
        hyb_alloc = frontier4.best_for_budget(max_gamma_sq=50.0)
        assert hyb_alloc.remaining_cat_ebits < pure_alloc.remaining_cat_ebits

        obs = PauliString("ZZZZ").to_matrix()
        pure_res = simulate_noisy_hybrid_schedule(
            plan4, pure_alloc.cut_block_indices, level=1, bell_fidelity=0.95, psi0=psi0, observable=obs, total_shots=50000
        )
        hyb_res = simulate_noisy_hybrid_schedule(
            plan4, hyb_alloc.cut_block_indices, level=1, bell_fidelity=0.95, psi0=psi0, observable=obs, total_shots=50000
        )
        assert hyb_res["noisy_state_fidelity"] > pure_res["noisy_state_fidelity"]

        best_noisy = select_noisy_optimal_allocation(frontier4, level=1, bell_fidelity=0.95, total_shots=50000)
        assert best_noisy["best_allocation"].remaining_cat_ebits <= pure_alloc.remaining_cat_ebits

    def test_four_primitive_phase_diagram(self):
        assert classify_dqc_primitive(0.01, cat_ebits_per_step=4, cut_rank=2, level=4, max_gamma_sq=100.0)["winner"] == "pauli_cut"
        assert classify_dqc_primitive(0.8, cat_ebits_per_step=4, cut_rank=2, level=0, max_gamma_sq=100.0)["winner"] in ("cat_telegate", "symplectic_cutrank")
        assert classify_dqc_primitive(0.8, cat_ebits_per_step=4, cut_rank=2, level=8, max_gamma_sq=100.0)["winner"] == "adaptive_rus"
        grid = compute_dqc_phase_diagram(l1_grid=(0.01, 0.5), levels=(1, 8), max_gamma_sq=100.0)
        assert len(grid["winner_grid"]) == 2 and len(grid["winner_grid"][0]) == 2
