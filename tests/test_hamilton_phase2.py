"""Unit tests for Phase-2 HDH Hamiltonian extensions:
  - Joint Multi-Gate LOCC Cutting (Schmitt-Piveteau-Sutter Quantum 2025)
  - Dynamic TeleData + TeleGate Qubit Migration in HDH
  - Jordan-Wigner, Global Bravyi-Kitaev, and QPU-Aligned Block-BK mappings
  - Localized CS-Decomposed Distributed Double Factorization
  - Discrete-Event Photonic Link-Layer & Finite-Buffer Distillation Latency
"""

from __future__ import annotations

import numpy as np
import pytest

from hdh.passes.cut import cost as hdh_cut_cost
from hdh.hamilton import (
    Dyadic,
    HamiltonProc,
    Partition,
    PhotonicHardwareProfile,
    bbpssw_round,
    benchmark_plan_photonic_wallclock,
    build_2d_grid_partitions,
    build_bk_matrix,
    build_block_bk_matrix,
    build_dynamic_hamilton_hdh,
    build_jw_matrix,
    compile_distributed_double_factorization,
    compile_hamilton_dqc,
    compute_exact_hybrid_pareto,
    cs_decomposition_cross_qpu_angles,
    distillation_plan,
    double_factorize_integrals,
    mo_integrals_to_mapped_hamilton_proc,
    optimize_dynamic_teledata_telegate,
    verify_joint_locc_qpd_exact,
)


def test_joint_locc_constructive_qpd_and_knapsack_pareto():
    v = verify_joint_locc_qpd_exact([0.14, 0.22, 0.08])
    assert v["reconstruction_error"] < 1e-14
    assert v["min_eig_rho_pos"] >= -1e-14
    assert v["min_eig_rho_neg"] >= -1e-14
    assert abs(v["gamma_joint_locc"] - v["gamma_l1_constructive"]) < 1e-13
    assert v["gamma_joint_locc"] < v["gamma_indep_lo"]

    proc = HamiltonProc(
        6,
        [
            (Dyadic(1, 3), "XXIIII"),
            (Dyadic(1, 3), "IIIXX I".replace(" ", "")),
            (Dyadic(1, 6), "XIIXII"),
            (Dyadic(1, 6), "IXIIXI"),
            (Dyadic(1, 6), "IIXIIX"),
            (Dyadic(1, 7), "ZIIZII"),
            (Dyadic(1, 7), "IZIIZI"),
            (Dyadic(1, 7), "IIZIIZ"),
        ],
    )
    part = Partition((0, 0, 0, 1, 1, 1))
    plan = compile_hamilton_dqc(proc, capacities=(3, 3), partition=part, optimize_bch=False)
    f_lo = compute_exact_hybrid_pareto(plan, level=None, cutting_mode="lo")
    f_jl = compute_exact_hybrid_pareto(plan, level=None, cutting_mode="joint_locc_global")
    a_lo = f_lo.best_for_budget(100.0)
    a_jl = f_jl.best_for_budget(100.0)
    assert a_jl.remaining_cat_ebits <= a_lo.remaining_cat_ebits
    assert f_jl.pure_cutting().log_gamma_sq < f_lo.pure_cutting().log_gamma_sq


def test_dynamic_teledata_telegate_viterbi_and_live_hdh_cut():
    L = 4
    n = L * L
    horiz, vert = [], []
    for r in range(L):
        for c in range(L):
            q = r * L + c
            if c + 1 < L:
                for p in ("X", "Y", "Z"):
                    s = ["I"] * n
                    s[q] = p
                    s[q + 1] = p
                    horiz.append((Dyadic(1, 4), "".join(s)))
            if r + 1 < L:
                for p in ("X", "Y", "Z"):
                    s = ["I"] * n
                    s[q] = p
                    s[q + L] = p
                    vert.append((Dyadic(1, 4), "".join(s)))
    p_row, p_col = build_2d_grid_partitions(L, L)
    dyn = optimize_dynamic_teledata_telegate(
        [("horiz", HamiltonProc(n, horiz)), ("vert", HamiltonProc(n, vert))],
        capacities=(4, 4, 4, 4),
        candidate_partitions=[p_row, p_col],
        mode="ping_pong",
    )
    assert dyn.best_static_ebits == 36
    assert dyn.total_ebits == 12
    assert dyn.total_teledata_ebits == 12
    assert dyn.total_telegate_ebits == 0
    g, psets, summ = build_dynamic_hamilton_hdh(dyn)
    q_cut, _ = hdh_cut_cost(g, psets)
    assert int(round(q_cut)) == dyn.total_ebits == summ["expected_quantum_cut_ebits"]


def test_fermion_mappings_isospectral_without_pyscf():
    rng = np.random.default_rng(12)
    n_orb = 3
    A = rng.normal(size=(n_orb, n_orb))
    h_mo = 0.5 * (A + A.T)
    # Build positive semidefinite symmetric chemist ERI tensor V_{pqrs} = sum_m G_m[p,q] G_m[r,s]
    g_chem = np.zeros((n_orb, n_orb, n_orb, n_orb), dtype=float)
    for _ in range(4):
        M = rng.normal(size=(n_orb, n_orb)) * 0.25
        M = 0.5 * (M + M.T)
        g_chem += np.einsum("pq,rs->pqrs", M, M)

    eigs = {}
    for mn in ("jw", "bk", "block_bk"):
        proc, sh = mo_integrals_to_mapped_hamilton_proc(
            h_mo, g_chem, e_nuc=0.5, mapping=mn, capacities=(2, 2, 2), dyadic_bits=14, coeff_cutoff=1e-7
        )
        eigs[mn] = np.sort(np.linalg.eigvalsh(proc.hamiltonian_matrix() + sh * np.eye(1 << (2 * n_orb))))
    assert float(np.max(np.abs(eigs["jw"] - eigs["bk"]))) < 1e-11
    assert float(np.max(np.abs(eigs["jw"] - eigs["block_bk"]))) < 1e-11
    assert build_jw_matrix(6).shape == build_bk_matrix(6).shape == build_block_bk_matrix((2, 2, 2)).shape == (6, 6)


def test_localized_cs_double_factorization_exact_synthetic():
    rng = np.random.default_rng(99)
    n_orb = 8
    A = rng.normal(size=(n_orb, n_orb)) * 0.3
    h_mo = 0.5 * (A + A.T)
    g_chem = np.zeros((n_orb, n_orb, n_orb, n_orb), dtype=float)
    # Two mostly-localized QPU clusters with weak cross-talk
    for k in range(6):
        M = np.zeros((n_orb, n_orb))
        blk = slice(0, 4) if k < 3 else slice(4, 8)
        R = rng.normal(size=(4, 4)) * 0.35
        M[blk, blk] = 0.5 * (R + R.T)
        M += 0.03 * (rng.normal(size=(n_orb, n_orb)))
        M = 0.5 * (M + M.T)
        g_chem += np.einsum("pq,rs->pqrs", M, M)

    orb_qpu = [0, 0, 0, 0, 1, 1, 1, 1]
    df_mod = double_factorize_integrals(h_mo, g_chem, df_tol=1e-12, gamma_tol=1e-12, orb_qpu=orb_qpu)
    g_rec = np.zeros_like(g_chem)
    for lay in df_mod.layers:
        G = lay.U_orb @ np.diag(lay.eigvals_orb) @ lay.U_orb.T
        g_rec += np.einsum("pq,rs->pqrs", G, G)
    assert float(np.linalg.norm(g_chem - g_rec)) < 1e-12

    res = compile_distributed_double_factorization(df_mod, orb_qpu, max_gamma_sq=100.0, t_sim=0.25)
    assert res["max_cs_reconstruction_error"] < 1e-12
    assert res["total_hdh_cs_joint_locc_ebits"] < res["total_naive_df_ebits"]

    # Direct CS check on random orthogonal matrix across 3 non-square QPUs
    Q, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    cs_out = cs_decomposition_cross_qpu_angles(Q, [0, 0, 1, 1, 2, 2, 2])
    assert cs_out["cs_reconstruction_error"] < 1e-12


def test_photonic_link_distillation_and_wallclock_mc():
    f1, p1 = bbpssw_round(0.96)
    assert f1 > 0.96 and 0.85 < p1 < 1.0
    assert distillation_plan(0.96, rounds=1, buffer_qubits=1)["feasible"] == 0.0
    assert distillation_plan(0.96, rounds=2, buffer_qubits=4)["feasible"] == 1.0

    proc = HamiltonProc(
        4,
        [
            (Dyadic(1, 3), "XXII"),
            (Dyadic(1, 3), "IIZZ"),
            (Dyadic(1, 4), "XIXI"),
            (Dyadic(1, 7), "YIYI"),
            (Dyadic(1, 8), "ZIIZ"),
            (Dyadic(1, 8), "IZZI"),
        ],
    )
    pl = compile_hamilton_dqc(proc, capacities=(2, 2), partition=Partition((0, 0, 1, 1)), optimize_bch=False)
    hw = PhotonicHardwareProfile("IonTrap-200Hz-F96-B4", raw_bell_rate_hz=200.0, raw_bell_fidelity=0.96, buffer_qubits=4)
    res = benchmark_plan_photonic_wallclock(pl, level_m=2, hw=hw, eps_est=0.05, max_gamma_sq=100.0, n_mc_shots=30, seed=5)
    assert res["best_hybrid"]["wall_clock_time_s"] <= res["best_pure"]["wall_clock_time_s"] * 1.1
    assert res["best_hybrid_ebits_per_step"] <= pl.cat_ebits_per_step
