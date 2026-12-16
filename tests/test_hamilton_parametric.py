"""Unit tests for Parametric Distributed Ansatz Compilation (QAOA, UCCSD, Cut-Aware ADAPT-VQE)."""

from __future__ import annotations

import numpy as np

from hdh.passes.cut import cost as hdh_cut_cost
from hdh.hamilton import (
    Dyadic,
    HamiltonProc,
    ParametricDistributedAnsatz,
    ParametricOperator,
    Partition,
    PauliString,
    build_qaoa_parametric_ansatz,
    build_uccsd_fermionic_pool,
    mo_integrals_to_mapped_hamilton_proc,
    run_distributed_adapt_vqe,
)


def test_qaoa_parametric_skeleton_and_live_hdh_cut_cost():
    edges = []
    for cl in range(4):
        base = cl * 4
        for i in range(4):
            for j in range(i + 1, 4):
                edges.append((base + i, base + j, 0.9))
    for c1 in range(4):
        for c2 in range(c1 + 1, 4):
            edges.append((c1 * 4, c2 * 4, 0.55))
            edges.append((c1 * 4 + 1, c2 * 4 + 1, 0.05))
            edges.append((c1 * 4 + 2, c2 * 4 + 2, 0.06))

    part = Partition(tuple(q // 4 for q in range(16)))
    qaoa = build_qaoa_parametric_ansatz(16, edges, p_layers=2, capacities=(4, 4, 4, 4), partition=part)
    # Zero angles -> 0 ebits automatically!
    snap0 = qaoa.reallocate_for_parameters([0.0, 0.0, 0.0, 0.0], max_gamma_sq=100.0)
    assert snap0.remaining_cat_ebits == 0

    snap_lo = qaoa.reallocate_for_parameters([0.22, 0.4, 0.22, 0.4], max_gamma_sq=100.0, cutting_mode="lo")
    snap_jl = qaoa.reallocate_for_parameters([0.22, 0.4, 0.22, 0.4], max_gamma_sq=100.0, cutting_mode="joint_locc_global")
    assert snap_jl.remaining_cat_ebits <= snap_lo.remaining_cat_ebits < qaoa.total_pure_cat_ebits
    g, psets = qaoa.to_hdh_graph(snap_jl)
    qc, cc = hdh_cut_cost(g, psets)
    assert int(round(qc)) == snap_jl.remaining_cat_ebits
    assert int(round(cc)) == len(snap_jl.cut_op_indices)


def test_uccsd_pool_and_cut_aware_adapt_vqe():
    # Synthetic 2-dimer 4-orbital (8q, 2x4 QPUs) molecular Hamiltonian with strong intra-QPU & weak inter-QPU terms
    h_mo = np.array(
        [
            [-0.9, -0.55, -0.04, 0.0],
            [-0.55, -0.9, 0.0, -0.04],
            [-0.04, 0.0, -0.9, -0.55],
            [0.0, -0.04, -0.55, -0.9],
        ],
        dtype=float,
    )
    g_chem = np.zeros((4, 4, 4, 4), dtype=float)
    for p in range(4):
        g_chem[p, p, p, p] = 0.85
    for p, q in ((0, 1), (2, 3)):
        g_chem[p, p, q, q] = g_chem[q, q, p, p] = 0.50
        g_chem[p, q, p, q] = g_chem[p, q, q, p] = g_chem[q, p, p, q] = g_chem[q, p, q, p] = 0.14
    for p, q in ((0, 2), (1, 3)):
        g_chem[p, p, q, q] = g_chem[q, q, p, p] = 0.12
        g_chem[p, q, p, q] = g_chem[p, q, q, p] = g_chem[q, p, p, q] = g_chem[q, p, q, p] = 0.02

    proc, shift = mo_integrals_to_mapped_hamilton_proc(
        h_mo, g_chem, e_nuc=1.0, mapping="jw", dyadic_bits=12, coeff_cutoff=1e-5
    )
    H_mat = proc.hamiltonian_matrix()
    psi_ref = np.zeros(256, dtype=np.complex128)
    psi_ref[int("10011001", 2)] = 1.0
    part = Partition((0, 0, 0, 0, 1, 1, 1, 1))
    pool = build_uccsd_fermionic_pool(n_orb=4, n_occ=2, include_generalized=True)
    assert len(pool) >= 24

    r_cut = run_distributed_adapt_vqe(
        H_mat, shift, psi_ref, pool, capacities=(4, 4), partition=part,
        max_iters=14, comm_penalty=3.0, max_gamma_sq=100.0, use_joint_locc=True
    )
    init_err_mha = abs(r_cut["e_init_ha"] - r_cut["e_fci_ha"]) * 1000.0
    assert r_cut["final_err_mha"] < 10.0 and r_cut["final_err_mha"] < 0.02 * init_err_mha
    assert r_cut["final_hybrid_joint_locc_ebits"] <= r_cut["final_pure_cat_ebits"]
    assert r_cut["final_seam_s_half_bits"] >= 0.0
    g, psets = r_cut["final_ansatz"].to_hdh_graph(r_cut["final_snapshot"])
    qc, _ = hdh_cut_cost(g, psets)
    assert int(round(qc)) == r_cut["final_hybrid_joint_locc_ebits"]
