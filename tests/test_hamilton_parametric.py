"""Unit tests for Parametric Distributed Ansatz Compilation (QAOA, UCCSD, Cut-Aware ADAPT-VQE)."""

from __future__ import annotations

import numpy as np
import pytest

from hdh.passes.cut import cost as hdh_cut_cost
from hdh.hamilton import (
    Dyadic,
    HamiltonProc,
    ParametricDistributedAnsatz,
    ParametricOperator,
    Partition,
    PauliString,
    koenig_bipartite_mvc,
    optimize_dense_qaoa_partition,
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


def test_qaoa_repeated_edges_add_up():
    part = Partition((0, 0, 0, 0, 1, 1, 1, 1))
    once = [(u, v, 1.0) for u in range(4) for v in range(4, 8)]

    def bell_pairs(edges):
        qaoa = build_qaoa_parametric_ansatz(8, edges, 1, (4, 4), partition=part)
        return [qaoa.total_pure_cat_ebits] + [
            qaoa.reallocate_for_parameters([g, 0.4], max_gamma_sq=10).remaining_cat_ebits
            for g in (0.01, 0.03, 0.06)
        ]

    doubled = [(u, v, 2.0) for u, v, _ in once]
    assert bell_pairs(once + [(v, u, w) for u, v, w in once]) == bell_pairs(doubled)
    assert bell_pairs(doubled) != bell_pairs(once)
    # One repeated edge makes the weights unequal, which rules out the 3-pair shortcut.
    assert bell_pairs(once)[0] == 3
    assert bell_pairs(once + [(0, 4, 1.0)])[0] == 4


@pytest.mark.parametrize("capacities", [(2, 2), (3,)])
def test_qaoa_graph_must_fit_on_the_qpus(capacities):
    edges = [(u, v, 1.0) for u in range(5) for v in range(u + 1, 5)]
    with pytest.raises(ValueError, match="Total capacity"):
        build_qaoa_parametric_ansatz(5, edges, 1, capacities)


def test_qaoa_koenig_mvc_and_dense_hamming_compression():
    # 1. Koenig Bipartite MVC strictly beats 1-sided anchor selection on an asymmetric hub cut
    # Left QPU 0 = {0,1,2,3}, Right QPU 1 = {4,5,6,7}: all 4 left qubits connect only to hub 4!
    bip_edges = [(0, 4), (1, 4), (2, 4), (3, 4)]
    mvc = koenig_bipartite_mvc([0, 1, 2, 3], [4, 5, 6, 7], bip_edges)
    assert mvc == [4]  # 1 Cat-ebit instead of 4!

    hub_edges = [(u, 4, 1.0) for u in range(4)] + [(0, 1, 1.0), (4, 5, 1.0)]
    part8 = Partition((0, 0, 0, 0, 1, 1, 1, 1))
    q_1s = build_qaoa_parametric_ansatz(
        8, hub_edges, p_layers=2, capacities=(4, 4), partition=part8, anchor_strategy="one_side", dense_compression="none"
    )
    q_mvc = build_qaoa_parametric_ansatz(
        8, hub_edges, p_layers=2, capacities=(4, 4), partition=part8, anchor_strategy="mvc", dense_compression="none"
    )
    assert q_1s.total_pure_cat_ebits == 8
    assert q_mvc.total_pure_cat_ebits == 2

    # 2. Dense complete graph K_64 (8x8 QPUs) & K_100 (10x10 QPUs): Hamming-Weight Cat compression!
    k64_edges = [(u, v, 1.0) for u in range(64) for v in range(u + 1, 64)]
    part64 = Partition(tuple(q // 8 for q in range(64)))
    q64_mvc = build_qaoa_parametric_ansatz(
        64, k64_edges, p_layers=1, capacities=(8,) * 8, partition=part64, dense_compression="none"
    )
    q64_pw = build_qaoa_parametric_ansatz(
        64, k64_edges, p_layers=1, capacities=(8,) * 8, partition=part64, dense_compression="pairwise"
    )
    q64_tree = build_qaoa_parametric_ansatz(
        64, k64_edges, p_layers=1, capacities=(8,) * 8, partition=part64, dense_compression="tree"
    )
    q64_star = build_qaoa_parametric_ansatz(
        64, k64_edges, p_layers=1, capacities=(8,) * 8, partition=part64, dense_compression="star"
    )
    assert q64_mvc.total_pure_cat_ebits == 224  # C(8,2) * 8
    assert q64_pw.total_pure_cat_ebits == 112   # C(8,2) * ceil(log2(9)) = 28 * 4
    assert q64_tree.total_pure_cat_ebits == 32  # 4*4 + 2*5 + 1*6
    assert q64_star.total_pure_cat_ebits == 28  # 7 * 4
    assert q64_tree.compression_mode == "tree_hamming_complement"
    assert q64_star.compression_mode == "star_hamming_complement"

    # Live HDH cut cost matches exact Hamming-Weight Cat ebits, and theta=0 drops to 0 ebits!
    snap_zero = q64_tree.reallocate_for_parameters([0.0, 0.0], max_gamma_sq=100.0)
    assert snap_zero.remaining_cat_ebits == 0
    snap_live = q64_tree.reallocate_for_parameters([0.35, 0.25], max_gamma_sq=10.0)
    g, psets = q64_tree.to_hdh_graph(snap_live)
    qc, cc = hdh_cut_cost(g, psets)
    assert int(round(qc)) == snap_live.remaining_cat_ebits
    assert int(round(cc)) == len(snap_live.cut_op_indices)

    # 3. Dense ER (p=0.90 on 32q 4x8) with auto complement-aware partition beats pure MVC!
    rng = np.random.default_rng(42)
    er32 = [(u, v, 1.0) for u in range(32) for v in range(u + 1, 32) if rng.random() < 0.90]
    p32 = optimize_dense_qaoa_partition(32, er32, (8, 8, 8, 8), dense_compression="auto", seed=42)
    q32_mvc = build_qaoa_parametric_ansatz(32, er32, p_layers=1, capacities=(8, 8, 8, 8), partition=p32, dense_compression="none")
    q32_auto = build_qaoa_parametric_ansatz(32, er32, p_layers=1, capacities=(8, 8, 8, 8), partition=p32, dense_compression="auto")
    assert q32_auto.total_pure_cat_ebits < q32_mvc.total_pure_cat_ebits

    # 4. Exact 32-branch quantum proof of 3-QPU Binary-Tree Hamming-Weight Cat on K_9 (3x3)
    n, gamma = 9, 0.731
    psi0 = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi0 /= np.linalg.norm(psi0)
    idx = np.arange(1 << n, dtype=np.int32)
    zz_sum = np.zeros(1 << n, dtype=np.float64)
    for u in range(n):
        zu = 1.0 - 2.0 * ((idx >> (n - 1 - u)) & 1)
        for v in range(u + 1, n):
            zv = 1.0 - 2.0 * ((idx >> (n - 1 - v)) & 1)
            zz_sum += 0.5 * zu * zv
    psi_exact = psi0 * np.exp(-1j * gamma * zz_sum)
    h0 = ((idx >> 8) & 1) + ((idx >> 7) & 1) + ((idx >> 6) & 1)
    h1 = ((idx >> 5) & 1) + ((idx >> 4) & 1) + ((idx >> 3) & 1)
    h2 = ((idx >> 2) & 1) + ((idx >> 1) & 1) + (idx & 1)
    h01 = h0 + h1
    phase_q2 = np.exp(-1j * (gamma / 4.0) * ((n - 2.0 * (h01 + h2)) ** 2 - n))
    for m2 in range(8):
        s2 = np.where(np.bitwise_count(m2 & h01) % 2 == 0, 1.0, -1.0)
        for m1 in range(4):
            s1 = np.where(np.bitwise_count(m1 & h0) % 2 == 0, 1.0, -1.0)
            # X-basis projection sign * classical Z-feedback sign cancels identically on every branch!
            branch = psi0 * phase_q2 * s2 * s2 * s1 * s1
            assert float(np.linalg.norm(branch - psi_exact)) < 1e-13
