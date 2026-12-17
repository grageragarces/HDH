"""Tests for multi-backend lowering: Qiskit/OpenQASM 3, native MBQC, Pi_k^meas RUS, and statevector."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest
from qiskit import qasm3

from hdh.models.base import Model
from hdh.passes.cut import cost as hdh_cut_cost
from hdh.hamilton import (
    BlockMPS,
    Dyadic,
    HamiltonProc,
    Partition,
    binary_entropy,
    block_mps_canonicalize_and_entropies,
    block_mps_l2_error_up_to_phase,
    compile_hamilton_dqc,
    compute_exact_hybrid_pareto,
    emit_distributed_trotter_step,
    emit_mbqc_trotter_step,
    evaluate_noisy_rus_crossover,
    evaluate_plan_rus_vs_cat_vs_hybrid,
    evolve_multirate_block_mps,
    evolve_trotter_block_mps,
    exact_multirate_unitary,
    exact_statevector_evolution,
    mbqc_wire_partitions_for_hdh,
    multirate_o1_statevector,
    multirate_o2_statevector,
    rus_expected_ebits_single_rotation,
    simulate_noisy_rus_single_rotation,
    simulate_rus_pi_meas_exact,
    statevector_error_up_to_phase,
    trotter_o1_statevector,
    trotter_o2_statevector,
    verify_emitted_mbqc_trotter_step,
    verify_emitted_trotter_step_unitary,
    verify_mbqc_cat_burst_statevector,
)


class TestQiskitDistributedEmitter:
    @pytest.mark.parametrize(
        "terms,expected_ebits",
        [
            ([(Dyadic(1, 3), "XX")], 1),
            ([(Dyadic(1, 3), "XX"), (Dyadic(1, 4), "YY")], 2),
            ([(Dyadic(1, 3), "XX"), (Dyadic(1, 4), "YY"), (Dyadic(-1, 5), "ZZ")], 3),
        ],
    )
    def test_kak_bonds_exact_unitary_and_bell_count(self, terms, expected_ebits):
        plan = compile_hamilton_dqc(
            HamiltonProc(2, terms),
            capacities=(1, 1),
            partition=Partition((0, 1)),
            optimize_bch=False,
        )
        v = verify_emitted_trotter_step_unitary(plan, level=1)
        assert v["state_l2_error"] < 1e-12
        assert abs(v["ancilla_zero_prob"] - 1.0) < 1e-12
        assert v["emitted_bell_pairs"] == v["predicted_cat_ebits"] == expected_ebits

    def test_3qpu_fanin_and_symplectic_clique_emission_exact(self):
        proc = HamiltonProc(
            6,
            [
                (Dyadic(1, 4), "XXIIZZ"),
                (Dyadic(1, 5), "XXIIYY"),
                (Dyadic(1, 5), "XIZIYI"),
                (Dyadic(1, 4), "ZZIIII"),
                (Dyadic(1, 4), "IIXXII"),
            ],
        )
        plan = compile_hamilton_dqc(
            proc,
            capacities=(2, 2, 2),
            partition=Partition((0, 0, 1, 1, 2, 2)),
            optimize_bch=False,
        )
        v = verify_emitted_trotter_step_unitary(plan, level=1)
        assert v["state_l2_error"] < 1e-12
        assert abs(v["ancilla_zero_prob"] - 1.0) < 1e-12
        assert v["emitted_bell_pairs"] == v["predicted_cat_ebits"]

    @pytest.mark.parametrize(
        "terms,assignment",
        [
            ([(-0.15, "XXX"), (0.2, "ZZX")], (0, 1, 2)),
            ([(-0.15, "ZZX"), (-0.05, "ZXZ")], (0, 1, 2)),
            ([(0.06, "XIYZ"), (0.04, "XIZX"), (0.03, "YIZZ")], (0, 1, 1, 2)),
            # Keeps a term on all three QPUs after diagonalizing.
            ([(-0.05, "ZXY"), (0.1, "ZZX"), (0.06, "ZYZ")], (0, 1, 2)),
        ],
    )
    def test_clique_terms_sharing_an_anchor_across_different_qpu_pairs(self, terms, assignment):
        # Diagonalizing these leaves terms such as IZZ and ZIZ, which share a qubit but reach
        # different QPUs, so one Bell pair cannot serve both.
        plan = compile_hamilton_dqc(
            HamiltonProc.from_pauli_list([(p, c) for c, p in terms]),
            capacities=tuple(assignment.count(q) for q in sorted(set(assignment))),
            partition=Partition(assignment),
            optimize_bch=False,
        )
        assert [b.kind for b in plan.blocks] == ["symplectic_clique"]
        v = verify_emitted_trotter_step_unitary(plan, level=1)
        assert v["state_l2_error"] < 1e-12
        assert abs(v["ancilla_zero_prob"] - 1.0) < 1e-12
        assert v["emitted_bell_pairs"] == v["predicted_cat_ebits"]

    def test_random_hamiltonians_on_three_qpus_are_emitted_exactly(self):
        rng = np.random.default_rng(7)
        cliques = 0
        for _ in range(60):
            terms = {"".join(rng.choice(list("XYZ"), 3)): float(rng.uniform(0.03, 0.2)) for _ in range(4)}
            plan = compile_hamilton_dqc(
                HamiltonProc.from_pauli_list(list(terms.items())),
                capacities=(1, 1, 1),
                partition=Partition((0, 1, 2)),
                optimize_bch=False,
            )
            cliques += any(b.kind == "symplectic_clique" for b in plan.blocks)
            v = verify_emitted_trotter_step_unitary(plan, level=1)
            assert v["state_l2_error"] < 1e-10, terms
            assert v["emitted_bell_pairs"] == v["predicted_cat_ebits"], terms
        assert cliques >= 20

    def test_cat_burst_must_span_one_pair_of_qpus(self):
        plan = compile_hamilton_dqc(
            HamiltonProc.from_pauli_list([("IZZ", 0.1), ("ZIZ", 0.1)]),
            capacities=(1, 1, 1),
            partition=Partition((0, 1, 2)),
            optimize_bch=False,
        )
        merged = replace(plan.blocks[0], terms=[t for b in plan.blocks for t in b.terms])
        with pytest.raises(ValueError, match="same two QPUs"):
            emit_distributed_trotter_step(replace(plan, blocks=[merged]))

    def test_hybrid_dynamic_feedforward_openqasm3_export(self):
        proc = HamiltonProc(
            4,
            [
                (Dyadic(1, 2), "XXII"),
                (Dyadic(1, 3), "IXXI"),
                (Dyadic(1, 7), "ZIIZ"),
                (Dyadic(1, 8), "YIIY"),
            ],
        )
        part = Partition((0, 0, 1, 1))
        plan = compile_hamilton_dqc(proc, capacities=(2, 2), partition=part, optimize_bch=False)
        alloc = compute_exact_hybrid_pareto(plan, level=None).best_for_budget(50.0)
        assert alloc.remaining_cat_ebits < plan.cat_ebits_per_step

        em = emit_distributed_trotter_step(
            plan, level=2, allocation=alloc, dynamic_feedforward=True
        )
        assert em.bell_pairs_consumed == alloc.remaining_cat_ebits
        assert em.cut_blocks_omitted == len(alloc.cut_block_indices)
        qasm_str = qasm3.dumps(em.circuit)
        assert "OPENQASM 3" in qasm_str
        assert "measure" in qasm_str and "if (" in qasm_str


class TestNativeMBQCEmitter:
    @pytest.mark.parametrize("thetas", [[0.37, -0.52], [0.0, 0.41], [0.785, -0.785]])
    def test_mbqc_cat_burst_16_branch_statevector_proof(self, thetas):
        proof = verify_mbqc_cat_burst_statevector(thetas)
        assert proof["n_branches_verified"] == 16
        assert abs(proof["total_probability"] - 1.0) < 1e-14
        assert proof["max_branch_l2_error"] < 1e-14
        assert proof["cross_qpu_cz_edges"] == 1

    def test_mbqc_lowering_satisfies_hdh_model_and_exact_cz_cut(self):
        proc = HamiltonProc(
            6,
            [
                (Dyadic(1, 3), "XXIIII"),
                (Dyadic(1, 3), "IIXXII"),
                (Dyadic(1, 4), "IIXYII"),
                (Dyadic(1, 7), "ZIIIIZ"),
                (Dyadic(1, 4), "XIZIYI"),
            ],
        )
        part = Partition((0, 0, 1, 1, 2, 2))
        plan = compile_hamilton_dqc(proc, capacities=(2, 2, 2), partition=part, optimize_bch=False)
        alloc = compute_exact_hybrid_pareto(plan, level=None).best_for_budget(50.0)

        for cur_alloc, expected_cz in [
            (None, plan.cat_ebits_per_step),
            (alloc, alloc.remaining_cat_ebits),
        ]:
            em = emit_mbqc_trotter_step(plan, allocation=cur_alloc)
            assert isinstance(em.mbqc, Model)
            g = em.mbqc.build_hdh()
            # Check HDH Model Protocol invariants on emitted MBQC graph
            for edge in g.hyperedges:
                if g.hyperedge_types[edge] == "q":
                    assert all(g.node_types[n] == "q" for n in edge)
            # Live hdh.passes.cut.cost must match cross_qpu_cz_edges exactly
            q_cut, _ = hdh_cut_cost(g, mbqc_wire_partitions_for_hdh(g, em, 3))
            assert em.cross_qpu_cz_edges == q_cut == expected_cz


    @pytest.mark.parametrize("level", [0, 2])
    @pytest.mark.parametrize(
        "terms,assignment,kinds",
        [
            ([("XYZ", 0.1), ("YIZ", -0.07), ("IYI", 0.2)], (0, 0, 0), {"local"}),
            ([("XYZ", 0.1), ("XYX", 0.07), ("XYY", 0.2)], (0, 0, 1), {"cat_burst"}),
            ([("XX", 0.1), ("YY", -0.07)], (0, 1), {"bell_merged"}),
            ([("XX", 0.1), ("YY", -0.07), ("ZZ", 0.2)], (0, 1), {"bell_merged"}),
            ([("XYZY", 0.1)], (0, 1, 2, 2), {"multi_qpu"}),
            ([("XXX", -0.15), ("ZZX", 0.2)], (0, 1, 2), {"symplectic_clique"}),
            ([("XIYZ", 0.06), ("XIZX", 0.04), ("YIZZ", 0.03)], (0, 1, 1, 2), {"symplectic_clique"}),
            ([("ZXY", -0.05), ("ZZX", 0.1), ("ZYZ", 0.06)], (0, 1, 2), {"symplectic_clique"}),
            ([("XII", 0.12), ("IXI", 0.15), ("ZZI", 0.2), ("YIY", 0.03), ("XYZ", 0.06)], (0, 1, 2),
             {"local", "cat_burst", "multi_qpu"}),
        ],
    )
    def test_pattern_runs_and_matches_the_exact_step(self, terms, assignment, kinds, level):
        plan = compile_hamilton_dqc(
            HamiltonProc.from_pauli_list(terms),
            capacities=tuple(assignment.count(q) for q in sorted(set(assignment))),
            partition=Partition(assignment),
            optimize_bch=False,
        )
        assert {b.kind for b in plan.blocks} == kinds
        v = verify_emitted_mbqc_trotter_step(plan, level=level)
        assert v["state_l2_error"] < 1e-12
        assert v["cross_qpu_cz_edges"] == v["predicted_cat_ebits"]

        pattern = emit_mbqc_trotter_step(plan, level=level)
        graph = pattern.mbqc.build_hdh()
        bins = mbqc_wire_partitions_for_hdh(graph, pattern, plan.partition.n_qpus)
        assert hdh_cut_cost(graph, bins)[0] == plan.cat_ebits_per_step

    def test_every_measurement_outcome_gives_the_same_state(self):
        plan = compile_hamilton_dqc(
            HamiltonProc.from_pauli_list([("YX", 0.11), ("ZI", 0.2)]),
            capacities=(1, 1),
            partition=Partition((0, 1)),
            optimize_bch=False,
        )
        pattern = emit_mbqc_trotter_step(plan)
        psi = np.array([0.5, 0.1 + 0.4j, -0.3j, 0.2 - 0.6j])
        psi /= np.linalg.norm(psi)
        expected = plan.scheduled_proc.trotter_step_unitary(0) @ psi
        assert pattern.measurements == 9
        for branch in itertools.product((0, 1), repeat=pattern.measurements):
            outcomes, p_ones = iter(branch), []
            out = pattern._run(psi, lambda p_one: p_ones.append(p_one) or next(outcomes))
            assert np.allclose(p_ones, 0.5)  # the outcomes say nothing about the state
            assert abs(np.vdot(expected, out)) == pytest.approx(1, abs=1e-12)

    def test_commands_and_model_describe_the_same_pattern(self):
        plan = compile_hamilton_dqc(
            HamiltonProc.from_pauli_list([("XXX", -0.15), ("ZZX", 0.2), ("IYI", 0.1)]),
            capacities=(1, 1, 1),
            partition=Partition((0, 1, 2)),
        )
        pattern = emit_mbqc_trotter_step(plan)
        model = pattern.mbqc.pattern
        assert model[:3] == [("N", [], w) for w in pattern.input_wires]
        assert len(model) == 3 + len(pattern.commands)
        for (kind, reads, makes), command in zip(model[3:], pattern.commands):
            assert kind == command.kind
            assert (reads, makes) == {
                "N": ([], command.wires[0]),
                "E": (list(command.wires), command.wires[-1]),
                "M": (list(command.wires), command.outcome),
                "C": ([command.outcome], f"corr_{command.outcome}"),
            }[kind]

    def test_simulate_arguments(self):
        plan = compile_hamilton_dqc(
            HamiltonProc.from_pauli_list([("XX", 0.1)]), capacities=(1, 1)
        )
        pattern = emit_mbqc_trotter_step(plan)
        assert np.array_equal(pattern.simulate(seed=3), pattern.simulate([1, 0, 0, 0], seed=3))
        with pytest.raises(ValueError, match="4 amplitudes"):
            pattern.simulate([1, 0])


class TestCertifiedAdaptiveRUS:
    def test_binary_entropy_and_analytic_rus_properties(self):
        assert binary_entropy(0.0) == 0.0
        assert binary_entropy(1.0) == 0.0
        assert abs(binary_entropy(0.5) - 1.0) < 1e-15
        assert abs(binary_entropy(0.2) - binary_entropy(0.8)) < 1e-15

        r0 = rus_expected_ebits_single_rotation(0.0)
        assert r0["expected_ebits_entropy"] == 0.0
        r_big = rus_expected_ebits_single_rotation(1.0)
        assert r_big["expected_ebits_entropy"] == 1.0 and r_big["k_max"] == 0

        # m-independent total expected ebits 2^m * E_RUS(theta / 2^m) converges smoothly
        totals = []
        for m in (0, 2, 4, 6, 8):
            r = rus_expected_ebits_single_rotation(0.2 / (1 << m))
            assert r["expected_attempts"] <= 2.0
            assert r["expected_ebits_procrustean"] >= r["expected_ebits_entropy"] - 1e-12
            totals.append((1 << m) * r["expected_ebits_entropy"])
        assert all(t < 1.25 for t in totals)
        assert abs(totals[-1] - totals[-2]) < 0.02

    @pytest.mark.parametrize("m_level", [0, 3, 6])
    def test_pi_meas_rus_monte_carlo_exact_unitary(self, m_level):
        theta = 0.2 / float(1 << m_level)
        mc = simulate_rus_pi_meas_exact(theta, n_trials=300, seed=100 + m_level)
        assert mc["max_trial_l2_error"] < 1e-12
        assert abs(mc["mc_expected_rounds"] - mc["analytic_expected_rounds"]) < 0.35

    def test_hybrid_rus_beats_pure_rus_and_fixed_cat_at_deep_m(self):
        proc = HamiltonProc(
            4,
            [
                (Dyadic(1, 3), "XXII"),
                (Dyadic(1, 3), "IXXI"),
                (Dyadic(1, 7), "ZIIZ"),
                (Dyadic(1, 8), "YIIY"),
            ],
        )
        part = Partition((0, 0, 1, 1))
        plan = compile_hamilton_dqc(proc, capacities=(2, 2), partition=part, optimize_bch=False)
        res = evaluate_plan_rus_vs_cat_vs_hybrid(plan, levels=(0, 4, 8), max_gamma_sq=100.0)
        row8 = res["sweep"][-1]
        assert row8["hybrid_rus_ebits_entropy"] < row8["pure_rus_ebits_entropy"]
        assert row8["fixed_cat_ebits"] > 10.0 * row8["hybrid_rus_ebits_entropy"]

    def test_noisy_rus_hardware_link_models_and_crossover(self):
        # Single-rotation noisy MC: native weak-state keeps high 2^m survival while bell-converted collapses
        th = 0.2 / 64.0
        mc_nat = simulate_noisy_rus_single_rotation(th, bell_fidelity=0.99, noise_model="native_weak_state", n_trials=200)
        mc_bell = simulate_noisy_rus_single_rotation(th, bell_fidelity=0.99, noise_model="bell_converted", n_trials=200)
        assert (mc_nat["mean_fidelity"] ** 64) > 0.95
        assert (mc_bell["mean_fidelity"] ** 64) < 0.30

        proc = HamiltonProc(
            4,
            [
                (Dyadic(1, 3), "XXII"),
                (Dyadic(1, 3), "IXXI"),
                (Dyadic(1, 7), "ZIIZ"),
                (Dyadic(1, 8), "YIIY"),
            ],
        )
        part = Partition((0, 0, 1, 1))
        plan = compile_hamilton_dqc(proc, capacities=(2, 2), partition=part, optimize_bch=False)
        cross = evaluate_noisy_rus_crossover(plan, fidelities=(0.99,), levels=(0, 2, 4, 6, 8))
        c99 = cross["by_fidelity"]["0.990"]
        assert c99["m_cross_native_over_hybrid_cat"] is not None
        row8 = c99["curves"][-1]
        assert row8["survival_hybrid_rus_native"] > row8["survival_hybrid_cat"]
        assert row8["survival_hybrid_cat"] > row8["survival_bell_converted_rus"]


class TestBitwiseStatevectorPropagator:
    def test_matches_dense_matrices_for_exact_trotter_and_multirate(self):
        proc = HamiltonProc(
            4,
            [
                (Dyadic(1, 3), "XXII"),
                (Dyadic(1, 3), "YYII"),
                (Dyadic(1, 4), "IIZZ"),
                (Dyadic(1, 5), "IXXI"),
                (Dyadic(1, 6), "ZIIZ"),
            ],
        )
        part = Partition((0, 0, 1, 1))
        plan = compile_hamilton_dqc(proc, capacities=(2, 2), partition=part, optimize_bch=False)
        rng = np.random.default_rng(123)
        psi0 = rng.normal(size=16) + 1j * rng.normal(size=16)
        psi0 /= np.linalg.norm(psi0)

        # Exact expm_multiply vs dense expm
        assert np.linalg.norm(exact_statevector_evolution(proc, psi0) - (proc.exact_unitary() @ psi0)) < 1e-13
        # O1 Trotter vs dense
        assert np.linalg.norm(
            trotter_o1_statevector(plan.scheduled_proc, psi0, r=4)
            - (plan.scheduled_proc.trotter_unitary(2) @ psi0)
        ) < 1e-13
        # Multi-rate O1 vs dense exact_multirate_unitary, and loc-outer Strang O2 vs dense
        u_mr1 = exact_multirate_unitary(plan.h_loc, plan.h_cut, m_cut=2, delta=1, order=1)
        u_loc_half = np.linalg.matrix_power(plan.h_loc.trotter_step_unitary(3, order=2), 2)
        u_cut_full = plan.h_cut.trotter_step_unitary(1, order=2)
        u_mr2_loc_outer = np.linalg.matrix_power(u_loc_half @ u_cut_full @ u_loc_half, 2)
        assert np.linalg.norm(multirate_o1_statevector(plan.h_loc, plan.h_cut, psi0, r_cut=4, delta=1) - (u_mr1 @ psi0)) < 1e-13
        assert np.linalg.norm(multirate_o2_statevector(plan.h_loc, plan.h_cut, psi0, r_cut=2, delta=1) - (u_mr2_loc_outer @ psi0)) < 1e-13

        # O2 converges faster than O1
        psi_ex = exact_statevector_evolution(proc, psi0)
        e_o1 = statevector_error_up_to_phase(trotter_o1_statevector(proc, psi0, r=4), psi_ex)
        e_o2 = statevector_error_up_to_phase(trotter_o2_statevector(proc, psi0, r=4), psi_ex)
        assert e_o2 < e_o1

    def test_12_qubit_matrix_free_smoke(self):
        n = 12
        terms = [
            (Dyadic(1, 4), "I" * i + "XX" + "I" * (n - i - 2)) for i in range(n - 1)
        ] + [
            (Dyadic(1, 4), "I" * i + "ZZ" + "I" * (n - i - 2)) for i in range(n - 1)
        ]
        proc = HamiltonProc(n, terms)
        rng = np.random.default_rng(7)
        psi0 = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        psi0 /= np.linalg.norm(psi0)
        psi_ex = exact_statevector_evolution(proc, psi0)
        psi_o2 = trotter_o2_statevector(proc, psi0, r=4)
        assert abs(np.linalg.norm(psi_ex) - 1.0) < 1e-12
        assert statevector_error_up_to_phase(psi_o2, psi_ex) < 0.2

    def test_qpu_aligned_block_mps_exact_and_entanglement(self):
        # 6-qubit 3-QPU (2x2x2) workload with intra-QPU, 2-QPU, and 3-QPU long-range k-local terms
        proc = HamiltonProc(
            6,
            [
                (Dyadic(1, 3), "XXIIII"),
                (Dyadic(1, 3), "IIYYII"),
                (Dyadic(1, 3), "IIIIZZ"),
                (Dyadic(1, 5), "IXXIII"),
                (Dyadic(1, 5), "IIIYYI"),
                (Dyadic(1, 6), "XIZIYI"),
            ],
        )
        part = Partition((0, 0, 1, 1, 2, 2))
        plan = compile_hamilton_dqc(proc, capacities=(2, 2, 2), partition=part, optimize_bch=False)

        mps0 = BlockMPS.from_product_state(part, probe_seed=42, mode="hf_excited")
        psi0 = mps0.to_statevector()

        mps_o1 = evolve_trotter_block_mps(plan.scheduled_proc, mps0, r=2, order=1, max_chi=32)
        mps_o2 = evolve_trotter_block_mps(plan.scheduled_proc, mps0, r=2, order=2, max_chi=32)
        mps_mr = evolve_multirate_block_mps(
            plan.h_loc, plan.h_cut, mps0, r_cut=2, delta=1, order=2, max_chi=32
        )

        psi_o1 = trotter_o1_statevector(plan.scheduled_proc, psi0, r=2)
        psi_o2 = trotter_o2_statevector(plan.scheduled_proc, psi0, r=2)
        psi_mr = multirate_o2_statevector(plan.h_loc, plan.h_cut, psi0, r_cut=2, delta=1)

        assert statevector_error_up_to_phase(mps_o1.to_statevector(), psi_o1) < 1e-12
        assert statevector_error_up_to_phase(mps_o2.to_statevector(), psi_o2) < 1e-12
        assert statevector_error_up_to_phase(mps_mr.to_statevector(), psi_mr) < 1e-12

        # Exact O(K d chi^3) Block-MPS inner product matches full statevector L2 distance
        d_mps = block_mps_l2_error_up_to_phase(mps_o1, mps_o2)
        d_sv = statevector_error_up_to_phase(psi_o1, psi_o2)
        assert abs(d_mps - d_sv) < 1e-12

        # Canonical Schmidt entropies across the 2 inter-QPU cuts are non-negative and bounded
        ent = block_mps_canonicalize_and_entropies(mps_o2)
        assert len(ent["inter_qpu_entropies_ebits"]) == 2
        assert ent["sum_inter_qpu_entropy_ebits"] > 0.0
        assert ent["sum_inter_qpu_entropy_ebits"] < 2.0
