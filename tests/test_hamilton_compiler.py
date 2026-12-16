"""Tests for the certified distributed Hamiltonian compiler and native HamiltonModel."""

from __future__ import annotations

import pytest

from hdh.hdh import EdgeRole, HDH, NodeType
from hdh.models.base import Model
from hdh.models.hamilton import (
    HamiltonModel,
    partition_to_hdh_sets,
    trotter_step_to_hdh_circuit,
)
from hdh.passes.cut import compute_cut, cost as hdh_cut_cost, parallelism
from hdh.hamilton import (
    Dyadic,
    HamiltonProc,
    Partition,
    compile_hamilton_dqc,
    exact_multirate_unitary,
    frobenius_distance_up_to_phase,
    select_multirate_delta,
)


def _clustered_xxz_6q(eta_k: int = 4) -> HamiltonProc:
    """Two strongly coupled 3-qubit clusters connected by a weak bond of strength 1/2^eta_k."""
    terms = []
    # Cluster A: qubits 0, 1, 2
    for i, j in ((0, 1), (1, 2)):
        for pa in ("X", "Y", "Z"):
            s = ["I"] * 6
            s[i] = pa
            s[j] = pa
            terms.append((Dyadic(1, 2), "".join(s)))
    # Cluster B: qubits 3, 4, 5
    for i, j in ((3, 4), (4, 5)):
        for pa in ("X", "Y", "Z"):
            s = ["I"] * 6
            s[i] = pa
            s[j] = pa
            terms.append((Dyadic(1, 2), "".join(s)))
    # Weak cross-cut bond (2, 3)
    for pa in ("X", "Y", "Z"):
        s = ["I"] * 6
        s[2] = pa
        s[3] = pa
        terms.append((Dyadic(1, eta_k), "".join(s)))
    return HamiltonProc(6, terms)


class TestCertifiedCompiler:
    @pytest.mark.parametrize(
        "n_qubits,capacities",
        [
            (4, (2, 2)),
            (6, (3, 3)),
            (6, (2, 2, 2)),
            (8, (4, 4)),
            (7, (4, 3)),
        ],
    )
    def test_strict_capacities_and_theorem32_certification(self, n_qubits, capacities):
        terms = []
        for i in range(n_qubits - 1):
            s = ["I"] * n_qubits
            s[i] = "X"
            s[i + 1] = "X"
            terms.append((Dyadic(1, 3), "".join(s)))
            s2 = ["I"] * n_qubits
            s2[i] = "Z"
            s2[i + 1] = "Z"
            terms.append((Dyadic(1, 4), "".join(s2)))
        proc = HamiltonProc(n_qubits, terms)
        plan = compile_hamilton_dqc(proc, capacities=capacities)

        assert plan.certified_equiv is True
        assert plan.scheduled_proc.equiv(proc)
        # Strict capacity check on every QPU
        counts = [0] * len(capacities)
        for qpu in plan.partition.assignment:
            counts[qpu] += 1
        for used, cap in zip(counts, capacities):
            assert used <= cap

    def test_cross_cut_cancellation_eliminates_ebits(self):
        proc = HamiltonProc(
            4,
            [
                (Dyadic(1, 2), "XXII"),
                (Dyadic(1, 2), "IXXI"),
                (Dyadic(1, 2), "IIZZ"),
                (Dyadic(-1, 2), "IXXI"),  # cancels cross-cut term across anticommuting slice
            ],
        )
        plan = compile_hamilton_dqc(proc, capacities=(2, 2), partition=Partition((0, 0, 1, 1)))
        assert plan.certified_equiv is True
        assert plan.cat_ebits_per_step == 0

    def test_kak_exact_bell_merged_bond_ebit_accounting(self):
        part = Partition((0, 1))
        p_xx = HamiltonProc(2, [(Dyadic(1, 3), "XX")])
        p_xxyy = HamiltonProc(2, [(Dyadic(1, 3), "XX"), (Dyadic(1, 4), "YY")])
        p_xyz = HamiltonProc(
            2, [(Dyadic(1, 3), "XX"), (Dyadic(1, 4), "YY"), (Dyadic(-1, 5), "ZZ")]
        )
        assert compile_hamilton_dqc(p_xx, (1, 1), partition=part, optimize_bch=False).cat_ebits_per_step == 1
        assert compile_hamilton_dqc(p_xxyy, (1, 1), partition=part, optimize_bch=False).cat_ebits_per_step == 2
        assert compile_hamilton_dqc(p_xyz, (1, 1), partition=part, optimize_bch=False).cat_ebits_per_step == 3

    def test_multirate_halving_activates_on_clustered_chain_and_improves_accuracy(self):
        proc = _clustered_xxz_6q(eta_k=5)
        part = Partition((0, 0, 0, 1, 1, 1))
        plan = compile_hamilton_dqc(proc, capacities=(3, 3), partition=part, optimize_bch=True)
        d1 = int(plan.multirate_o1["delta_star"])
        d2 = int(plan.multirate_o2["delta_star"])
        assert d1 >= 1 and d2 >= 1

        # Exact unitary accuracy check: multi-rate beats uniform step at identical ebits
        u_ex = proc.exact_unitary()
        err_uniform = frobenius_distance_up_to_phase(
            exact_multirate_unitary(plan.h_loc, plan.h_cut, m_cut=2, delta=0, order=1), u_ex
        )
        err_mr = frobenius_distance_up_to_phase(
            exact_multirate_unitary(plan.h_loc, plan.h_cut, m_cut=2, delta=d1, order=1), u_ex
        )
        assert err_mr < err_uniform * 0.6

        # Selector stays conservative (delta_star == 0) when local Hamiltonian is empty
        empty_loc = HamiltonProc(2, [])
        cut_only = HamiltonProc(2, [(Dyadic(1, 2), "XX"), (Dyadic(1, 2), "ZZ")])
        assert select_multirate_delta(empty_loc, cut_only, order=1)["delta_star"] == 0
        assert select_multirate_delta(empty_loc, cut_only, order=2)["delta_star"] == 0

    def test_stage3_bch_order_2_scheduler_certified_and_preserves_ebits(self):
        proc = _clustered_xxz_6q(eta_k=3).halve(2)
        part = Partition((0, 0, 0, 1, 1, 1))
        pl1 = compile_hamilton_dqc(proc, capacities=(3, 3), partition=part, optimize_bch=True, bch_order=1)
        pl2 = compile_hamilton_dqc(proc, capacities=(3, 3), partition=part, optimize_bch=True, bch_order=2)
        assert pl2.certified_equiv is True
        assert pl2.scheduled_proc.equiv(proc)
        assert pl2.cat_ebits_per_step == pl1.cat_ebits_per_step
        u_ex = proc.exact_unitary()
        err2 = frobenius_distance_up_to_phase(pl2.scheduled_proc.trotter_unitary(1, order=2), u_ex) / 8.0
        assert err2 < 0.25

    def test_64_qubit_8_qpu_scaling_and_certification(self):
        n = 64
        terms = []
        for i in range(n - 1):
            s = ["I"] * n
            s[i] = "X"
            s[i + 1] = "X"
            terms.append((Dyadic(1, 3), "".join(s)))
            s2 = ["I"] * n
            s2[i] = "Z"
            s2[i + 1] = "Z"
            terms.append((Dyadic(1, 4), "".join(s2)))
        proc = HamiltonProc(n, terms)
        plan = compile_hamilton_dqc(proc, capacities=(8,) * 8, optimize_bch=False)
        assert plan.certified_equiv is True
        assert plan.cat_ebits_per_step > 0


class TestNativeHamiltonModelIntegration:
    def test_hamilton_model_protocol_and_live_hdh_cut_cost(self):
        proc = _clustered_xxz_6q(eta_k=4)
        part = Partition((0, 0, 0, 1, 1, 1))
        plan = compile_hamilton_dqc(proc, capacities=(3, 3), partition=part, optimize_bch=True)

        model = HamiltonModel.from_compiled_plan(plan)
        assert isinstance(model, Model)
        graph = model.build_hdh()
        assert isinstance(graph, HDH)

        # Live hdh.passes.cut.cost must match plan.cat_ebits_per_step exactly
        sets = partition_to_hdh_sets(graph, plan.partition)
        q_cut, c_cut = hdh_cut_cost(graph, sets)
        assert q_cut == plan.cat_ebits_per_step
        assert c_cut == 0

        # Entangled hyperedges carry EdgeRole.TELEGATE
        telegate_edges = [
            e for e in graph.hyperedges if graph.edge_role.get(e) == EdgeRole.TELEGATE
        ]
        assert len(telegate_edges) >= 1
        assert all(graph.hyperedge_types[e] == NodeType.QUANTUM for e in telegate_edges)

        # Compatible with standard HDH partitioner and parallelism metric
        parts, cut_val = compute_cut(graph, k=2, cap=3)
        assert cut_val >= 0
        assert set().union(*parts) == graph.nodes
        par = parallelism(graph, sets)
        assert isinstance(par, dict) and len(par) > 0

    def test_hamilton_model_shrinks_hdh_vs_circuit_level_trotter(self):
        proc = HamiltonProc(
            6,
            [
                (Dyadic(1, 3), "XXYYZZ"),
                (Dyadic(1, 4), "XYZXZY"),
                (Dyadic(1, 4), "ZZXXYY"),
                (Dyadic(1, 5), "YYYYXX"),
            ],
        )
        ham_graph = HamiltonModel(proc).build_hdh()
        circ_graph = trotter_step_to_hdh_circuit(proc).build_hdh()
        assert len(ham_graph.hyperedges) == 4
        assert len(circ_graph.hyperedges) > 10 * len(ham_graph.hyperedges)
