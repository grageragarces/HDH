"""Tests for the standard HDH hybrid entanglement + circuit-cutting cutter and pass.

Covers:
  1. Explicit compatibility gating across all five HDH models (HamiltonModel, Circuit,
     MBQC, QW, QCA) plus unsupported opaque gates and custom metadata opt-in.
  2. Exactness of the O(R * E_tot) 0-1 Knapsack DP against exhaustive 2^R brute-force
     enumeration for both LO and Joint-LOCC, plus live `hdh.passes.cut.cost` equality.
  3. Composable usage as both a standalone cutter (`hybrid_knapsack_cutter`) and an
     option beyond existing cutters (`compute_cut(..., hybrid_cut=True)`,
     `metis_telegate(..., hybrid_cut=True)`, and `apply_hybrid_cut`), including
     heterogeneous device capacities and network distances.
  4. Limit & regime tests: shot-budget saturation on maximally entangling cuts,
     noisy-link fidelity crossover, and Hamiltonian m-independent vs. gate-level depth scaling.
"""

from __future__ import annotations

import itertools
import math
import pytest

from hdh.hdh import EdgeRole, HDH, NodeType, Realisation
from hdh.models.circuit import Circuit
from hdh.models.hamilton import HamiltonModel, trotter_step_to_hdh_circuit
from hdh.models.mbqc import MBQC
from hdh.models.qca import QCA
from hdh.models.qw import QW
from hdh.hamilton import Dyadic, HamiltonProc, compile_hamilton_dqc
from hdh.passes.cut import (
    apply_hybrid_cut,
    compute_cut,
    cost as hdh_cut_cost,
    hybrid_knapsack_cutter,
    is_hybrid_cut_compatible,
    metis_telegate,
)


# ---------------------------------------------------------------------------
# 1. Model Compatibility Checks across all 5 HDH Models
# ---------------------------------------------------------------------------


def test_compatibility_across_all_five_models():
    # Compatible: Circuit with supported 2q gates
    c = Circuit()
    c.add_instruction("h", [0])
    c.add_instruction("cx", [0, 1])
    c.add_instruction("rzz", [1, 2], params=[0.15])
    c.add_instruction("cp", [2, 3], params=[0.20])
    c.add_instruction("measure", [3])
    ok, kind = is_hybrid_cut_compatible(c)
    assert ok and kind == "circuit"
    ok_h, kind_h = is_hybrid_cut_compatible(c.build_hdh())
    assert ok_h and kind_h == "circuit"

    # Compatible: MBQC pattern
    m = MBQC()
    for lbl in ("a", "b", "c", "d"):
        m.add_operation("N", [], lbl)
    m.add_operation("E", ["a", "b"], "b")
    m.add_operation("E", ["b", "c"], "c")
    m.add_operation("E", ["c", "d"], "d")
    m.add_operation("M", ["a"], "ma")
    ok, kind = is_hybrid_cut_compatible(m)
    assert ok and kind == "mbqc"

    # Compatible: HamiltonModel (both raw HamiltonProc and compiled plan)
    proc = HamiltonProc(
        4,
        [
            (Dyadic(1, 3), "ZZII"),
            (Dyadic(1, 3), "IIZZ"),
            (Dyadic(1, 6), "IZZI"),
            (Dyadic(1, 7), "IXXI"),
        ],
    )
    hm_raw = HamiltonModel(proc)
    ok, kind = is_hybrid_cut_compatible(hm_raw)
    assert ok and kind == "hamilton"
    plan = compile_hamilton_dqc(proc, capacities=(2, 2))
    hm_plan = HamiltonModel.from_compiled_plan(plan)
    ok_p, kind_p = is_hybrid_cut_compatible(hm_plan)
    assert ok_p and kind_p == "hamilton"

    # Incompatible: QW (Quantum Walk)
    w = QW()
    s1 = w.add_coin("q0")
    s2 = w.add_shift(s1)
    w.add_measurement(s2, "m0")
    ok_qw, reason_qw = is_hybrid_cut_compatible(w)
    assert not ok_qw and "QW" in reason_qw
    ok_qw_h, _ = is_hybrid_cut_compatible(w.build_hdh())
    assert not ok_qw_h
    with pytest.raises(ValueError, match="QW"):
        hybrid_knapsack_cutter(w, k=2, cap=2)
    with pytest.raises(ValueError, match="QW"):
        compute_cut(w.build_hdh(), k=2, cap=2, hybrid_cut=True)
    with pytest.raises(ValueError, match="QW"):
        metis_telegate(w.build_hdh(), 2, 2, hybrid_cut=True)

    # Incompatible: QCA (Quantum Cellular Automata)
    qca = QCA(topology={"A": ["B"], "B": ["A"]}, measurements={"A"}, steps=1)
    ok_qca, reason_qca = is_hybrid_cut_compatible(qca)
    assert not ok_qca and "QCA" in reason_qca
    with pytest.raises(ValueError, match="QCA"):
        hybrid_knapsack_cutter(qca, k=2, cap=1)
    with pytest.raises(ValueError, match="QCA"):
        compute_cut(qca.build_hdh(), k=2, cap=1, hybrid_cut=True)

    # Compatible: 3-qubit CCX / CCZ / CSWAP gates (2-QPU and 3-QPU QPDs)
    for g3 in ("ccx", "ccz", "cswap"):
        c3 = Circuit()
        c3.add_instruction(g3, [0, 1, 2])
        ok3, kind3 = is_hybrid_cut_compatible(c3)
        assert ok3 and kind3 == "circuit"

    # Incompatible: Circuit with unsupported 4-qubit gate or missing rotation param
    c_mcx = Circuit()
    c_mcx.add_instruction("mcx", [0, 1, 2, 3])
    ok_mcx, reason_mcx = is_hybrid_cut_compatible(c_mcx)
    assert not ok_mcx and "mcx" in reason_mcx
    with pytest.raises(ValueError):
        hybrid_knapsack_cutter(c_mcx, k=2, cap=2)

    # Incompatible: a cut gate would run whatever its condition says (#115)
    c_cond = Circuit()
    c_cond.add_instruction("measure", [2], [0])
    c_cond.add_instruction("cx", [0, 1], bits=[0], cond_flag="p")
    ok_cond, reason_cond = is_hybrid_cut_compatible(c_cond)
    assert not ok_cond and "'cx' depends on a measurement" in reason_cond
    with pytest.raises(ValueError, match="'cx' depends on a measurement"):
        hybrid_knapsack_cutter(c_cond, k=2, cap=2)

    c_noparam = Circuit()
    c_noparam.add_instruction("rzz", [0, 1])  # missing params=[theta]
    ok_np, reason_np = is_hybrid_cut_compatible(c_noparam)
    assert not ok_np and "gate_params" in reason_np

    # Custom model opt-in via explicit edge_metadata['cut_log_gamma_sq']
    g_custom = HDH()
    n0 = g_custom.add_node("q0", 0)
    n1 = g_custom.add_node("q1", 0)
    n0p = g_custom.add_node("q0", 1)
    n1p = g_custom.add_node("q1", 1)
    e = g_custom.add_hyperedge({n0, n1, n0p, n1p}, NodeType.QUANTUM, name="my_custom_2q")
    g_custom.edge_metadata[e] = {"cut_log_gamma_sq": 2.0 * math.log(1.2), "cut_alpha_locc": math.log(1.1)}
    ok_c, kind_c = is_hybrid_cut_compatible(g_custom)
    assert ok_c and kind_c == "custom"
    res_c = apply_hybrid_cut(g_custom, [{n0, n0p}, {n1, n1p}], max_gamma_sq=10.0)
    assert res_c.remaining_ebits == 0
    assert res_c.ebits_saved == 1
    assert hdh_cut_cost(res_c.hdh, res_c.partitions) == (0.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Exactness vs Brute-Force Enumeration & Live HDH Cost Invariants
# ---------------------------------------------------------------------------


def test_knapsack_exact_vs_bruteforce_lo_and_joint_locc():
    # 6q circuit split across 2 QPUs {0,1,2} | {3,4,5} with 6 cross-QPU gates of varying angles
    c = Circuit()
    angles = [0.0, 0.04, 0.12, 0.28, 0.60]
    for idx, th in enumerate(angles):
        c.add_instruction("rzz", [idx % 3, 3 + (idx % 3)], params=[th])
    c.add_instruction("cx", [0, 3])
    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] in {"q0", "q1", "q2"}}
    p1 = g.nodes - p0

    for mode in ("lo", "joint_locc"):
        res = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=100.0, cutting_mode=mode)
        # Verify live HDH cut cost matches exactly
        q_cost, c_cost = hdh_cut_cost(res.hdh, res.partitions)
        assert int(round(q_cost)) == res.remaining_ebits
        assert int(round(c_cost)) == len(res.cut_edges)
        assert res.total_ebits == 6
        assert res.gamma_sq <= 100.0 + 1e-9

        # Compare every point on the DP Pareto frontier against exact 2^6 brute-force enumeration
        profs = res.edge_profiles
        brute: dict[int, float] = {}
        for r in range(len(profs) + 1):
            for combo in itertools.combinations(range(len(profs)), r):
                e_saved = sum(profs[i].ebits for i in combo)
                if mode == "lo":
                    lg = sum(profs[i].log_gamma_sq_lo for i in combo)
                else:
                    a_sum = sum(profs[i].alpha_locc for i in combo)
                    lg = 0.0 if a_sum == 0.0 else 2.0 * math.log(2.0 * math.exp(a_sum) - 1.0)
                g2 = math.exp(lg)
                if e_saved not in brute or g2 < brute[e_saved]:
                    brute[e_saved] = g2

        for e_saved, g2_dp in res.pareto_frontier:
            assert g2_dp == pytest.approx(brute[e_saved], rel=1e-9, abs=1e-9)

    # Zero-angle gate is cut for free (gamma_sq == 1.0 even at max_gamma_sq = 1.0!)
    res_zero_budget = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=1.0, cutting_mode="joint_locc")
    assert res_zero_budget.ebits_saved == 1  # only the rzz(0.0) gate
    assert res_zero_budget.gamma_sq == pytest.approx(1.0, abs=1e-12)


def test_joint_locc_strictly_beats_lo_on_parallel_cuts():
    # Two parallel CX gates across QPU 0 | QPU 1:
    #   LO:         gamma^2 = 3^4 = 81 > 60  -> can only cut 1 CX inside budget 60!
    #   Joint-LOCC: gamma^2 = 7^2 = 49 <= 60 -> cuts BOTH CX gates inside budget 60!
    c = Circuit()
    c.add_instruction("cx", [0, 2])
    c.add_instruction("cx", [1, 3])
    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] in {"q0", "q1"}}
    p1 = g.nodes - p0

    res_lo = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=60.0, cutting_mode="lo")
    res_jl = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=60.0, cutting_mode="joint_locc")
    assert res_lo.ebits_saved == 1 and res_lo.remaining_ebits == 1
    assert res_jl.ebits_saved == 2 and res_jl.remaining_ebits == 0
    assert res_jl.gamma_sq == pytest.approx(49.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Composable Cutters, MBQC, HamiltonModel, & Heterogeneous Devices
# ---------------------------------------------------------------------------


def test_composable_hybrid_option_across_cutters_and_models():
    # Circuit via compute_cut(..., hybrid_cut=True), metis_telegate(..., hybrid_cut=True),
    # and standalone hybrid_knapsack_cutter with heterogeneous capacities and distances!
    c = Circuit()
    c.add_instruction("cx", [0, 1])
    c.add_instruction("cx", [2, 3])
    c.add_instruction("cx", [4, 5])
    c.add_instruction("rzz", [1, 2], params=[0.08])
    c.add_instruction("rzz", [3, 4], params=[0.05])
    c.add_instruction("cx", [0, 5])

    dist = [
        [0.0, 1.0, 4.0],
        [1.0, 0.0, 1.0],
        [4.0, 1.0, 0.0],
    ]
    res_std = hybrid_knapsack_cutter(c, k=3, cap=[2, 2, 2], max_gamma_sq=100.0, dist=dist)
    assert res_std.remaining_ebits < res_std.total_ebits
    qc, cc = hdh_cut_cost(res_std.hdh, res_std.partitions)
    assert int(round(qc)) == res_std.remaining_ebits
    assert int(round(cc)) == len(res_std.cut_edges)

    # Option directly on compute_cut (heterogeneous capacities [2, 4])
    g_cc = c.build_hdh()
    parts_cc, hyb_cc = compute_cut(g_cc, k=2, cap=[2, 4], hybrid_cut=True, max_gamma_sq=100.0)
    assert hyb_cc.remaining_ebits <= hyb_cc.total_ebits
    assert int(round(hdh_cut_cost(g_cc, parts_cc)[0])) == hyb_cc.remaining_ebits

    # Option directly on metis_telegate (tests automatic wire-bin lifting!)
    g_mt = c.build_hdh()
    bins, hyb_mt, ok_cap, _method = metis_telegate(g_mt, 2, 3, hybrid_cut=True, max_gamma_sq=100.0)
    assert ok_cap
    assert len(bins) == 2
    assert hyb_mt.remaining_ebits < hyb_mt.total_ebits
    assert int(round(hdh_cut_cost(g_mt, hyb_mt.partitions)[0])) == hyb_mt.remaining_ebits

    # MBQC pattern with 4 cross-QPU E (CZ) edges
    m = MBQC()
    for lbl in ("a0", "a1", "b0", "b1"):
        m.add_operation("N", [], lbl)
    m.add_operation("E", ["a0", "a1"], "a1")
    m.add_operation("E", ["b0", "b1"], "b1")
    m.add_operation("E", ["a0", "b0"], "b0")
    m.add_operation("E", ["a1", "b1"], "b1")
    res_m = hybrid_knapsack_cutter(m, k=2, cap=2, max_gamma_sq=100.0, cutting_mode="joint_locc")
    assert res_m.model_kind == "mbqc"
    assert res_m.total_ebits == 2
    assert res_m.remaining_ebits == 0
    assert res_m.gamma_sq == pytest.approx(49.0, rel=1e-9)
    assert hdh_cut_cost(res_m.hdh, res_m.partitions) == (0.0, 2.0)

    # HamiltonModel: m-independent cutting through the unified cutter!
    proc = HamiltonProc(
        4,
        [
            (Dyadic(1, 2), "ZZII"),
            (Dyadic(1, 2), "IIZZ"),
            (Dyadic(1, 3), "IZZI"),      # strong cross-cut
            (Dyadic(1, 64), "IXXI"),     # weak cross-cut
            (Dyadic(1, 64), "ZIIZ"),     # weak cross-cut
        ],
    )
    hm = HamiltonModel(proc)
    res_hm = hybrid_knapsack_cutter(hm, k=2, cap=2, max_gamma_sq=100.0)
    assert res_hm.model_kind == "hamilton"
    assert res_hm.is_m_independent
    assert res_hm.ebits_saved >= 2
    assert int(round(hdh_cut_cost(res_hm.hdh, res_hm.partitions)[0])) == res_hm.remaining_ebits


# ---------------------------------------------------------------------------
# 4. Limit & Regime Tests (Saturation, Noisy Crossover, Depth Scaling)
# ---------------------------------------------------------------------------


def test_limit_high_entanglement_shot_budget_saturation():
    # Stress test: 8 qubits, 12 maximally entangling CX gates crossing QPU 0 | QPU 1.
    # Under Joint-LOCC, cutting k CX gates costs (2^(k+1) - 1)^2:
    #   k=1 -> 9, k=2 -> 49 <= 100, k=3 -> 225 > 100.
    # The cutter MUST saturate cleanly at k=2 (keeping 10 CX gates entangled) and never exceed budget!
    c = Circuit()
    for rep in range(3):
        for q in range(4):
            c.add_instruction("cx", [q, 4 + q])
    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] in {"q0", "q1", "q2", "q3"}}
    p1 = g.nodes - p0

    res = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=100.0, cutting_mode="joint_locc")
    assert res.total_ebits == 12
    assert res.ebits_saved == 2
    assert res.remaining_ebits == 10
    assert res.gamma_sq == pytest.approx(49.0, rel=1e-9)
    assert all(res.hdh.edge_role[e] == EdgeRole.TELEGATE.value for e in res.entangled_edges)
    assert all(res.hdh.phi[e] == Realisation.PREDICTED.value for e in res.cut_edges)


def test_limit_noisy_link_fidelity_crossover():
    # Mixed weak & medium cross-QPU rotations:
    #   - At ultra-clean links (F = 0.9999, N = 10^4 shots), shot variance dominates -> keep more entangled!
    #   - At noisy links (F = 0.96, N = 10^5 shots), Bell-pair error dominates -> cut aggressively!
    c = Circuit()
    for th in (0.05, 0.08, 0.12, 0.20, 0.30, 0.45):
        c.add_instruction("rzz", [0, 1], params=[th])
    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] == "q0"}
    p1 = g.nodes - p0

    res_clean = apply_hybrid_cut(
        g, [p0, p1], max_gamma_sq=1000.0, bell_fidelity=0.9999, n_shots=10_000
    )
    res_noisy = apply_hybrid_cut(
        g, [p0, p1], max_gamma_sq=1000.0, bell_fidelity=0.96, n_shots=100_000
    )
    assert res_clean.selected_by == "noisy_rmse"
    assert res_noisy.selected_by == "noisy_rmse"
    assert res_noisy.ebits_saved > res_clean.ebits_saved
    assert res_noisy.remaining_ebits < res_clean.remaining_ebits


def test_limit_hamiltonian_m_independent_vs_gate_level_depth_blowup():
    # Same 4-qubit Hamiltonian with 3 weak cross-cut terms:
    #   - HamiltonModel cuts all 3 weak terms with m-independent Gamma^2 <= 100 (0 remaining ebits!)
    #   - Gate-level Trotterized Circuit (CNOT ladders repeated 2 steps = 12 cross-QPU CX gates!)
    #     is NOT m-independent and saturates at only 2 cut CX gates inside Gamma^2 <= 100!
    proc = HamiltonProc(
        4,
        [
            (Dyadic(1, 3), "ZZII"),
            (Dyadic(1, 3), "IIZZ"),
            (Dyadic(1, 64), "IZZI"),
            (Dyadic(1, 64), "IXXI"),
            (Dyadic(1, 64), "ZIIZ"),
        ],
    )
    hm = HamiltonModel(proc)
    g_hm = hm.build_hdh()
    p0_hm = {n for n in g_hm.nodes if g_hm.wire_of[n] in {"q0", "q1"}}
    p1_hm = g_hm.nodes - p0_hm
    res_hm = apply_hybrid_cut(g_hm, [p0_hm, p1_hm], max_gamma_sq=100.0)
    assert res_hm.is_m_independent
    assert res_hm.remaining_ebits == 0

    # Gate-level Trotterization (level=1 -> 2 repeated steps of CNOT ladders)
    step_circ = trotter_step_to_hdh_circuit(proc, level=1)
    c_multi = Circuit()
    for _ in range(2):
        for name, qargs, cargs, mflags, cflag, params in step_circ.instructions:
            c_multi.add_instruction(name, qargs, cargs, mflags, cflag, params)
    g_c = c_multi.build_hdh()
    p0_c = {n for n in g_c.nodes if g_c.wire_of[n] in {"q0", "q1"}}
    p1_c = g_c.nodes - p0_c
    res_c = apply_hybrid_cut(g_c, [p0_c, p1_c], max_gamma_sq=100.0)
    assert not res_c.is_m_independent
    assert res_c.remaining_ebits > 0
    assert res_c.total_ebits > res_hm.total_ebits


# ---------------------------------------------------------------------------
# 5. Edge Cases: Quarter-Turn Gates, SWAP, Wire Cuts, Distance Tie-Breaking,
#    base_cutter='hamilton', Qiskit Interop, & Input Validation
# ---------------------------------------------------------------------------


def test_exact_quarter_turn_swap_periodicity_and_reset():
    # Quarter-turn cs / csx: exact |sin(pi/4)| = 1/sqrt(2) -> LO gamma^2 = (1 + sqrt(2))^2
    c_cs = Circuit()
    c_cs.add_instruction("reset", [0])
    c_cs.add_instruction("cs", [0, 1])
    ok, kind = is_hybrid_cut_compatible(c_cs)
    assert ok and kind == "circuit"
    g_cs = c_cs.build_hdh()
    p0 = {n for n in g_cs.nodes if g_cs.wire_of[n] == "q0"}
    p1 = g_cs.nodes - p0
    r_cs_lo = apply_hybrid_cut(g_cs, [p0, p1], max_gamma_sq=100.0, cutting_mode="lo")
    expected_cs_g2 = (1.0 + math.sqrt(2.0)) ** 2
    assert r_cs_lo.remaining_ebits == 0
    assert r_cs_lo.gamma_sq == pytest.approx(expected_cs_g2, rel=1e-9)

    # SWAP: 2 ebits, LO gamma^2 = 81, Joint-LOCC gamma^2 = 49
    c_sw = Circuit()
    c_sw.add_instruction("swap", [0, 1])
    g_sw = c_sw.build_hdh()
    p0_sw = {n for n in g_sw.nodes if g_sw.wire_of[n] == "q0"}
    p1_sw = g_sw.nodes - p0_sw
    r_sw_lo = apply_hybrid_cut(g_sw, [p0_sw, p1_sw], max_gamma_sq=100.0, cutting_mode="lo")
    r_sw_jl = apply_hybrid_cut(g_sw, [p0_sw, p1_sw], max_gamma_sq=100.0, cutting_mode="joint_locc")
    assert r_sw_lo.total_ebits == 2 and r_sw_lo.gamma_sq == pytest.approx(81.0, rel=1e-9)
    assert r_sw_jl.total_ebits == 2 and r_sw_jl.gamma_sq == pytest.approx(49.0, rel=1e-9)

    # Product angles (rzz(pi), rzz(-pi), cp(2*pi)) have Gamma^2 == 1.0; +/- symmetry holds
    c_per = Circuit()
    c_per.add_instruction("rzz", [0, 1], params=[math.pi])
    c_per.add_instruction("cp", [0, 1], params=[2.0 * math.pi])
    c_per.add_instruction("rzz", [0, 1], params=[-0.15])
    g_per = c_per.build_hdh()
    p0_p = {n for n in g_per.nodes if g_per.wire_of[n] == "q0"}
    p1_p = g_per.nodes - p0_p
    r_per1 = apply_hybrid_cut(g_per, [p0_p, p1_p], max_gamma_sq=1.0)
    assert r_per1.ebits_saved == 2  # both product gates cut for free!
    assert r_per1.gamma_sq == pytest.approx(1.0, abs=1e-12)
    r_per_all = apply_hybrid_cut(g_per, [p0_p, p1_p], max_gamma_sq=10.0, cutting_mode="lo")
    assert r_per_all.remaining_ebits == 0
    assert r_per_all.gamma_sq == pytest.approx((1.0 + 2.0 * abs(math.sin(0.15))) ** 2, rel=1e-9)


def test_wire_cut_teledata_and_inplace_isolation():
    # Single-wire temporal split across two partitions:
    #   - LO wire cut costs gamma^2 = 16.0
    #   - Joint-LOCC wire cut costs gamma^2 = 9.0
    #   - When kept entangled (max_gamma_sq=1.0), role is EdgeRole.TELEDATA
    c = Circuit()
    c.add_instruction("h", [0])
    c.add_instruction("x", [0])
    g = c.build_hdh()
    nodes_sorted = sorted(g.nodes, key=lambda nid: g.time_map[nid])
    p0 = {nodes_sorted[0]}
    p1 = set(nodes_sorted[1:])
    orig_tau = dict(g.tau)
    orig_roles = dict(g.edge_role)

    # inplace=False must leave original HDH untouched
    r_lo = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=20.0, cutting_mode="lo", inplace=False)
    r_jl = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=20.0, cutting_mode="joint_locc", inplace=False)
    r_keep = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=1.0, cutting_mode="joint_locc", inplace=False)
    assert dict(g.tau) == orig_tau
    assert dict(g.edge_role) == orig_roles

    assert r_lo.gamma_sq == pytest.approx(16.0, rel=1e-9)
    assert r_jl.gamma_sq == pytest.approx(9.0, rel=1e-9)
    assert r_keep.remaining_ebits == 1
    assert r_keep.hdh.edge_role[r_keep.entangled_edges[0]] == EdgeRole.TELEDATA.value


def test_distance_weighted_tie_breaking_and_comm_metrics_interop():
    from hdh.passes import communication_metrics

    # 3 QPUs with dist(0,1)=1 and dist(0,2)=10; two identical CX gates crossing (0,1) and (0,2).
    # At max_gamma_sq=15.0 (only 1 CX fits, Gamma^2=9), the Knapsack MUST cut the distant (0,2) link!
    c = Circuit()
    c.add_instruction("cx", [0, 1])
    c.add_instruction("cx", [0, 2])
    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] == "q0"}
    p1 = {n for n in g.nodes if g.wire_of[n] == "q1"}
    p2 = {n for n in g.nodes if g.wire_of[n] == "q2"}
    dist = [
        [0.0, 1.0, 10.0],
        [1.0, 0.0, 1.0],
        [10.0, 1.0, 0.0],
    ]
    res = apply_hybrid_cut(g, [p0, p1, p2], max_gamma_sq=15.0, dist=dist)
    assert res.ebits_saved == 1
    assert res.remaining_ebits == 1
    assert res.weighted_ebits_saved == pytest.approx(10.0, rel=1e-9)
    # communication_metrics (quantum_only=True) sees only the remaining 1 physical Bell pair!
    metrics = communication_metrics(res.hdh, res.partitions, quantum_only=True)
    assert metrics["total_cut_pairs"] == 1
    assert metrics["pair_demand"] == {(0, 1): 1}


def test_base_cutter_hamilton_summary_and_validation_errors():
    proc = HamiltonProc(
        4,
        [
            (Dyadic(1, 2), "ZZII"),
            (Dyadic(1, 2), "IIZZ"),
            (Dyadic(1, 3), "IZZI"),
            (Dyadic(1, 64), "IXXI"),
        ],
    )
    # Uncompiled HamiltonModel via base_cutter="hamilton"
    res_raw = hybrid_knapsack_cutter(
        HamiltonModel(proc), k=2, cap=2, base_cutter="hamilton", max_gamma_sq=100.0
    )
    assert res_raw.model_kind == "hamilton" and res_raw.is_m_independent
    assert "Bell pairs" in res_raw.summary() and "m-independent" in res_raw.summary()

    # Pre-compiled HamiltonModel via base_cutter="hamilton"
    plan = compile_hamilton_dqc(proc, capacities=(2, 2))
    res_plan = hybrid_knapsack_cutter(
        HamiltonModel.from_compiled_plan(plan),
        k=2,
        cap=2,
        base_cutter="hamilton",
        max_gamma_sq=100.0,
    )
    assert res_plan.is_m_independent
    assert int(round(hdh_cut_cost(res_plan.hdh, res_plan.partitions)[0])) == res_plan.remaining_ebits

    # Empty / single-QPU trivial cases
    c_empty = Circuit()
    res_empty = hybrid_knapsack_cutter(c_empty, k=2, cap=2)
    assert res_empty.total_ebits == 0 and res_empty.ebit_reduction_pct == 0.0

    c_1qpu = Circuit()
    c_1qpu.add_instruction("cx", [0, 1])
    res_1qpu = hybrid_knapsack_cutter(c_1qpu, k=1, cap=2)
    assert res_1qpu.total_ebits == 0 and res_1qpu.gamma_sq == 1.0

    # Validation errors
    g = c_1qpu.build_hdh()
    with pytest.raises(ValueError, match="cutting_mode"):
        apply_hybrid_cut(g, [g.nodes], cutting_mode="bogus")
    with pytest.raises(ValueError, match="max_gamma_sq"):
        apply_hybrid_cut(g, [g.nodes], max_gamma_sq=0.5)
    with pytest.raises(ValueError, match="bell_fidelity"):
        apply_hybrid_cut(g, [g.nodes], bell_fidelity=0.98)
    with pytest.raises(ValueError, match="bell_fidelity"):
        apply_hybrid_cut(g, [g.nodes], bell_fidelity=1.5, n_shots=1000)
    with pytest.raises(ValueError, match="n_shots"):
        apply_hybrid_cut(g, [g.nodes], bell_fidelity=0.98, n_shots=0)
    with pytest.raises(ValueError, match="HamiltonModel"):
        hybrid_knapsack_cutter(c_1qpu, k=1, cap=2, base_cutter="hamilton")
    with pytest.raises(ValueError, match="base_cutter"):
        hybrid_knapsack_cutter(c_1qpu, k=1, cap=2, base_cutter="unknown")


def test_from_qiskit_end_to_end_hybrid_cutter():
    qiskit = pytest.importorskip("qiskit")
    from hdh.converters import from_qiskit

    qc = qiskit.QuantumCircuit(4, 4)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(2, 3)
    qc.cp(0.12, 1, 2)
    qc.cs(0, 3)
    qc.measure(range(4), range(4))

    g = from_qiskit(qc)
    ok, kind = is_hybrid_cut_compatible(g)
    assert ok and kind == "circuit"
    res = hybrid_knapsack_cutter(g, k=2, cap=2, max_gamma_sq=100.0)
    assert res.total_ebits >= 1
    assert res.remaining_ebits < res.total_ebits
    qc_cost, cc_cost = hdh_cut_cost(res.hdh, res.partitions)
    assert int(round(qc_cost)) == res.remaining_ebits
    assert int(round(cc_cost)) >= len(res.cut_edges)


def test_main_compat_numpy_cap_and_mbqc_deps():
    import numpy as np

    # 1. Compatibility with numpy integer capacity (b4d3263 on main)
    c = Circuit()
    c.add_instruction("cx", [0, 1])
    c.add_instruction("cx", [2, 3])
    c.add_instruction("rzz", [1, 2], params=[0.08])
    res_np = hybrid_knapsack_cutter(c, k=2, cap=np.int64(2), base_cutter="metis_telegate", max_gamma_sq=100.0)
    assert res_np.remaining_ebits == 0

    proc = HamiltonProc(4, [(Dyadic(1, 2), "ZZII"), (Dyadic(1, 2), "IIZZ"), (Dyadic(1, 64), "IXXI")])
    res_hnp = hybrid_knapsack_cutter(
        HamiltonModel(proc), k=2, cap=np.int64(2), base_cutter="hamilton", max_gamma_sq=100.0
    )
    assert res_hnp.is_m_independent and res_hnp.remaining_ebits == 0

    # 2. Compatibility with measurement-dependent MBQC patterns (ac69cbc on main)
    m = MBQC()
    for lbl in ("a0", "a1", "b0", "b1"):
        m.add_operation("N", [], lbl)
    m.add_operation("E", ["a0", "a1"], "a1")
    m.add_operation("E", ["b0", "b1"], "b1")
    m.add_operation("E", ["a0", "b0"], "b0")
    m.add_operation("M", ["a0"], "m0")
    m.add_operation("M", ["b0", "m0"], "m1")  # depends on earlier outcome m0
    ok_m, kind_m = is_hybrid_cut_compatible(m)
    assert ok_m and kind_m == "mbqc"
    res_m = hybrid_knapsack_cutter(m, k=2, cap=2, max_gamma_sq=100.0)
    assert res_m.remaining_ebits == 0
    assert int(round(hdh_cut_cost(res_m.hdh, res_m.partitions)[0])) == 0


def test_main_compat_graphix_converter():
    # Compatibility with Graphix converter HDHs (PR #93 / #105 on main)
    graphix = pytest.importorskip("graphix")
    from hdh.converters import from_graphix

    gc = graphix.Circuit(2)
    gc.cnot(0, 1)
    g_gx = from_graphix(gc.transpile().pattern)
    ok_gx, kind_gx = is_hybrid_cut_compatible(g_gx)
    assert ok_gx and kind_gx == "mbqc"
    res_gx = hybrid_knapsack_cutter(g_gx, k=2, cap=2, max_gamma_sq=100.0)
    assert res_gx.remaining_ebits <= res_gx.total_ebits
    assert int(round(hdh_cut_cost(res_gx.hdh, res_gx.partitions)[0])) == res_gx.remaining_ebits
    # Preserves original graphix metadata on hyperedges
    assert any("graphix" in meta for meta in res_gx.hdh.edge_metadata.values())


