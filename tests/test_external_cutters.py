"""Per-cutter bring-up, schema, model-gating, capacity-audit, and mock-worker
tests for HDH's internal and external cutter comparison framework.

Every registered cutter (internal HDH, Tier 1 native hypergraph/graph/ILP,
Tier 1 circuit wrappers, and Tier 2 isolated-environment workers) is tested
through the same contract. Optional extras or unprovisioned isolated
environments are skipped with an actionable message; installed cutters are
strictly verified.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
from qiskit import QuantumCircuit

from hdh.converters import from_qiskit
from hdh.models.mbqc import MBQC
from hdh.models.qca import QCA
from hdh.models.qw import QW
from hdh.passes.external import (
    ComparisonResult,
    CutterCategory,
    HardwareSpec,
    cutter_status,
    ensure_circuit_hdh,
    export_hgr,
    is_circuit_hdh,
    list_cutters,
    run_cutter,
    run_isolated_worker,
)


def _chain_6q_hdh():
    qc = QuantumCircuit(6)
    qc.h(0)
    for i in range(5):
        qc.cx(i, i + 1)
    return from_qiskit(qc)


def _mbqc_hdh():
    m = MBQC()
    for lbl in ["a", "b", "c", "d"]:
        m.add_operation("N", [], lbl)
    m.add_operation("E", ["a", "b"], "b")
    m.add_operation("E", ["b", "c"], "c")
    m.add_operation("E", ["c", "d"], "d")
    m.add_operation("M", ["a"], "m_a")
    return m.build_hdh()


def _qw_hdh():
    w = QW()
    s1 = w.add_shift(w.add_coin("q0"))
    s2 = w.add_shift(w.add_coin(s1))
    w.add_measurement(s2, "m0")
    return w.build_hdh()


def _qca_hdh():
    qca = QCA(
        topology={"A": ["B"], "B": ["A", "C"], "C": ["B", "D"], "D": ["C"]},
        measurements={"A", "D"},
        steps=2,
    )
    return qca.build_hdh()


ALL_CUTTER_NAMES = [c.name for c in list_cutters()]
NATIVE_CUTTER_NAMES = [c.name for c in list_cutters() if c.ran_on_hdh]
CIRCUIT_ONLY_CUTTER_NAMES = [c.name for c in list_cutters() if not c.ran_on_hdh]


# ---------------------------------------------------------------------------
# 1. Schema, .hgr export, model guards, and mock Tier 2 subprocess protocol
# ---------------------------------------------------------------------------

class TestSchemaAndProtocol:

    def test_hardware_spec_roundtrip(self):
        spec = HardwareSpec(k=3, cap=[4, 3, 2], dist=[[0, 1, 2], [1, 0, 1], [2, 1, 0]], seed=7)
        assert spec.is_heterogeneous()
        restored = HardwareSpec.from_dict(spec.to_dict())
        assert restored == spec

    def test_comparison_result_roundtrip(self):
        res = ComparisonResult(
            backend="mock",
            display_name="Mock Cutter",
            version="1.0.0",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            feasible=True,
            ebits=3.0,
            runtime_s=0.01,
        )
        assert ComparisonResult.from_dict(res.to_dict()) == res

    def test_model_compatibility_guard(self):
        ok, _ = is_circuit_hdh(_chain_6q_hdh())
        assert ok

        for label, hdh in [("MBQC", _mbqc_hdh()), ("QW", _qw_hdh()), ("QCA", _qca_hdh())]:
            ok_non, reason = is_circuit_hdh(hdh)
            assert not ok_non, f"{label} should be rejected by is_circuit_hdh"
            assert reason
            with pytest.raises(ValueError, match="quantum circuits only"):
                ensure_circuit_hdh(hdh, "dummy_circuit_cutter")

    def test_export_hgr_across_models(self):
        for hdh in [_chain_6q_hdh(), _mbqc_hdh(), _qca_hdh()]:
            hgr, wires = export_hgr(hdh)
            lines = [ln for ln in hgr.splitlines() if ln.strip()]
            n_edges, n_verts, fmt = map(int, lines[0].split())
            assert fmt == 1
            assert n_verts == len(wires)
            assert len(lines) - 1 == n_edges

    def test_mock_isolated_worker_roundtrip(self, tmp_path: Path):
        worker = tmp_path / "mock_worker.py"
        worker.write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "inp = json.loads(Path(sys.argv[1]).read_text())\n"
            "out = {\n"
            "    'backend': 'mock_isolated',\n"
            "    'display_name': 'Mock Isolated',\n"
            "    'version': '0.0.1',\n"
            "    'category': 'dqc_entanglement',\n"
            "    'ran_on_hdh': False,\n"
            "    'isolated_env': True,\n"
            "    'feasible': True,\n"
            "    'ebits': float(inp['hardware']['k']),\n"
            "    'primitive_breakdown': {'mock': 1.0},\n"
            "    'runtime_s': 0.001,\n"
            "    'caveats': ['mock'],\n"
            "    'metadata': {},\n"
            "}\n"
            "Path(sys.argv[2]).write_text(json.dumps(out))\n",
            encoding="utf-8",
        )
        res = run_isolated_worker(
            python_exe=Path(sys.executable),
            worker_script=worker,
            payload={"hardware": HardwareSpec(k=2, cap=3).to_dict()},
            timeout_s=15.0,
        )
        assert res.backend == "mock_isolated"
        assert res.isolated_env is True
        assert res.ran_on_hdh is False
        assert res.ebits == 2.0
        assert "subprocess_wall_s" in res.metadata

    def test_mock_isolated_worker_failure_surfaces_stderr(self, tmp_path: Path):
        worker = tmp_path / "fail_worker.py"
        worker.write_text("import sys; sys.stderr.write('boom\\n'); sys.exit(2)\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="boom"):
            run_isolated_worker(
                python_exe=Path(sys.executable),
                worker_script=worker,
                payload={"hardware": HardwareSpec(k=2, cap=3).to_dict()},
                timeout_s=15.0,
            )

    def test_cutter_status_lists_all_registered(self):
        status = cutter_status()
        assert set(status.keys()) == set(ALL_CUTTER_NAMES)
        assert "hdh_compute_cut" in status
        assert status["hdh_compute_cut"]["available"] is True


# ---------------------------------------------------------------------------
# 2. Per-cutter bring-up verification tests (every single registered cutter)
# ---------------------------------------------------------------------------

def _skip_if_unavailable(name: str):
    status = cutter_status()[name]
    if not status["available"]:
        pytest.skip(f"{name} unavailable: {status['reason']}")


@pytest.mark.parametrize("name", ALL_CUTTER_NAMES)
def test_cutter_small_circuit_bringup(name: str):
    """Every available cutter must run cleanly on a 6-qubit chain and return a valid schema."""
    _skip_if_unavailable(name)
    hdh = _chain_6q_hdh()
    spec = HardwareSpec(k=2, cap=3, seed=0)

    res = run_cutter(name, hdh, spec)
    assert isinstance(res, ComparisonResult)
    assert res.backend == name
    assert res.version
    assert res.runtime_s >= 0.0
    assert res.category in {c.value for c in CutterCategory}

    if res.category == CutterCategory.CIRCUIT_CUTTING.value:
        assert res.ebits is None, "Circuit cutting backends must not conflate gamma^2 with ebits."
        if res.feasible:
            assert res.gamma_sq is not None and res.gamma_sq >= 1.0
    else:
        assert res.gamma_sq is None, "Entanglement/HDH backends must report ebits, not gamma^2."
        assert res.ebits is not None and res.ebits >= 0.0

    # Round-trip JSON serializability for comparison stage artifacts.
    roundtripped = ComparisonResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert roundtripped.backend == res.backend


@pytest.mark.parametrize("name", ALL_CUTTER_NAMES)
def test_cutter_heterogeneous_capacity_audit(name: str):
    """Capacity overflow must be audited honestly under heterogeneous caps [4, 2]."""
    _skip_if_unavailable(name)
    hdh = _chain_6q_hdh()
    spec = HardwareSpec(k=2, cap=[4, 2], seed=0)

    res = run_cutter(name, hdh, spec)
    assert res.capacity_overflow >= 0
    if res.capacity_overflow > 0:
        assert not res.feasible
        assert not res.capacities_enforced
    if res.heterogeneous_caps_supported and res.feasible:
        assert res.capacity_overflow == 0


@pytest.mark.parametrize("name", CIRCUIT_ONLY_CUTTER_NAMES)
@pytest.mark.parametrize("model_name,builder", [("MBQC", _mbqc_hdh), ("QW", _qw_hdh), ("QCA", _qca_hdh)])
def test_circuit_only_cutters_reject_non_circuit_models(name: str, model_name: str, builder):
    """External circuit-only cutters must cleanly reject non-circuit HDH models."""
    hdh = builder()
    spec = HardwareSpec(k=2, cap=4, seed=0)
    with pytest.raises(ValueError, match="quantum circuits only"):
        run_cutter(name, hdh, spec)


@pytest.mark.parametrize("name", NATIVE_CUTTER_NAMES)
@pytest.mark.parametrize("model_name,builder", [("MBQC", _mbqc_hdh), ("QW", _qw_hdh), ("QCA", _qca_hdh)])
def test_hdh_native_cutters_work_on_non_circuit_models(name: str, model_name: str, builder):
    """HDH-native cutters (internal + hypergraph/graph/ILP) must work across all HDH models."""
    _skip_if_unavailable(name)
    hdh = builder()
    spec = HardwareSpec(k=2, cap=4, seed=0)
    res = run_cutter(name, hdh, spec)
    assert res.ran_on_hdh is True
    assert res.ebits is not None and res.ebits >= 0.0


def test_comparison_stage_end_to_end_and_vector_figure(tmp_path: Path):
    """Bring all available internal + external cutters together in the comparison
    stage and verify both CSV/JSON export and editable vector (.svg + .pdf) figure generation."""
    pytest.importorskip("mqt.bench")
    from benchmarks.external_vs_internal_comparison import (
        plot_comparison,
        run_comparison_stage,
        save_outputs,
    )

    report = run_comparison_stage(
        circuit_name="cdkm_ripple_carry_adder",
        n_qubits=8,
        caps=[3, 3, 2],
        seed=0,
        timeout_s=30.0,
    )
    assert not report["errors"], f"Unexpected cutter errors: {report['errors']}"
    assert len(report["results"]) >= 2  # at minimum hdh_compute_cut + hdh_metis_telegate

    data_paths = save_outputs(report, out_dir=tmp_path)
    fig_paths = plot_comparison(report, out_dir=tmp_path)
    assert data_paths["json"].is_file()
    assert data_paths["csv"].is_file()
    assert fig_paths["svg"].is_file() and fig_paths["svg"].stat().st_size > 1000
    assert fig_paths["pdf"].is_file() and fig_paths["pdf"].stat().st_size > 1000


def test_new_exporters_and_scotch_topology_mapping():
    """Verify SCOTCH (.grf/.tgt), FREIGHT (.netl), and PaToH (.patoh) exporters and SCOTCH deco 0."""
    from hdh.passes.external import (
        export_freight_netl,
        export_patoh,
        export_scotch_arch,
        export_scotch_graph,
    )

    hdh = _chain_6q_hdh()
    grf_text, grf_wires = export_scotch_graph(hdh)
    assert len(grf_wires) == 6
    assert grf_text.splitlines()[2] == "0 010"

    tgt_cmpltw = export_scotch_arch([4, 2])
    assert tgt_cmpltw.strip() == "cmpltw 2 4 2"

    dist = [[0, 1, 10], [1, 0, 1], [10, 1, 0]]
    tgt_deco = export_scotch_arch([2, 2, 2], dist=dist)
    assert tgt_deco.splitlines()[0] == "deco 0"
    assert tgt_deco.splitlines()[-1] == "1 10 1"

    netl_text, netl_wires = export_freight_netl(hdh)
    assert len(netl_wires) == 6
    assert netl_text.splitlines()[0].startswith("6 ")

    patoh_text, patoh_wires = export_patoh(hdh)
    assert len(patoh_wires) == 6
    assert patoh_text.splitlines()[0].startswith("1 6 ")

    if cutter_status()["scotch_gmap"]["available"]:
        res = run_cutter("scotch_gmap", hdh, HardwareSpec(k=3, cap=[2, 2, 2], dist=dist, seed=0))
        assert res.feasible is True
        assert res.topology_aware is True
        assert res.metadata["arch_mode"] == "deco"
        assert res.ebits == 2.0


def test_hdh_burst_comm_aggregation_soundness_and_models():
    """Verify HDH-native Cat-comm / TP-comm burst aggregation, budget enforcement, and exact statevector equivalence."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from hdh.converters.qiskit_converter import from_qiskit
    from hdh.passes.comm_schedule import aggregate_comm_bursts
    from hdh.passes.cut import compute_cut, cost

    # 1. Exact Qiskit statevector equivalence of a Cat-comm burst with intervening Z-diagonal RZ
    # Original 3-qubit circuit: q0 on QPU 0, {q1, q2} on QPU 1; 3 remote CXs + intervening RZ(q0).
    qc_orig = QuantumCircuit(3)
    qc_orig.ry(0.7, 0)
    qc_orig.rx(0.4, 1)
    qc_orig.ry(0.9, 2)
    qc_orig.cx(0, 1)
    qc_orig.rx(0.5, 1)
    qc_orig.cx(0, 2)
    qc_orig.rz(1.1, 0)  # commutes with Z-axis Cat-entangler on q0
    qc_orig.cx(0, 1)

    # Cat-comm equivalent using 1 auxiliary ancilla (qubit 3 on QPU 1) and 1 single Cat-entangler:
    # Entangle anc = CX(0, 3), execute all 3 CXs locally on QPU 1 using qubit 3, then disentangle.
    qc_cat = QuantumCircuit(4)
    qc_cat.ry(0.7, 0)
    qc_cat.rx(0.4, 1)
    qc_cat.ry(0.9, 2)
    qc_cat.cx(0, 3)      # Cat-entangler (1 e-bit)
    qc_cat.cx(3, 1)
    qc_cat.rx(0.5, 1)
    qc_cat.cx(3, 2)
    qc_cat.rz(1.1, 0)    # local Z-diagonal on q0
    qc_cat.cx(3, 1)
    qc_cat.cx(0, 3)      # coherent disentangler (equivalent to H + M + conditional Z)

    sv_orig = Statevector.from_instruction(qc_orig)
    sv_cat_full = Statevector.from_instruction(qc_cat)
    # Ancilla qubit 3 must return cleanly to |0> and the remaining 3 qubits must match identically.
    sv_expected = Statevector.from_label("0").tensor(sv_orig)
    assert np.allclose(sv_cat_full.data, sv_expected.data, atol=1e-12)

    # Verify HDH aggregate_comm_bursts fuses all 3 remote CXs into 1 single Cat-comm e-bit.
    hdh = from_qiskit(qc_orig)
    q0_nodes = {n for n in hdh.nodes if hdh.wire_of.get(n) == "q0"}
    parts = [q0_nodes, set(hdh.nodes) - q0_nodes]
    assert cost(hdh, parts)[0] == 3.0

    agg0 = aggregate_comm_bursts(hdh, parts, comm_qubits_per_qpu=0)
    assert agg0["raw_ebits"] == 3 and agg0["aggregated_ebits"] == 3 and agg0["ebits_saved"] == 0

    agg1 = aggregate_comm_bursts(hdh, parts, comm_qubits_per_qpu=1)
    assert agg1["raw_ebits"] == 3
    assert agg1["aggregated_ebits"] == 1
    assert agg1["cat_comm_bursts"] == 1
    assert agg1["peak_comm_qubits_per_qpu"] == [0, 1]

    # 2. Works natively on non-circuit MBQC HDH (CZ entanglement edges `e` are Z-diagonal).
    mbqc_hdh = _mbqc_hdh()
    mbqc_parts, _ = compute_cut(mbqc_hdh, 2, [4, 4])
    mbqc_agg = aggregate_comm_bursts(mbqc_hdh, mbqc_parts, comm_qubits_per_qpu=2)
    assert mbqc_agg["aggregated_ebits"] <= mbqc_agg["raw_ebits"]
    assert all(p <= 2 for p in mbqc_agg["peak_comm_qubits_per_qpu"])


def test_hdh_burst_comm_full_mqtbench_statevector_verification():
    """Compile real MQT Bench circuits with aggregate_comm_bursts into explicit physical
    distributed Qiskit circuits (local 2Q gates + coherent Cat-comm/TP-comm/telegate)
    and assert exact e-bit counts and exact Statevector fidelity == 1.0."""
    pytest.importorskip("mqt.bench")
    import itertools
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from benchmarks.external_vs_internal_comparison import load_mqtbench_circuit
    from hdh.converters.qiskit_converter import from_qiskit
    from hdh.passes.comm_schedule import aggregate_comm_bursts
    from hdh.passes.cut import compute_cut, kahypar_cutter

    cases = [
        ("cdkm_ripple_carry_adder", 8, [3, 2, 2, 1]),
        ("vbe_ripple_carry_adder", 7, [2, 2, 2, 1]),
        ("qft", 8, [3, 2, 2, 1]),
        ("qaoa", 8, [3, 2, 2, 1]),
    ]

    for cname, n, caps in cases:
        qc = load_mqtbench_circuit(cname, n)
        hdh = from_qiskit(qc)
        k = len(caps)
        parts, _ = kahypar_cutter(hdh, k, caps, seed=0) if cutter_status()["hdh_kahypar"]["available"] else compute_cut(hdh, k, caps)
        agg = aggregate_comm_bursts(hdh, parts, comm_qubits_per_qpu=2)

        node_to_p = {nd: i for i, p in enumerate(parts) for nd in p}
        wire_home = {hdh.wire_of[nd]: node_to_p[nd] for nd in hdh.nodes if hdh.node_types.get(nd) == "q"}

        n_tot = n + 2 * k
        dqc = QuantumCircuit(n_tot)
        phys_qpu = [wire_home[f"q{i}"] for i in range(n)] + [p for p in range(k) for _ in range(2)]
        comm_free = {p: [n + 2 * p, n + 2 * p + 1] for p in range(k)}
        bursts = agg["bursts"]

        time_map = hdh.time_map
        sorted_edges = sorted(
            hdh.hyperedges,
            key=lambda e: (
                max((time_map.get(nd, 0) for nd in e), default=0),
                min((time_map.get(nd, 0) for nd in e), default=0),
                tuple(sorted(e)),
            ),
        )
        wire_occ = {f"q{i}": [] for i in range(n)}
        for e in sorted_edges:
            if hdh.hyperedge_types.get(e, "q") != "q":
                continue
            g = (hdh.gate_name.get(e) or "").lower()
            if g.endswith("_stage1") or g.endswith("_stage3"):
                continue
            t = max((time_map.get(nd, 0) for nd in e), default=0)
            for w in sorted({hdh.wire_of[nd] for nd in e if nd in hdh.wire_of}):
                wire_occ[w].append(t)

        ptr = {f"q{i}": 0 for i in range(n)}
        timed_gates = []
        for idx, inst in enumerate(qc.data):
            op = inst.operation
            if op.name in {"barrier", "measure", "reset", "id"}:
                continue
            qidxs = [qc.qubits.index(q) for q in inst.qubits]
            ts = []
            for q in qidxs:
                w = f"q{q}"
                ts.append(wire_occ[w][ptr[w]])
                ptr[w] += 1
            assert len(set(ts)) == 1
            timed_gates.append((ts[0], idx, op, qidxs))
        timed_gates.sort(key=lambda x: (x[0], x[1]))

        active_tp = {}
        active_cat = {}
        burst_cq = {}
        opened = set()
        closed = set()
        ebits_spent = 0

        for t, grp in itertools.groupby(timed_gates, key=lambda x: x[0]):
            for b_idx, b in enumerate(bursts):
                if b_idx not in opened and b["t_start"] <= t <= b["t_end"]:
                    w_idx = int(b["source_wire"][1:])
                    pt = b["target_qpu"]
                    assert comm_free[pt], f"Comm-qubit overflow on QPU {pt} for {cname}"
                    cq = comm_free[pt].pop(0)
                    burst_cq[b_idx] = cq
                    opened.add(b_idx)
                    if b["protocol"] == "tp_comm":
                        dqc.swap(w_idx, cq)
                        ebits_spent += 1
                        active_tp[w_idx] = (cq, pt)
                    else:
                        axis = None
                        for tg_t, _, tg_op, tg_qs in timed_gates:
                            if b["t_start"] <= tg_t <= b["t_end"] and len(tg_qs) == 2 and w_idx in tg_qs:
                                other = tg_qs[1] if tg_qs[0] == w_idx else tg_qs[0]
                                if wire_home[f"q{other}"] == pt:
                                    axis = ("Z" if tg_qs[0] == w_idx else "X") if tg_op.name == "cx" else "Z"
                                    break
                        if axis == "Z":
                            dqc.cx(w_idx, cq)
                        else:
                            dqc.h(cq)
                            dqc.cx(cq, w_idx)
                            dqc.h(cq)
                        ebits_spent += 1
                        active_cat[(w_idx, pt)] = (cq, axis)

            for _, _, op, qidxs in grp:
                if len(qidxs) == 1:
                    q0 = qidxs[0]
                    dqc.append(op, [active_tp[q0][0] if q0 in active_tp else q0])
                elif len(qidxs) == 2:
                    q0, q1 = qidxs
                    c0 = [(active_tp[q0][0], active_tp[q0][1], "tp")] if q0 in active_tp else [(q0, wire_home[f"q{q0}"], "home")] + [(cq, pt, f"cat_{ax}") for (w, pt), (cq, ax) in active_cat.items() if w == q0]
                    c1 = [(active_tp[q1][0], active_tp[q1][1], "tp")] if q1 in active_tp else [(q1, wire_home[f"q{q1}"], "home")] + [(cq, pt, f"cat_{ax}") for (w, pt), (cq, ax) in active_cat.items() if w == q1]
                    chosen = None
                    for pq0, qp0, m0 in c0:
                        for pq1, qp1, m1 in c1:
                            if qp0 != qp1 or (m0.startswith("cat_") and m1.startswith("cat_")):
                                continue
                            if m0 == "cat_Z" and op.name not in {"cx", "cz", "cp", "crz", "rzz"}:
                                continue
                            if m0 == "cat_X" or (m1 == "cat_Z" and op.name == "cx") or (m1 == "cat_X" and op.name != "cx"):
                                continue
                            chosen = (pq0, pq1, qp0)
                            break
                        if chosen:
                            break
                    if chosen is not None:
                        pq0, pq1, qp = chosen
                        assert phys_qpu[pq0] == phys_qpu[pq1] == qp
                        dqc.append(op, [pq0, pq1])
                    else:
                        pq0 = active_tp[q0][0] if q0 in active_tp else q0
                        pq1 = active_tp[q1][0] if q1 in active_tp else q1
                        assert phys_qpu[pq0] != phys_qpu[pq1]
                        dqc.append(op, [pq0, pq1])
                        ebits_spent += 1

            for b_idx, b in enumerate(bursts):
                if b_idx in opened and b_idx not in closed and b["t_end"] <= t:
                    w_idx = int(b["source_wire"][1:])
                    pt = b["target_qpu"]
                    cq = burst_cq[b_idx]
                    closed.add(b_idx)
                    if b["protocol"] == "tp_comm":
                        dqc.swap(w_idx, cq)
                        ebits_spent += 1
                        del active_tp[w_idx]
                    else:
                        _, axis = active_cat.pop((w_idx, pt))
                        if axis == "Z":
                            dqc.cx(w_idx, cq)
                        else:
                            dqc.h(cq)
                            dqc.cx(cq, w_idx)
                            dqc.h(cq)
                    comm_free[pt].append(cq)

        assert ebits_spent == agg["aggregated_ebits"], f"{cname}: sim={ebits_spent} != agg={agg['aggregated_ebits']}"
        sv_orig = Statevector.from_instruction(qc)
        sv_dist = Statevector.from_instruction(dqc)
        sv_expected = Statevector.from_label("0" * (2 * k)).tensor(sv_orig)
        fidelity = float(np.abs(np.vdot(sv_expected.data, sv_dist.data)) ** 2)
        assert np.isclose(fidelity, 1.0, atol=1e-10), f"{cname}: fidelity={fidelity}"


def test_scaling_suite_capacity_and_qubit_helpers():
    """Verify scaling suite qubit-count rounding and all 5 capacity-regime generators."""
    from benchmarks.mqtbench_scaling_suite import DEFAULT_REGIMES, make_caps, valid_qubit_count

    for nom in (20, 30, 40, 50, 75, 100):
        vbe_n = valid_qubit_count("vbe_ripple_carry_adder", nom)
        assert vbe_n >= 4 and (vbe_n - 1) % 3 == 0
        cdkm_n = valid_qubit_count("cdkm_ripple_carry_adder", nom)
        assert cdkm_n >= 4 and cdkm_n % 2 == 0

    for reg in DEFAULT_REGIMES:
        caps = make_caps(40, reg)
        assert all(c >= 2 for c in caps)
        if reg.startswith("tight_"):
            assert sum(caps) == 40
        else:
            assert sum(caps) > 40
