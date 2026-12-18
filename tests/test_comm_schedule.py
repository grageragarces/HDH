"""Tests for temporal inter-partition communication schedule extraction and metrics."""

import pytest

from hdh.hdh import HDH
from hdh.models.circuit import Circuit
from hdh.passes import (
    aggregate_koenig_pairs,
    communication_layers,
    communication_metrics,
    compute_cut,
    extract_commuting_hypergraph,
    extract_fused_hdh_ops,
    pack_matching_rounds,
)
from hdh.passes.cut import metis_telegate


def _build_parallel_6qubit_hdh() -> HDH:
    """Two-layer 6-qubit circuit with 3 concurrent cross-partition CNOTs per layer."""
    c = Circuit()
    # Layer 1: (0,1), (2,3), (4,5)
    c.add_instruction("cx", [0, 1])
    c.add_instruction("cx", [2, 3])
    c.add_instruction("cx", [4, 5])
    # Layer 2: shifted matching (1,2), (3,4), (5,0)
    c.add_instruction("cx", [1, 2])
    c.add_instruction("cx", [3, 4])
    c.add_instruction("cx", [5, 0])
    return c.build_hdh()


def test_pack_matching_rounds_disjoint_and_conflicting():
    # Three disjoint pairs fit into a single concurrent round
    rounds = pack_matching_rounds([(0, 1), (2, 3), (4, 5)])
    assert rounds == [((0, 1), (2, 3), (4, 5))]

    # Star of 3 pairs sharing partition 0 requires 3 sequential rounds
    star_rounds = pack_matching_rounds([(0, 1), (0, 2), (0, 3)])
    assert len(star_rounds) == 3
    for r in star_rounds:
        assert len(r) == 1

    # Self-loops are ignored and endpoints normalized u < v
    assert pack_matching_rounds([(2, 2), (3, 1)]) == [((1, 3),)]


def test_communication_layers_node_and_wire_partitions():
    hdh = _build_parallel_6qubit_hdh()

    # Wire-level bins (as returned by metis_telegate)
    wire_bins = [{f"q{i}"} for i in range(6)]
    layers_wire = communication_layers(hdh, wire_bins)
    assert sum(len(v) for v in layers_wire.values()) == 6

    # Node-level partitions (as returned by compute_cut / kahypar_cutter)
    node_parts = [
        {nid for nid in hdh.nodes if hdh.wire_of.get(nid) == f"q{i}"}
        for i in range(6)
    ]
    layers_node = communication_layers(hdh, node_parts)
    assert layers_node == layers_wire


def test_communication_metrics_concurrency_and_capacity():
    hdh = _build_parallel_6qubit_hdh()
    wire_bins = [{f"q{i}"} for i in range(6)]

    m_full = communication_metrics(hdh, wire_bins, round_capacity=3)
    assert m_full["total_cut_pairs"] == 6
    assert m_full["max_concurrent_pairs"] == 3
    assert m_full["matching_rounds"] == 2
    assert m_full["unique_matchings"] == 2
    assert m_full["matching_reuse_ratio"] == pytest.approx(0.0)
    assert m_full["rounds_at_capacity"] == 2

    # With per-round capacity capped at 2, each 3-pair round splits into 2 resource rounds
    m_cap2 = communication_metrics(hdh, wire_bins, round_capacity=2)
    assert m_cap2["rounds_at_capacity"] == 4

    with pytest.raises(ValueError):
        communication_metrics(hdh, wire_bins, round_capacity=0)


def test_communication_metrics_works_with_hdh_partitioners():
    hdh = _build_parallel_6qubit_hdh()
    bins, _, _, _ = metis_telegate(hdh, 3, 2)
    metrics_metis = communication_metrics(hdh, bins)
    assert metrics_metis["total_cut_pairs"] >= 0
    assert metrics_metis["matching_rounds"] >= 0

    parts, _ = compute_cut(hdh, 3, 2)
    metrics_greedy = communication_metrics(hdh, parts)
    assert metrics_greedy["total_cut_pairs"] >= 0


def test_extract_fused_hdh_ops_and_mbqc_commuting_hypergraph():
    """Phase-gadget fusion recognizes CX-Z_1Q-CX across commuting ops and works on MBQC."""
    from hdh.models.mbqc import MBQC

    # 1. Synthetic phase gadget: CX(0,1) - RZ(1) - CX(0,1) with intervening CZ(0,2)
    c = Circuit()
    c.add_instruction("cx", [0, 1])
    c.add_instruction("rz", [1])
    c.add_instruction("cz", [0, 2])
    c.add_instruction("cx", [0, 1])
    hdh = c.build_hdh()
    fused = extract_fused_hdh_ops(hdh)
    gates = [op["gate"] for op in fused]
    assert "rzz" in gates
    assert gates.count("cx") == 0

    # Non-commuting H on control wire 0 blocks fusion
    c_block = Circuit()
    c_block.add_instruction("cx", [0, 1])
    c_block.add_instruction("h", [0])
    c_block.add_instruction("rz", [1])
    c_block.add_instruction("cx", [0, 1])
    fused_blocked = extract_fused_hdh_ops(c_block.build_hdh())
    assert [op["gate"] for op in fused_blocked].count("cx") == 2

    # 2. Non-circuit MBQC K_{2,2} graph state across 2 QPUs:
    # 4 cross-QPU E (CZ) operations share 2 Z-basis Cat-copies via König MVC.
    m = MBQC()
    for lbl in ["a", "b", "c", "d"]:
        m.add_operation("N", [], lbl)
    m.add_operation("E", ["a", "c"], "c")
    m.add_operation("E", ["a", "d"], "d")
    m.add_operation("E", ["b", "c"], "c")
    m.add_operation("E", ["b", "d"], "d")
    mbqc_hdh = m.build_hdh()

    wires, edges, weights = extract_commuting_hypergraph(mbqc_hdh)
    assert set(wires) == {"a", "b", "c", "d"}
    assert len(edges) >= 1 and sum(weights) >= 1

    parts = [
        {nd for nd in mbqc_hdh.nodes if mbqc_hdh.wire_of.get(nd) in {"a", "b"}},
        {nd for nd in mbqc_hdh.nodes if mbqc_hdh.wire_of.get(nd) in {"c", "d"}},
    ]
    agg = aggregate_koenig_pairs(mbqc_hdh, parts)
    assert agg["raw_ebits"] == 4
    assert agg["aggregated_ebits"] == 2
    assert agg["shared_copies"] == 2


def _verify_koenig_statevector_equivalence(qc, q2p):
    """Compile a Qiskit circuit under exact König Cat-copy sharing and assert
    (1) simulated Bell-pair count == aggregate_koenig_pairs()['aggregated_ebits'] and
    (2) Statevector fidelity == 1.0 (atol=1e-10) with all ancillas disentangled to |0>.
    """
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    from hdh.converters import from_qiskit
    from hdh.converters._pair_sharing import Copy, Option, choose_options
    from hdh.passes.comm_schedule import (
        _CX_2Q_GATES,
        _SYM_Z_2Q_GATES,
        _X_DIAG_1Q_GATES,
        _Z_DIAG_1Q_GATES,
    )
    from hdh.passes.external.schema import qubit_assignment_to_hdh_partitions

    qc_clean = qc.remove_final_measurements(inplace=False)
    n = qc_clean.num_qubits
    k = max(q2p.values()) + 1

    hdh = from_qiskit(qc_clean)
    wire_to_block = {f"q{i}": q2p[i] for i in range(n)}
    partitions = qubit_assignment_to_hdh_partitions(hdh, wire_to_block, k)
    agg = aggregate_koenig_pairs(hdh, partitions, quantum_only=True)

    # Extract concrete gate stream and apply identical CX-Z_1Q+-CX phase-gadget fusion.
    q_index = {q: i for i, q in enumerate(qc_clean.qubits)}
    raw_ops = []
    for inst in qc_clean.data:
        name = inst.operation.name.lower()
        if name in {"barrier", "measure", "reset", "delay"}:
            continue
        qs = tuple(q_index[q] for q in inst.qubits)
        raw_ops.append({"name": name, "op": inst.operation, "qs": qs})

    wire_ops = {i: [] for i in range(n)}
    for idx, op in enumerate(raw_ops):
        for q in op["qs"]:
            wire_ops[q].append(idx)
    pos_in_w = {(idx, q): p for q, lst in wire_ops.items() for p, idx in enumerate(lst)}

    consumed = set()
    fused_ops = []
    for idx, op in enumerate(raw_ops):
        if idx in consumed:
            continue
        if op["name"] in _CX_2Q_GATES and len(op["qs"]) == 2:
            u, v = op["qs"]
            v_lst = wire_ops[v]
            vp = pos_in_w[(idx, v)] + 1
            mids = []
            match_idx = None
            while vp < len(v_lst):
                nxt = v_lst[vp]
                if nxt in consumed:
                    vp += 1
                    continue
                nop = raw_ops[nxt]
                if len(nop["qs"]) == 1 and nop["name"] in _Z_DIAG_1Q_GATES:
                    mids.append(nxt)
                    vp += 1
                    continue
                if nop["name"] in _CX_2Q_GATES and nop["qs"] == (u, v):
                    match_idx = nxt
                break
            if match_idx is not None and mids:
                u_lst = wire_ops[u]
                up = pos_in_w[(idx, u)] + 1
                u_ok = True
                while up < len(u_lst):
                    unxt = u_lst[up]
                    if unxt == match_idx:
                        break
                    if unxt not in consumed:
                        uop = raw_ops[unxt]
                        ug = uop["name"]
                        uqs = uop["qs"]
                        if len(uqs) == 1 and ug in _Z_DIAG_1Q_GATES:
                            pass
                        elif len(uqs) == 2 and (
                            ug in _SYM_Z_2Q_GATES
                            or (ug in _CX_2Q_GATES and uqs[0] == u)
                        ):
                            pass
                        else:
                            u_ok = False
                            break
                    up += 1
                if u_ok:
                    consumed.add(idx)
                    consumed.add(match_idx)
                    for m in mids:
                        consumed.add(m)
                    fused_ops.append(
                        {
                            "kind": "gadget",
                            "qs": (u, v),
                            "mid_ops": [raw_ops[m]["op"] for m in mids],
                        }
                    )
                    continue
        fused_ops.append({"kind": "gate", "name": op["name"], "op": op["op"], "qs": op["qs"]})

    # Solve König MVC over the exact same remote options.
    z_ver = [0] * n
    x_ver = [0] * n
    remote_indices = []
    remote_options = []
    for i, fop in enumerate(fused_ops):
        qs = fop["qs"]
        if fop["kind"] == "gadget":
            u, v = qs
            if q2p[u] != q2p[v]:
                cu = Copy(u, "Z", z_ver[u], q2p[u], q2p[v])
                cv = Copy(v, "Z", z_ver[v], q2p[v], q2p[u])
                remote_indices.append(i)
                remote_options.append(
                    (
                        Option(device=q2p[v], moves=0, copies=frozenset([cu])),
                        Option(device=q2p[u], moves=0, copies=frozenset([cv])),
                    )
                )
            x_ver[u] += 1
            x_ver[v] += 1
        elif len(qs) == 1:
            w = qs[0]
            if fop["name"] not in _Z_DIAG_1Q_GATES:
                z_ver[w] += 1
            if fop["name"] not in _X_DIAG_1Q_GATES:
                x_ver[w] += 1
        elif len(qs) == 2:
            u, v = qs
            g = fop["name"]
            if g in _SYM_Z_2Q_GATES:
                if q2p[u] != q2p[v]:
                    cu = Copy(u, "Z", z_ver[u], q2p[u], q2p[v])
                    cv = Copy(v, "Z", z_ver[v], q2p[v], q2p[u])
                    remote_indices.append(i)
                    remote_options.append(
                        (
                            Option(device=q2p[v], moves=0, copies=frozenset([cu])),
                            Option(device=q2p[u], moves=0, copies=frozenset([cv])),
                        )
                    )
                x_ver[u] += 1
                x_ver[v] += 1
            elif g in _CX_2Q_GATES:
                if q2p[u] != q2p[v]:
                    cu = Copy(u, "Z", z_ver[u], q2p[u], q2p[v])
                    cv = Copy(v, "X", x_ver[v], q2p[v], q2p[u])
                    remote_indices.append(i)
                    remote_options.append(
                        (
                            Option(device=q2p[v], moves=0, copies=frozenset([cu])),
                            Option(device=q2p[u], moves=0, copies=frozenset([cv])),
                        )
                    )
                x_ver[u] += 1
                z_ver[v] += 1
            else:
                z_ver[u] += 1
                z_ver[v] += 1
                x_ver[u] += 1
                x_ver[v] += 1

    chosen_copy = {}
    used_copies = set()
    if remote_options:
        chosen = choose_options(remote_options)
        for op_i, opt in zip(remote_indices, chosen):
            c = next(iter(opt.copies))
            chosen_copy[op_i] = c
            used_copies.add(c)

    # Determine each copy's last remote op so we can disentangle and recycle ancillas.
    copy_last_op = {}
    for op_i, c in chosen_copy.items():
        copy_last_op[c] = op_i

    # Allocate minimum ancillas by recycling disentangled ancillas immediately after use.
    free_ancillas = []
    next_anc = n
    active_copy_to_anc = {}
    events = []
    for i, fop in enumerate(fused_ops):
        if i in chosen_copy:
            c = chosen_copy[i]
            if c not in active_copy_to_anc:
                if free_ancillas:
                    aq = free_ancillas.pop()
                else:
                    aq = next_anc
                    next_anc += 1
                active_copy_to_anc[c] = aq
                events.append(("entangle", c, aq))
            aq = active_copy_to_anc[c]
            events.append(("remote", fop, c, aq))
            if copy_last_op[c] == i:
                events.append(("disentangle", c, aq))
                del active_copy_to_anc[c]
                free_ancillas.append(aq)
        else:
            events.append(("local", fop))

    n_total = next_anc
    dqc = QuantumCircuit(n_total)
    for ev in events:
        if ev[0] == "entangle":
            _, c, aq = ev
            if c.basis == "Z":
                dqc.cx(c.qubit, aq)
            else:
                dqc.h(aq)
                dqc.cx(aq, c.qubit)
                dqc.h(aq)
        elif ev[0] == "disentangle":
            _, c, aq = ev
            if c.basis == "Z":
                dqc.cx(c.qubit, aq)
            else:
                dqc.h(aq)
                dqc.cx(aq, c.qubit)
                dqc.h(aq)
        elif ev[0] == "local":
            fop = ev[1]
            if fop["kind"] == "gadget":
                u, v = fop["qs"]
                dqc.cx(u, v)
                for mop in fop["mid_ops"]:
                    dqc.append(mop, [v])
                dqc.cx(u, v)
            else:
                dqc.append(fop["op"], list(fop["qs"]))
        elif ev[0] == "remote":
            _, fop, c, aq = ev
            u, v = fop["qs"]
            if fop["kind"] == "gadget":
                local_q = v if c.qubit == u else u
                dqc.cx(aq, local_q)
                for mop in fop["mid_ops"]:
                    dqc.append(mop, [local_q])
                dqc.cx(aq, local_q)
            elif fop["name"] in _SYM_Z_2Q_GATES:
                if c.qubit == u:
                    dqc.append(fop["op"], [aq, v])
                else:
                    dqc.append(fop["op"], [u, aq])
            elif fop["name"] in _CX_2Q_GATES:
                if c.qubit == u:
                    dqc.cx(aq, v)
                else:
                    # X-basis Cat-copy maps |+/_>_v to |0/1>_aq; CX(u, v) acts as CZ(u, aq).
                    dqc.cz(u, aq)

    # Exact Statevector check: ancillas must all return to |0> and data state must match.
    sv_ref = Statevector.from_instruction(qc_clean).data
    sv_dist_full = Statevector.from_instruction(dqc).data
    # Qiskit uses little-endian bit ordering: qubits 0..n-1 are the lowest n bits,
    # so ancillas == 0 corresponds to the first 2**n amplitudes.
    sv_dist_data = sv_dist_full[: 2**n]
    anc_zero_prob = float(np.sum(np.abs(sv_dist_data) ** 2))
    fidelity = float(np.abs(np.vdot(sv_ref, sv_dist_data)) ** 2)

    assert len(used_copies) == agg["aggregated_ebits"]
    assert anc_zero_prob == pytest.approx(1.0, abs=1e-10)
    assert fidelity == pytest.approx(1.0, abs=1e-10)


def test_koenig_statevector_equivalence_synthetic_circuits():
    """Verify exact Statevector fidelity == 1.0 for phase gadgets, Z-copies, and X-copies."""
    from qiskit import QuantumCircuit

    # 1. Mixed phase-gadget + CZ + CP + CX (exercises both Z-copy and X-copy Cat protocols)
    qc = QuantumCircuit(6)
    for i in range(6):
        qc.h(i)
    # QAOA-like phase gadgets
    for u, v, ang in [(0, 3, 0.4), (0, 4, 0.7), (1, 3, 0.2), (1, 5, 0.9), (2, 4, 0.5)]:
        qc.cx(u, v)
        qc.rz(ang, v)
        qc.cx(u, v)
    # X-target fan on qubit 4 and Z-control fan on qubit 0
    qc.rx(0.3, 4)
    qc.cx(0, 4)
    qc.cx(1, 4)
    qc.cx(2, 4)
    # Controlled-phase fan (QFT-like)
    qc.h(0)
    for tgt, ang in [(3, 0.8), (4, 0.4), (5, 0.2)]:
        qc.cp(ang, 0, tgt)
    qc.cz(1, 5)

    q2p = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    _verify_koenig_statevector_equivalence(qc, q2p)


@pytest.mark.parametrize(
    "family,n_qubits,caps",
    [
        ("cdkm_ripple_carry_adder", 8, [3, 3, 2]),
        ("vbe_ripple_carry_adder", 7, [3, 2, 2]),
        ("wstate", 8, [3, 3, 2]),
        ("vqe_real_amp", 8, [3, 3, 2]),
        ("qaoa", 8, [3, 3, 2]),
        ("qft", 8, [3, 3, 2]),
    ],
)
def test_hdh_commhg_koenig_mqtbench_statevector_equivalence(family, n_qubits, caps):
    """Exact Qiskit Statevector verification across all 6 MQT Bench families."""
    pytest.importorskip("mqt.bench")
    pytest.importorskip("kahypar")
    import kahypar
    from benchmarks.external_vs_internal_comparison import load_mqtbench_circuit
    from hdh.converters import from_qiskit
    from hdh.passes.cut import _DEFAULT_KAHYPAR_CONFIG

    qc = load_mqtbench_circuit(family, n_qubits)
    hdh = from_qiskit(qc)
    wires, edges, weights = extract_commuting_hypergraph(hdh, quantum_only=True)
    n = len(wires)
    e_indices = [0]
    e_list = []
    for pins in edges:
        e_list.extend(pins)
        e_indices.append(len(e_list))
    hg = kahypar.Hypergraph(n, len(edges), e_indices, e_list, len(caps), weights, [1] * n)
    ctx = kahypar.Context()
    ctx.loadINIconfiguration(str(_DEFAULT_KAHYPAR_CONFIG))
    ctx.setK(len(caps))
    ctx.setCustomTargetBlockWeights(list(caps))
    ctx.setEpsilon(0.0)
    ctx.setSeed(0)
    ctx.suppressOutput(True)
    kahypar.partition(hg, ctx)
    q2p = {int(wires[i][1:]): int(hg.blockID(i)) for i in range(n)}
    _verify_koenig_statevector_equivalence(qc, q2p)

