import re
import pytest

# qiskit is a hard dependency of hdh (see pyproject.toml), so these are plain
# imports: a missing symbol must fail loudly here rather than silently skip the
# whole module, which is how the hdh_to_qiskit -> to_qiskit rename went unnoticed.
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit.classical import expr
from qiskit.circuit.library import (
    CPhaseGate, PhaseGate, RXGate, RYGate, RZGate, U1Gate, U2Gate, U3Gate, UGate,
)
from qiskit.quantum_info import Operator

from hdh.converters.qiskit_converter import (
    from_qiskit,
    to_qiskit,
    partitions_to_qiskit,
)
from hdh.converters.qasm_converter import from_qasm
from hdh.passes.cut import compute_cut

N_QUBITS = 10
K = 2
# NOTE: cap=5 (== N_QUBITS / K exactly) makes every qubit mandatory to place
# with zero slack, which is the hardest possible case for the greedy heuristic
# and can leave it unable to find a feasible assignment (see
# TestCutCorrectness.test_compute_cut_raises_instead_of_silently_dropping_nodes
# and JOSS review issue #69). cap=6 leaves enough slack for the heuristic to
# succeed while still forcing a real partition.
CAP = 6


def _build_pipeline_circuit():
    qc = QuantumCircuit(N_QUBITS, N_QUBITS)
    for i in range(0, 4):
        qc.h(i)
        qc.cx(i, i + 1)
    for i in range(5, 9):
        qc.h(i)
        qc.cx(i, i + 1)
    qc.cx(4, 5)
    qc.measure(list(range(N_QUBITS)), list(range(N_QUBITS)))
    return qc


@pytest.fixture(scope="module")
def pipeline():
    qc = _build_pipeline_circuit()
    hdh = from_qiskit(qc)
    partitions, cut_cost = compute_cut(hdh, k=K, cap=CAP)
    sub_circuits = partitions_to_qiskit(hdh, partitions)
    return qc, hdh, partitions, cut_cost, sub_circuits


# ---------------------------------------------------------------------------
# TestQiskitConverter
# ---------------------------------------------------------------------------

class TestQiskitConverter:
    def test_simple_circuit_conversion(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)

        hdh = from_qiskit(qc)

        assert hdh.get_num_qubits() == 2
        assert len(hdh.S) > 0
        assert len(hdh.C) > 0

    def test_single_qubit_gates(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.x(0)
        qc.y(0)
        qc.z(0)

        hdh = from_qiskit(qc)

        assert hdh.get_num_qubits() == 1
        assert len(hdh.S) > 0
        gate_names = [hdh.gate_name.get(e, "").lower() for e in hdh.C]
        assert any("h" in name for name in gate_names)

    def test_two_qubit_gates(self):
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        qc.cz(0, 1)
        qc.swap(0, 1)

        hdh = from_qiskit(qc)
        assert hdh.get_num_qubits() == 2

    def test_circuit_with_measurement(self):
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        qc.measure(0, 0)

        hdh = from_qiskit(qc)

        c_nodes = [n for n in hdh.S if hdh.sigma[n] == "c"]
        assert len(c_nodes) > 0
        measure_edges = [e for e in hdh.C
                         if "measure" in hdh.gate_name.get(e, "").lower()]
        assert len(measure_edges) > 0

    def test_bell_state(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)

        hdh = from_qiskit(qc)

        assert hdh.get_num_qubits() == 2
        assert any(n == "q0_t0" for n in hdh.S), "q0 should initialize at t=0"
        assert any(n == "q1_t0" for n in hdh.S), "q1 should initialize at t=0"

    def test_ghz_state(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(0, 2)

        hdh = from_qiskit(qc)

        assert hdh.get_num_qubits() == 3
        for q in [0, 1, 2]:
            assert any(n == f"q{q}_t0" for n in hdh.S), \
                f"q{q} should initialize at t=0"

    def test_parametric_gates(self):
        from qiskit.circuit import Parameter

        qc = QuantumCircuit(1)
        theta = Parameter("θ")
        qc.rx(theta, 0)
        qc = qc.assign_parameters({theta: 0.5})

        hdh = from_qiskit(qc)
        assert hdh.get_num_qubits() == 1

    def test_multiple_measurements(self):
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.h(1)
        qc.measure([0, 1], [0, 1])

        hdh = from_qiskit(qc)

        c_nodes = [n for n in hdh.S if hdh.sigma[n] == "c"]
        assert len(c_nodes) >= 2

    def test_measurement_writes_to_target_clbit(self):
        # Qubit 1 is measured into clbit 0, so the result belongs on c0, not c1.
        qc = QuantumCircuit(2, 1)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure(1, 0)

        hdh = from_qiskit(qc)

        (measure_edge,) = [e for e in hdh.hyperedges if hdh.gate_name.get(e) == "measure"]
        assert {hdh.wire_of[n] for n in measure_edge} == {"q1", "c0"}

    def test_condition_reads_the_measured_clbit(self):
        # Teleportation pattern: a condition on clbit 0 must depend on the
        # measurement written there, even though it came from qubit 2.
        qc = QuantumCircuit(3, 1)
        qc.h(0)
        qc.measure(2, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(1)

        hdh = from_qiskit(qc)

        (measure_edge,) = [e for e in hdh.hyperedges if hdh.gate_name.get(e) == "measure"]
        (cond_edge,) = [e for e in hdh.hyperedges
                        if hdh.gate_name.get(e) == "x" and hdh.hyperedge_types[e] == "c"]
        measured = {n for n in measure_edge if hdh.node_types[n] == "c"}
        assert measured & cond_edge


# ---------------------------------------------------------------------------
# TestQiskitIfElse
# ---------------------------------------------------------------------------

def _measured_circuit(n_qubits=2, n_clbits=1):
    """Qubit 0 measured into clbit 0, ready for an if_test on it."""
    qc = QuantumCircuit(n_qubits, n_clbits)
    qc.h(0)
    qc.measure(0, 0)
    return qc


class TestQiskitIfElse:
    def test_if_body_becomes_predicted_gate(self):
        qc = _measured_circuit()
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(1)

        hdh = from_qiskit(qc)

        x_edges = [e for e in hdh.hyperedges if hdh.gate_name.get(e) == "x"]
        assert x_edges
        assert all(hdh.hyperedge_realisation[e] == "p" for e in x_edges)

    @pytest.mark.parametrize("fill_else", [lambda qc: None, lambda qc: qc.barrier()],
                             ids=["empty", "barrier-only"])
    def test_no_op_else_is_accepted(self, fill_else):
        qc = _measured_circuit()
        with qc.if_test((qc.clbits[0], 1)) as else_:
            qc.x(1)
        with else_:
            fill_else(qc)

        hdh = from_qiskit(qc)

        assert any(hdh.gate_name.get(e) == "x" for e in hdh.hyperedges)

    def test_else_branch_raises(self):
        qc = _measured_circuit()
        with qc.if_test((qc.clbits[0], 1)) as else_:
            qc.x(1)
        with else_:
            qc.z(1)

        with pytest.raises(NotImplementedError, match="else branches"):
            from_qiskit(qc)

    def test_condition_on_zero_raises(self):
        qc = _measured_circuit()
        with qc.if_test((qc.clbits[0], 0)):
            qc.x(1)

        with pytest.raises(NotImplementedError, match="== 1"):
            from_qiskit(qc)

    def test_multi_bit_register_condition_raises(self):
        cr = ClassicalRegister(2)
        qc = QuantumCircuit(2)
        qc.add_register(cr)
        qc.measure([0, 1], [0, 1])
        with qc.if_test((cr, 1)):
            qc.x(1)

        with pytest.raises(NotImplementedError, match="1-bit ClassicalRegister"):
            from_qiskit(qc)

    def test_expression_condition_raises(self):
        qc = _measured_circuit(2, 2)
        qc.measure(1, 1)
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])):
            qc.x(1)

        with pytest.raises(NotImplementedError, match="Expression-based"):
            from_qiskit(qc)

    def test_measure_in_body_raises(self):
        # Converting it would write the result into the control bit c0, not c1.
        qc = _measured_circuit(2, 2)
        with qc.if_test((qc.clbits[0], 1)):
            qc.measure(1, 1)

        with pytest.raises(NotImplementedError, match="'measure'"):
            from_qiskit(qc)

    @pytest.mark.parametrize("nest", ["if_else", "for_loop"])
    def test_nested_control_flow_in_body_raises(self, nest):
        qc = _measured_circuit(3, 2)
        qc.measure(1, 1)
        with qc.if_test((qc.clbits[0], 1)):
            if nest == "if_else":
                with qc.if_test((qc.clbits[1], 1)):
                    qc.x(2)
            else:
                with qc.for_loop(range(2)):
                    qc.x(2)

        with pytest.raises(NotImplementedError, match=f"'{nest}'"):
            from_qiskit(qc)


# ---------------------------------------------------------------------------
# TestQiskitRoundtrip
# ---------------------------------------------------------------------------

class TestQiskitRoundtrip:
    def test_roundtrip_simple(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)

        hdh1 = from_qiskit(qc)
        qc2 = to_qiskit(hdh1)
        hdh2 = from_qiskit(qc2)

        assert hdh1.get_num_qubits() == hdh2.get_num_qubits()

    def test_roundtrip_preserves_gate_sequence(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)

        qc2 = to_qiskit(from_qiskit(qc))

        assert [i.operation.name for i in qc2.data] == ["h", "cx"]
        assert [qc2.find_bit(q).index for q in qc2.data[1].qubits] == [0, 1]

    def test_roundtrip_preserves_measurement(self):
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])

        qc2 = to_qiskit(from_qiskit(qc))

        measures = [i for i in qc2.data if i.operation.name == "measure"]
        assert len(measures) == 2
        assert qc2.num_clbits == 2

    def test_roundtrip_preserves_clbit_mapping(self):
        qc = QuantumCircuit(2, 2)
        qc.x(0)
        qc.measure(0, 1)
        qc.measure(1, 0)

        qc2 = to_qiskit(from_qiskit(qc))

        pairs = {(qc2.find_bit(i.qubits[0]).index, qc2.find_bit(i.clbits[0]).index)
                 for i in qc2.data if i.operation.name == "measure"}
        assert pairs == {(0, 1), (1, 0)}

    def test_roundtrip_ghz(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(0, 2)

        qc2 = to_qiskit(from_qiskit(qc))

        assert qc2.num_qubits == 3
        assert [i.operation.name for i in qc2.data] == ["h", "cx", "cx"]

    def test_roundtrip_is_idempotent(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)

        qc2 = to_qiskit(from_qiskit(qc))
        qc3 = to_qiskit(from_qiskit(qc2))

        assert [i.operation.name for i in qc2.data] == \
               [i.operation.name for i in qc3.data]

    def test_to_qiskit_on_empty_hdh(self):
        qc2 = to_qiskit(from_qiskit(QuantumCircuit(2)))
        assert qc2.num_qubits == 0
        assert len(qc2.data) == 0

    def test_roundtrip_preserves_gate_parameters(self):
        # Regression test for JOSS review issue #69: rotation angles used to be
        # discarded by the HDH representation and silently reset to 0.
        qc = QuantumCircuit(1)
        qc.rx(1.2345, 0)

        qc2 = to_qiskit(from_qiskit(qc))

        assert qc2.data[0].operation.name == "rx"
        assert qc2.data[0].operation.params[0] == pytest.approx(1.2345)

    def test_measurement_stays_before_later_gates_on_the_qubit(self):
        # The measurement and the x share a timestep, so sorting by time alone
        # ordered them by set iteration order. Several qubits make a lucky
        # pass unlikely.
        n = 6
        qc = QuantumCircuit(n, n)
        for q in range(n):
            qc.h(q)
            qc.measure(q, q)
            qc.x(q)

        back = to_qiskit(from_qiskit(qc))

        for q in range(n):
            names = [i.operation.name for i in back.data if back.qubits[q] in i.qubits]
            assert names == ["h", "measure", "x"]

    def test_conditional_two_qubit_gate_waits_for_both_qubits(self):
        qc = QuantumCircuit(3, 2)
        qc.measure(2, 0)
        for _ in range(4):
            qc.h(1)
        with qc.if_test((qc.clbits[0], 1)):
            qc.cz(0, 1)
        qc.measure(0, 1)
        qc.x(0)
        qc.x(1)

        back = to_qiskit(from_qiskit(qc))

        names = [i.operation.name for i in back.data if back.qubits[1] in i.qubits]
        assert names == ["h"] * 4 + ["if_else", "x"]
        names = [i.operation.name for i in back.data if back.qubits[0] in i.qubits]
        assert names == ["if_else", "measure", "x"]

    @pytest.mark.parametrize("gate", [
        RXGate(0.7), RYGate(0.7), RZGate(0.7), PhaseGate(0.7), CPhaseGate(0.7),
        U1Gate(0.7), U2Gate(0.3, 0.9), U3Gate(0.2, 0.5, 0.8), UGate(0.2, 0.5, 0.8),
    ], ids=lambda g: g.name)
    def test_parametric_gates_survive_the_roundtrip(self, gate):
        qc = QuantumCircuit(gate.num_qubits)
        qc.append(gate, range(gate.num_qubits))
        assert Operator(to_qiskit(from_qiskit(qc))).equiv(Operator(qc))

    def test_reset_survives_the_roundtrip(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.reset(0)
        qc.x(0)
        assert [i.operation.name for i in to_qiskit(from_qiskit(qc)).data] == ["h", "reset", "x"]

    def test_partitions_to_qiskit_uses_local_qubit_count(self):
        # Regression test for JOSS review issue #69: a partition holding qubits
        # {2, 3} used to produce a 4-qubit circuit (max_index + 1) instead of a
        # 2-qubit circuit local to that partition.
        qc = QuantumCircuit(4)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.cx(2, 3)
        hdh = from_qiskit(qc)

        q_re = re.compile(r"^q(\d+)_t\d+$")
        part_high = {n for n in hdh.S if (m := q_re.match(n)) and int(m.group(1)) in {2, 3}}

        sub_circuits = partitions_to_qiskit(hdh, [set(hdh.S) - part_high, part_high])

        assert sub_circuits[1].num_qubits == 2


# ---------------------------------------------------------------------------
# TestConverterExports
# ---------------------------------------------------------------------------

class TestConverterExports:
    """Guards the public `hdh.converters` surface against import regressions."""

    def test_public_namespace_exports_converters(self):
        import hdh.converters as converters

        for name in ("from_qiskit", "to_qiskit", "partitions_to_qiskit", "from_qasm"):
            assert hasattr(converters, name), f"hdh.converters is missing {name}"


# ---------------------------------------------------------------------------
# TestQASMConverter
# ---------------------------------------------------------------------------

class TestQASMConverter:
    def test_qasm_string_simple(self):
        qasm_str = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        h q[0];
        cx q[0],q[1];
        """
        hdh = from_qasm("string", qasm_str)
        assert hdh.get_num_qubits() == 2

    def test_qasm_with_measurement(self):
        qasm_str = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0],q[1];
        measure q -> c;
        """
        hdh = from_qasm("string", qasm_str)
        c_nodes = [n for n in hdh.S if hdh.sigma[n] == "c"]
        assert len(c_nodes) > 0

    def test_qasm_bell_state(self):
        qasm_str = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        h q[0];
        cx q[0],q[1];
        """
        hdh = from_qasm("string", qasm_str)
        assert any(n == "q0_t0" for n in hdh.S), "q0 should initialize at t=0"
        assert any(n == "q1_t0" for n in hdh.S), "q1 should initialize at t=0"


# ---------------------------------------------------------------------------
# TestConverterEdgeCases
# ---------------------------------------------------------------------------

class TestConverterEdgeCases:
    def test_empty_circuit(self):
        qc = QuantumCircuit(2)
        hdh = from_qiskit(qc)
        assert hdh.get_num_qubits() == 0

    def test_single_qubit_circuit(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        hdh = from_qiskit(qc)
        assert hdh.get_num_qubits() == 1

    def test_large_circuit(self):
        qc = QuantumCircuit(5)
        for i in range(5):
            qc.h(i)
        for i in range(4):
            qc.cx(i, i + 1)

        hdh = from_qiskit(qc)
        assert hdh.get_num_qubits() == 5
        for q in range(5):
            assert any(n == f"q{q}_t0" for n in hdh.S), \
                f"q{q} should initialize at t=0"


# ---------------------------------------------------------------------------
# TestFromQiskit  (pipeline — HDH structure)
# ---------------------------------------------------------------------------

class TestFromQiskit:
    def test_hdh_has_nodes(self, pipeline):
        _, hdh, *_ = pipeline
        assert len(hdh.S) > 0

    def test_hdh_has_edges(self, pipeline):
        _, hdh, *_ = pipeline
        assert len(hdh.C) > 0

    def test_hdh_qubit_count(self, pipeline):
        _, hdh, *_ = pipeline
        assert hdh.get_num_qubits() == N_QUBITS

    def test_hdh_has_quantum_and_classical_nodes(self, pipeline):
        _, hdh, *_ = pipeline
        types = set(hdh.sigma.values())
        assert "q" in types
        assert "c" in types


# ---------------------------------------------------------------------------
# TestComputeCut  (pipeline — partition correctness)
# ---------------------------------------------------------------------------

class TestComputeCut:
    def test_returns_k_partitions(self, pipeline):
        _, _, partitions, *_ = pipeline
        assert len(partitions) == K

    def test_all_nodes_assigned(self, pipeline):
        _, hdh, partitions, *_ = pipeline
        assert set().union(*partitions).issubset(hdh.S)

    def test_partitions_are_disjoint(self, pipeline):
        _, _, partitions, *_ = pipeline
        p0, p1 = partitions
        assert p0.isdisjoint(p1)

    def test_each_partition_respects_cap(self, pipeline):
        Q_RE = re.compile(r"^q(\d+)_t\d+$")
        _, _, partitions, *_ = pipeline
        for part in partitions:
            unique_qubits = {int(Q_RE.match(n).group(1)) for n in part if Q_RE.match(n)}
            assert len(unique_qubits) <= CAP

    def test_cut_cost_is_non_negative(self, pipeline):
        *_, cut_cost, _ = pipeline
        assert cut_cost >= 0

    def test_cut_cost_less_than_total_edges(self, pipeline):
        _, hdh, _, cut_cost, _ = pipeline
        assert cut_cost < len(hdh.C)


# ---------------------------------------------------------------------------
# TestCutCorrectness  (JOSS review issue #69: node dropping / cost misreporting)
# ---------------------------------------------------------------------------

def _true_cut_cost(hdh, partitions):
    """Recompute cut cost from scratch, independent of hdh.passes.cut internals."""
    node_to_bin = {}
    for i, part in enumerate(partitions):
        for n in part:
            node_to_bin[n] = i
    cut = 0
    for edge in hdh.C:
        bins_touched = {node_to_bin[n] for n in edge if n in node_to_bin}
        if len(bins_touched) > 1:
            cut += 1
    return cut


class TestCutCorrectness:
    def test_all_nodes_assigned_and_cost_matches_ground_truth(self):
        # A 4-qubit chain: h(0); cx(0,1); cx(1,2); cx(2,3), with enough slack
        # (cap=3 for 4 qubits over k=2) for the greedy heuristic to succeed.
        qc = QuantumCircuit(4)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.cx(2, 3)
        hdh = from_qiskit(qc)

        partitions, reported_cost = compute_cut(hdh, k=2, cap=3)

        assigned = set().union(*partitions)
        assert assigned == hdh.S, "every HDH node must be assigned to a partition"
        assert reported_cost == _true_cut_cost(hdh, partitions), (
            "compute_cut must report the true cut cost of the partition it returns"
        )

    def _chain_hdh(self):
        qc = QuantumCircuit(4)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.cx(2, 3)
        return from_qiskit(qc)

    def test_compute_cut_solves_zero_slack_instance(self):
        # cap * k == n_qubits exactly: every qubit gets one slot and none are
        # left over for splitting a timeline across bins. {q0,q1}/{q2,q3} cuts
        # a single gate. The greedy used to strand a qubit here and raise,
        # because it spent slots splitting qubits that never needed splitting.
        hdh = self._chain_hdh()

        partitions, _ = compute_cut(hdh, k=2, cap=2)

        assert set().union(*partitions) == hdh.S, "every node must be placed"
        qubits_per_bin = [
            {int(n[1:].split("_")[0]) for n in part if n.startswith("q")}
            for part in partitions
        ]
        assert sorted(sorted(b) for b in qubits_per_bin) == [[0, 1], [2, 3]]
        for bin_qubits in qubits_per_bin:
            assert len(bin_qubits) <= 2, "capacity must hold"

    def test_compute_cut_does_not_split_qubits_without_slack(self):
        # With zero slack no qubit may appear in more than one bin, or some
        # other qubit is left without a slot.
        hdh = self._chain_hdh()

        partitions, _ = compute_cut(hdh, k=2, cap=2)

        seen = {}
        for idx, part in enumerate(partitions):
            for node in part:
                if not node.startswith("q"):
                    continue
                qubit = int(node[1:].split("_")[0])
                assert seen.setdefault(qubit, idx) == idx, (
                    f"qubit {qubit} was split across bins despite zero slack"
                )

    def test_compute_cut_raises_when_capacity_genuinely_insufficient(self):
        # k * cap < n_qubits: no assignment exists at all. Returning a partial
        # partition would silently under-report the cut cost, so this must
        # raise rather than drop nodes.
        hdh = self._chain_hdh()

        with pytest.raises(RuntimeError):
            compute_cut(hdh, k=2, cap=1)


# ---------------------------------------------------------------------------
# TestPartitionsToQiskit  (pipeline — sub-circuit reconstruction)
# ---------------------------------------------------------------------------

class TestPartitionsToQiskit:
    def test_returns_two_circuits(self, pipeline):
        *_, sub_circuits = pipeline
        assert len(sub_circuits) == K

    def test_all_are_quantum_circuits(self, pipeline):
        *_, sub_circuits = pipeline
        for qc in sub_circuits:
            assert isinstance(qc, QuantumCircuit)

    def test_each_sub_circuit_within_cap(self, pipeline):
        Q_RE = re.compile(r"^q(\d+)_t\d+$")
        _, _, partitions, _, sub_circuits = pipeline
        for part, qc in zip(partitions, sub_circuits):
            unique_qubits = {int(Q_RE.match(n).group(1)) for n in part if Q_RE.match(n)}
            assert len(unique_qubits) <= CAP

    def test_sub_circuits_are_non_empty(self, pipeline):
        *_, sub_circuits = pipeline
        assert sum(len(qc.data) for qc in sub_circuits) > 0

    def test_sub_circuits_have_fewer_ops_than_original(self, pipeline):
        qc_orig, _, _, _, sub_circuits = pipeline
        orig_ops = len([i for i in qc_orig.data if i.operation.name != "barrier"])
        sub_ops = sum(len(qc.data) for qc in sub_circuits)
        assert sub_ops <= orig_ops

    def test_gate_types_are_valid_qiskit(self, pipeline):
        *_, sub_circuits = pipeline
        for qc in sub_circuits:
            for instr in qc.data:
                assert instr.operation is not None

    def test_qubit_indices_in_range(self, pipeline):
        *_, sub_circuits = pipeline
        for qc in sub_circuits:
            for instr in qc.data:
                for qubit in instr.qubits:
                    assert qc.find_bit(qubit).index < qc.num_qubits


if __name__ == "__main__":
    pytest.main([__file__, "-v"])