import math
import random

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import (
    CCXGate, CPhaseGate, CSwapGate, CXGate, CYGate, CZGate, ECRGate, HGate, RXGate, RXXGate,
    RYYGate, RZGate, SwapGate, TGate, get_standard_gate_name_mapping, iSwapGate,
)

from hdh.converters import from_qiskit, to_distributed_qiskit
from hdh.models.circuit import Circuit
from hdh.models.mbqc import MBQC
from hdh.passes.cut import (
    apply_hybrid_cut, compute_cut, cost, is_hybrid_cut_compatible, metis_telegate,
)
from hdh.passes.primitives import BELL_LABEL

from .dynamic_sim import fidelity_on, run_branch

ONE_QUBIT = [HGate(), TGate(), RXGate(0.7), RZGate(1.1)]
MULTI_QUBIT = [CXGate(), CYGate(), CZGate(), CPhaseGate(0.9), SwapGate(), iSwapGate(),
               CCXGate(), CSwapGate(), RXXGate(0.8), RYYGate(0.6), ECRGate()]


def _random_circuit(rng, n_qubits=3, depth=8):
    """Gates, mid-circuit measurements and conditional gates, each measurement
    into its own bit."""
    qc = QuantumCircuit(n_qubits, depth)
    for q in range(n_qubits):
        qc.append(rng.choice(ONE_QUBIT), [q])
    measured = []
    for _ in range(depth):
        kind = rng.choice(["one", "multi", "multi", "multi", "measure", "if"])
        gate = rng.choice(ONE_QUBIT if kind == "one" else MULTI_QUBIT)
        qubits = rng.sample(range(n_qubits), gate.num_qubits)
        if kind == "measure":
            qc.measure(qubits[0], len(measured))
            measured.append(len(measured))
        elif kind == "if" and measured:
            with qc.if_test((qc.clbits[rng.choice(measured)], 1)):
                qc.append(gate, qubits)
        else:
            qc.append(gate, qubits)
    return qc


def _random_node_partition(hdh, k, rng):
    partitions = [set() for _ in range(k)]
    for node in sorted(hdh.nodes):
        rng.choice(partitions).add(node)
    return partitions


def _wires(*groups):
    return [{f"q{q}" for q in group} for group in groups]


def _assert_equivalent(original, result, seed=0):
    """Follow one branch of the distributed circuit, then the original circuit
    with the same outcomes, and compare probabilities and final states."""
    state, outcomes, probabilities = run_branch(result.circuit, seed=seed)

    used = sorted({original.find_bit(i.clbits[0]).index
                   for i in original.data if i.operation.name == "measure"})
    data_bits = dict(zip(used, result.circuit.cregs[0] if used else []))
    expected, _, expected_probabilities = run_branch(
        original, forced={original.clbits[i]: outcomes[b] for i, b in data_bits.items()})
    # Compared jointly: measurements on different qubits may happen in another
    # order, which changes each one's probability given the previous ones.
    assert math.prod(probabilities[b] for b in data_bits.values()) == pytest.approx(
        math.prod(expected_probabilities.values()))

    qubits = [result.circuit.find_bit(result.output_qubits[q]).index
              for q in range(original.num_qubits)]
    assert fidelity_on(state, qubits, expected) == pytest.approx(1)


def _assert_only_bell_pairs_cross_devices(result):
    crossing = 0
    for item in result.circuit.data:
        devices = {result.device_of[result.circuit.find_bit(q).index] for q in item.qubits}
        if len(devices) > 1:
            assert item.operation.label == BELL_LABEL
            crossing += 1
    assert crossing == result.ebits


def _cut_quantum_edges(hdh, partitions):
    part_of = {n: d for d, part in enumerate(partitions) for n in part}
    return {e for e in hdh.hyperedges
            if hdh.hyperedge_types[e] == "q" and len({part_of[n] for n in e}) > 1}


def _every_gate_on_several_qubits():
    for name, gate in sorted(get_standard_gate_name_mapping().items()):
        if gate.num_qubits > 1:
            angles = [0.3, 0.5, 0.7, 1.1][:len(gate.params)]
            yield pytest.param(gate.base_class(*angles) if angles else gate, id=name)


class TestEquivalence:
    @pytest.mark.parametrize("gate", _every_gate_on_several_qubits())
    def test_every_standard_gate_across_devices(self, gate):
        """One qubit per device, starting from a state that shows any difference."""
        qc = QuantumCircuit(gate.num_qubits)
        for q in range(gate.num_qubits):
            qc.ry(0.4 + 0.3 * q, q)
            qc.rz(0.9 - 0.2 * q, q)
        qc.append(gate, range(gate.num_qubits))
        result = to_distributed_qiskit(
            from_qiskit(qc), _wires(*([q] for q in range(gate.num_qubits))))
        _assert_equivalent(qc, result)
        _assert_only_bell_pairs_cross_devices(result)
        assert result.ebits > 0

    @pytest.mark.parametrize("seed", range(40))
    def test_any_node_partition_of_a_random_circuit(self, seed):
        # Random node partitions also move qubits during gates and measure on
        # one device what another one needs, which real partitioners rarely do.
        rng = random.Random(seed)
        qc = _random_circuit(rng)
        hdh = from_qiskit(qc)
        partitions = _random_node_partition(hdh, 2 + seed % 2, rng)

        result = to_distributed_qiskit(hdh, partitions)

        _assert_equivalent(qc, result, seed)
        _assert_only_bell_pairs_cross_devices(result)
        cut = _cut_quantum_edges(hdh, partitions)
        assert set(result.edge_roles) == cut
        assert result.ebits >= len(cut)

    @pytest.mark.parametrize("seed", range(20))
    @pytest.mark.parametrize("primitives", [["teledata"], ["teledata", "telegate"]],
                             ids=["teledata", "both"])
    def test_qubits_fixed_to_devices(self, seed, primitives):
        rng = random.Random(100 + seed)
        qc = _random_circuit(rng)
        result = to_distributed_qiskit(from_qiskit(qc), _wires([0, 2], [1]), primitives)
        _assert_equivalent(qc, result, seed)
        _assert_only_bell_pairs_cross_devices(result)
        assert {c.kind for c in result.communications} <= {*primitives, "classical"}

    def test_partition_from_compute_cut(self):
        qc = QuantumCircuit(5, 5)
        qc.h(0)
        for q in range(4):
            qc.cx(q, q + 1)
        qc.ccx(0, 2, 4)
        qc.measure(range(5), range(5))
        hdh = from_qiskit(qc)
        partitions, cut_cost = compute_cut(hdh, k=2, cap=3)
        result = to_distributed_qiskit(hdh, partitions)
        assert cut_cost > 0
        _assert_equivalent(qc, result)

    def test_partition_from_metis_telegate(self):
        qc = QuantumCircuit(4)
        for a, b in ((0, 1), (2, 3), (1, 2), (0, 1), (2, 3)):
            qc.h(a)
            qc.cx(a, b)
        hdh = from_qiskit(qc)
        bins, _, _, _ = metis_telegate(hdh, 2, 2)
        result = to_distributed_qiskit(hdh, bins)
        _assert_equivalent(qc, result)
        assert result.ebits == 1

    def test_uncut_circuit_needs_no_communication(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        result = to_distributed_qiskit(from_qiskit(qc), _wires([0, 1], []))
        assert result.communications == [] and result.classical_bits == 0
        assert [i.operation.name for i in result.circuit.data] == ["h", "cx"]


class TestPrimitiveChoice:
    @staticmethod
    def _distribute(gate, partitions, **kwargs):
        qc = QuantumCircuit(gate.num_qubits)
        qc.append(gate, range(gate.num_qubits))
        return to_distributed_qiskit(from_qiskit(qc), partitions, **kwargs)

    @pytest.mark.parametrize("gate, partitions, expected", [
        (CXGate(), ([0], [1]), [("telegate", 0, 1)]),
        (CXGate(), ([1], [0]), [("telegate", 1, 0)]),
        (SwapGate(), ([0], [1]), [("teledata", 1, 0), ("teledata", 0, 1)]),
        (CCXGate(), ([0], [1], [2]), [("telegate", 0, 2), ("telegate", 1, 2)]),
        (CCXGate(), ([0, 2], [1]), [("telegate", 1, 0)]),
        (CSwapGate(), ([0], [1, 2]), [("telegate", 0, 1)]),
    ], ids=["cx", "cx-reversed", "swap", "ccx-3-devices", "ccx-2-devices", "cswap"])
    def test_cheapest_option_is_used(self, gate, partitions, expected):
        result = self._distribute(gate, _wires(*partitions))
        assert [(c.kind, c.source, c.target) for c in result.communications] == expected

    def test_teledata_only_moves_the_qubit_there_and_back(self):
        result = self._distribute(CXGate(), _wires([0], [1]), primitives=["teledata"])
        assert [c.kind for c in result.communications] == ["teledata"] * 2
        assert result.classical_bits == 4

    def test_telegate_only_rejects_a_gate_without_control(self):
        with pytest.raises(ValueError, match="swap.*teledata"):
            self._distribute(SwapGate(), _wires([0], [1]), primitives=["telegate"])

    def test_telegate_only_rejects_a_qubit_changing_device(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        with pytest.raises(ValueError, match="Qubit 0 moves from device 0 to 1"):
            to_distributed_qiskit(from_qiskit(qc), [{"q0_t0"}, {"q0_t1"}], ["telegate"])


class TestResources:
    def test_matches_cost_for_controlled_gates(self):
        qc = QuantumCircuit(4)
        for a, b in ((0, 1), (1, 2), (0, 3), (2, 3), (1, 2)):
            qc.cx(a, b)
        hdh = from_qiskit(qc)
        nodes = [{n for n in hdh.nodes if hdh.wire_of[n] in wires} for wires in _wires([0, 1], [2, 3])]
        assert to_distributed_qiskit(hdh, nodes).ebits == cost(hdh, nodes)[0] == 3

    @pytest.mark.parametrize("gate", [CXGate(), CZGate(), SwapGate(), CCXGate()], ids=lambda g: g.name)
    def test_a_condition_does_not_hide_the_link_between_qubits(self, gate):
        """Cutting a gate costs the same whether or not it depends on a bit (#115)."""
        n = gate.num_qubits
        plain, conditional = QuantumCircuit(n, 1), QuantumCircuit(n, 1)
        for qc in (plain, conditional):
            for q in range(n):
                qc.ry(0.4 + q, q)
            qc.measure(0, 0)
        plain.append(gate, range(n))
        with conditional.if_test((conditional.clbits[0], 1)):
            conditional.append(gate, range(n))

        quantum_costs, pairs = [], []
        for qc in (plain, conditional):
            hdh = from_qiskit(qc)
            groups = _wires([0], range(1, n))
            groups[0].add("c0")
            nodes = [{x for x in hdh.nodes if hdh.wire_of[x] in wires} for wires in groups]
            result = to_distributed_qiskit(hdh, nodes)
            _assert_equivalent(qc, result)
            quantum_costs.append(cost(hdh, nodes)[0])
            pairs.append(result.ebits)
            assert _cut_quantum_edges(hdh, nodes) == set(result.edge_roles)
        assert quantum_costs == [1, 1]
        assert pairs[0] == pairs[1] >= 1

    @pytest.mark.parametrize("gate", [
        param for param in _every_gate_on_several_qubits() if param.values[0].num_qubits == 2])
    def test_pairs_for_one_gate(self, gate):
        """RXX, RYY and ECR used to take two pairs, where the hybrid cutter planned one (#123)."""
        qc = QuantumCircuit(2)
        qc.append(gate, [0, 1])
        hdh = from_qiskit(qc)
        nodes = [{n for n in hdh.nodes if hdh.wire_of[n] == wire} for wire in ("q0", "q1")]
        needs_two = gate.name in ("swap", "iswap", "dcx", "xx_minus_yy", "xx_plus_yy")
        for share_pairs in (False, True):
            result = to_distributed_qiskit(hdh, nodes, share_pairs=share_pairs)
            assert result.ebits == (2 if needs_two else 1)
        if is_hybrid_cut_compatible(hdh)[0]:
            assert apply_hybrid_cut(hdh, nodes, max_gamma_sq=1.0).remaining_ebits == result.ebits

    def test_communication_qubits_are_reused(self):
        qc = QuantumCircuit(2)
        for _ in range(5):
            qc.cx(0, 1)
        result = to_distributed_qiskit(from_qiskit(qc), _wires([0], [1]))
        assert {r.name: r.size for r in result.circuit.qregs} == {
            "qpu0": 1, "qpu1": 1, "qpu0_comm": 1, "qpu1_comm": 1}
        assert result.ebits == 5
        _assert_equivalent(qc, result)

    def test_a_bit_is_sent_once_per_device(self):
        qc = QuantumCircuit(2, 1)
        qc.h(0)
        qc.measure(0, 0)
        for _ in range(3):
            with qc.if_test((qc.clbits[0], 1)):
                qc.x(1)
        result = to_distributed_qiskit(from_qiskit(qc), _wires([0], [1]))
        assert [(c.kind, c.source, c.target, c.wire) for c in result.communications] == [
            ("classical", 0, 1, "c0")]
        assert (result.ebits, result.classical_bits) == (0, 1)

    @pytest.mark.parametrize("seed", range(10))
    def test_to_hdh_only_cuts_bell_pairs(self, seed):
        rng = random.Random(200 + seed)
        hdh = from_qiskit(_random_circuit(rng))
        result = to_distributed_qiskit(hdh, _random_node_partition(hdh, 3, rng))
        distributed, partitions = result.to_hdh()
        assert len(partitions) == 3
        assert set().union(*partitions) == distributed.nodes
        assert cost(distributed, partitions)[0] == result.ebits

    def test_input_hdh_is_not_modified(self):
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        hdh = from_qiskit(qc)
        to_distributed_qiskit(hdh, _wires([0], [1]))
        assert hdh.edge_role == {}


class TestUnsupportedInput:
    def test_other_models_are_rejected(self):
        m = MBQC()
        m.add_operation("N", [], "a")
        m.add_operation("N", [], "b")
        m.add_operation("E", ["a", "b"], "b")
        with pytest.raises(NotImplementedError, match="Only HDHs of circuits"):
            to_distributed_qiskit(m.build_hdh(), [{"a"}, {"b"}])

    def test_unassigned_qubit_is_rejected(self):
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        with pytest.raises(ValueError, match="none of the partitions"):
            to_distributed_qiskit(from_qiskit(qc), _wires([0]))

    @pytest.mark.parametrize("partitions, name", [
        ([{"q0", "q1"}, {"q1"}], "q1"),
        ([{"q0_t0", "q0_t1", "q1"}, {"q0_t1"}], "q0_t1"),
    ])
    def test_a_qubit_on_two_devices_is_rejected(self, partitions, name):
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        with pytest.raises(ValueError, match=f"'{name}' is in partitions 0 and 1"):
            to_distributed_qiskit(from_qiskit(qc), partitions)

    def test_unknown_gate_is_rejected_rather_than_skipped(self):
        c = Circuit()
        c.add_instruction("mystery", [0, 1])
        with pytest.raises(NotImplementedError, match="mystery"):
            to_distributed_qiskit(c.build_hdh(), _wires([0], [1]))

    def test_unknown_primitive_is_rejected(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        with pytest.raises(ValueError, match="communication primitive"):
            to_distributed_qiskit(from_qiskit(qc), _wires([0]), ["carrier pigeon"])
