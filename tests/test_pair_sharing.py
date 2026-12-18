"""Tests for `to_distributed_qiskit(..., share_pairs=True)`, where gates share Bell pairs (#99)."""
import itertools
import random

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import (
    CCXGate, CCZGate, CPhaseGate, CXGate, CZGate, HGate, RXGate, RXXGate, RYYGate, RZGate, RZZGate,
)

from hdh.converters import from_qiskit, to_distributed_qiskit
from hdh.passes.cut import compute_cut, cost
from hdh.passes.primitives import BELL_LABEL

from .test_distributed_converter import (
    _assert_equivalent, _assert_only_bell_pairs_cross_devices, _cut_quantum_edges,
    _random_circuit, _random_node_partition, _wires,
)


def _distribute(qc, *groups, **options):
    return to_distributed_qiskit(from_qiskit(qc), _wires(*groups), share_pairs=True, **options)


def _transfers(result):
    """Who is copied or moved where, e.g. [("telegate", "q0", 1)]."""
    return [(c.kind, c.wire, c.target) for c in result.communications if c.kind != "classical"]


def _qft(n):
    qc = QuantumCircuit(n)
    for target in reversed(range(n)):
        qc.h(target)
        for control in range(target):
            qc.cp(3.141592653589793 / 2 ** (target - control), control, target)
    return qc


def _start(n, bits=0):
    """A circuit whose state shows any wrong gate."""
    qc = QuantumCircuit(n, bits)
    for q in range(n):
        qc.ry(0.4 + 0.3 * q, q)
        qc.rz(0.9 - 0.2 * q, q)
    return qc


class TestSavings:
    @pytest.mark.parametrize("n, separate, shared", [(4, 4, 2), (8, 16, 4), (16, 64, 8)])
    def test_qft(self, n, separate, shared):
        hdh = from_qiskit(_qft(n))
        halves = _wires(range(n // 2), range(n // 2, n))
        assert to_distributed_qiskit(hdh, halves).ebits == separate
        assert to_distributed_qiskit(hdh, halves, share_pairs=True).ebits == shared

    def test_qft_gives_the_same_state(self):
        qc = _start(6).compose(_qft(6))
        _assert_equivalent(qc, _distribute(qc, range(3), range(3, 6)))

    def test_one_control_for_several_gates(self):
        qc = _start(4)
        for target in (1, 2, 3):
            qc.cx(0, target)
        result = _distribute(qc, [0], [1, 2, 3])
        assert _transfers(result) == [("telegate", "q0", 1)]
        _assert_equivalent(qc, result)

    @pytest.mark.parametrize("hub", [0, 3])
    def test_the_qubit_worth_copying_is_found(self, hub):
        """Either qubit of a CZ can be copied, but only the one in all of them saves pairs."""
        others = [q for q in range(4) if q != hub]
        qc = _start(4)
        for q in others:
            qc.cz(q, hub)
        groups = [[hub], others] if hub == 0 else [others, [hub]]
        result = _distribute(qc, *groups)
        assert [wire for _, wire, _ in _transfers(result)] == [f"q{hub}"]
        _assert_equivalent(qc, result)

    def test_each_other_device_needs_its_own_copy(self):
        qc = _start(5)
        for target in (1, 3, 2, 4):
            qc.cx(0, target)
        result = _distribute(qc, [0], [1, 2], [3, 4])
        assert _transfers(result) == [("telegate", "q0", 1), ("telegate", "q0", 2)]
        _assert_equivalent(qc, result)

    def test_gates_with_several_controls(self):
        qc = _start(5)
        qc.ccx(0, 1, 3)
        qc.cx(0, 4)
        qc.ccx(1, 0, 4)
        result = _distribute(qc, [0, 1, 2], [3, 4])
        assert sorted(_transfers(result)) == [("telegate", "q0", 1), ("telegate", "q1", 1)]
        _assert_equivalent(qc, result)

    def test_copying_controls_beats_moving_the_target(self):
        """For one CCX both take 2 pairs, but only the copies can be used again."""
        qc = _start(4)
        qc.ccx(0, 1, 2)
        qc.ccx(0, 1, 3)
        result = _distribute(qc, [0, 1], [2, 3])
        assert sorted(_transfers(result)) == [("telegate", "q0", 1), ("telegate", "q1", 1)]
        _assert_equivalent(qc, result)

    def test_gates_of_different_sizes_share_a_copy(self):
        qc = _start(4)
        qc.ccz(3, 0, 1)
        qc.cz(3, 2)
        result = _distribute(qc, [0, 1, 2], [3])
        assert _transfers(result) == [("telegate", "q3", 0)]
        _assert_equivalent(qc, result)

    def test_copies_that_exist_anyway_are_taken_into_account(self):
        """The CNOT needs a copy of qubit 3, which then does the first CZ for free.
        A copy of qubit 4 does the other two."""
        qc = _start(5)
        qc.cx(3, 0)
        qc.cz(3, 1)
        qc.cz(1, 4)
        qc.cz(4, 2)
        result = _distribute(qc, [0, 1, 2], [3, 4])
        assert sorted(_transfers(result)) == [("telegate", "q3", 0), ("telegate", "q4", 0)]
        _assert_equivalent(qc, result)

    @pytest.mark.parametrize("seed", range(40))
    def test_no_choice_of_copies_is_better(self, seed):
        """Compare with every way of choosing which qubit to copy, for each gate."""
        # Each gate, with the basis in which it is diagonal on each of its qubits, if any.
        # A copy made in one basis works until a gate that isn't diagonal in it.
        gates = [(HGate(), "-"), (RXGate(0.3), "X"), (RZGate(0.3), "Z"), (CXGate(), "ZX"),
                 (CZGate(), "ZZ"), (CPhaseGate(0.7), "ZZ"), (RZZGate(0.4), "ZZ"),
                 (RXXGate(0.4), "XX"), (RXXGate(0.9), "XX"), (RYYGate(0.5), "YY")]
        rng = random.Random(seed)
        n, devices = 5, [0, 0, 1, 1, rng.randrange(3)]
        qc, cut_gates = _start(n), []
        changes = {(q, basis): 0 for q in range(n) for basis in "XYZ"}
        while len(cut_gates) < 9:
            gate, bases = rng.choice(gates)
            qubits = rng.sample(range(n), gate.num_qubits)
            qc.append(gate, qubits)
            if len({devices[q] for q in qubits}) == 2:
                a, b = qubits
                copies = [(a, bases[0], changes[a, bases[0]], devices[b])]
                if gate.name != "cx":  # either qubit can be copied
                    copies.append((b, bases[1], changes[b, bases[1]], devices[a]))
                cut_gates.append(copies)
            for q, diagonal in zip(qubits, bases):
                for basis in set("XYZ") - {diagonal}:
                    changes[q, basis] += 1
        fewest = min(len(set(choice)) for choice in itertools.product(*cut_gates))

        groups = [[q for q in range(n) if devices[q] == d] for d in range(3)]
        result = _distribute(qc, *groups)
        assert result.ebits == fewest
        _assert_equivalent(qc, result, seed)


class TestWhenACopyStops:
    """After any of these, qubit 0 has changed, so its old copy can't be used."""

    @pytest.mark.parametrize("change", [
        lambda qc: qc.h(0),
        lambda qc: qc.x(0),
        lambda qc: qc.cx(1, 0),
        lambda qc: qc.swap(0, 1),
        lambda qc: qc.reset(0),
        lambda qc: qc.measure(0, 0),
        lambda qc: qc.rxx(0.4, 0, 1),
    ], ids=["h", "x", "target of a gate", "swap", "reset", "measure", "rxx"])
    def test_a_change_needs_a_new_pair(self, change):
        qc = _start(4, 1)
        qc.cx(0, 2)
        change(qc)
        qc.cx(0, 3)
        result = _distribute(qc, [0, 1], [2, 3])
        assert _transfers(result) == [("telegate", "q0", 1)] * 2
        _assert_equivalent(qc, result)

    def test_a_conditional_change_needs_a_new_pair(self):
        qc = _start(4, 1)
        qc.measure(1, 0)
        qc.cx(0, 2)
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
        qc.cx(0, 3)
        result = _distribute(qc, [0, 1], [2, 3])
        assert result.ebits == 2
        for seed in range(6):
            _assert_equivalent(qc, result, seed)

    @pytest.mark.parametrize("no_change", [
        lambda qc: qc.rz(0.3, 0),
        lambda qc: qc.t(0),
        lambda qc: qc.cx(0, 1),
        lambda qc: qc.cz(1, 0),
        lambda qc: qc.h(2),
    ], ids=["rz", "t", "control of a gate", "cz", "other qubit"])
    def test_other_gates_keep_the_copy(self, no_change):
        qc = _start(4)
        qc.cx(0, 2)
        no_change(qc)
        qc.cx(0, 3)
        result = _distribute(qc, [0, 1], [2, 3])
        assert result.ebits == 1
        _assert_equivalent(qc, result)

    @pytest.mark.parametrize("gate, between, pairs", [
        ("rxx", "rx", 1), ("rxx", "x", 1), ("rxx", "rz", 2), ("rxx", "ry", 2),
        ("ryy", "ry", 1), ("ryy", "y", 1), ("ryy", "rz", 2), ("ryy", "rx", 2),
        ("rzz", "rz", 1), ("rzz", "z", 1), ("rzz", "rx", 2), ("rzz", "ry", 2),
    ])
    def test_a_copy_in_another_basis(self, gate, between, pairs):
        """RXX and RYY can share a copy too, but other gates end it than for a control."""
        qc = _start(4)
        getattr(qc, gate)(0.6, 0, 2)
        getattr(qc, between)(*([0.3] if between[0] == "r" else []), 0)
        getattr(qc, gate)(0.8, 0, 3)
        result = _distribute(qc, [0, 1], [2, 3])
        assert _transfers(result) == [("telegate", "q0", 1)] * pairs
        _assert_equivalent(qc, result)

    def test_gates_in_different_bases_need_their_own_copies(self):
        qc = _start(4)
        qc.rzz(0.6, 0, 2)
        qc.rxx(0.7, 0, 3)
        qc.h(2)  # so that a copy of qubit 2 can't do both rzz gates instead
        qc.rzz(0.8, 0, 2)
        result = _distribute(qc, [0, 1], [2, 3])
        assert result.ebits == 3
        _assert_equivalent(qc, result)

    def test_a_move_needs_a_new_pair(self):
        """Qubit 0 is copied to device 1, moves to device 2, and is copied again."""
        qc = _start(3)
        qc.cx(0, 1)
        qc.p(0.3, 0)
        qc.cx(0, 2)
        hdh = from_qiskit(qc)
        (step,) = [e for e in hdh.hyperedges if hdh.gate_name[e] == "p"]
        moves_at = max(hdh.time_map[node] for node in step)
        partitions = [set(), set(), set()]
        for node in hdh.nodes:
            if hdh.wire_of[node] == "q0":
                partitions[2 if hdh.time_map[node] >= moves_at else 0].add(node)
            else:
                partitions[1].add(node)
        result = to_distributed_qiskit(hdh, partitions, share_pairs=True)
        assert _transfers(result) == [
            ("telegate", "q0", 1), ("teledata", "q0", 2), ("telegate", "q0", 1)]
        _assert_equivalent(qc, result)

    def test_a_copy_is_given_back_after_its_last_gate(self):
        """So that its communication qubit can be used again."""
        qc = _start(4)
        qc.cx(0, 2)
        qc.cx(0, 3)
        qc.cx(1, 2)
        qc.cx(1, 3)
        result = _distribute(qc, [0, 1], [2, 3])
        assert result.ebits == 2
        assert {r.name: r.size for r in result.circuit.qregs if "comm" in r.name} == {
            "qpu0_comm": 1, "qpu1_comm": 1}


class TestAnyCircuit:
    @pytest.mark.parametrize("seed", range(60))
    def test_random_circuit_and_node_partition(self, seed):
        """Qubits that move at any time, measurements, resets and conditions."""
        rng = random.Random(1000 + seed)
        qc = _random_circuit(rng, depth=10)
        hdh = from_qiskit(qc)
        if seed % 3:
            partitions = _random_node_partition(hdh, 2 + seed % 2, rng)
        else:
            groups = _wires([0, 2], [1])
            partitions = [{n for n in hdh.nodes if hdh.wire_of[n] in g} for g in groups]
            partitions[0] |= hdh.nodes - set().union(*partitions)
        separate = to_distributed_qiskit(hdh, partitions)
        shared = to_distributed_qiskit(hdh, partitions, share_pairs=True)

        _assert_equivalent(qc, shared, seed)
        _assert_only_bell_pairs_cross_devices(shared)
        assert shared.ebits <= separate.ebits
        # Every cut still has a primitive, even if it uses another gate's pair.
        assert set(shared.edge_roles) == _cut_quantum_edges(hdh, partitions)

        distributed, devices = shared.to_hdh()
        assert cost(distributed, devices)[0] == shared.ebits

    def test_partition_from_compute_cut(self):
        qc = _start(6).compose(_qft(6))
        hdh = from_qiskit(qc)
        partitions, cut_cost = compute_cut(hdh, k=2, cap=4)
        result = to_distributed_qiskit(hdh, partitions, share_pairs=True)
        assert result.ebits < cut_cost
        _assert_equivalent(qc, result)


class TestOptions:
    def test_off_by_default(self):
        qc = _start(3)
        qc.cx(0, 1)
        qc.cx(0, 2)
        hdh, groups = from_qiskit(qc), _wires([0], [1, 2])
        assert to_distributed_qiskit(hdh, groups).ebits == 2
        assert to_distributed_qiskit(hdh, groups, share_pairs=False).ebits == 2

    def test_teledata_alone_shares_nothing(self):
        qc = _start(3)
        qc.cx(0, 1)
        qc.cx(0, 2)
        result = _distribute(qc, [0], [1, 2], primitives=["teledata"])
        assert {kind for kind, _, _ in _transfers(result)} == {"teledata"}
        assert result.ebits == 4
        _assert_equivalent(qc, result)

    @pytest.mark.parametrize("gate", [CCXGate(), CCZGate()], ids=["ccx", "ccz"])
    def test_telegate_alone(self, gate):
        qc = _start(4)
        qc.append(gate, [0, 1, 2])
        qc.append(gate, [1, 0, 3])
        result = _distribute(qc, [0, 1], [2, 3], primitives=["telegate"])
        assert {kind for kind, _, _ in _transfers(result)} == {"telegate"}
        assert result.ebits == 2
        _assert_equivalent(qc, result)

    def test_noise_model_still_covers_every_link(self):
        pytest.importorskip("qiskit_aer")
        result = _distribute(_qft(4), [0, 1], [2, 3])
        bells = [i for i in result.circuit.data if i.operation.label == BELL_LABEL]
        assert len(bells) == result.ebits == 2
        assert result.noise_model(bell_fidelity=0.9) is not None
