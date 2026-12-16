import random
import sys

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator, Statevector, average_gate_fidelity, state_fidelity

from hdh.converters import from_qiskit, to_distributed_qiskit
from hdh.passes.primitives import BELL_LABEL

from .test_distributed_converter import _random_circuit, _random_node_partition, _wires

pytest.importorskip("qiskit_aer")
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_aer.noise import NoiseModel  # noqa: E402

BELL_STATE = Statevector([1, 0, 0, 1]) / 2 ** 0.5
SHOTS = 20_000


def _chain(n_qubits, groups):
    """A GHZ circuit, so that links join consecutive groups only."""
    qc = QuantumCircuit(n_qubits, n_qubits)
    qc.h(0)
    for q in range(n_qubits - 1):
        qc.cx(q, q + 1)
    qc.measure(range(n_qubits), range(n_qubits))
    return to_distributed_qiskit(from_qiskit(qc), _wires(*groups))


def _pairs(result, label):
    """Qubit indices of the cx gates carrying `label`."""
    return [[result.circuit.find_bit(q).index for q in item.qubits]
            for item in result.circuit.data
            if item.operation.name == "cx" and item.operation.label == label]


def _entangle(result, noise, pair, label):
    """Fidelity with a Bell state of the pair made by a noisy cx on `pair`."""
    qc = QuantumCircuit(result.circuit.num_qubits)
    qc.h(pair[0])
    qc.append(CXGate(label=label), pair)
    qc.save_density_matrix(pair)
    simulator = AerSimulator(method="density_matrix", noise_model=noise)
    return state_fidelity(simulator.run(qc).result().data()["density_matrix"], BELL_STATE)


def _success_rate(circuit, noise, accepted, n_bits, **transpile_options):
    """Fraction of shots whose original bits (read c0 first) are in `accepted`."""
    simulator = AerSimulator(noise_model=noise, seed_simulator=7)
    counts = simulator.run(transpile(circuit, simulator, **transpile_options), shots=SHOTS
                           ).result().get_counts()
    good = sum(n for key, n in counts.items()
               if key.replace(" ", "")[::-1][:n_bits] in accepted)
    return good / SHOTS


class TestLevels:
    @pytest.mark.parametrize("fidelity", [1.0, 0.99, 0.9, 0.6, 0.25])
    @pytest.mark.parametrize("groups", [[[0], [1]], [[1], [0]]], ids=["0-to-1", "1-to-0"])
    def test_bell_pairs_have_the_requested_fidelity(self, groups, fidelity):
        result = _chain(2, groups)
        (pair,) = _pairs(result, BELL_LABEL)
        noise = result.noise_model(bell_fidelity=fidelity)
        assert _entangle(result, noise, pair, BELL_LABEL) == pytest.approx(fidelity)

    @pytest.mark.parametrize("fidelity", [1.0, 0.9])
    def test_local_gate_noise_leaves_bell_pairs_alone(self, fidelity):
        # Both are cx gates; only the label tells them apart.
        result = _chain(3, [[0, 1], [2]])
        noise = result.noise_model(bell_fidelity=fidelity, gate_error=0.05)
        (bell,) = _pairs(result, BELL_LABEL)
        local = _pairs(result, None)
        assert local
        assert _entangle(result, noise, bell, BELL_LABEL) == pytest.approx(fidelity)
        for pair in local:
            assert _entangle(result, noise, pair, None) == pytest.approx(0.95)

    def test_gate_error_is_the_average_error_rate(self):
        result = _chain(2, [[0, 1]])
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        qc.save_superop()
        simulator = AerSimulator(method="superop", noise_model=result.noise_model(gate_error=0.02))
        channel = simulator.run(qc).result().data()["superop"]
        assert average_gate_fidelity(channel, Operator(CXGate())) == pytest.approx(0.98)

    def test_three_qubit_gates_are_noisy_too(self):
        qc = QuantumCircuit(3, 3)
        qc.x([0, 1])
        qc.ccx(0, 1, 2)
        qc.measure(range(3), range(3))
        result = to_distributed_qiskit(from_qiskit(qc), _wires([0, 1, 2]))
        assert _success_rate(result.circuit, result.noise_model(gate_error=0.05), {"111"}, 3) < 0.9

    def test_each_link_can_have_its_own_fidelity(self):
        result = _chain(3, [[0], [1], [2]])
        # Links can be given in either direction, and unused ones are fine.
        noise = result.noise_model(bell_fidelity={(1, 0): 0.95, (1, 2): 0.7, (0, 2): 0.5})
        first, second = _pairs(result, BELL_LABEL)
        assert _entangle(result, noise, first, BELL_LABEL) == pytest.approx(0.95)
        assert _entangle(result, noise, second, BELL_LABEL) == pytest.approx(0.7)

    def test_readout_error(self):
        result = _chain(1, [[0]])
        noise = result.noise_model(readout_error=0.1)
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)
        assert _success_rate(qc, noise, {"0"}, 1) == pytest.approx(0.9, abs=0.01)

    def test_default_levels_are_noiseless(self):
        noise = _chain(3, [[0, 1], [2]]).noise_model()
        assert isinstance(noise, NoiseModel) and noise.is_ideal()


class TestSimulation:
    @pytest.mark.parametrize("level", range(4))
    def test_remote_cnot_fails_as_often_as_predicted(self, level):
        # A Bell pair of fidelity F is fully mixed with probability 4(1 - F)/3,
        # and the target is then random.
        qc = QuantumCircuit(2, 2)
        qc.x(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
        result = to_distributed_qiskit(from_qiskit(qc), _wires([0], [1]))
        rate = _success_rate(result.circuit, result.noise_model(bell_fidelity=0.7), {"11"}, 2,
                             optimization_level=level)
        assert rate == pytest.approx(1 - 2 * (1 - 0.7) / 3, abs=0.01)

    def test_noise_reaches_conditional_gates(self):
        qc = QuantumCircuit(2, 3)
        qc.x(0)
        qc.measure(0, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.cx(0, 1)
        qc.measure([0, 1], [1, 2])
        result = to_distributed_qiskit(from_qiskit(qc), _wires([0, 1]))
        assert _success_rate(result.circuit, result.noise_model(), {"111"}, 3) == 1
        assert _success_rate(result.circuit, result.noise_model(gate_error=0.3), {"111"}, 3
                             ) == pytest.approx(0.7, abs=0.01)

    def test_lower_fidelity_gives_worse_results(self):
        result = _chain(4, [[0, 1], [2, 3]])
        rates = [_success_rate(result.circuit, result.noise_model(bell_fidelity=f),
                               {"0000", "1111"}, 4) for f in (1.0, 0.95, 0.8, 0.5)]
        assert rates[0] == 1
        assert rates == sorted(rates, reverse=True) and rates[-1] < 0.75

    @pytest.mark.parametrize("seed", range(10))
    def test_transpiling_keeps_every_bell_pair(self, seed):
        # Noise is attached to the label and the qubits, so losing or moving
        # either would silently make the links perfect.
        rng = random.Random(300 + seed)
        hdh = from_qiskit(_random_circuit(rng))
        result = to_distributed_qiskit(hdh, _random_node_partition(hdh, 2, rng))
        simulator = AerSimulator(noise_model=result.noise_model(0.9, gate_error=0.01))
        for level in range(4):
            circuit = transpile(result.circuit, simulator, optimization_level=level)
            devices = [{result.device_of[circuit.find_bit(q).index] for q in item.qubits}
                       for item in circuit.data]
            labels = [item.operation.label == BELL_LABEL for item in circuit.data]
            assert sum(labels) == result.ebits
            assert all((len(d) == 2) == is_bell for d, is_bell in zip(devices, labels))


class TestErrors:
    @pytest.mark.parametrize("levels, message", [
        ({"bell_fidelity": 1.1}, "bell_fidelity"),
        ({"bell_fidelity": 0.1}, "bell_fidelity"),
        ({"bell_fidelity": {(0, 1): 2}}, r"link \(0, 1\)"),
        ({"gate_error": -0.1}, "gate_error"),
        ({"readout_error": 1.5}, "readout_error"),
    ])
    def test_out_of_range_level(self, levels, message):
        with pytest.raises(ValueError, match=message):
            _chain(2, [[0], [1]]).noise_model(**levels)

    def test_link_without_a_fidelity(self):
        with pytest.raises(ValueError, match=r"links \[\(1, 2\)\]"):
            _chain(3, [[0], [1], [2]]).noise_model(bell_fidelity={(0, 1): 0.9})

    def test_missing_aer_says_how_to_install_it(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "qiskit_aer.noise", None)
        with pytest.raises(ImportError, match=r"hdh\[aer\]"):
            _chain(2, [[0], [1]]).noise_model()
