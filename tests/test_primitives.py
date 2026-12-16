import itertools

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, RZGate, XGate, YGate, ZGate
from qiskit.quantum_info import Statevector, random_statevector

from hdh.passes.primitives import BELL_LABEL, teledata, telegate

from .dynamic_sim import fidelity_on, run_branch

OUTCOMES = list(itertools.product((0, 1), repeat=2))


def _with_ancillas(state, n):
    return Statevector.from_int(0, 2 ** n).tensor(state)


def _bell_pairs(qc):
    return sum(item.operation.label == BELL_LABEL for item in qc.data)


class TestTeledata:
    @pytest.mark.parametrize("outcome", OUTCOMES)
    def test_moves_the_state_for_every_outcome(self, outcome):
        qc = teledata()
        psi = random_statevector(2, seed=1)
        state, _, _ = run_branch(qc, _with_ancillas(psi, 2), forced=dict(zip(qc.clbits, outcome)))
        assert fidelity_on(state, [2], psi) == pytest.approx(1)

    def test_preserves_entanglement_with_a_third_qubit(self):
        # A qubit's own state can survive while its correlations are lost.
        psi = random_statevector(4, seed=2)
        qc = QuantumCircuit(4, 2)
        qc.compose(teledata(), [0, 2, 3], [0, 1], inplace=True)
        for seed in range(4):
            state, _, _ = run_branch(qc, _with_ancillas(psi, 2), seed=seed)
            assert fidelity_on(state, [3, 1], psi) == pytest.approx(1)


class TestTelegate:
    @pytest.mark.parametrize("gate", [XGate(), YGate(), ZGate(), HGate(), RZGate(0.7)],
                             ids=lambda g: g.name)
    @pytest.mark.parametrize("outcome", OUTCOMES)
    def test_matches_the_local_controlled_gate(self, gate, outcome):
        psi = random_statevector(4, seed=3)
        local = QuantumCircuit(2)
        local.append(gate.control(), [0, 1])
        qc = telegate(gate)
        state, _, _ = run_branch(qc, _with_ancillas(psi, 2), forced=dict(zip(qc.clbits, outcome)))
        assert fidelity_on(state, [0, 1], psi.evolve(local)) == pytest.approx(1)

    def test_default_gate_is_a_cnot(self):
        for control in (0, 1):
            state, _, _ = run_branch(telegate(), Statevector.from_int(control, 16))
            assert state.probabilities([1])[1] == pytest.approx(control)


@pytest.mark.parametrize("circuit, first_device", [(teledata(), {0, 1}), (telegate(), {0, 2})],
                         ids=["teledata", "telegate"])
def test_only_the_bell_pair_crosses_devices(circuit, first_device):
    assert _bell_pairs(circuit) == 1
    for item in circuit.data:
        qubits = {circuit.find_bit(q).index for q in item.qubits}
        if item.operation.label != BELL_LABEL:
            assert qubits <= first_device or not qubits & first_device
