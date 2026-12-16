"""Statevector simulation of circuits with mid-circuit measurement.

`qiskit.quantum_info` can't evolve a state through measurements or `if_test`,
and Qiskit Aer isn't a dependency, so the tests follow one measurement branch
at a time with this.
"""
import numpy as np
from qiskit.quantum_info import Statevector, partial_trace, state_fidelity


def run_branch(qc, initial=None, seed=0, forced=None):
    """Run `qc` along one measurement branch.

    Args:
        initial: Starting state; all zeros by default.
        seed: Seeds the outcomes that aren't forced.
        forced: ``{clbit: outcome}`` for measurements whose outcome is imposed.

    Returns:
        ``(state, outcomes, probabilities)``, the last two keyed by clbit.
    """
    rng = np.random.default_rng(seed)
    forced = forced or {}
    state = initial if initial is not None else Statevector.from_int(0, 2 ** qc.num_qubits)
    outcomes = {bit: 0 for bit in qc.clbits}
    probabilities = {}

    def measure(state, qubit, outcome=None):
        p_one = float(state.probabilities([qubit])[1])
        if outcome is None:
            outcome = int(rng.random() < p_one)
        probability = p_one if outcome else 1 - p_one
        assert probability > 1e-9, "forced an impossible outcome"
        indices = (np.arange(len(state.data)) >> qubit) & 1
        data = np.where(indices == outcome, state.data, 0) / np.sqrt(probability)
        return Statevector(data), outcome, probability

    for item in qc.data:
        op, qubits = item.operation, [qc.find_bit(q).index for q in item.qubits]
        if op.name == "measure":
            bit = item.clbits[0]
            state, outcomes[bit], probabilities[bit] = measure(state, qubits[0], forced.get(bit))
        elif op.name == "reset":
            state, outcome, _ = measure(state, qubits[0])
            if outcome:
                state = _apply_x(state, qubits[0])
        elif op.name == "if_else":
            bit, value = op.condition
            if outcomes[bit] == value:
                body = op.blocks[0]
                for inner in body.data:
                    targets = [qubits[body.find_bit(q).index] for q in inner.qubits]
                    state = state.evolve(inner.operation, qargs=targets)
        else:
            state = state.evolve(op, qargs=qubits)
    return state, outcomes, probabilities


def _apply_x(state, qubit):
    return Statevector(state.data[np.arange(len(state.data)) ^ (1 << qubit)])


def fidelity_on(state, qubits, expected):
    """Fidelity of `qubits` (in that order) with the pure state `expected`."""
    others = [q for q in range(state.num_qubits) if q not in qubits]
    # partial_trace keeps the remaining qubits in ascending order.
    order = np.argsort(np.argsort(qubits)).tolist()
    reduced = partial_trace(state, others)
    if len(qubits) > 1:
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import PermutationGate
        qc = QuantumCircuit(len(qubits))
        qc.append(PermutationGate(order), range(len(qubits)))
        reduced = reduced.evolve(qc)
    return state_fidelity(reduced, expected)
