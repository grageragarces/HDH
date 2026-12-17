"""
Tests for the circuits that replace cut links. The local operations are checked
exactly, as maps on density matrices. Whole simulations are sampled with Qiskit
Aer and compared with the exact result.
"""

import itertools
import math

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Operator

from hdh.hamilton import (
    HamiltonProc,
    Partition,
    PauliString,
    compile_hamilton_dqc,
    compute_exact_hybrid_pareto,
    emit_cut_circuits,
)
from hdh.hamilton.cut_circuits import _cut_options, _emit_cut_rotation
from hdh.hamilton.hybrid import q_party_pauli_cut_gamma

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
         "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def pauli_matrix(label, little_endian=False):
    matrix = np.eye(1)
    for ch in (reversed(label) if little_endian else label):
        matrix = np.kron(matrix, PAULI[ch])
    return matrix


def apply_signed(circuit, rho):
    """Run `circuit` on `rho`, multiplying by -1 for every measured 1."""
    n = circuit.num_qubits
    for item in circuit.data:
        qubits = [circuit.find_bit(q).index for q in item.qubits]
        if item.operation.name == "measure":
            z = pauli_matrix("".join("Z" if q == qubits[0] else "I" for q in range(n)), True)
            zero, one = (np.eye(2**n) + z) / 2, (np.eye(2**n) - z) / 2
            rho = zero @ rho @ zero - one @ rho @ one
        else:
            step = QuantumCircuit(n)
            step.append(item.operation, qubits)
            u = Operator(step).data
            rho = u @ rho @ u.conj().T
    return rho


@pytest.mark.parametrize("label, assignment", [
    ("ZZ", (0, 1)), ("XY", (0, 1)), ("YXZI", (0, 0, 1, 1)), ("XIYZ", (0, 1, 0, 1)),
    ("XYZ", (0, 1, 2)), ("ZYXY", (0, 1, 2, 2)), ("XZYX", (0, 1, 2, 3)),
])
@pytest.mark.parametrize("theta", [0.05, 0.6, 1.2, 2.0, -0.4, math.pi / 2])
def test_options_add_up_to_the_rotation(label, assignment, theta):
    """The weighted options equal exp(-i*theta*P) exactly, for any state."""
    p, part, n = PauliString(label), Partition(assignment), len(label)
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    rho = a @ a.conj().T / np.trace(a @ a.conj().T)

    n_qpus = len(set(assignment))
    options = _cut_options(theta, n_qpus)
    assert sum(o.probability for o in options) == pytest.approx(1)
    result = np.zeros_like(rho)
    for option in options:
        data, signs = QuantumRegister(n, "q"), ClassicalRegister(n_qpus, "sign")
        circuit = QuantumCircuit(data, signs)
        stats = {"local_1q": 0, "local_2q": 0}
        _emit_cut_rotation(circuit, data, part, p, option, list(signs), stats)
        for item in circuit.data:  # nothing acts across QPUs
            assert len({assignment[circuit.find_bit(q).index] for q in item.qubits}) == 1
        weight = q_party_pauli_cut_gamma(theta, n_qpus) * option.probability * option.sign
        result += weight * apply_signed(circuit, rho)

    matrix = pauli_matrix(label, little_endian=True)
    u = math.cos(theta) * np.eye(2**n) - 1j * math.sin(theta) * matrix
    assert np.allclose(result, u @ rho @ u.conj().T)


TWO_QPUS = ([("XIII", 0.11), ("IZXI", 0.04), ("YYII", 0.21), ("IIXZ", 0.17), ("IIIX", 0.13),
             ("IXXI", 0.15), ("YIIZ", 0.03)], (2, 2), (0, 0, 1, 1))
THREE_QPUS = ([("XII", 0.12), ("IXI", 0.15), ("IIX", 0.09), ("ZZI", 0.2), ("YIY", 0.03),
               ("XYZ", 0.06)], (1, 1, 1), (0, 1, 2))


def compiled(terms, capacities, assignment):
    # An order of blocks and its reverse are equally good, and which one wins can depend on the
    # machine. Keeping the order fixed makes the sampled tests equally sensitive everywhere.
    plan = compile_hamilton_dqc(HamiltonProc.from_pauli_list(terms), capacities=capacities,
                                partition=Partition(assignment), optimize_bch=False)
    return plan, compute_exact_hybrid_pareto(plan)


@pytest.mark.parametrize("system", [TWO_QPUS, THREE_QPUS])
@pytest.mark.parametrize("level", [0, 2, 4])
def test_overhead_matches_the_cost_model(system, level):
    plan, _ = compiled(*system)
    at_level = compute_exact_hybrid_pareto(plan, level=level)
    for allocation, limit in zip(at_level.points, compute_exact_hybrid_pareto(plan).points):
        runs = emit_cut_circuits(plan, allocation, shots=1, level=level)
        assert runs.gamma_sq == pytest.approx(allocation.gamma_sq)
        assert runs.bell_pairs == allocation.remaining_cat_ebits * 2**level
        if allocation.cut_block_indices == limit.cut_block_indices:
            assert runs.gamma_sq <= limit.gamma_sq * (1 + 1e-9)


def test_circuits_are_separate_when_every_link_is_cut():
    plan, frontier = compiled(*THREE_QPUS)
    runs = emit_cut_circuits(plan, frontier.pure_cutting(), shots=200, level=1, seed=0)
    assert runs.bell_pairs == 0
    for circuit in runs.circuits:
        for item in circuit.data:
            qubits = [circuit.find_bit(q).index for q in item.qubits]
            assert max(qubits) < 3  # the qubits for Bell pairs are idle
            assert len({plan.partition.assignment[q] for q in qubits}) == 1


def test_shots_are_split_reproducibly():
    plan, frontier = compiled(*TWO_QPUS)
    allocation = frontier.best_for_budget(100)
    first, second = (emit_cut_circuits(plan, allocation, 500, level=2, seed=7) for _ in range(2))
    assert sum(first.shots) == 500
    assert first.shots == second.shots and first.circuits == second.circuits


def test_no_cuts_gives_one_circuit():
    plan, frontier = compiled(*TWO_QPUS)
    runs = emit_cut_circuits(plan, frontier.pure_entanglement(), shots=100, level=1)
    assert (len(runs.circuits), runs.shots, runs.gamma) == (1, [100], 1.0)


def test_invalid_arguments():
    plan, frontier = compiled(*TWO_QPUS)
    allocation = frontier.best_for_budget(100)
    for wrong in ({"basis": "ZZ"}, {"basis": "ZZZI"}, {"initial_state": QuantumCircuit(2)},
                  {"shots": 0}):
        with pytest.raises(ValueError):
            emit_cut_circuits(plan, allocation, **{"shots": 10, **wrong})
    runs = emit_cut_circuits(plan, allocation, shots=10, basis="XZZZ", seed=0)
    counts = [{"0" * c.num_clbits: s} for c, s in zip(runs.circuits, runs.shots)]
    runs.expectation_value(counts, "XIIZ")
    with pytest.raises(ValueError, match="can't be read"):
        runs.expectation_value(counts, "ZIII")
    with pytest.raises(ValueError, match="counts"):
        runs.expectation_value(counts[:-1], "XIII")


def exact_value(proc, level, state, observable):
    evolved = proc.trotter_unitary(level) @ state
    return float(np.real(evolved.conj() @ pauli_matrix(observable) @ evolved))


@pytest.mark.parametrize("system, cut, basis", [
    (TWO_QPUS, "weak", "ZZZZ"),
    (TWO_QPUS, "weak", "XYXY"),
    (THREE_QPUS, "weak", "YZX"),
    (THREE_QPUS, "three-way", "ZYY"),
])
@pytest.mark.parametrize("level", [0, 1])
def test_sampled_result_matches_the_full_simulation(system, cut, basis, level):
    """Every observable agrees with the plan that uses all links."""
    aer = pytest.importorskip("qiskit_aer")
    plan, frontier = compiled(*system)
    if cut == "weak":
        allocation = frontier.best_for_budget(10)
    else:  # cut only the link between three QPUs
        three_way = {i for i, b in enumerate(plan.blocks) if b.kind == "multi_qpu"}
        allocation = next(a for a in frontier.points if set(a.cut_block_indices) == three_way)
    assert allocation.cut_block_indices and allocation.remaining_cat_ebits
    n = len(basis)
    prepare, state = QuantumCircuit(n), np.eye(1)[0]
    for q, angle in enumerate(np.linspace(0.5, 1.9, n)):
        prepare.ry(angle, q)
        state = np.kron(state, [math.cos(angle / 2), math.sin(angle / 2)])

    runs = emit_cut_circuits(plan, allocation, shots=40_000, level=level, basis=basis,
                             initial_state=prepare, seed=3)
    # Aer seeds shot i with seed + i, so neighbouring seeds would share randomness.
    simulator, seeds = aer.AerSimulator(), np.random.default_rng(5)
    counts = [simulator.run(c, shots=s, seed_simulator=int(seeds.integers(2**31))).result().get_counts()
              for c, s in zip(runs.circuits, runs.shots)]
    left_out = HamiltonProc(n, [t for i, b in enumerate(plan.blocks)
                                if i not in allocation.cut_block_indices for t in b.terms])
    sensitivity = 0
    for kept in itertools.product([False, True], repeat=n):
        if not any(kept):
            continue
        observable = "".join(b if k else "I" for b, k in zip(basis, kept))
        expected = exact_value(plan.scheduled_proc, level, state, observable)
        value, error = runs.expectation_value(counts, observable)
        assert abs(value - expected) < 4 * error
        assert error <= runs.gamma / math.sqrt(40_000)
        gap = abs(expected - exact_value(left_out, level, state, observable))
        sensitivity = max(sensitivity, gap / error)
    # Without the cut links, at least one result would be clearly wrong.
    assert sensitivity > 8
