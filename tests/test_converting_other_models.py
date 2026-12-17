"""
Converters to circuit SDKs only accept HDHs of circuits (#104).

They used to return an empty circuit for any other model, or one with only its measurements.
"""

import pytest
from qiskit import QuantumCircuit

from hdh.converters import from_qiskit, partitions_to_qiskit, to_distributed_qiskit, to_qiskit
from hdh.hamilton import HamiltonProc
from hdh.hdh import HDH
from hdh.models.circuit import Circuit
from hdh.models.hamilton import HamiltonModel
from hdh.models.mbqc import MBQC
from hdh.models.qca import QCA
from hdh.models.qw import QW


def mbqc_pattern():
    mbqc = MBQC()
    mbqc.add_operation("N", [], "q0")
    mbqc.add_operation("N", [], "q1")
    mbqc.add_operation("E", ["q0", "q1"], "q1")
    mbqc.add_operation("M", ["q0"], "c0")
    return mbqc.build_hdh()


def quantum_walk():
    walk = QW()
    state = walk.add_shift(walk.add_coin("q0"))
    walk.add_measurement(state, "c0")
    return walk.build_hdh()


def cellular_automaton():
    """Its measurements look just like a circuit's. Only its updates don't."""
    return QCA(
        topology={"q0": ["q1"], "q1": ["q0"]}, measurements={"q0"}, steps=2
    ).build_hdh()


def hamiltonian():
    return HamiltonModel(HamiltonProc.from_pauli_list([("XX", 0.1), ("ZI", 0.2)])).build_hdh()


def graphix_pattern():
    graphix = pytest.importorskip("graphix")
    from hdh.converters.graphix_converter import from_graphix

    circuit = graphix.Circuit(1)
    circuit.rx(0, 0.25)
    return from_graphix(circuit.transpile().pattern)


def built_by_hand():
    """It names its gates, but doesn't record which qubits they act on."""
    hdh = HDH()
    hdh.add_hyperedge({hdh.add_node("q0", 0, "q"), hdh.add_node("q0", 1, "q")}, "q", name="h")
    return hdh


def unusual_names():
    """A measurement, but not of a qubit that a circuit could have."""
    hdh = HDH()
    hdh.add_hyperedge(
        {hdh.add_node("photon", 0, "q"), hdh.add_node("click", 1, "c")}, "c", name="measure"
    )
    return hdh


def to_pennylane(hdh):
    pytest.importorskip("pennylane")
    from hdh.converters.pennylane_converter import to_pennylane

    return to_pennylane(hdh)


def in_one_partition(convert):
    def on_one_device(hdh):
        return convert(hdh, [hdh.nodes])
    on_one_device.__name__ = convert.__name__
    return on_one_device


def name(function):
    return function.__name__


CONVERTERS = [
    to_qiskit, to_pennylane, in_one_partition(partitions_to_qiskit),
    in_one_partition(to_distributed_qiskit),
]


@pytest.mark.parametrize("convert", CONVERTERS, ids=name)
@pytest.mark.parametrize("build", [
    mbqc_pattern, quantum_walk, cellular_automaton, hamiltonian, graphix_pattern, built_by_hand,
    unusual_names,
], ids=name)
def test_other_models_are_refused(build, convert):
    with pytest.raises(NotImplementedError, match="Only HDHs of circuits can be"):
        convert(build())


def test_the_error_says_what_is_wrong_and_what_to_do():
    with pytest.raises(NotImplementedError) as error:
        to_qiskit(mbqc_pattern())
    assert str(error.value) == (
        "Only HDHs of circuits can be converted to Qiskit. In this one, step 'n' (q0_t0) is not "
        "recorded as a circuit gate. Use an HDH from a circuit converter such as from_qiskit, or "
        "from hdh.models.circuit.Circuit."
    )


def test_a_partition_that_looks_like_a_circuit_is_refused():
    """Keeping only a measurement would hide that the rest of the automaton was lost."""
    hdh = cellular_automaton()
    (measurement,) = (e for e in hdh.hyperedges if hdh.gate_name[e] == "measure")
    with pytest.raises(NotImplementedError, match="Only HDHs of circuits can be"):
        partitions_to_qiskit(hdh, [set(measurement)])


@pytest.mark.parametrize("convert", CONVERTERS, ids=name)
def test_every_kind_of_circuit_step_is_accepted(convert):
    circuit = Circuit()
    circuit.add_instruction("h", [0])
    circuit.add_instruction("rx", [1], params=[0.3])
    circuit.add_instruction("ccx", [0, 1, 2])
    circuit.add_instruction("cp", [1, 2], params=[0.2])
    circuit.add_instruction("measure", [0])
    circuit.add_conditional_gate(0, 1, "x")
    circuit.add_conditional_gate(0, 1, "cx", additional_qubits=[2])
    circuit.add_instruction("reset", [0])
    convert(circuit.build_hdh())


@pytest.mark.parametrize("convert", CONVERTERS, ids=name)
def test_a_circuit_with_no_gates_is_accepted(convert):
    convert(from_qiskit(QuantumCircuit(2)))
