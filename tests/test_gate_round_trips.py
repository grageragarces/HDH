"""
Gates survive the trip through an HDH, or give an error (#106).

The gates come from Qiskit's and PennyLane's own lists, so new ones are covered too. Each one is
compared by its matrix: a missing or changed gate would give a circuit that computes something else.
"""

import inspect

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ControlledGate
from qiskit.circuit.library import get_standard_gate_name_mapping
from qiskit.quantum_info import Operator

from hdh.converters import from_qiskit, partitions_to_qiskit, to_qiskit
from hdh.models.circuit import Circuit

NOT_GATES = {"measure", "reset", "delay", "global_phase"}
ANGLES = [0.3, 0.5, 0.7, 1.1]


def qiskit_gates():
    """Every gate in Qiskit's standard library, with a different value for each angle."""
    for name, gate in sorted(get_standard_gate_name_mapping().items()):
        if name not in NOT_GATES:
            yield gate.base_class(*ANGLES[:len(gate.params)]) if gate.params else gate


def circuit_of(gate, qubits=None):
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, qubits or range(gate.num_qubits))
    return circuit


def same_matrix(a, b):
    return np.shape(a) == np.shape(b) and np.allclose(a, b, atol=1e-7)


# --- Qiskit ---


@pytest.mark.parametrize("gate", qiskit_gates(), ids=lambda gate: gate.name)
def test_every_standard_gate_comes_back_unchanged(gate):
    backwards = list(reversed(range(gate.num_qubits)))  # the order of the qubits matters
    original = circuit_of(gate, backwards)
    converted = to_qiskit(from_qiskit(original))
    (step,) = converted.data
    assert step.operation.name == gate.name
    assert [float(p) for p in step.operation.params] == pytest.approx(gate.params)
    assert same_matrix(Operator(converted).data, Operator(original).data)


@pytest.mark.parametrize(
    "gate", [g for g in qiskit_gates() if isinstance(g, ControlledGate)], ids=lambda g: g.name
)
def test_gates_triggered_by_a_zero_come_back(gate):
    for state in range(2**gate.num_ctrl_qubits):
        original = circuit_of(gate.base_class(*gate.params, ctrl_state=state))
        converted = to_qiskit(from_qiskit(original))
        assert same_matrix(Operator(converted).data, Operator(original).data), state


def test_reset_comes_back():
    circuit = QuantumCircuit(1)
    circuit.reset(0)
    assert [step.operation.name for step in to_qiskit(from_qiskit(circuit)).data] == ["reset"]


def unitary():
    circuit = QuantumCircuit(2)
    circuit.unitary(np.eye(4)[[1, 0, 3, 2]], [0, 1])
    return circuit


def custom():
    definition = QuantumCircuit(2, name="my_gate")
    definition.h(0)
    definition.cx(0, 1)
    return circuit_of(definition.to_gate())


def to_pennylane(hdh):
    pytest.importorskip("pennylane")
    from hdh.converters.pennylane_converter import to_pennylane

    return to_pennylane(hdh)


def to_partitions(hdh):
    return partitions_to_qiskit(hdh, [hdh.nodes])


@pytest.mark.parametrize("convert", [to_qiskit, to_partitions, to_pennylane])
@pytest.mark.parametrize("circuit, name", [(unitary(), "unitary"), (custom(), "my_gate")])
def test_a_gate_that_cannot_be_rebuilt_gives_an_error(circuit, name, convert):
    with pytest.raises(NotImplementedError, match=f"'{name}'.*[Dd]ecompose"):
        convert(from_qiskit(circuit))


def test_the_advice_in_the_error_works():
    circuit = custom()
    assert same_matrix(
        Operator(to_qiskit(from_qiskit(circuit.decompose()))).data, Operator(circuit).data
    )


@pytest.mark.parametrize("convert", [to_qiskit, to_pennylane])
def test_the_wrong_number_of_angles_gives_an_error(convert):
    circuit = Circuit()
    circuit.add_instruction("u3", [0], params=[0.3])
    with pytest.raises(ValueError, match="'u3' takes 3 angles, but the HDH has 1"):
        convert(circuit.build_hdh())


@pytest.mark.parametrize("convert", [to_qiskit, to_pennylane])
def test_a_missing_angle_gives_a_warning(convert):
    circuit = Circuit()
    circuit.add_instruction("rx", [0])
    with pytest.warns(UserWarning, match="'rx'.*angle"):
        convert(circuit.build_hdh())


@pytest.mark.parametrize("convert", [to_qiskit, to_pennylane])
@pytest.mark.parametrize("name, qubits, angles", [("x", [0, 1], None), ("crx", [0], [0.3])])
def test_the_wrong_number_of_qubits_gives_an_error(name, qubits, angles, convert):
    circuit = Circuit()
    circuit.add_instruction(name, qubits, params=angles)
    with pytest.raises((NotImplementedError, ValueError)):
        convert(circuit.build_hdh())


def test_a_conditional_gate_still_runs_when_the_bit_is_1():
    circuit = QuantumCircuit(2, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.crx(0.3, 1, 0)
    converted = to_qiskit(from_qiskit(circuit))
    step = converted.data[-1]
    assert step.operation.condition == (converted.clbits[0], 1)
    (inner,) = step.operation.blocks[0].data
    assert inner.operation.name == "crx"
    assert inner.operation.params == [0.3]
    assert [converted.find_bit(q).index for q in step.qubits] == [1, 0]


def test_pennylane_refuses_a_condition_on_a_bit_that_was_never_measured():
    """The gate ran every time, though the bit is always 0 and it should never run."""
    circuit = QuantumCircuit(1, 1)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(0)
    hdh = from_qiskit(circuit)
    with pytest.raises(NotImplementedError, match="'x' depends on classical bit 0"):
        to_pennylane(hdh)


def test_a_gate_that_needs_a_bit_from_another_device_is_left_out():
    """It was kept without its condition, so it ran every time."""
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(1)
    with circuit.if_test((circuit.clbits[1], 1)):
        circuit.z(1)
    hdh = from_qiskit(circuit)
    first = {n for n in hdh.nodes if hdh.wire_of[n] in ("q0", "c0")}
    _, second = partitions_to_qiskit(hdh, [first, hdh.nodes - first])
    assert [step.operation.name for step in second.data] == ["measure", "if_else"]
    (inner,) = second.data[1].operation.blocks[0].data
    assert inner.operation.name == "z"


# --- PennyLane ---


def pennylane_gates():
    """Every PennyLane gate with a fixed number of qubits and plain numbers as parameters."""
    try:
        import pennylane as qml
    except ImportError:
        return
    found = {}
    for _, cls in inspect.getmembers(qml, inspect.isclass):
        if not issubclass(cls, qml.operation.Operation):
            continue
        wires, count = cls.num_wires, cls.num_params
        if not isinstance(wires, int) or not isinstance(count, int) or wires > 4:
            continue
        try:
            gate = cls(*ANGLES[:count], wires=range(wires))
            qml.matrix(gate, wire_order=range(wires))
        except Exception:  # takes something other than angles, or has no matrix
            continue
        found[gate.name] = gate
    for cls in (qml.S, qml.T, qml.SX):
        gate = qml.adjoint(cls(0))
        found[gate.name] = gate
    yield from (found[name] for name in sorted(found))


def test_pennylane_resets_are_kept():
    qml = pytest.importorskip("pennylane")
    from hdh.converters.pennylane_converter import from_pennylane

    def program():
        qml.Hadamard(0)
        qml.measure(0, reset=True)
        qml.PauliX(0)

    hdh = from_pennylane(qml.tape.make_qscript(program)())
    assert [s.operation.name for s in to_qiskit(hdh).data] == ["h", "measure", "reset", "x"]

    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.reset(0)
    _, reset = to_pennylane(from_qiskit(circuit)).operations
    assert reset.reset


def matrix(gate_or_script, qubits):
    import pennylane as qml

    return np.array(qml.matrix(gate_or_script, wire_order=range(qubits)))


@pytest.mark.parametrize("gate", pennylane_gates(), ids=lambda gate: gate.name)
def test_every_pennylane_gate_comes_back_unchanged(gate):
    import pennylane as qml
    from hdh.converters.pennylane_converter import from_pennylane

    qubits = len(gate.wires)
    (converted,) = to_pennylane(from_pennylane(qml.tape.QuantumScript([gate]))).operations
    assert converted.name == gate.name
    assert same_matrix(matrix(converted, qubits), matrix(gate, qubits))


@pytest.mark.parametrize("gate", pennylane_gates(), ids=lambda gate: gate.name)
def test_pennylane_to_qiskit_is_right_or_gives_an_error(gate):
    import pennylane as qml
    from hdh.converters.pennylane_converter import from_pennylane

    qubits = len(gate.wires)
    hdh = from_pennylane(qml.tape.QuantumScript([gate]))
    try:
        converted = to_qiskit(hdh)
    except NotImplementedError:
        assert gate.name not in COMMON_IN_PENNYLANE
    else:
        # Qiskit puts the first qubit last.
        assert same_matrix(Operator(converted.reverse_bits()).data, matrix(gate, qubits))


COMMON_IN_PENNYLANE = {
    "Hadamard", "PauliX", "PauliY", "PauliZ", "S", "T", "SX", "Adjoint(S)", "Adjoint(T)",
    "Adjoint(SX)", "RX", "RY", "RZ", "PhaseShift", "U1", "U2", "U3", "CNOT", "CY", "CZ", "CH",
    "SWAP", "ISWAP", "ECR", "CRX", "CRY", "CRZ", "ControlledPhaseShift", "IsingXX", "IsingYY",
    "IsingZZ", "Toffoli", "CCZ", "CSWAP",
}


@pytest.mark.parametrize("gate", qiskit_gates(), ids=lambda gate: gate.name)
def test_qiskit_to_pennylane_is_right_or_gives_an_error(gate):
    circuit = circuit_of(gate)
    try:
        converted = to_pennylane(from_qiskit(circuit))
    except NotImplementedError:
        assert gate.name not in COMMON_IN_QISKIT
    else:
        assert same_matrix(
            matrix(converted, gate.num_qubits), Operator(circuit.reverse_bits()).data
        )


COMMON_IN_QISKIT = {
    "id", "h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg", "rx", "ry", "rz", "p", "u",
    "u1", "u2", "u3", "cx", "cy", "cz", "ch", "swap", "iswap", "ecr", "crx", "cry", "crz", "cp",
    "cu1", "rxx", "ryy", "rzz", "ccx", "ccz", "cswap",
}
