"""
Gates that depend on a measurement, from Qiskit, Cirq (#110) and PennyLane.

An HDH can only store the condition that one bit is 1. Any other condition has to give an error:
the gate used to run when it shouldn't.
"""

import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.quantum_info import Statevector

from hdh.converters import (
    from_cirq, from_pennylane, from_qasm, from_qiskit, to_pennylane, to_qiskit,
)

from .dynamic_sim import fidelity_on, run_branch


def assert_teleports(circuit, state):
    """Qubit 2 has to end in `state` for every result of the two measurements."""
    assert circuit.num_clbits == 2
    for results in itertools.product((0, 1), repeat=2):
        final, _, probabilities = run_branch(circuit, forced=dict(zip(circuit.clbits, results)))
        assert fidelity_on(final, [2], state) == pytest.approx(1)
        assert list(probabilities.values()) == pytest.approx([0.5, 0.5])


def state_to_teleport():
    circuit = QuantumCircuit(1)
    circuit.ry(0.7, 0)
    circuit.rz(1.1, 0)
    return Statevector(circuit)


def conditions_of(circuit):
    """``(name, bit)`` for each conditional gate of a Qiskit circuit."""
    found = []
    for step in circuit.data:
        if step.operation.name == "if_else":
            bit, value = step.operation.condition
            assert value == 1
            for inner in step.operation.blocks[0].data:
                found.append((inner.operation.name, circuit.find_bit(bit).index))
    return found


# --- Qiskit ---


def test_the_qubits_of_a_ready_made_block_are_those_of_the_if_test():
    """The qubits of the block itself were used, so X was applied to qubit 0."""
    block = QuantumCircuit(2)
    block.x(0)
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    circuit.if_test((circuit.clbits[0], 1), block, [1, 0], [])
    converted = to_qiskit(from_qiskit(circuit))
    assert [converted.find_bit(q).index for q in converted.data[-1].qubits] == [1]


def test_a_condition_in_openqasm():
    """With Qiskit 1 the condition was dropped, so the gate ran every time."""
    source = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        creg c[1];
        h q[0];
        measure q[0] -> c[0];
        if(c==1) cx q[0], q[1];
    """
    converted = to_qiskit(from_qasm("string", source))
    assert conditions_of(converted) == [("cx", 0)]


def test_a_condition_inside_another_gives_an_error():
    """With Qiskit 1's `c_if`, the inner condition was dropped."""
    inner = QuantumCircuit(1, 2)
    if hasattr(Instruction, "c_if"):
        inner.x(0).c_if(0, 1)
    else:
        with inner.if_test((inner.clbits[0], 1)):
            inner.x(0)
    circuit = QuantumCircuit(1, 2)
    circuit.if_test((circuit.clbits[1], 1), inner, [0], [0, 1])
    with pytest.raises(NotImplementedError, match="may only contain gates"):
        from_qiskit(circuit)


def test_other_openqasm_conditions_give_an_error():
    source = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; creg c[1]; if(c==0) x q[0];'
    with pytest.raises(NotImplementedError, match="== 1"):
        from_qasm("string", source)


def loop():
    circuit = QuantumCircuit(2)
    with circuit.for_loop(range(3)):
        circuit.cx(0, 1)
    return circuit


def switch():
    circuit = QuantumCircuit(1, 1)
    with circuit.switch(circuit.clbits[0]) as case:
        with case(0):
            circuit.x(0)
    return circuit


def assignment():
    circuit = QuantumCircuit(1, 1)
    circuit.store(circuit.clbits[0], True)  # it was left out, so later conditions were wrong
    return circuit


@pytest.mark.parametrize("circuit, name", [
    (loop(), "for_loop"), (switch(), "switch_case"), (assignment(), "store"),
])
def test_what_is_not_a_gate_gives_an_error(circuit, name):
    """A loop with three gates between two devices counted as one."""
    with pytest.raises(NotImplementedError, match=name):
        from_qiskit(circuit)


# --- Cirq ---


def test_teleportation_in_cirq():
    cirq = pytest.importorskip("cirq")
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        cirq.ry(0.7)(q[0]), cirq.rz(1.1)(q[0]),
        cirq.H(q[1]), cirq.CNOT(q[1], q[2]),
        cirq.CNOT(q[0], q[1]), cirq.H(q[0]),
        cirq.measure(q[0], key="z"), cirq.measure(q[1], key="x"),
        cirq.X(q[2]).with_classical_controls("x"), cirq.Z(q[2]).with_classical_controls("z"),
    )
    assert_teleports(to_qiskit(from_cirq(circuit)), state_to_teleport())


def test_a_cirq_key_that_is_measured_twice():
    """Cirq uses the last result, unless the condition says which one."""
    cirq = pytest.importorskip("cirq")
    a, b = cirq.LineQubit.range(2)
    key = cirq.MeasurementKey("m")
    circuit = cirq.Circuit(
        cirq.X(a), cirq.measure(a, key="m"), cirq.X(a), cirq.measure(a, key="m"),
        cirq.X(b).with_classical_controls("m"),
        cirq.Z(b).with_classical_controls(cirq.KeyCondition(key, index=0)),
    )
    converted = to_qiskit(from_cirq(circuit))
    first, last = [
        converted.find_bit(s.clbits[0]).index for s in converted.data
        if s.operation.name == "measure"
    ]
    assert first != last
    assert conditions_of(converted) == [("x", last), ("z", first)]


def test_a_condition_on_a_cirq_subcircuit_applies_to_each_gate():
    cirq = pytest.importorskip("cirq")
    a, b, c = cirq.LineQubit.range(3)
    inner = cirq.CircuitOperation(cirq.FrozenCircuit(cirq.H(b), cirq.CNOT(b, c)))
    for part in (inner, cirq.CircuitOperation(cirq.FrozenCircuit(inner))):
        circuit = cirq.Circuit(cirq.measure(a, key="m"), part.with_classical_controls("m"))
        assert conditions_of(to_qiskit(from_cirq(circuit))) == [("h", 0), ("cx", 0)]


def test_cirq_conditions_that_an_hdh_cannot_store_give_an_error():
    cirq = pytest.importorskip("cirq")
    import sympy

    a, b, c = cirq.LineQubit.range(3)
    x = cirq.X(c)
    m, k = cirq.measure(a, key="m"), cirq.measure(b, key="k")
    bitmask = cirq.BitMaskKeyCondition("m", target_value=0, equal_target=True)
    for operations, message in [
        ([m, k, x.with_classical_controls("m", "k")], "several conditions"),
        ([m, x.with_classical_controls(sympy.Eq(sympy.Symbol("m"), 0))], "expression"),
        ([m, x.with_classical_controls(bitmask)], "expression"),
        ([cirq.measure(a, b, key="m"), x.with_classical_controls("m")], "measures 2 qubits"),
    ]:
        with pytest.raises(NotImplementedError, match=message):
            from_cirq(cirq.Circuit(operations))
    with pytest.raises(ValueError, match="'m', which isn't measured before it"):
        from_cirq(cirq.Circuit(x.with_classical_controls("m")))


# --- PennyLane ---


def import_pennylane(program):
    qml = pytest.importorskip("pennylane")
    return from_pennylane(qml.tape.make_qscript(program)())


def test_teleportation_in_pennylane():
    qml = pytest.importorskip("pennylane")

    def program():
        qml.RY(0.7, 0)
        qml.RZ(1.1, 0)
        qml.Hadamard(1)
        qml.CNOT([1, 2])
        qml.CNOT([0, 1])
        qml.Hadamard(0)
        z, x = qml.measure(0), qml.measure(1)
        qml.cond(x, qml.PauliX)(2)
        qml.cond(z == 1, qml.PauliZ)(2)

    assert_teleports(to_qiskit(import_pennylane(program)), state_to_teleport())


@pytest.mark.parametrize("condition", [
    lambda qml, m, k: qml.cond(m == 0, qml.PauliX)(2),
    lambda qml, m, k: qml.cond(~m, qml.PauliX)(2),
    lambda qml, m, k: qml.cond(m & k, qml.PauliX)(2),
    lambda qml, m, k: qml.cond(m, qml.PauliX, qml.PauliZ)(2),
    lambda qml, m, k: qml.cond(m >= 0, qml.PauliX)(2),
], ids=["equal to 0", "not", "and", "else", "always"])
def test_pennylane_conditions_that_an_hdh_cannot_store_give_an_error(condition):
    """They all became "if m is 1", so the gate ran for the wrong results."""
    qml = pytest.importorskip("pennylane")

    def program():
        m, k = qml.measure(0), qml.measure(1)
        condition(qml, m, k)

    with pytest.raises(NotImplementedError, match="condition that one measurement gives 1"):
        import_pennylane(program)


def test_a_pennylane_postselection_gives_an_error():
    qml = pytest.importorskip("pennylane")
    for outcome in (0, 1):
        with pytest.raises(NotImplementedError, match="postselect"):
            import_pennylane(lambda: qml.measure(0, postselect=outcome))


def test_a_changed_pennylane_gate_keeps_its_condition():
    qml = pytest.importorskip("pennylane")

    def program():
        m = qml.measure(0)
        qml.cond(m, qml.QubitUnitary)(np.diag([1, 1j]), wires=1)

    assert conditions_of(to_qiskit(import_pennylane(program))) == [("s", 0)]


def test_measurements_stay_in_order_in_pennylane():
    """A measurement and the next gate on its qubit swapped places, depending on chance."""
    pytest.importorskip("pennylane")
    circuit = QuantumCircuit(8, 16)  # with one qubit, chance could hide the mistake
    for q in range(8):
        circuit.measure(q, q)
        circuit.x(q)
        circuit.measure(q, 8 + q)
    operations = to_pennylane(from_qiskit(circuit)).operations
    for q in range(8):
        on_q = [op.name for op in operations if list(op.wires) == [q]]
        assert on_q == ["MidMeasureMP", "PauliX", "MidMeasureMP"]


def test_two_measurements_in_a_row_are_both_kept_in_pennylane():
    """The second one was dropped."""
    pytest.importorskip("pennylane")
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.measure(0, 0)
    circuit.measure(0, 1)
    with circuit.if_test((circuit.clbits[1], 1)):
        circuit.x(1)
    names = [op.name for op in to_pennylane(from_qiskit(circuit)).operations]
    assert names == ["Hadamard", "MidMeasureMP", "MidMeasureMP", "Conditional(PauliX)"]
