"""
Gates survive the trip through an HDH, or give an error (#106, #108).

The gates come from each SDK's own list, so new ones are covered too. Each one is
compared by its matrix: a missing or changed gate would give a circuit that computes something else.
"""

import inspect

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ControlledGate, Parameter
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


def same_effect(a, b):
    """Whether two matrices are equal up to a global phase, which can't be measured."""
    return np.shape(a) == np.shape(b) and abs(np.vdot(a, b)) == pytest.approx(len(a), abs=1e-7)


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


@pytest.mark.parametrize("convert", [to_qiskit, to_partitions, to_pennylane])
def test_a_missing_angle_gives_an_error(convert):
    """It was set to 0, which gives a circuit that computes something else."""
    by_hand = Circuit()
    by_hand.add_instruction("rx", [0])
    without_a_value = QuantumCircuit(1)
    without_a_value.rx(Parameter("a"), 0)
    for hdh in (by_hand.build_hdh(), from_qiskit(without_a_value)):
        with pytest.raises(ValueError, match="doesn't have the angles of gate 'rx'"):
            convert(hdh)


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
        same = same_effect if gate.name == "Rot" else same_matrix
        # Qiskit puts the first qubit last.
        assert same(Operator(converted.reverse_bits()).data, matrix(gate, qubits))


COMMON_IN_PENNYLANE = {
    "Hadamard", "PauliX", "PauliY", "PauliZ", "S", "T", "SX", "Adjoint(S)", "Adjoint(T)",
    "Adjoint(SX)", "RX", "RY", "RZ", "PhaseShift", "U1", "U2", "U3", "CNOT", "CY", "CZ", "CH",
    "SWAP", "ISWAP", "ECR", "CRX", "CRY", "CRZ", "ControlledPhaseShift", "IsingXX", "IsingYY",
    "IsingZZ", "Toffoli", "CCZ", "CSWAP",
}


def qiskit_gates_and_open_controls():
    """Also the gates triggered by a control being 0."""
    for gate in qiskit_gates():
        yield gate
        if isinstance(gate, ControlledGate):
            for state in range(2**gate.num_ctrl_qubits - 1):
                yield gate.base_class(*gate.params, ctrl_state=state)


@pytest.mark.parametrize("gate", qiskit_gates_and_open_controls(), ids=lambda gate: gate.name)
def test_every_qiskit_gate_converts_to_pennylane_and_back(gate):
    pytest.importorskip("pennylane")
    from hdh.converters.pennylane_converter import from_pennylane

    circuit = circuit_of(gate, list(reversed(range(gate.num_qubits))))
    expected = Operator(circuit.reverse_bits()).data
    converted = to_pennylane(from_qiskit(circuit))
    assert len(converted.operations) == 1
    assert same_matrix(matrix(converted, gate.num_qubits), expected)
    try:
        back = to_qiskit(from_pennylane(converted))
    except NotImplementedError:
        # PennyLane only has a matrix for these, and an HDH doesn't store matrices.
        assert gate.num_qubits > 3 or gate.base_class.__name__ in {
            "RZXGate", "XXPlusYYGate", "XXMinusYYGate"
        }
    else:
        # PennyLane numbers the wires in the order they first appear.
        numbers = {wire: i for i, wire in enumerate(converted.wires)}
        order = [numbers[q] for q in range(gate.num_qubits)]
        restored = QuantumCircuit(gate.num_qubits)
        restored.compose(back, [order.index(i) for i in range(gate.num_qubits)], inplace=True)
        assert same_effect(Operator(restored.reverse_bits()).data, expected)


def test_changed_pennylane_gates_get_the_name_of_the_gate_they_are_equal_to():
    qml = pytest.importorskip("pennylane")
    from hdh.converters.pennylane_converter import from_pennylane

    def program():
        qml.ctrl(qml.S(1), control=0)
        qml.ctrl(qml.Hadamard(1), control=0, control_values=[0])
        qml.MultiControlledX([0, 1, 2], control_values=[0, 1])
        qml.pow(qml.PauliX(0), 0.5)
        qml.QubitUnitary(np.diag([1, 1j]), wires=0)
        qml.adjoint(qml.RX(0.3, 0))
        qml.Rot(0.3, 0.5, 0.7, 0)

    script = qml.tape.make_qscript(program)()
    converted = to_qiskit(from_pennylane(script))
    names = [step.operation.name for step in converted.data]
    assert names == ["cs", "ch_o0", "ccx_o2", "sx", "s", "u", "u"]
    assert same_effect(Operator(converted.reverse_bits()).data, matrix(script, 3))


def test_a_pennylane_matrix_can_be_imported():
    """It crashed, so the circuit couldn't be partitioned either."""
    qml = pytest.importorskip("pennylane")
    from hdh.converters.pennylane_converter import from_pennylane

    unitary = np.array(Operator.from_label("XY").data @ np.diag([1, 1, 1, 1j]))
    hdh = from_pennylane(qml.tape.QuantumScript([qml.QubitUnitary(unitary, wires=[0, 1])]))
    assert hdh.get_num_qubits() == 2
    with pytest.raises(NotImplementedError, match="'qubitunitary'"):
        to_qiskit(hdh)


def test_pennylane_barriers_and_identities_do_not_link_qubits():
    qml = pytest.importorskip("pennylane")
    from hdh.converters.pennylane_converter import from_pennylane

    def program():
        qml.Hadamard(0)
        qml.Barrier(wires=[0, 1])
        qml.Identity(wires=[0, 1])
        qml.Hadamard(1)

    hdh = from_pennylane(qml.tape.make_qscript(program)())
    assert all(len({hdh.wire_of[node] for node in edge}) == 1 for edge in hdh.hyperedges)
    assert [s.operation.name for s in to_qiskit(hdh).data].count("h") == 2


# --- Cirq ---


def cirq_gates():
    """Every gate that Cirq has ready to use, and several powers of each kind that has them."""
    try:
        import cirq
    except ImportError:
        return
    found = [gate for _, gate in inspect.getmembers(cirq) if isinstance(gate, cirq.Gate)]
    for _, cls in inspect.getmembers(cirq, inspect.isclass):
        if issubclass(cls, cirq.EigenGate):
            for power in (1, -1, 0.5, -0.5, 0.25, -0.25, 0.3, 1.7, 3):
                try:
                    found += [cls(exponent=power), cls(exponent=power, global_shift=-0.5)]
                except TypeError:  # rx, ry, rz and ms take an angle
                    break
    found += [cirq.rx(0.3), cirq.ry(0.3), cirq.rz(0.3), cirq.rx(np.pi), cirq.ms(0.3)]
    found += [
        cirq.PhasedXPowGate(phase_exponent=0.2, exponent=0.3),
        cirq.PhasedXZGate(x_exponent=0.2, z_exponent=0.3, axis_phase_exponent=0.4),
        cirq.FSimGate(0.3, 0.5),
        cirq.MatrixGate(cirq.testing.random_unitary(2, random_state=1)),
        cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=1)),
        cirq.ControlledGate(cirq.H),
        cirq.ControlledGate(cirq.rx(0.3)),
        cirq.ControlledGate(cirq.X, control_values=[0]),
        cirq.ControlledGate(cirq.Y**0.3, control_values=[0]),
        cirq.ControlledGate(cirq.X, num_controls=3),
    ]
    yield from found


def matrix_after(convert, hdh):
    """The matrix of a converted circuit, with the first qubit first as in Cirq and Braket."""
    converted = convert(hdh)
    if isinstance(converted, QuantumCircuit):
        return Operator(converted.reverse_bits()).data
    return matrix(converted, hdh.get_num_qubits())


@pytest.mark.parametrize("convert", [to_qiskit, to_pennylane])
@pytest.mark.parametrize("gate", cirq_gates(), ids=lambda gate: repr(gate).splitlines()[0])
def test_cirq_to_other_sdks_is_right_or_gives_an_error(gate, convert):
    import cirq
    from hdh.converters import from_cirq

    qubits = cirq.LineQubit.range(cirq.num_qubits(gate))
    circuit = cirq.Circuit(gate(*reversed(qubits)))  # the order of the qubits matters
    try:
        converted = matrix_after(convert, from_cirq(circuit))
    except NotImplementedError:
        if convert is to_qiskit:
            # Qiskit has no gate for these: powers of swap and of gates on three qubits, fSim,
            # phased iSwap, a matrix on two qubits, three controls, and CCY.
            assert isinstance(gate, (
                cirq.SwapPowGate, cirq.CCXPowGate, cirq.CCYPowGate, cirq.CCZPowGate,
                cirq.FSimGate, cirq.PhasedISwapPowGate, cirq.MatrixGate, cirq.ControlledGate,
                cirq.CliffordGate,
            ))
        assert len(qubits) > 1
        assert gate not in (cirq.CX, cirq.CZ, cirq.SWAP, cirq.ISWAP, cirq.CCX, cirq.CSWAP)
    else:
        assert same_effect(converted, circuit.unitary(qubit_order=qubits))


def test_cirq_gates_get_the_name_of_the_gate_that_is_applied():
    cirq = pytest.importorskip("cirq")
    from hdh.converters import from_cirq

    q = cirq.LineQubit(0)
    gates = [cirq.T, cirq.S**-1, cirq.X**0.5, cirq.X**3, cirq.rx(0.3), cirq.Y**0.3]
    converted = to_qiskit(from_cirq(cirq.Circuit(gate(q) for gate in gates)))
    assert [step.operation.name for step in converted.data] == ["t", "sdg", "sx", "x", "rx", "ry"]


def test_a_cirq_gate_of_your_own_is_not_taken_for_a_standard_one():
    cirq = pytest.importorskip("cirq")
    from hdh.converters import from_cirq

    class ISWAP(cirq.Gate):  # the name of a standard gate, but another matrix
        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(cirq.SWAP**0.5)

    circuit = cirq.Circuit(ISWAP()(*cirq.LineQubit.range(2)))
    with pytest.raises(NotImplementedError, match="can't be rebuilt"):
        to_qiskit(from_cirq(circuit))


def test_cirq_subcircuits_are_expanded():
    cirq = pytest.importorskip("cirq")
    from hdh.converters import from_cirq

    a, b = cirq.LineQubit.range(2)
    inner = cirq.CircuitOperation(cirq.FrozenCircuit(cirq.H(a), cirq.CNOT(a, b)), repetitions=2)
    circuit = cirq.Circuit(cirq.CircuitOperation(cirq.FrozenCircuit(inner, cirq.T(b))))
    converted = to_qiskit(from_cirq(circuit))
    assert [s.operation.name for s in converted.data] == ["h", "cx", "h", "cx", "t"]
    assert same_effect(Operator(converted.reverse_bits()).data, circuit.unitary())


def test_cirq_resets_and_repeated_measurements_are_kept():
    """Both results of a qubit went to the same bit, so the first one was lost."""
    cirq = pytest.importorskip("cirq")
    from hdh.converters import from_cirq

    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.X(b), cirq.measure(b, key="first"), cirq.reset(b), cirq.measure(a, b, key="second")
    )
    converted = to_qiskit(from_cirq(circuit))
    on_b = [s for s in converted.data if converted.find_bit(s.qubits[0]).index == 1]
    assert [s.operation.name for s in on_b] == ["x", "measure", "reset", "measure"]
    measured = [s.clbits[0] for s in converted.data if s.operation.name == "measure"]
    assert len(set(measured)) == 3


def test_cirq_identities_do_not_link_qubits():
    cirq = pytest.importorskip("cirq")
    from hdh.converters import from_cirq

    qubits = cirq.LineQubit.range(2)
    hdh = from_cirq(cirq.Circuit(cirq.IdentityGate(2)(*qubits), cirq.wait(*qubits, nanos=5)))
    assert all(len({hdh.wire_of[node] for node in edge}) == 1 for edge in hdh.hyperedges)


def test_what_an_hdh_cannot_store_from_cirq_gives_an_error():
    cirq = pytest.importorskip("cirq")
    from hdh.converters import from_cirq

    a = cirq.LineQubit(0)
    noisy = {(0,): np.array([[0.9, 0.1], [0.2, 0.8]])}
    for option in ({"invert_mask": (True,)}, {"confusion_map": noisy}):
        with pytest.raises(NotImplementedError, match="changes its result"):
            from_cirq(cirq.Circuit(cirq.measure(a, key="m", **option)))


def test_a_cirq_gate_on_a_three_level_system_is_not_taken_for_one_on_a_qubit():
    cirq = pytest.importorskip("cirq")
    from hdh.converters import from_cirq

    circuit = cirq.Circuit(cirq.XPowGate(dimension=3)(cirq.LineQid(0, dimension=3)))
    with pytest.raises(NotImplementedError, match="can't be rebuilt"):
        to_qiskit(from_cirq(circuit))


def test_a_cirq_angle_without_a_value_gives_an_error():
    cirq = pytest.importorskip("cirq")
    import sympy
    from hdh.converters import from_cirq

    hdh = from_cirq(cirq.Circuit(cirq.X(cirq.LineQubit(0)) ** sympy.Symbol("t")))
    with pytest.raises(ValueError, match="angles of gate 'rx'"):
        to_qiskit(hdh)


# --- Braket ---

# The gates of Braket that Qiskit doesn't have.
ONLY_IN_BRAKET = {"MS", "PSwap", "XY", "CPhaseShift00"}


def braket_instructions():
    """Every Braket gate, alone and with each option that changes it."""
    try:
        from braket.circuits import Gate, Instruction
    except ImportError:
        return
    for name, cls in inspect.getmembers(Gate, inspect.isclass):
        qubits = cls.fixed_qubit_count() if issubclass(cls, Gate) else None
        if not isinstance(qubits, int) or not qubits:  # any number of qubits, or a global phase
            continue
        count = sum(a.startswith("angle") for a in inspect.signature(cls).parameters)
        gate, target = cls(*ANGLES[:count]), list(reversed(range(qubits)))
        yield pytest.param(Instruction(gate, target), id=name)
        for options in ({"power": 0.5}, {"power": -1}, {"control": [qubits]},
                        {"control": [qubits], "control_state": [0]},
                        {"control": [qubits], "power": 0.3},
                        {"control": [qubits + 1, qubits], "control_state": [1, 0]}):
            yield pytest.param(Instruction(gate, target, **options), id=f"{name}-{options}")


@pytest.mark.parametrize("convert", [to_qiskit, to_pennylane])
@pytest.mark.parametrize("instruction", braket_instructions())
def test_braket_to_other_sdks_is_right_or_gives_an_error(instruction, convert):
    from braket.circuits import Circuit as BraketCircuit
    from hdh.converters import from_braket

    circuit = BraketCircuit([instruction])
    hdh = from_braket(circuit)
    assert hdh.get_num_qubits() == len(circuit.qubits)
    try:
        converted = matrix_after(convert, hdh)
    except NotImplementedError:
        assert len(circuit.qubits) > 1
        if convert is to_qiskit:
            # One qubit with a control always works. So do Braket's plain gates, but for a few.
            assert (len(instruction.control), len(instruction.target)) != (1, 1)
            if not instruction.control and instruction.power == 1:
                assert instruction.operator.name in ONLY_IN_BRAKET
    else:
        assert same_effect(converted, circuit.to_unitary())


def test_a_braket_control_counts_as_a_link_between_devices():
    """The control was dropped, so partitioning didn't see that the gate joins two qubits."""
    pytest.importorskip("braket.circuits")
    from braket.circuits import Circuit as BraketCircuit
    from hdh.converters import from_braket
    from hdh.passes.cut import cost

    def links(circuit):
        hdh = from_braket(circuit)
        first = {node for node in hdh.nodes if hdh.wire_of[node] == "q0"}
        return cost(hdh, [first, hdh.nodes - first])

    assert links(BraketCircuit().x(1, control=0)) == links(BraketCircuit().cnot(0, 1)) != (0, 0)


def test_a_braket_matrix_is_recognised_if_qiskit_has_the_gate():
    pytest.importorskip("braket.circuits")
    from braket.circuits import Circuit as BraketCircuit
    from hdh.converters import from_braket

    def convert(unitary, targets):
        circuit = BraketCircuit().unitary(matrix=np.array(unitary, dtype=complex), targets=targets)
        return [step.operation.name for step in to_qiskit(from_braket(circuit)).data]

    assert convert(np.diag([1, 1j]), [0]) == ["s"]
    assert convert(np.eye(4)[[0, 1, 3, 2]], [0, 1]) == ["cx"]
    assert convert(np.diag([1, np.exp(0.3j)]), [0]) == ["u"]
    with pytest.raises(NotImplementedError, match="'unitary'"):
        convert(np.eye(4)[[3, 1, 2, 0]] * np.array([1, 1j, 1, 1]), [0, 1])


def test_a_braket_angle_without_a_value_gives_an_error():
    pytest.importorskip("braket.circuits")
    from braket.circuits import Circuit as BraketCircuit, FreeParameter
    from hdh.converters import from_braket

    for circuit in (
        BraketCircuit().rx(0, FreeParameter("a")),
        BraketCircuit().rx(0, FreeParameter("a"), control=1),
    ):
        with pytest.raises(ValueError, match="angles of gate"):
            to_qiskit(from_braket(circuit))
