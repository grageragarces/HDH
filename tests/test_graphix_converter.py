"""
Tests for the Graphix converter (#45).

Graphix node n becomes quantum wire "q{n}". Its measurement outcome is classical wire "c{n}",
and corrections applied to it are classical wires "x{n}" and "z{n}".
"""

import math

import numpy as np
import pytest

graphix = pytest.importorskip("graphix")

from graphix import Circuit, Pattern, command
from graphix.branch_selector import FixedBranchSelector
from graphix.clifford import Clifford
from graphix.measurements import Measurement
from graphix.parameter import Placeholder
from graphix.pattern import RunnabilityError
from graphix.random_objects import rand_circuit
from graphix.sim.statevec import Statevector
from graphix.states import BasicStates

from hdh.converters.graphix_converter import from_graphix, to_graphix
from hdh.hamilton import (
    HamiltonProc,
    Partition,
    compile_hamilton_dqc,
    emit_mbqc_trotter_step,
)
from hdh.models.circuit import Circuit as HDHCircuit
from hdh.models.mbqc import MBQC
from hdh.passes.cut import compute_cut, cost


def chain():
    """Four qubits in a row, where later steps depend on earlier outcomes."""
    return Pattern(
        input_nodes=[0],
        cmds=[
            command.N(1),
            command.N(2),
            command.N(3),
            command.E((0, 1)),
            command.E((1, 2)),
            command.E((2, 3)),
            command.M(0, Measurement.XY(0.25)),
            command.M(1, Measurement.XY(-0.4), s_domain={0}),
            command.M(2, Measurement.XY(0.7), s_domain={1}, t_domain={0}),
            command.X(3, {2}),
            command.Z(3, {1}),
        ],
        output_nodes=[3],
    )


def random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    state = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return state / np.linalg.norm(state)


def assert_same_behaviour(first, second, branches=12):
    """Both patterns give the same state for the same input and measurement outcomes."""
    assert first.input_nodes == second.input_nodes
    assert first.output_nodes == second.output_nodes
    measured = sorted(first.measurement_commands())
    assert measured == sorted(second.measurement_commands())
    state = Statevector(random_state(len(first.input_nodes)))
    rng = np.random.default_rng(1)
    for _ in range(branches):
        outcomes = {node: int(rng.integers(2)) for node in measured}
        a, b = (
            p.simulate(
                input_state=state, branch_selector=FixedBranchSelector(outcomes), optimized=False
            ).flatten()
            for p in (first, second)
        )
        assert abs(np.vdot(a, b)) == pytest.approx(1, abs=1e-9)


# --- Graphix -> HDH ---


def test_each_command_becomes_a_hyperedge():
    hdh = from_graphix(chain())
    wires = {"q": set(), "c": set()}
    for node in hdh.nodes:
        wires[hdh.node_types[node]].add(hdh.wire_of[node])
    assert wires == {"q": {"q0", "q1", "q2", "q3"}, "c": {"c0", "c1", "c2", "x3", "z3"}}

    edges = {}
    for edge in hdh.hyperedges:
        key = (hdh.gate_name[edge], str(hdh.hyperedge_types[edge]))
        edges.setdefault(key, set()).add(frozenset(hdh.wire_of[node] for node in edge))
    assert edges["e", "q"] == {
        frozenset({"q0", "q1"}), frozenset({"q1", "q2"}), frozenset({"q2", "q3"})
    }
    # Each measurement also reads the earlier outcomes in either of its domains.
    assert edges["m", "c"] == {
        frozenset({"q0", "c0"}), frozenset({"q1", "c0", "c1"}), frozenset({"q2", "c0", "c1", "c2"})
    }
    assert edges["c", "c"] == {frozenset({"c2", "x3"}), frozenset({"c1", "z3"})}


def test_outcomes_come_before_whatever_depends_on_them():
    hdh = from_graphix(chain())
    node = {hdh.wire_of[n]: n for n in hdh.nodes if hdh.node_types[n] == "c"}
    assert node["c0"] in hdh.get_ancestry(node["c1"])
    assert {node["c0"], node["c1"], node["c2"]} <= hdh.get_ancestry(node["x3"])
    assert node["c2"] not in hdh.get_ancestry(node["z3"])


@pytest.mark.parametrize("devices, expected", [
    ([{0, 1, 2, 3}], (0, 0)),
    ([{0}, {1, 2, 3}], (1, 2)),  # outcome 0 is needed by measurements 1 and 2
    ([{0, 1}, {2, 3}], (1, 2)),  # measurement 2 and the Z correction need earlier outcomes
    ([{0, 2}, {1, 3}], (3, 3)),  # everything crosses except the Z correction
    ([{0}, {1}, {2}, {3}], (3, 4)),
])
def test_cuts_count_the_links_and_the_outcomes_sent(devices, expected):
    """Counted by hand: CZs across devices, and steps that need an outcome from another one."""
    hdh = from_graphix(chain())
    bins = [{n for n in hdh.nodes if int(hdh.wire_of[n][1:]) in d} for d in devices]
    assert cost(hdh, bins) == expected


def test_imported_patterns_can_be_partitioned():
    pattern = rand_circuit(3, 3, np.random.default_rng(0)).transpile().pattern
    hdh = from_graphix(pattern)
    assert hdh.get_num_qubits() == pattern.n_node
    capacity = math.ceil(pattern.n_node / 2) + 1
    bins, _ = compute_cut(hdh, k=2, cap=capacity)
    assert set().union(*bins) == hdh.nodes
    assert sum(map(len, bins)) == len(hdh.nodes)
    for b in bins:
        assert len({hdh.wire_of[n] for n in b if hdh.node_types[n] == "q"}) <= capacity


def test_local_cliffords_are_rewritten():
    pattern = chain()
    pattern.add(command.C(3, Clifford.S))
    before = list(pattern)
    converted = to_graphix(from_graphix(pattern))
    assert list(pattern) == before  # the original is left alone
    assert not converted.clifford_commands()
    state = Statevector(random_state(1))
    a, b = (p.simulate(input_state=state, rng=np.random.default_rng(0)).flatten()
            for p in (pattern, converted))
    assert abs(np.vdot(a, b)) == pytest.approx(1, abs=1e-9)


def test_a_pattern_that_cannot_run_is_refused():
    pattern = Pattern(
        input_nodes=[0, 1],
        cmds=[command.M(0, Measurement.X, s_domain={1}), command.M(1, Measurement.X)],
    )
    with pytest.raises(RunnabilityError):
        from_graphix(pattern)


# --- Graphix -> HDH -> Graphix ---


@pytest.mark.parametrize("prepare", ["as transpiled", "standardized", "signals shifted"])
@pytest.mark.parametrize("seed", range(4))
def test_round_trip_of_random_circuits(seed, prepare):
    pattern = rand_circuit(2, 2, np.random.default_rng(seed)).transpile().pattern
    if prepare != "as transpiled":
        pattern.standardize()
    if prepare == "signals shifted":
        pattern.shift_signals()
    assert_same_behaviour(pattern, to_graphix(from_graphix(pattern)))


@pytest.mark.parametrize("measurement", [
    Measurement.XY(0.3), Measurement.YZ(0.3), Measurement.XZ(0.3),
    Measurement.X, -Measurement.Y, Measurement.Z,
], ids=str)
def test_round_trip_keeps_every_kind_of_measurement(measurement):
    pattern = Pattern(
        input_nodes=[1, 0],
        cmds=[
            command.N(2, BasicStates.ZERO),
            command.N(3),
            command.E((0, 3)),
            command.E((1, 3)),
            command.M(1, Measurement.XY(0.1)),
            command.M(3, measurement, s_domain={1}, t_domain={1}),
            command.X(0, {1, 3}),
            command.Z(2, {3}),
            command.X(2, {1}),
        ],
        output_nodes=[2, 0],  # not in numerical order
    )
    assert_same_behaviour(pattern, to_graphix(from_graphix(pattern)), branches=4)


def test_round_trip_keeps_symbolic_angles():
    angle = Placeholder("angle")
    circuit = Circuit(1)
    circuit.rx(0, angle)
    pattern = circuit.transpile().pattern
    converted = to_graphix(from_graphix(pattern))
    assert converted.is_parameterized()
    assert_same_behaviour(
        pattern.with_parameter(angle, 0.3), converted.with_parameter(angle, 0.3)
    )


# --- HDH's own patterns -> Graphix ---


@pytest.mark.parametrize("terms, assignment, kinds", [
    ([("XY", 0.1), ("IZ", 0.2)], (0, 0), {"local"}),
    ([("XYZ", 0.1), ("XYX", 0.07)], (0, 0, 1), {"cat_burst"}),
    ([("XX", 0.1), ("YY", -0.07), ("ZZ", 0.2)], (0, 1), {"bell_merged"}),
    ([("XYZ", 0.1)], (0, 1, 2), {"multi_qpu"}),
    ([("XXX", -0.15), ("ZZX", 0.2)], (0, 1, 2), {"symplectic_clique"}),
])
def test_hamiltonian_patterns_run_correctly_in_graphix(terms, assignment, kinds):
    """Graphix's simulator, which shares no code with HDH, gives the exact Trotter step."""
    plan = compile_hamilton_dqc(
        HamiltonProc.from_pauli_list(terms),
        capacities=tuple(assignment.count(q) for q in sorted(set(assignment))),
        partition=Partition(assignment),
        optimize_bch=False,
    )
    assert {b.kind for b in plan.blocks} == kinds
    emitted = emit_mbqc_trotter_step(plan, level=1)
    pattern = to_graphix(emitted)
    assert len(pattern.input_nodes) == len(pattern.output_nodes) == len(assignment)
    assert sum(c.kind.name == "E" for c in pattern) == (
        emitted.local_cz_edges + emitted.cross_qpu_cz_edges
    )
    psi = random_state(len(assignment))
    expected = plan.scheduled_proc.trotter_step_unitary(1) @ psi
    for seed in range(4):
        out = pattern.simulate(input_state=Statevector(psi), rng=np.random.default_rng(seed))
        assert abs(np.vdot(expected, out.flatten())) == pytest.approx(1, abs=1e-9)


# --- What can't be converted back ---


def test_an_hdh_without_measurement_angles_is_refused():
    """Guessing an angle of 0 would give a pattern that runs but is wrong."""
    mbqc = MBQC()
    mbqc.add_operation("N", [], "q0")
    mbqc.add_operation("N", [], "q1")
    mbqc.add_operation("E", ["q0", "q1"], "q1")
    mbqc.add_operation("M", ["q0"], "c0")
    with pytest.raises(ValueError, match="angle"):
        to_graphix(mbqc.build_hdh())


def test_an_hdh_of_another_model_is_refused():
    circuit = HDHCircuit()
    circuit.add_instruction("cx", [0, 1])
    with pytest.raises(ValueError, match="measurement pattern"):
        to_graphix(circuit.build_hdh())
