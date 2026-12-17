"""
Tests for distributed Graphix patterns (#94).

`to_distributed_graphix` must give a pattern that computes the same as the original, in which
only shared pairs join two devices. Counts are checked against the original HDH, or against the
distributed pattern itself, rather than against the function's own records.
"""

import itertools
import math

import numpy as np
import pytest

graphix = pytest.importorskip("graphix")

from graphix import Circuit, Pattern, command
from graphix.branch_selector import FixedBranchSelector
from graphix.measurements import Measurement
from graphix.parameter import Placeholder
from graphix.random_objects import rand_circuit
from graphix.sim.statevec import Statevector
from graphix.states import BasicStates

from hdh.converters.graphix_converter import from_graphix, to_distributed_graphix, to_graphix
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
    return Statevector(state / np.linalg.norm(state))


def final_state(pattern, state, outcomes):
    branch = {node: outcomes[node] for node in pattern.measurement_commands()}
    return pattern.simulate(
        input_state=state, branch_selector=FixedBranchSelector(branch), optimized=False
    ).flatten()


def assert_same_computation(original, distributed, branches=None):
    """Same final state for the same outcomes, whatever the link qubits' outcomes are.

    Checks every combination of outcomes, or `branches` random ones.
    """
    assert len(distributed.input_nodes) == len(original.input_nodes)
    assert distributed.output_nodes == original.output_nodes
    measured = sorted(distributed.measurement_commands())
    assert set(original.measurement_commands()) <= set(measured)
    if branches is None:
        choices = itertools.product((0, 1), repeat=len(measured))
    else:
        choices = np.random.default_rng(1).integers(2, size=(branches, len(measured))).tolist()
    state = random_state(len(original.input_nodes))
    for choice in choices:
        outcomes = dict(zip(measured, choice))
        a, b = (final_state(p, state, outcomes) for p in (original, distributed))
        assert abs(np.vdot(a, b)) == pytest.approx(1, abs=1e-9)


def assert_only_pairs_and_bits_cross(result):
    """Read off the distributed pattern: what crosses between devices is what was reported."""
    device = result.device_of
    crossing_links = []
    bits = set()  # (outcome, device it is sent to)
    nodes = set(result.pattern.input_nodes)
    for cmd in result.pattern:
        if isinstance(cmd, command.N):
            nodes.add(cmd.node)
        elif isinstance(cmd, command.E):
            if device[cmd.nodes[0]] != device[cmd.nodes[1]]:
                crossing_links.append(frozenset(cmd.nodes))
        else:
            domain = cmd.s_domain | cmd.t_domain if isinstance(cmd, command.M) else cmd.domain
            bits |= {(n, device[cmd.node]) for n in domain if device[n] != device[cmd.node]}
    assert set(device) == nodes
    assert len(crossing_links) == result.ebits
    assert set(crossing_links) == {frozenset(pair) for pair in result.shared_pairs}
    assert len(bits) == result.classical_bits
    # Both halves of a pair are new, and used up by the link they were made for.
    halves = [n for pair in result.shared_pairs for n in pair]
    assert len(halves) == len(set(halves))
    assert not set(halves) & {*result.pattern.input_nodes}


def pairs_needed(hdh, bins):
    """A step that entangles qubits across d devices needs d - 1 pairs."""
    device = {node: d for d, part in enumerate(bins) for node in part}
    return sum(
        len({device[n] for n in edge}) - 1 for edge in hdh.hyperedges if hdh.gate_name[edge] == "e"
    )


def by_qubit(hdh, devices):
    """Node sets that keep each Graphix node, and all that concerns it, on one device."""
    return [{n for n in hdh.nodes if int(hdh.wire_of[n][1:]) in d} for d in devices]


def random_bins(hdh, k, rng):
    """Every HDH node on a random device, so qubits often move."""
    bins = [set() for _ in range(k)]
    for node in sorted(hdh.nodes):
        bins[rng.integers(k)].add(node)
    return bins


# --- Same result, for every outcome ---


@pytest.mark.parametrize("devices, pairs, sent", [
    ([{0, 1, 2, 3}], 0, set()),
    ([{0}, {1, 2, 3}], 1, {("c0", 1)}),  # two measurements need it, but it is sent once
    ([{0, 1}, {2, 3}], 1, {("c0", 1), ("c1", 1)}),
    ([{0, 2}, {1, 3}], 3, {("c0", 1), ("c1", 0), ("c2", 1)}),
    ([{0}, {1}, {2}, {3}], 3, {("c0", 1), ("c0", 2), ("c1", 2), ("c1", 3), ("c2", 3)}),
])
def test_links_and_outcomes_counted_by_hand(devices, pairs, sent):
    hdh = from_graphix(chain())
    result = to_distributed_graphix(hdh, by_qubit(hdh, devices))
    assert result.ebits == pairs
    outcomes = [c for c in result.communications if c.kind == "classical"]
    assert {(c.wire, c.target) for c in outcomes} == sent
    assert len(outcomes) == len(sent)
    assert all(c.source == next(i for i, d in enumerate(devices) if int(c.wire[1:]) in d)
               for c in outcomes)
    assert result.classical_bits == 2 * pairs + len(sent)
    assert_only_pairs_and_bits_cross(result)
    assert_same_computation(chain(), result.pattern)


@pytest.mark.parametrize("placement", itertools.product(range(3), repeat=3), ids=str)
def test_every_way_to_split_one_entangling_step(placement):
    """The step reads qubits 0 and 1 and gives qubit 1's new state. Each can be anywhere."""
    pattern = Pattern([0, 1], [command.E((0, 1))], [0, 1])
    hdh = from_graphix(pattern)
    states = sorted(hdh.nodes, key=lambda n: (hdh.wire_of[n], hdh.time_map[n]))
    assert [hdh.wire_of[n] for n in states] == ["q0", "q1", "q1"]
    bins = [{n for n, d in zip(states, placement) if d == device} for device in range(3)]

    result = to_distributed_graphix(hdh, bins)
    assert result.ebits == len(set(placement)) - 1
    q0, q1_before, q1_after = placement
    moves = [(c.wire, c.source, c.target) for c in result.communications if c.kind == "teledata"]
    assert moves == ([("q1", q1_before, q1_after)] if q1_before != q1_after else [])
    # Qubit 1 can be entangled from either of its devices, so a link is needed only if it never meets qubit 0.
    links = [(c.wire, c.source, c.target) for c in result.communications if c.kind == "telegate"]
    assert links == ([("q0", q0, q1_after)] if q0 not in (q1_before, q1_after) else [])
    # It starts and ends where the partition says.
    first, second = result.pattern.input_nodes
    assert (result.device_of[first], result.device_of[second]) == placement[:2]
    assert (result.device_of[0], result.device_of[1]) == (placement[0], placement[2])
    assert_only_pairs_and_bits_cross(result)
    assert_same_computation(pattern, result.pattern)


@pytest.mark.parametrize("devices", [2, 3, 4])
@pytest.mark.parametrize("prepare", ["as transpiled", "standardized", "signals shifted"])
@pytest.mark.parametrize("seed", range(4))
def test_random_circuits_split_at_random(seed, prepare, devices):
    rng = np.random.default_rng(seed)
    # Standardizing prepares every qubit at the start, which is slow to simulate.
    depth = 2 if prepare == "as transpiled" else 1
    pattern = rand_circuit(2, depth, rng).transpile().pattern
    if prepare != "as transpiled":
        pattern.standardize()
    if prepare == "signals shifted":
        pattern.shift_signals()
    hdh = from_graphix(pattern)
    bins = random_bins(hdh, devices, rng)
    result = to_distributed_graphix(hdh, bins)
    assert result.ebits == pairs_needed(hdh, bins) > 0
    assert_only_pairs_and_bits_cross(result)
    assert_same_computation(to_graphix(hdh), result.pattern, branches=6)


@pytest.mark.parametrize("k", [2, 3])
def test_partitions_from_compute_cut(k):
    pattern = rand_circuit(3, 3, np.random.default_rng(0)).transpile().pattern
    hdh = from_graphix(pattern)
    bins, _ = compute_cut(hdh, k=k, cap=math.ceil(pattern.n_node / k) + 2)
    result = to_distributed_graphix(hdh, bins)
    assert result.num_devices == k
    assert result.ebits == pairs_needed(hdh, bins) >= cost(hdh, bins)[0] > 0
    assert_only_pairs_and_bits_cross(result)
    assert_same_computation(to_graphix(hdh), result.pattern, branches=6)


def test_a_correction_before_the_qubit_moves():
    """The correction must land on the qubit where it is at that point, then travel with it."""
    pattern = Pattern(
        input_nodes=[0, 1, 2],
        cmds=[
            command.E((0, 1)),
            command.M(0, Measurement.XY(0.2)),
            command.X(1, {0}),
            command.E((2, 1)),
            command.Z(1, {0}),
        ],
        output_nodes=[1, 2],
    )
    hdh = from_graphix(pattern)
    last = max((n for n in hdh.nodes if hdh.wire_of[n] == "q1"), key=hdh.time_map.get)
    result = to_distributed_graphix(hdh, [hdh.nodes - {last}, {last}])
    assert [c.kind for c in result.communications] == ["teledata", "classical"]
    assert_only_pairs_and_bits_cross(result)
    assert_same_computation(pattern, result.pattern)


@pytest.mark.parametrize("measurement", [
    Measurement.XY(0.3), Measurement.YZ(0.3), Measurement.XZ(0.3), Measurement.X, Measurement.Z,
], ids=str)
def test_every_kind_of_measurement_and_preparation(measurement):
    pattern = Pattern(
        input_nodes=[1, 0],
        cmds=[
            command.N(2, BasicStates.ZERO),
            command.N(3),
            command.E((0, 3)),
            command.E((1, 3)),
            command.E((3, 2)),
            command.M(1, Measurement.XY(0.1)),
            command.M(3, measurement, s_domain={1}, t_domain={1}),
            command.X(0, {1, 3}),
            command.Z(2, {3}),
        ],
        output_nodes=[2, 0],  # not in numerical order
    )
    hdh = from_graphix(pattern)
    rng = np.random.default_rng(3)
    result = to_distributed_graphix(hdh, random_bins(hdh, 2, rng))
    assert result.ebits > 0
    assert_only_pairs_and_bits_cross(result)
    assert_same_computation(pattern, result.pattern, branches=16)


# --- The result is an ordinary pattern ---


def test_the_result_converts_back_to_an_hdh():
    """In its HDH, the only entangling steps that `cost` finds cut are the shared pairs."""
    hdh = from_graphix(chain())
    result = to_distributed_graphix(hdh, by_qubit(hdh, [{0, 2}, {1, 3}]))
    again = from_graphix(result.pattern)
    bins = by_qubit(again, [
        {n for n, d in result.device_of.items() if d == device} for device in range(2)
    ])
    assert cost(again, bins)[0] == result.ebits == 3


def test_the_result_can_be_standardized():
    hdh = from_graphix(chain())
    result = to_distributed_graphix(hdh, by_qubit(hdh, [{0, 1}, {2, 3}]))
    result.pattern.standardize()
    crossing = {
        frozenset(c.nodes) for c in result.pattern
        if isinstance(c, command.E) and len({result.device_of[n] for n in c.nodes}) > 1
    }
    assert crossing == {frozenset(pair) for pair in result.shared_pairs}
    assert_same_computation(chain(), result.pattern)


def test_optimising_before_splitting():
    """Graphix's Pauli preprocessing would remove the shared pairs if it were used afterwards."""
    pattern = rand_circuit(3, 1, np.random.default_rng(0)).transpile().pattern
    size = pattern.n_node
    pattern.infer_pauli_measurements()
    pattern = pattern.remove_pauli_measurements(copy=True)
    assert pattern.n_node < size
    hdh = from_graphix(pattern)
    result = to_distributed_graphix(hdh, random_bins(hdh, 2, np.random.default_rng(0)))
    assert result.ebits > 0
    assert_only_pairs_and_bits_cross(result)
    a, b = (p.simulate(rng=np.random.default_rng(seed)).flatten()
            for seed, p in enumerate((pattern, result.pattern)))
    assert abs(np.vdot(a, b)) == pytest.approx(1, abs=1e-9)


def test_symbolic_angles_are_kept():
    angle = Placeholder("angle")
    circuit = Circuit(1)
    circuit.rx(0, angle)
    pattern = circuit.transpile().pattern
    hdh = from_graphix(pattern)
    result = to_distributed_graphix(hdh, by_qubit(hdh, [{0}, {1, 2}]))
    assert_same_computation(
        pattern.with_parameter(angle, 0.3), result.pattern.with_parameter(angle, 0.3)
    )


def test_nothing_is_added_on_one_device():
    hdh = from_graphix(chain())
    result = to_distributed_graphix(hdh, [set(), hdh.nodes, set()])
    assert list(result.pattern) == list(chain())
    assert result.communications == result.shared_pairs == []
    assert result.ebits == result.classical_bits == 0
    assert result.num_devices == 3  # empty ones included
    assert set(result.device_of.values()) == {1}


def test_partitions_can_name_wires_and_qubits_are_enough():
    """`metis_telegate` gives wires. Where outcomes and corrections are placed has no effect."""
    hdh = from_graphix(chain())
    by_wire = to_distributed_graphix(hdh, [{"q0", "q1"}, {"q2", "q3"}])
    by_node = to_distributed_graphix(hdh, by_qubit(hdh, [{0, 1}, {2, 3}]))
    assert list(by_wire.pattern) == list(by_node.pattern)
    assert by_wire.communications == by_node.communications
    assert by_wire.device_of == by_node.device_of


# --- What can't be distributed ---


def test_a_qubit_without_a_device_is_refused():
    hdh = from_graphix(chain())
    with pytest.raises(ValueError, match="q3.*none of the partitions"):
        to_distributed_graphix(hdh, by_qubit(hdh, [{0, 1}, {2}]))


def test_a_qubit_on_two_devices_is_refused():
    hdh = from_graphix(chain())
    with pytest.raises(ValueError, match="'q2' is in partitions 0 and 1"):
        to_distributed_graphix(hdh, [{"q0", "q1", "q2"}, {"q2", "q3"}])


def test_hdhs_that_are_not_from_graphix_are_refused():
    circuit = HDHCircuit()
    circuit.add_instruction("cx", [0, 1])
    mbqc = MBQC()
    mbqc.add_operation("N", [], "q0")
    mbqc.add_operation("M", ["q0"], "c0")
    for model in (circuit, mbqc):
        hdh = model.build_hdh()
        with pytest.raises(ValueError, match="from_graphix"):
            to_distributed_graphix(hdh, [hdh.nodes])
