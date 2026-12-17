"""Convert between Graphix measurement patterns and HDHs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import count, groupby
from typing import TYPE_CHECKING, Dict, Iterable, List, Sequence, Set, Tuple, Union

from graphix import Pattern, command
from graphix.measurements import Measurement

from hdh.converters.distributed_converter import Communication, _device_of_each
from hdh.hdh import EdgeRole, HDH, Hyperedge, NodeID
from hdh.models.mbqc import MBQC

if TYPE_CHECKING:
    from hdh.hamilton.mbqc_emitter import EmittedMBQCPattern


def from_graphix(pattern: Pattern) -> HDH:
    """Convert a Graphix `Pattern` to an HDH.

    Graphix node ``n`` becomes the quantum wire ``q<n>`` and its measurement outcome the
    classical wire ``c<n>``. Corrections on it become the classical wires ``x<n>`` and ``z<n>``.
    A measurement or correction is connected to every outcome it depends on, so cutting between
    them counts as classical communication.

    Local Clifford commands are first rewritten as measurements, which adds qubits. The pattern
    you pass in is not changed.

    Args:
        pattern: The pattern to convert. Angles may be symbolic.

    Raises:
        graphix.pattern.RunnabilityError: If the pattern can't run, for example because a
            measurement depends on a later outcome.
        NotImplementedError: If the pattern has a command with no MBQC counterpart, such as noise.

    Examples:
        >>> from graphix import Circuit
        >>> circuit = Circuit(2)
        >>> circuit.cnot(0, 1)
        >>> hdh = from_graphix(circuit.transpile().pattern)
        >>> hdh.get_num_qubits()
        4
    """
    if pattern.clifford_commands():
        pattern = pattern.remove_local_clifford_commands(copy=True)
    pattern.check_runnability()

    mbqc = MBQC()
    details: List[Dict] = []  # per operation, what the HDH's structure doesn't show
    inputs = {node: i for i, node in enumerate(pattern.input_nodes)}
    outputs = {node: i for i, node in enumerate(pattern.output_nodes)}

    for node in pattern.input_nodes:
        mbqc.add_operation("N", [], f"q{node}")
        details.append({"input": inputs[node], "output": outputs.get(node)})

    for cmd in pattern:
        if isinstance(cmd, command.N):
            mbqc.add_operation("N", [], f"q{cmd.node}")
            details.append({"state": cmd.state, "output": outputs.get(cmd.node)})
        elif isinstance(cmd, command.E):
            a, b = cmd.nodes
            mbqc.add_operation("E", [f"q{a}", f"q{b}"], f"q{b}")
            details.append({})
        elif isinstance(cmd, command.M):
            reads = [f"c{n}" for n in sorted(cmd.s_domain | cmd.t_domain)]
            mbqc.add_operation("M", [f"q{cmd.node}", *reads], f"c{cmd.node}")
            details.append({
                "measurement": cmd.measurement,
                "s_domain": set(cmd.s_domain),
                "t_domain": set(cmd.t_domain),
            })
        elif isinstance(cmd, (command.X, command.Z)):
            pauli = "x" if isinstance(cmd, command.X) else "z"
            mbqc.add_operation("C", [f"c{n}" for n in sorted(cmd.domain)], f"{pauli}{cmd.node}")
            details.append({})
        else:
            raise NotImplementedError(f"Can't convert the Graphix command {cmd}")

    hdh = mbqc.build_hdh()
    for edge, detail in zip(_edges_in_order(hdh), details):
        hdh.edge_metadata[edge] = {"graphix": detail}
    return hdh


def to_graphix(source: Union[HDH, EmittedMBQCPattern]) -> Pattern:
    """Convert an HDH, or a pattern for a Hamiltonian, to a Graphix `Pattern`.

    Args:
        source: An HDH made by `from_graphix`, or the result of `emit_mbqc_trotter_step`. For
            the second, the input and output nodes are in qubit order.

    Raises:
        ValueError: If the HDH wasn't made by `from_graphix`. Other HDHs don't record how each
            qubit is measured.

    Examples:
        >>> from hdh.hamilton import HamiltonProc, compile_hamilton_dqc, emit_mbqc_trotter_step
        >>> proc = HamiltonProc.from_pauli_list([("XX", 0.1), ("ZI", 0.2)])
        >>> plan = compile_hamilton_dqc(proc, capacities=(1, 1))
        >>> pattern = to_graphix(emit_mbqc_trotter_step(plan))
        >>> len(pattern.input_nodes), len(pattern.output_nodes)
        (2, 2)
    """
    if not isinstance(source, HDH):
        return _from_emitted(source)

    inputs: Dict[int, int] = {}  # position -> node
    outputs: Dict[int, int] = {}
    commands = []
    for edge in _edges_in_order(source):
        detail = source.edge_metadata.get(edge, {}).get("graphix")
        if detail is None:
            raise ValueError(
                "Only HDHs made by from_graphix can be converted back. This one doesn't come "
                "from a Graphix measurement pattern, so it has no measurement angles."
            )
        wires = {source.wire_of[n] for n in edge}
        nodes = {kind: sorted(int(w[1:]) for w in wires if w[0] == kind) for kind in "qcxz"}
        name = source.gate_name[edge]
        if name == "n":
            (node,) = nodes["q"]
            if "input" in detail:
                inputs[detail["input"]] = node
            else:
                commands.append(command.N(node, detail["state"]))
            if detail["output"] is not None:
                outputs[detail["output"]] = node
        elif name == "e":
            commands.append(command.E(tuple(nodes["q"])))
        elif name == "m":
            commands.append(command.M(nodes["q"][0], **detail))
        else:
            correction, kind = (command.X, "x") if nodes["x"] else (command.Z, "z")
            commands.append(correction(nodes[kind][0], set(nodes["c"])))
    return Pattern(
        input_nodes=[inputs[i] for i in sorted(inputs)],
        cmds=commands,
        output_nodes=[outputs[i] for i in sorted(outputs)],
    )


@dataclass
class DistributedPattern:
    """A measurement pattern spread over several devices, from `to_distributed_graphix`.

    Every step runs on the device of its node. The only steps that join two devices are the
    ones that entangle a shared pair.

    Attributes:
        pattern: The pattern, which runs like any other Graphix pattern. Nodes keep their
            original numbers, and the ones added for communication get new ones. A qubit that
            changes device uses a new node on each, and keeps its number on the last. Inputs
            and outputs are in their original order.
        communications: Every transfer between devices, in order.
        device_of: The device of each node.
        num_devices: Number of partitions given, including any left empty.
        shared_pairs: The nodes of each entangled pair shared by two devices.
    """
    pattern: Pattern
    communications: List[Communication]
    device_of: Dict[int, int]
    num_devices: int
    shared_pairs: List[Tuple[int, int]]

    @property
    def ebits(self) -> int:
        """Number of entangled pairs used."""
        return len(self.shared_pairs)

    @property
    def classical_bits(self) -> int:
        """Number of measurement outcomes sent between devices, two for each pair included."""
        return 2 * self.ebits + sum(c.kind == "classical" for c in self.communications)


def to_distributed_graphix(hdh: HDH, partitions: Sequence[Set[str]]) -> DistributedPattern:
    """Build one runnable Graphix pattern from a partitioned HDH, with the communication its
    cuts need.

    - Two qubits on different devices are entangled through a shared pair (telegate).
    - A qubit assigned to different devices over time is teleported (teledata).
    - A measurement outcome is sent once to each other device that needs it.

    An entangling step takes one pair fewer than the number of devices it touches: none on one
    device, one across two, and two across three. Pairs are never shared between steps.

    Only the devices of the qubits matter. Outcomes are known where the qubit was measured, and
    corrections are applied where the qubit is.

    Use Graphix's ``remove_pauli_measurements`` before `from_graphix`, not on the result: there it
    removes the shared pairs, and entangles qubits on different devices directly.

    Args:
        hdh: An HDH made by `from_graphix`.
        partitions: Node sets, e.g. from `compute_cut`, or wire sets, e.g. from
            `metis_telegate`.

    Raises:
        ValueError: If the HDH wasn't made by `from_graphix`, if a qubit's node is in no
            partition, or if anything is in more than one.

    Examples:
        >>> from graphix import Circuit
        >>> circuit = Circuit(1)
        >>> circuit.rx(0, 0.25)
        >>> hdh = from_graphix(circuit.transpile().pattern)
        >>> result = to_distributed_graphix(hdh, [{"q0", "q1"}, {"q2"}])
        >>> result.ebits, result.classical_bits
        (1, 4)
        >>> [(c.kind, c.wire) for c in result.communications]
        [('telegate', 'q1'), ('classical', 'c0'), ('classical', 'c1')]
    """
    return _PatternDistributor(hdh, partitions).run()


class _PatternDistributor:
    """State of one `to_distributed_graphix` call."""

    def __init__(self, hdh: HDH, partitions: Sequence[Set[str]]):
        self.hdh = hdh
        self.original = to_graphix(hdh)
        self.num_devices = len(partitions)
        self.part_of = _device_of_each(partitions)

        states: Dict[int, List[NodeID]] = {}
        for node in sorted(hdh.nodes, key=hdh.time_map.__getitem__):
            if hdh.node_types[node] == "q":
                states.setdefault(int(hdh.wire_of[node][1:]), []).append(node)
        self.new_nodes = count(max(states, default=-1) + 1)

        # Where each qubit still has to go, as (device, Graphix node). It is at the first.
        self.route: Dict[int, List[Tuple[int, int]]] = {}
        for qubit, nodes in sorted(states.items()):
            devices = [device for device, _ in groupby(map(self._device, nodes))]
            names = [next(self.new_nodes) for _ in devices[1:]] + [qubit]
            self.route[qubit] = list(zip(devices, names))

        self.device_of = {name: d for stops in self.route.values() for d, name in stops}
        self.commands: list = []
        self.shared_pairs: List[Tuple[int, int]] = []
        self.communications: List[Communication] = []
        self.sent: Set[Tuple[int, int]] = set()  # (outcome, device)

    def run(self) -> DistributedPattern:
        input_nodes = [self.route[qubit][0][1] for qubit in self.original.input_nodes]
        edges = [
            edge for edge in _edges_in_order(self.hdh)
            if "input" not in self.hdh.edge_metadata[edge]["graphix"]
        ]
        for edge, cmd in zip(edges, self.original):
            time = max(self.hdh.time_map[n] for n in edge)
            if isinstance(cmd, command.E):
                self._entangling_step(edge, time)
                continue
            device, name = self.route[cmd.node][0]
            if isinstance(cmd, command.N):
                self.commands.append(command.N(name, cmd.state))
            elif isinstance(cmd, command.M):
                # Measured on its last device, so under its own number.
                self._send(cmd.s_domain | cmd.t_domain, device, time)
                self.commands.append(cmd)
            else:
                self._send(cmd.domain, device, time)
                self.commands.append(type(cmd)(name, cmd.domain))
        return DistributedPattern(
            pattern=Pattern(
                input_nodes=input_nodes,
                cmds=self.commands,
                output_nodes=self.original.output_nodes,
            ),
            communications=self.communications,
            device_of=self.device_of,
            num_devices=self.num_devices,
            shared_pairs=self.shared_pairs,
        )

    def _device(self, node: NodeID) -> int:
        """The device `node` is assigned to, itself or through its wire."""
        for item in (node, self.hdh.wire_of[node]):
            if item in self.part_of:
                return self.part_of[item]
        raise ValueError(f"Node '{node}' is in none of the partitions.")

    def _entangling_step(self, edge: Hyperedge, time: int) -> None:
        """Entangle two qubits. One of them gets a new state, which may be on another device."""
        new_state = max(edge, key=self.hdh.time_map.__getitem__)
        wires = {self.hdh.wire_of[n] for n in edge}
        qubit = int(self.hdh.wire_of[new_state][1:])
        (other,) = (int(w[1:]) for w in wires if w != self.hdh.wire_of[new_state])

        source = self.route[qubit][0][0]
        moves = self._device(new_state) != source
        # Entangle first if they are together now. The step then needs no pair of its own.
        together = self.route[other][0][0] == source
        if moves and not together:
            self._move(qubit, time)
        self._entangle(other, qubit, time)
        if moves and together:
            self._move(qubit, time)

    def _entangle(self, a: int, b: int, time: int) -> None:
        """Apply a CZ, through a shared pair if the qubits are on different devices."""
        (device_a, node_a), (device_b, node_b) = self.route[a][0], self.route[b][0]
        if device_a == device_b:
            self._cz(node_a, node_b)
            return
        half_a, half_b = next(self.new_nodes), next(self.new_nodes)
        self.device_of.update({half_a: device_a, half_b: device_b})
        self._share_pair(half_a, half_b)
        self._cz(node_a, half_a)
        self._cz(half_b, node_b)
        self.commands += [
            command.M(half_a, Measurement.X),
            command.M(half_b, Measurement.X),
            command.Z(node_b, {half_a}),
            command.Z(node_a, {half_b}),
        ]
        self._log(EdgeRole.TELEGATE, device_a, device_b, a, time)

    def _move(self, qubit: int, time: int) -> None:
        """Teleport a qubit to the next device on its route."""
        (source, old), (target, new) = self.route[qubit][:2]
        half = next(self.new_nodes)
        self.device_of[half] = source
        self._share_pair(half, new)
        self._cz(old, half)
        self.commands += [
            command.M(old, Measurement.X),
            command.M(half, Measurement.X),
            command.X(new, {half}),
            command.Z(new, {old}),
        ]
        self.route[qubit].pop(0)
        self._log(EdgeRole.TELEDATA, source, target, qubit, time)

    def _share_pair(self, a: int, b: int) -> None:
        self.commands += [command.N(a), command.N(b)]
        self._cz(a, b)
        self.shared_pairs.append((a, b))

    def _cz(self, a: int, b: int) -> None:
        self.commands.append(command.E((min(a, b), max(a, b))))

    def _send(self, outcomes: Iterable[int], device: int, time: int) -> None:
        """Make sure `device` knows these outcomes, sending each at most once."""
        for outcome in sorted(outcomes):
            origin = self.device_of[outcome]
            if device != origin and (outcome, device) not in self.sent:
                self.sent.add((outcome, device))
                self.communications.append(
                    Communication("classical", origin, device, f"c{outcome}", time)
                )

    def _log(self, role: EdgeRole, source: int, target: int, qubit: int, time: int) -> None:
        self.communications.append(Communication(role.value, source, target, f"q{qubit}", time))


def _edges_in_order(hdh: HDH) -> List[Hyperedge]:
    """The hyperedges in the order of their operations. An MBQC HDH has one per timestep."""
    return sorted(hdh.C, key=lambda edge: max(hdh.time_map[n] for n in edge))


def _from_emitted(emitted: EmittedMBQCPattern) -> Pattern:
    """Convert the result of `emit_mbqc_trotter_step`."""
    nodes: Dict[str, int] = {}

    def node(wire: str) -> int:
        return nodes.setdefault(wire, len(nodes))

    inputs = [node(w) for w in emitted.input_wires]
    measured: Dict[str, int] = {}  # outcome -> the node it came from
    commands = []
    for cmd in emitted.commands:
        if cmd.kind == "N":
            commands.append(command.N(node(cmd.wires[0])))
        elif cmd.kind == "E":
            a, b = cmd.wires
            commands.append(command.E((node(a), node(b))))
        elif cmd.kind == "M":
            measured[cmd.outcome] = node(cmd.wires[0])
            plane = Measurement.XY if cmd.plane == "XY" else Measurement.YZ
            # Graphix measures angles in units of pi.
            commands.append(command.M(node(cmd.wires[0]), plane(cmd.angle / math.pi)))
        else:
            correction = command.X if cmd.pauli == "X" else command.Z
            commands += [correction(node(w), {measured[cmd.outcome]}) for w in cmd.wires]
    return Pattern(
        input_nodes=inputs, cmds=commands, output_nodes=[node(w) for w in emitted.output_wires]
    )
