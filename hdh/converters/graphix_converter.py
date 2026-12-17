"""Convert between Graphix measurement patterns and HDHs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Union

from graphix import Pattern, command
from graphix.measurements import Measurement

from hdh.hdh import HDH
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


def _edges_in_order(hdh: HDH) -> list:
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
