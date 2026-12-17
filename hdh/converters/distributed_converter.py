"""Turn a partitioned circuit HDH into one runnable distributed Qiskit circuit.

`partitions_to_qiskit` keeps only the gates local to each device. This module
also builds what it leaves out: every cut hyperedge becomes a communication
primitive (see `hdh.passes.primitives`), so the result computes what the
original circuit does while only Bell pairs and classical bits cross devices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Clbit, Gate, Qubit
from qiskit.quantum_info import Operator

from hdh.converters._pair_sharing import Copy, Option, choose_options
from hdh.converters.qiskit_converter import (
    _check_is_circuit, _Operation, _ordered_operations, _parse_cbit, _parse_qubit, _rebuild_gate, from_qiskit,
)
from hdh.hdh import EdgeRole, HDH, Hyperedge, NodeID, _coerce
from hdh.passes.primitives import (
    BELL_LABEL, _bell_pair, _cat_disentangle, _cat_entangle, _teleport,
)


@dataclass(frozen=True)
class Communication:
    """One transfer between two devices.

    Attributes:
        kind: ``"teledata"`` or ``"telegate"``, each using one Bell pair and two
            classical bits, or ``"classical"``, one measured bit.
        source: Device sending the state, holding the control, or that measured
            the bit.
        target: Device receiving it.
        wire: The HDH wire concerned, e.g. ``"q0"`` or ``"c1"``.
        time: Timestep, in the HDH, of the first operation that needs the transfer.
    """
    kind: str
    source: int
    target: int
    wire: str
    time: int


@dataclass
class DistributedCircuit:
    """A circuit spread over several devices, from `to_distributed_qiskit`.

    Attributes:
        circuit: The runnable circuit. Device ``i`` owns the registers ``qpu<i>``
            (one slot per qubit its partition holds) and ``qpu<i>_comm`` (Bell
            pair halves, reused). Register ``c`` holds the original circuit's
            bits, ordered as in `to_qiskit`, and ``comm`` the corrections.
        communications: Every transfer between devices, in order.
        device_of: For each of ``circuit.qubits``, the device it belongs to.
        num_devices: Number of partitions given, including any left empty.
        output_qubits: For each qubit index of the HDH, the circuit qubit holding
            its state at the end.
        edge_roles: For each cut quantum hyperedge, the primitive that replaced
            it. Store it with ``hdh.edge_role.update(...)`` if needed.
    """
    circuit: QuantumCircuit
    communications: List[Communication]
    device_of: List[int]
    num_devices: int
    output_qubits: Dict[int, Qubit]
    edge_roles: Dict[Hyperedge, str] = field(default_factory=dict)

    @property
    def ebits(self) -> int:
        """Number of Bell pairs used."""
        return sum(c.kind != "classical" for c in self.communications)

    @property
    def classical_bits(self) -> int:
        """Number of classical bits sent between devices, corrections included."""
        return 2 * self.ebits + sum(c.kind == "classical" for c in self.communications)

    def to_hdh(self) -> Tuple[HDH, List[Set[NodeID]]]:
        """The distributed circuit as an HDH, with each device's nodes.

        Communication is explicit in this HDH: the only quantum hyperedges that
        `hdh.passes.cut.cost` finds cut are the Bell pairs.

        Returns:
            ``(hdh, partitions)``, with one set of node IDs per device.
        """
        hdh = from_qiskit(self.circuit)
        device: Dict[NodeID, int] = {
            n: self.device_of[_parse_qubit(n)] for n in hdh.nodes if hdh.node_types[n] == "q"
        }
        # A bit lives where it is measured; one never measured, where it is read.
        by_measurement_first = sorted(
            hdh.hyperedges, key=lambda e: (hdh.gate_name.get(e) != "measure", sorted(e))
        )
        for edge in by_measurement_first:
            for node in edge:
                if hdh.node_types[node] == "c" and node not in device:
                    device[node] = next(device[n] for n in edge if hdh.node_types[n] == "q")

        partitions: List[Set[NodeID]] = [set() for _ in range(self.num_devices)]
        for node, d in device.items():
            partitions[d].add(node)
        return hdh, partitions

    def noise_model(
        self,
        bell_fidelity: Union[float, Mapping[Tuple[int, int], float]] = 1.0,
        gate_error: float = 0.0,
        readout_error: float = 0.0,
    ):
        """A Qiskit Aer noise model for this circuit, with separate noise levels
        for the network and for the devices. Needs ``pip install 'hdh[aer]'``.

        It only fits this circuit, since it depends on which device each qubit
        is on. Transpile the circuit for the simulator before running it, so
        that every gate is one the noise applies to. The result is an ordinary
        ``NoiseModel``, so other errors can be added to it.

        Args:
            bell_fidelity: Fidelity of the Bell pairs shared between devices,
                from 1 (perfect) to 0.25 (no entanglement left, pure noise).
                Either one value for all links, or one per link, e.g.
                ``{(0, 1): 0.95, (1, 2): 0.9}``.
            gate_error: Average error rate of the two-qubit gates inside each
                device. Single-qubit gates are ideal.
            readout_error: Probability that a measurement gives the wrong bit,
                including the measurements made by teledata and telegate.

        Raises:
            ImportError: If Qiskit Aer isn't installed.
            ValueError: If a level is out of range, or a link the circuit uses
                has no fidelity.

        Examples:
            >>> from qiskit import QuantumCircuit, transpile
            >>> from qiskit_aer import AerSimulator  # doctest: +SKIP
            >>> qc = QuantumCircuit(2, 2)
            >>> _ = qc.h(0); _ = qc.cx(0, 1); _ = qc.measure([0, 1], [0, 1])
            >>> distributed = to_distributed_qiskit(from_qiskit(qc), [{"q0"}, {"q1"}])
            >>> noise = distributed.noise_model(bell_fidelity=0.9)  # doctest: +SKIP
            >>> simulator = AerSimulator(noise_model=noise)  # doctest: +SKIP
            >>> job = simulator.run(transpile(distributed.circuit, simulator))  # doctest: +SKIP
        """
        try:
            from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
        except ImportError as error:
            raise ImportError(
                "Noise models need Qiskit Aer: pip install 'hdh[aer]'"
            ) from error

        _check_level("gate_error", gate_error, 0, 0.75)
        _check_level("readout_error", readout_error, 0, 1)
        links = self._link_fidelities(bell_fidelity)

        def two_qubit_error(error: float):
            # Depolarizing noise of strength p leaves a Bell pair with fidelity
            # 1 - 3p/4, and gives a two-qubit gate that same average error rate.
            return depolarizing_error(4 * error / 3, 2)

        qubits = range(self.circuit.num_qubits)
        device = self.device_of
        noise = NoiseModel()
        for (a, b), fidelity in links.items():
            if fidelity < 1:
                error = two_qubit_error(1 - fidelity)
                for pair in ((i, j) for i in qubits for j in qubits):
                    if (device[pair[0]], device[pair[1]]) in ((a, b), (b, a)):
                        noise.add_quantum_error(error, [BELL_LABEL], pair)
        if gate_error:
            # "cx" is what the transpiler turns any other gate into. The Bell pairs'
            # cx isn't affected: Aer looks up a labelled gate by its label only.
            names = sorted(_two_qubit_gate_names(self.circuit) | {"cx"})
            noise.add_all_qubit_quantum_error(two_qubit_error(gate_error), names)
        if readout_error:
            p = readout_error
            noise.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
        return noise

    def _link_fidelities(
        self, bell_fidelity: Union[float, Mapping[Tuple[int, int], float]]
    ) -> Dict[Tuple[int, int], float]:
        """The Bell pair fidelity of every link the circuit uses."""
        used = sorted({tuple(sorted((c.source, c.target)))
                       for c in self.communications if c.kind != "classical"})
        if not isinstance(bell_fidelity, Mapping):
            _check_level("bell_fidelity", bell_fidelity, 0.25, 1)
            return {link: bell_fidelity for link in used}

        given = {tuple(sorted(link)): fidelity for link, fidelity in bell_fidelity.items()}
        for link, fidelity in given.items():
            _check_level(f"bell_fidelity of link {link}", fidelity, 0.25, 1)
        missing = [link for link in used if link not in given]
        if missing:
            raise ValueError(f"No bell_fidelity given for links {missing}, which the circuit uses.")
        return {link: given[link] for link in used}


def _check_level(name: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}.")


def _two_qubit_gate_names(circuit: QuantumCircuit) -> Set[str]:
    """Names of the two-qubit gates in `circuit`, conditional ones included."""
    names = set()
    for item in circuit.data:
        for block in getattr(item.operation, "blocks", ()):
            names |= _two_qubit_gate_names(block)
        if isinstance(item.operation, Gate) and item.operation.num_qubits == 2:
            names.add(item.operation.name)
    return names


def to_distributed_qiskit(
    hdh: HDH,
    partitions: Sequence[Set[str]],
    primitives: Iterable[Union[EdgeRole, str]] = (EdgeRole.TELEDATA, EdgeRole.TELEGATE),
    share_pairs: bool = False,
) -> DistributedCircuit:
    """Build one runnable circuit from a partitioned HDH, inserting the
    communication its cuts need.

    - A qubit assigned to different devices over time is teleported (teledata).
    - A gate whose qubits are on different devices runs on one of them. A remote
      qubit the gate only uses as a control is shared with one Bell pair
      (telegate); any other is teleported there and, if needed, back. The device
      needing fewest Bell pairs is chosen.

    By default every cut is handled on its own, with its own Bell pairs. Each cut
    quantum hyperedge therefore takes at least one Bell pair, and exactly one
    for a qubit changing device between gates or a two-qubit controlled gate
    across two devices. It takes more for a gate with no control (e.g. swap),
    spanning three devices, or during which several qubits change device.

    With `share_pairs`, a control is shared only once for all the gates that use
    it on another device, until the qubit changes: when a gate uses it as more
    than a control, it is measured or it changes device. This never takes more
    Bell pairs, and can take fewer than `hdh.passes.cut.cost` counts.

    Args:
        hdh: An HDH of a circuit, e.g. from `from_qiskit`.
        partitions: Node sets, e.g. from `compute_cut`, or wire sets, e.g. from
            `metis_telegate`.
        primitives: The quantum primitives allowed: ``"teledata"``,
            ``"telegate"`` or both (default).
        share_pairs: Whether gates can share Bell pairs. Only telegate can.

    Raises:
        NotImplementedError: If the HDH isn't a circuit, or uses a gate that
            can't be rebuilt in Qiskit.
        ValueError: If a qubit's node is in no partition, if anything is in
            more than one, or if the allowed primitives can't implement a cut.

    Examples:
        >>> from qiskit import QuantumCircuit
        >>> qc = QuantumCircuit(2)
        >>> _ = qc.h(0); _ = qc.cx(0, 1)
        >>> result = to_distributed_qiskit(from_qiskit(qc), [{"q0"}, {"q1"}])
        >>> result.ebits, result.classical_bits
        (1, 2)
        >>> [(c.kind, c.source, c.target) for c in result.communications]
        [('telegate', 0, 1)]

        Two gates with the same control, with and without sharing:

        >>> qc = QuantumCircuit(3)
        >>> _ = qc.cx(0, 1); _ = qc.cx(0, 2)
        >>> hdh, partitions = from_qiskit(qc), [{"q0"}, {"q1", "q2"}]
        >>> to_distributed_qiskit(hdh, partitions).ebits
        2
        >>> to_distributed_qiskit(hdh, partitions, share_pairs=True).ebits
        1
    """
    allowed = {_coerce(EdgeRole, p, "communication primitive") for p in primitives}
    return _Distributor(hdh, partitions, allowed, share_pairs).run()


def _device_of_each(partitions: Sequence[Set[str]]) -> Dict[str, int]:
    """The device of each node or wire named in `partitions`."""
    part_of: Dict[str, int] = {}
    for device, part in enumerate(partitions):
        for item in sorted(part):
            if item in part_of:
                raise ValueError(
                    f"'{item}' is in partitions {part_of[item]} and {device}. Each node or "
                    f"wire can only be in one."
                )
            part_of[item] = device
    return part_of


def _copyable_qubits(gate: Gate) -> Set[int]:
    """The qubits `gate` only uses as controls (it is diagonal on them), so that
    a remote copy made by `_cat_entangle` can stand in for them."""
    matrix = Operator(gate).data
    basis = np.arange(len(matrix))
    copyable = set()
    for i in range(gate.num_qubits):
        bit = (basis >> i) & 1
        if np.allclose(matrix[bit[:, None] != bit[None, :]], 0):
            copyable.add(i)
    return copyable


class _Distributor:
    """State of one `to_distributed_qiskit` call."""

    def __init__(
        self,
        hdh: HDH,
        partitions: Sequence[Set[str]],
        allowed: Set[str],
        share_pairs: bool = False,
    ):
        self.hdh = hdh
        self.allowed = allowed
        self.share_pairs = share_pairs
        self.part_of = _device_of_each(partitions)
        _check_is_circuit(hdh, "distributed")

        states: Dict[int, List[NodeID]] = {}
        for node in hdh.nodes:
            if hdh.node_types[node] == "q":
                states.setdefault(_parse_qubit(node), []).append(node)

        # One slot per (device, qubit): what a partitioner's capacity counts.
        on_device: List[Set[int]] = [set() for _ in partitions]
        self.node_at: Dict[int, NodeID] = {}  # qubit -> its current state in the HDH
        for q, nodes in sorted(states.items()):
            self.node_at[q] = min(nodes, key=hdh.time_map.__getitem__)
            for node in nodes:
                on_device[self._device(node)].add(q)

        self.qc = QuantumCircuit()
        self.device_of: List[int] = []
        self.slot: Dict[Tuple[int, int], Qubit] = {}
        for d, qubits in enumerate(on_device):
            if qubits:
                register = QuantumRegister(len(qubits), f"qpu{d}")
                self.qc.add_register(register)
                self.device_of += [d] * len(qubits)
                self.slot.update({(d, q): bit for q, bit in zip(sorted(qubits), register)})

        bits = sorted({_parse_cbit(n) for n in hdh.nodes if hdh.node_types[n] == "c"})
        self.clbit: Dict[int, Clbit] = {}
        if bits:
            register = ClassicalRegister(len(bits), "c")
            self.qc.add_register(register)
            self.clbit = dict(zip(bits, register))

        self.at: Dict[int, Tuple[int, Qubit]] = {}  # qubit -> (device, circuit qubit)
        for q, node in self.node_at.items():
            device = self._device(node)
            self.at[q] = (device, self.slot[device, q])

        self.comm: List[List[Qubit]] = [[] for _ in partitions]       # all, per device
        self.free_comm: List[List[Qubit]] = [[] for _ in partitions]  # unused right now
        self.measured: Set[Qubit] = set()  # need a reset before reuse
        self.corrections: List[Clbit] = []
        self.knows_bit: Dict[int, Tuple[int, Set[int]]] = {}  # bit -> (origin, devices)
        self.copies: Dict[Tuple[int, int], Qubit] = {}  # (qubit, device) -> its copy there
        # With `share_pairs`, for each cut gate: where it runs, the operands it uses a
        # copy of, and those whose copy a later gate needs too.
        self.plan: Dict[_Operation, Tuple[int, Set[int], Set[int]]] = {}
        self.communications: List[Communication] = []
        self.edge_roles: Dict[Hyperedge, str] = {}

    def run(self) -> DistributedCircuit:
        operations = _ordered_operations(self.hdh)
        if self.share_pairs:
            self.plan = self._plan_sharing(operations)
        for op in operations:
            if op.name == "measure":
                self._measure(op)
            elif len(op.qubits) == 1:
                self._single_qubit_gate(op)
            else:
                self._multi_qubit_gate(op)

        for d, qubits in enumerate(self.comm):
            if qubits:
                self.qc.add_register(QuantumRegister(name=f"qpu{d}_comm", bits=qubits))
        if self.corrections:
            self.qc.add_register(ClassicalRegister(name="comm", bits=self.corrections))
        return DistributedCircuit(
            circuit=self.qc,
            communications=self.communications,
            device_of=self.device_of,
            num_devices=len(self.comm),
            output_qubits={q: qubit for q, (_, qubit) in self.at.items()},
            edge_roles=self.edge_roles,
        )

    # --- reading the HDH ---

    def _device(self, node: NodeID) -> int:
        """The device `node` is assigned to, itself or through its wire."""
        for item in (node, self.hdh.wire_of[node]):
            if item in self.part_of:
                return self.part_of[item]
        raise ValueError(f"Node '{node}' is in none of the partitions.")

    def _advance(self, q: int, time: int, role: Optional[str] = EdgeRole.TELEDATA.value) -> int:
        """Step qubit `q` to its state at `time` and return that state's device.

        If the step is cut, `role` is recorded for the hyperedge between the two
        states; pass None when that hyperedge also holds other qubits.
        """
        previous, node = self.node_at[q], self.hdh.node_id(f"q{q}", time)
        self.node_at[q] = node
        if role and self._device(previous) != self._device(node):
            self.edge_roles[frozenset({previous, node})] = role
        return self._device(node)

    # --- operations ---

    def _measure(self, op) -> None:
        (q,), (bit,) = op.qubits, op.bits
        device, qubit = self.at[q]
        self.qc.measure(qubit, self.clbit[bit])
        self.measured.add(qubit)
        self.knows_bit[bit] = (device, {device})
        # Node-level partitions place the bit too. Wire-level ones may not, and
        # it then stays where it was measured.
        node, wire = self.hdh.node_id(f"c{bit}", op.bit_times[0]), f"c{bit}"
        if node in self.part_of or wire in self.part_of:
            self._send_bit(bit, self._device(node), op.bit_times[0])

    def _single_qubit_gate(self, op) -> None:
        (q,), (time,) = op.qubits, op.qubit_times
        device = self._advance(q, time)
        self._move(q, device, time)
        self._apply(op, _rebuild_gate(op), [self.at[q][1]], device, time)

    def _multi_qubit_gate(self, op) -> None:
        gate = _rebuild_gate(op)
        # Three stages: reach the gate, the gate itself, leave the gate.
        end = op.qubit_times[0]
        gate_time = end - 1
        for q in op.qubits:
            self._move(q, self._advance(q, end - 2), end - 2)
        before = [self.at[q][0] for q in op.qubits]
        edge = {self.node_at[q] for q in op.qubits}
        after = [self._advance(q, gate_time, role=None) for q in op.qubits]
        edge |= {self.node_at[q] for q in op.qubits}

        if op in self.plan:
            device, shared, needed_later = self.plan[op]
        else:
            (device, shared), needed_later = self._plan(op, gate, before, after), set()
        if len({*before, *after}) > 1:
            role = EdgeRole.TELEGATE if shared else EdgeRole.TELEDATA
            self.edge_roles[frozenset(edge)] = role.value

        operands = []
        for i, q in enumerate(op.qubits):
            if i not in shared:
                self._move(q, device, gate_time)
                operands.append(self.at[q][1])
            else:
                if (q, device) not in self.copies:
                    self.copies[q, device] = self._share(q, device, gate_time)
                operands.append(self.copies[q, device])
        self._apply(op, gate, operands, device, gate_time)
        for i in sorted(shared - needed_later):
            q = op.qubits[i]
            self._unshare(q, self.copies.pop((q, device)), device)

        for q, d in zip(op.qubits, after):
            self._move(q, d, gate_time)
        for q in op.qubits:
            self._move(q, self._advance(q, end), end)

    def _plan(self, op, gate: Gate, before: List[int], after: List[int]) -> Tuple[int, Set[int]]:
        """Choose where to run a gate: ``(device, operands shared by telegate)``.

        `before` and `after` are the devices of each operand around the gate.
        """
        if len({*before, *after}) == 1:
            return before[0], set()
        options = self._options(op, _copyable_qubits(gate), before, after)
        _, device, shared = min(
            options, key=lambda option: (option[0] + len(option[2]), option[1]))
        return device, shared

    def _options(
        self, op, copyable: Set[int], before: List[int], after: List[int]
    ) -> List[Tuple[int, int, Set[int]]]:
        """Each way to run a cut gate: ``(teleportations, device, operands shared by telegate)``."""
        if EdgeRole.TELEGATE.value not in self.allowed:
            copyable = set()
        options = []
        for device in sorted({*before, *after}):
            shared = {i for i in copyable if before[i] == after[i] != device}
            moves = sum(
                (b != device) + (a != device)
                for i, (b, a) in enumerate(zip(before, after)) if i not in shared
            )
            if moves == 0 or EdgeRole.TELEDATA.value in self.allowed:
                options.append((moves, device, shared))
        if not options:
            raise ValueError(
                f"Gate '{op.name}' on qubits {list(op.qubits)} is cut in a way that needs the "
                f"'teledata' primitive, which is not allowed."
            )
        return options

    def _plan_sharing(
        self, operations: Sequence[_Operation]
    ) -> Dict[_Operation, Tuple[int, Set[int], Set[int]]]:
        """Choose where every cut gate runs, so that they can share Bell pairs."""
        device_of = {q: device for q, (device, _) in self.at.items()}
        version = dict.fromkeys(device_of, 0)  # of each qubit, see `Copy`

        def go_to(q: int, time: int) -> int:
            device = self._device(self.hdh.node_id(f"q{q}", time))
            if device != device_of[q]:
                device_of[q] = device
                version[q] += 1
            return device

        cut_gates: List[_Operation] = []
        options: List[List[Option]] = []
        for op in operations:
            if op.name == "measure":
                version[op.qubits[0]] += 1
                continue
            gate = _rebuild_gate(op)
            copyable = _copyable_qubits(gate) if isinstance(gate, Gate) else set()
            end = op.qubit_times[0]
            if len(op.qubits) > 1:
                before = [go_to(q, end - 2) for q in op.qubits]
                versions = [version[q] for q in op.qubits]
                after = [go_to(q, end - 1) for q in op.qubits]
                if len({*before, *after}) > 1:
                    cut_gates.append(op)
                    options.append([
                        Option(device, moves, frozenset(
                            Copy(op.qubits[i], versions[i], before[i], device) for i in shared))
                        for moves, device, shared in self._options(op, copyable, before, after)
                    ])
            for i, q in enumerate(op.qubits):
                go_to(q, end)
                if i not in copyable:
                    version[q] += 1

        plan = {}
        needed_later: Set[Copy] = set()
        for op, option in reversed(list(zip(cut_gates, choose_options(options)))):
            copied = {copy.qubit for copy in option.copies}
            kept = {copy.qubit for copy in option.copies & needed_later}
            plan[op] = (
                option.device,
                {i for i, q in enumerate(op.qubits) if q in copied},
                {i for i, q in enumerate(op.qubits) if q in kept},
            )
            needed_later |= option.copies
        return plan

    def _apply(self, op, gate: Gate, operands: List[Qubit], device: int, time: int) -> None:
        """Run `gate` on `device`, conditionally if `op` is."""
        if not op.conditional:
            self.qc.append(gate, operands)
        else:
            bit = op.bits[0]
            self._send_bit(bit, device, time)
            with self.qc.if_test((self.clbit[bit], 1)):
                self.qc.append(gate, operands)

    # --- communication ---

    def _send_bit(self, bit: int, device: int, time: int) -> None:
        """Make sure `device` knows a measured bit, sending it at most once."""
        if bit not in self.knows_bit:
            return  # never measured, so 0 everywhere
        origin, devices = self.knows_bit[bit]
        if device not in devices:
            devices.add(device)
            self.communications.append(Communication("classical", origin, device, f"c{bit}", time))

    def _move(self, q: int, device: int, time: int) -> None:
        """Teleport qubit `q` to `device`, if it isn't there."""
        source_device, source = self.at[q]
        if source_device == device:
            return
        if EdgeRole.TELEDATA.value not in self.allowed:
            raise ValueError(
                f"Qubit {q} moves from device {source_device} to {device} at timestep {time}, "
                f"which needs the 'teledata' primitive. Allow it, or use a partition that keeps "
                f"each qubit on one device (e.g. from metis_telegate)."
            )
        # The state lands in the qubit's own slot, or in a communication qubit
        # when it only visits this device to take part in a gate.
        target = self.slot.get((device, q))
        target = self._ready(target) if target is not None else self._take_comm(device)
        bell = self._take_comm(source_device)
        _bell_pair(self.qc, bell, target)
        _teleport(self.qc, source, bell, target, [self._new_clbit(), self._new_clbit()])
        self._discard(bell, source_device)
        self._discard(source, source_device)
        self.at[q] = (device, target)
        self._log(EdgeRole.TELEDATA, source_device, device, q, time)

    def _share(self, q: int, device: int, time: int) -> Qubit:
        """Give `device` a copy of control qubit `q`, until `_unshare`."""
        source_device, source = self.at[q]
        bell, copy = self._take_comm(source_device), self._take_comm(device)
        _bell_pair(self.qc, bell, copy)
        _cat_entangle(self.qc, source, bell, copy, self._new_clbit())
        self._discard(bell, source_device)
        self._log(EdgeRole.TELEGATE, source_device, device, q, time)
        return copy

    def _unshare(self, q: int, copy: Qubit, device: int) -> None:
        _cat_disentangle(self.qc, self.at[q][1], copy, self._new_clbit())
        self._discard(copy, device)

    def _log(self, role: EdgeRole, source: int, target: int, q: int, time: int) -> None:
        self.communications.append(Communication(role.value, source, target, f"q{q}", time))

    # --- circuit resources ---

    def _take_comm(self, device: int) -> Qubit:
        """A communication qubit of `device` in state 0, reused when possible."""
        if self.free_comm[device]:
            return self._ready(self.free_comm[device].pop(0))
        qubit = Qubit()
        self.qc.add_bits([qubit])
        self.device_of.append(device)
        self.comm[device].append(qubit)
        return qubit

    def _ready(self, qubit: Qubit) -> Qubit:
        """Reset `qubit` if it was measured since its last use."""
        if qubit in self.measured:
            self.qc.reset(qubit)
            self.measured.discard(qubit)
        return qubit

    def _discard(self, qubit: Qubit, device: int) -> None:
        """Mark a measured qubit as free for reuse."""
        self.measured.add(qubit)
        if qubit in self.comm[device]:
            self.free_comm[device].append(qubit)

    def _new_clbit(self) -> Clbit:
        # One per correction: an HDH can't order two values written to one bit.
        bit = Clbit()
        self.qc.add_bits([bit])
        self.corrections.append(bit)
        return bit
