"""Lowers compiled Hamiltonian blocks to measurement-based (MBQC) patterns.

`emit_mbqc_trotter_step` turns one Trotter step of a plan into N/E/M/C commands: prepare a
qubit in |+>, entangle two with CZ, measure one, and correct others depending on the outcome.
The result also comes as an `hdh.models.mbqc.MBQC` pattern, so `build_hdh()` and
`hdh.passes.cut.cost` count its links between QPUs.

Four building blocks make up every pattern. Each gives the same state for all measurement
outcomes, thanks to its correction (written for outcome 1):

  1. Rotation exp(-i*theta * Z...Z): CZ a new qubit to each wire and measure it in the YZ plane
     at angle 2*theta. Correction: Z on those wires.
  2. J(alpha) = H * diag(1, e^{i*alpha}): CZ a new qubit to the wire and measure the old one in
     the XY plane at angle -alpha. The state moves to the new qubit. Correction: X on it.
     Every single-qubit Clifford is a product of these.
  3. Opening a link: qubit `a` collects the parity of some wires on one QPU, one CZ joins it to
     qubit `b` on another QPU, and `a` is measured in X. Then `b` holds a copy of the parity.
     Correction: X on `b`. This is the only step that uses a CZ between QPUs.
  4. Closing a link: measure `b` in X. Correction: Z on the wires it was copied from.

Counting CZs between QPUs follows Quantum Hamlets (arXiv:2603.06387).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from hdh.models.mbqc import MBQC
from hdh.hdh import HDH

from .dyadic import Dyadic
from .pauli import CliffordGate, PauliString
from .distributed import Partition
from .compiler import CompiledBlock, CompiledPlan
from .emitter import _cat_burst_anchor
from .hybrid import HybridAllocation
from .symplectic import _diagonal_cat_bursts, synthesize_diagonalizing_clifford


@dataclass(frozen=True)
class MBQCCommand:
    """One command of a pattern.

    Attributes:
        kind: ``"N"`` prepares ``wires[0]`` in |+>, ``"E"`` applies CZ to two wires, ``"M"``
            measures ``wires[0]`` and discards it, and ``"C"`` applies ``pauli`` to every wire
            if the measurement ``outcome`` was 1.
        wires: The qubits it acts on.
        outcome: Label of the measurement result (``"M"`` writes it, ``"C"`` reads it).
        plane: ``"XY"`` or ``"YZ"``, for ``"M"``.
        angle: Direction of outcome 0 on the Bloch sphere, for ``"M"``. It points along
            cos(angle) X + sin(angle) Y in the XY plane, and cos(angle) Z + sin(angle) Y in
            the YZ plane.
        pauli: ``"X"`` or ``"Z"``, for ``"C"``.
    """

    kind: str
    wires: Tuple[str, ...]
    outcome: str = ""
    plane: str = ""
    angle: float = 0.0
    pauli: str = ""


@dataclass
class EmittedMBQCPattern:
    """A measurement pattern for one Trotter step, with counts of what it uses.

    Attributes:
        mbqc: The pattern as an `MBQC` model, for `build_hdh()`. It records which qubits each
            command uses, but not angles or corrections.
        commands: The full pattern, ready to run. The state it acts on starts on `input_wires`.
        input_wires: Wire of each qubit at the start.
        output_wires: Wire of each qubit at the end. Measurements move qubits to new wires.
        wire_qpu_map: The QPU that holds each wire.
    """

    mbqc: MBQC
    wire_qpu_map: Dict[str, int]
    n_data_qubits: int
    n_ancilla_qubits: int
    local_cz_edges: int
    cross_qpu_cz_edges: int
    measurements: int
    classical_corrections: int
    cut_blocks_omitted: int
    commands: List[MBQCCommand] = field(default_factory=list)
    input_wires: Tuple[str, ...] = ()
    output_wires: Tuple[str, ...] = ()

    def simulate(
        self, initial_state: Optional[np.ndarray] = None, seed: Optional[int] = None
    ) -> np.ndarray:
        """Run the pattern on a statevector, with random measurement outcomes.

        The outcomes don't change the result, apart from a global phase.

        Args:
            initial_state: The 2**n amplitudes to start from, with qubit 0 as the most
                significant bit. Defaults to |0...0>.
            seed: Makes the measurement outcomes reproducible.

        Returns:
            The final state, in the same qubit order.
        """
        rng = np.random.default_rng(seed)
        return self._run(initial_state, lambda p_one: int(rng.random() < p_one))

    def _run(
        self, initial_state: Optional[np.ndarray], choose: Callable[[float], int]
    ) -> np.ndarray:
        """Run the pattern; `choose` picks each outcome, given the probability of a 1."""
        n = self.n_data_qubits
        if initial_state is None:
            state = np.zeros(1 << n, dtype=complex)
            state[0] = 1.0
        else:
            state = np.array(initial_state, dtype=complex)
            if state.shape != (1 << n,):
                raise ValueError(f"The initial state must have {1 << n} amplitudes")
        state = state.reshape((2,) * n)
        live = list(self.input_wires)  # the wire on each axis of `state`
        results: Dict[str, int] = {}

        def ones(*wires: str) -> Tuple[object, ...]:
            return tuple(1 if w in wires else slice(None) for w in live)

        for command in self.commands:
            wires = command.wires
            if command.kind == "N":
                state = np.multiply.outer(state, np.full(2, math.sqrt(0.5)))
                live.append(wires[0])
            elif command.kind == "E":
                state[ones(*wires)] *= -1
            elif command.kind == "M":
                axis = live.index(wires[0])
                branches = [
                    np.tensordot(state, vector.conj(), axes=([axis], [0]))
                    for vector in _measurement_basis(command.plane, command.angle)
                ]
                weights = [float(np.sum(np.abs(b) ** 2)) for b in branches]
                result = choose(weights[1] / sum(weights))
                state = branches[result] / math.sqrt(weights[result])
                live.pop(axis)
                results[command.outcome] = result
            elif results[command.outcome]:
                for w in wires:
                    if command.pauli == "X":
                        state = np.flip(state, axis=live.index(w)).copy()
                    else:
                        state[ones(w)] *= -1
        return state.transpose([live.index(w) for w in self.output_wires]).reshape(-1)


def _measurement_basis(plane: str, angle: float) -> Tuple[np.ndarray, np.ndarray]:
    """The states for outcomes 0 and 1 (see `MBQCCommand.angle`)."""
    if plane == "XY":
        phase = np.exp(1j * angle)
        return np.array([1, phase]) / math.sqrt(2), np.array([1, -phase]) / math.sqrt(2)
    cos, sin = math.cos(angle / 2), math.sin(angle / 2)
    return np.array([cos, 1j * sin]), np.array([1j * sin, cos])


class _PatternBuilder:
    """Records commands, keeping track of the wire each data qubit is on."""

    def __init__(self, part: Partition, n_qubits: int) -> None:
        self.part = part
        self.mbqc = MBQC()
        self.commands: List[MBQCCommand] = []
        self.data = [f"q{q}" for q in range(n_qubits)]
        self.wire_qpu = {w: part.assignment[q] for q, w in enumerate(self.data)}
        for w in self.data:
            self.mbqc.add_operation("N", [], w)
        self.stats = {"ancillas": 0, "local_cz": 0, "cross_cz": 0, "meas": 0, "corr": 0}

    # --- The four commands ---

    def prepare(self, name: str, qpu: int) -> str:
        wire = f"{name}_{self.stats['ancillas']}"
        self.stats["ancillas"] += 1
        self.wire_qpu[wire] = qpu
        self.mbqc.add_operation("N", [], wire)
        self.commands.append(MBQCCommand("N", (wire,)))
        return wire

    def entangle(self, a: str, b: str) -> None:
        self.mbqc.add_operation("E", [a, b], b)
        self.commands.append(MBQCCommand("E", (a, b)))
        same_qpu = self.wire_qpu[a] == self.wire_qpu[b]
        self.stats["local_cz" if same_qpu else "cross_cz"] += 1

    def measure(
        self, wire: str, plane: str, angle: float, pauli: str, targets: Sequence[str]
    ) -> None:
        """Measure `wire`, then apply `pauli` to `targets` if the outcome is 1."""
        outcome = f"m_{wire}"
        self.mbqc.add_operation("M", [wire], outcome)
        self.mbqc.add_operation("C", [outcome], f"corr_{outcome}")
        self.commands.append(MBQCCommand("M", (wire,), outcome, plane, angle))
        self.commands.append(MBQCCommand("C", tuple(targets), outcome, pauli=pauli))
        self.stats["meas"] += 1
        self.stats["corr"] += 1

    # --- The four building blocks ---

    def rotate(self, wires: Sequence[str], theta: float) -> None:
        """Apply exp(-i*theta * Z...Z) to wires on one QPU."""
        ancilla = self.prepare("anc", self.wire_qpu[wires[0]])
        for w in wires:
            self.entangle(w, ancilla)
        self.measure(ancilla, "YZ", 2 * theta, "Z", wires)

    def j(self, q: int, alpha: float = 0.0) -> None:
        """Apply H * diag(1, e^{i*alpha}) to data qubit `q`."""
        old, new = self.data[q], self.prepare(f"q{q}", self.part.assignment[q])
        self.entangle(old, new)
        self.measure(old, "XY", -alpha, "X", [new])
        self.data[q] = new

    def open_link(self, qubits: Sequence[int], qpu: int) -> str:
        """Copy the parity of `qubits` to a new qubit on `qpu`, using one CZ between QPUs."""
        near = self.prepare("linkA", self.part.assignment[qubits[0]])
        for q in qubits:
            self.entangle(self.data[q], near)
        far = self.prepare("linkB", qpu)
        self.entangle(near, far)
        self.measure(near, "XY", 0.0, "X", [far])
        return far

    def close_link(self, far: str, qubits: Sequence[int]) -> None:
        self.measure(far, "XY", 0.0, "Z", [self.data[q] for q in qubits])

    # --- Gates and blocks made from them ---

    def to_z(self, qubits: Sequence[int], p: PauliString) -> None:
        """Turn each qubit so that its Pauli in `p` becomes Z."""
        for q in qubits:
            if p.paulis[q] == "X":
                self.j(q)
            elif p.paulis[q] == "Y":
                self.j(q, -math.pi / 2)

    def from_z(self, qubits: Sequence[int], p: PauliString) -> None:
        """Undo `to_z`. J(-pi/2) maps Y to Z, Z to X and X to Y, so two more complete the cycle."""
        for q in qubits:
            if p.paulis[q] == "X":
                self.j(q)
            elif p.paulis[q] == "Y":
                self.j(q, -math.pi / 2)
                self.j(q, -math.pi / 2)

    def clifford(self, gate: CliffordGate) -> None:
        if gate.kind == "H":
            self.j(gate.qubits[0])
        elif gate.kind in ("S", "SDG"):
            self.j(gate.qubits[0], math.pi / 2 if gate.kind == "S" else -math.pi / 2)
            self.j(gate.qubits[0])
        elif gate.kind == "CX":
            control, target = gate.qubits
            qpu = self.part.assignment[target]
            self.j(target)
            if self.part.assignment[control] == qpu:
                self.entangle(self.data[control], self.data[target])
            else:
                copy = self.open_link([control], qpu)
                self.entangle(copy, self.data[target])
                self.close_link(copy, [control])
            self.j(target)
        else:
            raise ValueError(f"Unsupported CliffordGate kind: {gate.kind}")

    def pauli_rotation(self, p: PauliString, theta: float) -> None:
        """Apply exp(-i*theta * P), with one link from each QPU to the last one."""
        support = list(p.support())
        if not support:
            return
        self.to_z(support, p)
        *others, hub = self.part.spanned_qpus(p)
        on = {qpu: [q for q in support if self.part.assignment[q] == qpu] for qpu in (*others, hub)}
        copies = [self.open_link(on[qpu], hub) for qpu in others]
        self.rotate(copies + [self.data[q] for q in on[hub]], theta)
        for qpu, copy in zip(others, copies):
            self.close_link(copy, on[qpu])
        self.from_z(support, p)

    def cat_burst(self, terms: Sequence[Tuple[Dyadic, PauliString]], scale: float) -> None:
        """Apply rotations that act identically on one QPU, sharing one link."""
        anchors, remote = _cat_burst_anchor(terms, self.part)
        self.to_z(anchors, terms[0][1])
        copy = self.open_link(anchors, remote)
        for c, p in reversed(terms):
            if c.is_zero():
                continue
            qubits = [q for q in p.support() if self.part.assignment[q] == remote]
            self.to_z(qubits, p)
            self.rotate([copy] + [self.data[q] for q in qubits], _theta(c, scale))
            self.from_z(qubits, p)
        self.close_link(copy, anchors)
        self.from_z(anchors, terms[0][1])

    def commuting_clique(self, terms: Sequence[Tuple[Dyadic, PauliString]], scale: float) -> None:
        """Apply commuting rotations by turning them all into Z rotations first."""
        diagonal = synthesize_diagonalizing_clifford(terms, self.part)
        for gate in reversed(diagonal.u_circuit):
            self.clifford(gate.dagger())
        bursts, rest = _diagonal_cat_bursts(diagonal.diag_terms, self.part)
        for idxs in bursts:
            self.cat_burst([diagonal.diag_terms[i] for i in idxs], scale)
        local = [i for i, (_, p) in enumerate(diagonal.diag_terms) if self.part.is_local_pauli(p)]
        for i in local + rest:
            c, p = diagonal.diag_terms[i]
            if not c.is_zero():
                self.pauli_rotation(p, _theta(c, scale))
        for gate in diagonal.u_circuit:
            self.clifford(gate)

    def bell_merged(self, terms: Sequence[Tuple[Dyadic, PauliString]], scale: float) -> None:
        """Apply XX, YY and ZZ rotations on one pair of qubits.

        In the basis used here XX acts as Z on the first qubit, YY as Z on the second and ZZ as
        -ZZ, so only ZZ still needs a link. The general method would also need one for YY.
        """
        a, b = terms[0][1].support()
        for q in (a, b):  # H S H
            self.j(q)
            self.j(q, math.pi / 2)
        self.clifford(CliffordGate("CX", (a, b)))
        self.j(a)
        for c, p in terms:
            on, sign = {"X": ((a,), 1), "Y": ((b,), 1), "Z": ((a, b), -1)}[p.paulis[a]]
            if not c.is_zero():
                image = "".join("Z" if q in on else "I" for q in range(len(self.data)))
                self.pauli_rotation(PauliString(image), sign * _theta(c, scale))
        self.j(a)
        self.clifford(CliffordGate("CX", (a, b)))
        for q in (a, b):  # the inverse of H S H
            self.j(q)
            self.j(q, -math.pi / 2)

    def block(self, block: CompiledBlock, scale: float) -> None:
        if block.kind == "cat_burst":
            self.cat_burst(block.terms, scale)
        elif block.kind == "bell_merged":
            self.bell_merged(block.terms, scale)
        elif block.kind == "symplectic_clique":
            self.commuting_clique(block.terms, scale)
        else:
            for c, p in reversed(block.terms):
                if not c.is_zero():
                    self.pauli_rotation(p, _theta(c, scale))


def _theta(c: Dyadic, scale: float) -> float:
    """Angle of the rotation exp(-2*pi*i * c*scale * P), written as exp(-i*theta * P)."""
    return 2.0 * math.pi * c.to_float() * scale


def emit_mbqc_trotter_step(
    plan: CompiledPlan,
    level: int = 0,
    allocation: Optional[HybridAllocation] = None,
) -> EmittedMBQCPattern:
    """Turn one Trotter step of a plan into a measurement-based (MBQC) pattern.

    `commands` on the result is the full pattern, with measurement angles and corrections, and
    `simulate` runs it. `mbqc` is the same pattern as an `MBQC` model, for partitioning and
    counting cuts. The pattern uses one CZ between QPUs for every Bell pair in the plan.

    Args:
        plan: The compiled plan.
        level: Use one of 2**level Trotter steps.
        allocation: Leave out the blocks this allocation cuts, so the pattern alone doesn't
            implement the full step.

    Examples:
        >>> from hdh.hamilton import HamiltonProc, compile_hamilton_dqc
        >>> proc = HamiltonProc.from_pauli_list([("XX", 0.1), ("ZI", 0.2)])
        >>> plan = compile_hamilton_dqc(proc, capacities=(1, 1))
        >>> pattern = emit_mbqc_trotter_step(plan)
        >>> pattern.cross_qpu_cz_edges == plan.cat_ebits_per_step == 1
        True
        >>> exact = plan.scheduled_proc.trotter_step_unitary(0)[:, 0]
        >>> bool(abs(abs(exact.conj() @ pattern.simulate(seed=1)) - 1) < 1e-12)
        True
    """
    n_q = plan.scheduled_proc.n_qubits
    scale = 1.0 / float(1 << level)
    cut_set = set(allocation.cut_block_indices) if allocation is not None else set()

    builder = _PatternBuilder(plan.partition, n_q)
    inputs = tuple(builder.data)
    # The last block acts first, as in HamiltonProc.trotter_step_unitary.
    for b_idx in range(len(plan.blocks) - 1, -1, -1):
        if b_idx not in cut_set:
            builder.block(plan.blocks[b_idx], scale)

    return EmittedMBQCPattern(
        mbqc=builder.mbqc,
        wire_qpu_map=builder.wire_qpu,
        n_data_qubits=n_q,
        n_ancilla_qubits=builder.stats["ancillas"],
        local_cz_edges=builder.stats["local_cz"],
        cross_qpu_cz_edges=builder.stats["cross_cz"],
        measurements=builder.stats["meas"],
        classical_corrections=builder.stats["corr"],
        cut_blocks_omitted=len(cut_set),
        commands=builder.commands,
        input_wires=inputs,
        output_wires=tuple(builder.data),
    )


def verify_emitted_mbqc_trotter_step(
    plan: CompiledPlan, level: int = 0, runs: int = 4
) -> Dict[str, float]:
    """Run the emitted pattern on a random state and compare it with the exact Trotter step.

    Each run has its own random measurement outcomes. The errors are the worst over all runs,
    up to a global phase.
    """
    pattern = emit_mbqc_trotter_step(plan, level=level)
    rng = np.random.default_rng(2026)
    dim = 1 << pattern.n_data_qubits
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    expected = plan.scheduled_proc.trotter_step_unitary(level) @ psi

    worst_error, worst_fidelity = 0.0, 1.0
    for seed in range(runs):
        out = pattern.simulate(psi, seed=seed)
        overlap = np.vdot(expected, out)
        phase = overlap / max(abs(overlap), 1e-15)
        worst_error = max(worst_error, float(np.linalg.norm(out - phase * expected)))
        worst_fidelity = min(worst_fidelity, float(abs(overlap) ** 2))
    return {
        "state_l2_error": worst_error,
        "state_fidelity": worst_fidelity,
        "cross_qpu_cz_edges": pattern.cross_qpu_cz_edges,
        "predicted_cat_ebits": plan.cat_ebits_per_step,
    }


def mbqc_wire_partitions_for_hdh(hdh_graph: HDH, emitted: EmittedMBQCPattern, n_qpus: int) -> List[set]:
    """Map every quantum node in `emitted.mbqc.build_hdh()` to its QPU partition set
    so `hdh.passes.cut.cost` directly counts the exact cross-QPU graph-state CZ edges!
    """
    bins: List[set] = [set() for _ in range(n_qpus)]
    for node in hdh_graph.nodes:
        w = hdh_graph.wire_of.get(node, "")
        if w in emitted.wire_qpu_map:
            bins[emitted.wire_qpu_map[w]].add(node)
    return bins


def verify_mbqc_cat_burst_statevector(
    thetas: Sequence[float],
) -> Dict[str, float]:
    """Exact statevector verification of the pure MBQC graph-state Cat-burst identity:
      |psi>_{q0, q1, q2} -> exp(-i * theta_0 Z_0 Z_1) * exp(-i * theta_1 Z_0 Z_2) |psi>
    implemented with ZERO CNOTs — ONLY |+> prep, graph-state CZ edges (STRICTLY 1 cross-QPU
    CZ between QPU A={q0, hA} and QPU B={q1, q2, hB, a0, a1}), X/YZ measurements, and
    classical Pauli-Z byproduct corrections across ALL measurement outcome branches!
    """
    assert len(thetas) == 2
    rng = np.random.default_rng(2026)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)

    # Exact target state on 3 data qubits (q0 on QPU A; q1, q2 on QPU B):
    # U_target = diag(exp(-i*(theta0 * z0*z1 + theta1 * z0*z2)))
    idx3 = np.arange(8)
    z0 = np.where((idx3 >> 2) & 1, -1.0, 1.0)
    z1 = np.where((idx3 >> 1) & 1, -1.0, 1.0)
    z2 = np.where(idx3 & 1, -1.0, 1.0)
    psi_ref = np.exp(-1j * (thetas[0] * z0 * z1 + thetas[1] * z0 * z2)) * psi

    # Simulate ALL 2^4 = 16 measurement outcome branches (sA, s0, s1, sB) explicitly!
    # Qubit order in 5-qubit state during open: (q0, q1, q2, hA, hB)
    # 1. Start: |psi>_{0,1,2} tensor |+>_hA tensor |+>_hB
    plus = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    st = np.kron(np.kron(psi, plus), plus)  # dim 32
    idx5 = np.arange(32)
    b_q0 = (idx5 >> 4) & 1
    b_hA = (idx5 >> 1) & 1
    b_hB = idx5 & 1
    # Apply local CZ(q0, hA) and SINGLE cross-QPU edge CZ(hA, hB)!
    st *= np.where((b_q0 & b_hA) == 1, -1.0, 1.0)
    st *= np.where((b_hA & b_hB) == 1, -1.0, 1.0)

    max_err = 0.0
    total_prob = 0.0
    st_r = st.reshape((8, 2, 2))  # (data3, hA, hB)

    for sA in (0, 1):
        # Project hA onto |+> (sA=0) or |-> (sA=1)
        bra_hA = np.array([1.0, 1.0 if sA == 0 else -1.0], dtype=complex) / math.sqrt(2.0)
        # Contract axis 1 (hA) -> shape (8, 2) = (data3, hB)
        st4 = np.tensordot(st_r, bra_hA.conj(), axes=([1], [0]))  # (8, 2)

        # Now on QPU B, attach ancilla a0 (local CZ to hB and q1), measure a0 in YZ((-1)^sA * theta0),
        # and ancilla a1 (local CZ to hB and q2), measure a1 in YZ((-1)^sA * theta1)!
        sign_sA = 1.0 if sA == 0 else -1.0
        for s0 in (0, 1):
            # Attach a0 in |+>, apply CZ(hB, a0) and CZ(q1, a0), project onto |psi_{s0}(alpha0)>
            alpha0 = sign_sA * thetas[0]
            bra0 = (
                np.array([math.cos(alpha0), -1j * math.sin(alpha0)], dtype=complex)
                if s0 == 0
                else np.array([-1j * math.sin(alpha0), math.cos(alpha0)], dtype=complex)
            )
            # Expand (8, 2) -> (8, 2, 2) for a0
            st5 = np.einsum("dh,a->dha", st4, plus)
            # CZ(q1, a0) and CZ(hB, a0)
            q1_bit = ((idx3 >> 1) & 1)[:, None]
            hB_bit = np.array([0, 1])[None, :]
            parity0 = (q1_bit ^ hB_bit)  # 0 or 1
            st5[:, :, 1] *= np.where(parity0 == 1, -1.0, 1.0)
            st4_after0 = np.einsum("dha,a->dh", st5, bra0)
            # Classical byproduct for s0 == 1: Z_{q1} Z_{hB} (100% local on QPU B!)
            if s0 == 1:
                st4_after0 *= np.where(parity0 == 1, -1.0, 1.0)

            for s1 in (0, 1):
                alpha1 = sign_sA * thetas[1]
                bra1 = (
                    np.array([math.cos(alpha1), -1j * math.sin(alpha1)], dtype=complex)
                    if s1 == 0
                    else np.array([-1j * math.sin(alpha1), math.cos(alpha1)], dtype=complex)
                )
                st5_1 = np.einsum("dh,a->dha", st4_after0, plus)
                q2_bit = (idx3 & 1)[:, None]
                parity1 = (q2_bit ^ hB_bit)
                st5_1[:, :, 1] *= np.where(parity1 == 1, -1.0, 1.0)
                st4_after1 = np.einsum("dha,a->dh", st5_1, bra1)
                if s1 == 1:
                    st4_after1 *= np.where(parity1 == 1, -1.0, 1.0)

                # Close: measure hB in X basis (outcome sB), apply classical Z byproduct on q0 if sB == 1!
                for sB in (0, 1):
                    bra_hB = np.array([1.0, 1.0 if sB == 0 else -1.0], dtype=complex) / math.sqrt(2.0)
                    psi_out = st4_after1 @ bra_hB.conj()
                    if sB == 1:
                        psi_out = psi_out * z0  # Z_{q0} byproduct correction!
                    prob = float(np.sum(np.abs(psi_out) ** 2))
                    total_prob += prob
                    psi_norm = psi_out / math.sqrt(prob)
                    ov = np.vdot(psi_ref, psi_norm)
                    ph = ov / max(abs(ov), 1e-15)
                    err = float(np.linalg.norm(psi_norm - ph * psi_ref))
                    max_err = max(max_err, err)

    return {
        "n_branches_verified": 16,
        "total_probability": total_prob,
        "max_branch_l2_error": max_err,
        "cross_qpu_cz_edges": 1,
    }
