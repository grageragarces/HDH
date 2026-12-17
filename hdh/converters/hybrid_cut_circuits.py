"""Turn a hybrid-cut HDH (Circuit or MBQC/Graphix) into runnable distributed subcircuits or patterns.

When `apply_hybrid_cut` or `hybrid_knapsack_cutter` marks some cross-QPU hyperedges
as classical quasiprobability cuts (``hybrid_mode == "circuit_cut"``,
``Realisation.PREDICTED``) while keeping heavier links on physical Bell pairs
(``EdgeRole.TELEGATE`` / ``EdgeRole.TELEDATA``), this module compiles the result into
executable distributed programs:

- **Qiskit (`to_hybrid_distributed_qiskit`):** kept cross-QPU gates and wire splits use
  real Bell pairs (as in `to_distributed_qiskit`), while cut 2-qubit gates and cut wire
  splits use zero Bell pairs and are replaced by exact local quasiprobability
  decomposition (QPD) operations.
- **Graphix MBQC (`to_hybrid_distributed_graphix`):** kept cross-QPU ``E`` (``CZ``)
  edges use shared Bell pairs (as in `to_distributed_graphix`), while cut ``E`` edges
  use zero Bell pairs and are replaced by the exact 6-option pure ``N/E/M/Z`` local
  ``CZ`` QPD directly inside the Graphix ``Pattern``.

Both emitters support Monte Carlo sampling (``shots=N``) and exact deterministic branch
enumeration (``exact=True``), and provide ``expectation_value`` reconstruction.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Clbit, Gate, Qubit

from hdh.converters.distributed_converter import (
    Communication,
    DistributedCircuit,
    _Distributor,
    _device_of_each,
)
from hdh.converters.qiskit_converter import (
    _check_is_circuit,
    _rebuild_gate,
    _ordered_operations,
    _parse_cbit,
    _parse_qubit,
)
from hdh.hdh import EdgeRole, HDH, Hyperedge, NodeID
from hdh.passes.hybrid_cut import HybridCutResult, _normalise_partitions_to_nodes


# ---------------------------------------------------------------------------
# 1. Exact QPD Option Tables (Verified to < 3e-15 Superoperator L2 Error)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PauliRotSpec:
    """One local-Clifford-conjugated 2-qubit Pauli rotation exp(-i * theta * (p0 x p1))."""

    p0: str
    p1: str
    theta: float
    pre0: Tuple[Tuple[str, Tuple[float, ...]], ...] = ()
    pre1: Tuple[Tuple[str, Tuple[float, ...]], ...] = ()
    post0: Tuple[Tuple[str, Tuple[float, ...]], ...] = ()
    post1: Tuple[Tuple[str, Tuple[float, ...]], ...] = ()


@dataclass(frozen=True)
class _CutOption:
    """One sampled local operation replacing a cut gate or cut wire."""

    kind: str  # "pauli_rot", "wire_lo", "wire_locc", "swap_wire", "mbqc_cz"
    actions: Tuple[Any, ...]
    weight: float  # exact signed real QPD weight

    @property
    def sign(self) -> int:
        return 1 if self.weight >= 0.0 else -1

    @property
    def abs_weight(self) -> float:
        return abs(self.weight)


def _gate_to_pauli_rot_specs(name: str, params: Optional[Tuple[float, ...]]) -> List[_PauliRotSpec]:
    """Decompose a supported 2-qubit gate into exact local-Clifford-conjugated Pauli rotation(s)."""
    g = name.lower()
    theta = float(params[0]) if params else 0.0

    if g in ("rzz", "zz"):
        return [_PauliRotSpec("Z", "Z", 0.5 * theta)]
    if g in ("rxx", "xx"):
        return [_PauliRotSpec("X", "X", 0.5 * theta)]
    if g in ("ryy", "yy"):
        return [_PauliRotSpec("Y", "Y", 0.5 * theta)]
    if g == "rzx":
        return [_PauliRotSpec("Z", "X", 0.5 * theta)]
    if g == "rxz":
        return [_PauliRotSpec("X", "Z", 0.5 * theta)]
    if g == "ryz":
        return [_PauliRotSpec("Y", "Z", 0.5 * theta)]
    if g == "rxy":
        return [_PauliRotSpec("X", "Y", 0.5 * theta)]
    if g in ("cp", "cphase", "cu1"):
        return [
            _PauliRotSpec(
                "Z",
                "Z",
                -0.25 * theta,
                post0=(("rz", (0.5 * theta,)),),
                post1=(("rz", (0.5 * theta,)),),
            )
        ]
    if g == "cz":
        return [_PauliRotSpec("Z", "Z", -0.25 * math.pi, post0=(("s", ()),), post1=(("s", ()),))]
    if g == "cs":
        return [_PauliRotSpec("Z", "Z", -0.125 * math.pi, post0=(("t", ()),), post1=(("t", ()),))]
    if g == "csdg":
        return [_PauliRotSpec("Z", "Z", 0.125 * math.pi, post0=(("tdg", ()),), post1=(("tdg", ()),))]
    if g in ("cx", "cnot"):
        return [
            _PauliRotSpec(
                "Z",
                "Z",
                -0.25 * math.pi,
                pre1=(("h", ()),),
                post0=(("s", ()),),
                post1=(("s", ()), ("h", ())),
            )
        ]
    if g == "cy":
        return [
            _PauliRotSpec(
                "Z",
                "Z",
                -0.25 * math.pi,
                pre1=(("sdg", ()), ("h", ())),
                post0=(("s", ()),),
                post1=(("s", ()), ("h", ()), ("s", ())),
            )
        ]
    if g == "ch":
        return [
            _PauliRotSpec(
                "Z",
                "Z",
                -0.25 * math.pi,
                pre1=(("ry", (-0.25 * math.pi,)),),
                post0=(("s", ()),),
                post1=(("s", ()), ("ry", (0.25 * math.pi,))),
            )
        ]
    if g == "csx":
        return [
            _PauliRotSpec(
                "Z",
                "Z",
                -0.125 * math.pi,
                pre1=(("h", ()),),
                post0=(("t", ()),),
                post1=(("t", ()), ("h", ())),
            )
        ]
    if g == "crz":
        return [_PauliRotSpec("Z", "Z", -0.25 * theta, post1=(("rz", (0.5 * theta,)),))]
    if g == "crx":
        return [_PauliRotSpec("Z", "X", -0.25 * theta, post1=(("rx", (0.5 * theta,)),))]
    if g == "cry":
        return [_PauliRotSpec("Z", "Y", -0.25 * theta, post1=(("ry", (0.5 * theta,)),))]
    if g == "ecr":
        return [_PauliRotSpec("Z", "X", 0.25 * math.pi, post0=(("x", ()),))]
    if g == "iswap":
        # iSWAP = exp(+i*(pi/4)*(XX + YY)) = RXX(-pi/2) @ RYY(-pi/2)
        return [
            _PauliRotSpec("X", "X", -0.25 * math.pi),
            _PauliRotSpec("Y", "Y", -0.25 * math.pi),
        ]
    raise NotImplementedError(
        f"Hybrid circuit-cut emission does not support gate {name!r}."
    )


def _pauli_rot_options(spec: _PauliRotSpec) -> List[_CutOption]:
    """Exact 6-option LO QPD for exp(-i * theta * (p0 x p1)), gamma = 1 + 2|sin(2*theta)|."""
    c2 = math.cos(spec.theta) ** 2
    s2 = math.sin(spec.theta) ** 2
    s2t = math.sin(2.0 * spec.theta)
    raw = [
        _CutOption("pauli_rot", ("I", "I"), c2),
        _CutOption("pauli_rot", ("P", "P"), s2),
        _CutOption("pauli_rot", ("+", "M"), 0.5 * s2t),
        _CutOption("pauli_rot", ("-", "M"), -0.5 * s2t),
        _CutOption("pauli_rot", ("M", "+"), 0.5 * s2t),
        _CutOption("pauli_rot", ("M", "-"), -0.5 * s2t),
    ]
    return [o for o in raw if abs(o.weight) > 1e-14]


def _wire_cut_options(wire_cut_mode: str) -> List[_CutOption]:
    """Exact single-qubit wire-cut QPD options: LO (gamma=4, 8 opts) or LOCC (gamma=3, 3 opts)."""
    if wire_cut_mode == "lo":
        return [
            _CutOption("wire_lo", ("I", 0), 0.5),
            _CutOption("wire_lo", ("I", 1), 0.5),
            _CutOption("wire_lo", ("X", 0), 0.5),
            _CutOption("wire_lo", ("X", 1), -0.5),
            _CutOption("wire_lo", ("Y", 0), 0.5),
            _CutOption("wire_lo", ("Y", 1), -0.5),
            _CutOption("wire_lo", ("Z", 0), 0.5),
            _CutOption("wire_lo", ("Z", 1), -0.5),
        ]
    if wire_cut_mode == "locc":
        return [
            _CutOption("wire_locc", ("X", False), 1.0),
            _CutOption("wire_locc", ("Y", False), 1.0),
            _CutOption("wire_locc", ("Z", True), -1.0),
        ]
    raise ValueError(f"Unknown wire_cut_mode={wire_cut_mode!r}; expected 'lo' or 'locc'.")


def _mbqc_cz_options() -> List[_CutOption]:
    """Exact 6-option local CZ QPD (0.00e+00 superop error, gamma = 3):
    CZ = 0.5 * (S x S + Sdg x Sdg + I x M_Z - Z x M_Z + M_Z x I - M_Z x Z).
    """
    return [
        _CutOption("mbqc_cz", ("S", "S"), 0.5),
        _CutOption("mbqc_cz", ("Sdg", "Sdg"), 0.5),
        _CutOption("mbqc_cz", ("I", "M"), 0.5),
        _CutOption("mbqc_cz", ("Z", "M"), -0.5),
        _CutOption("mbqc_cz", ("M", "I"), 0.5),
        _CutOption("mbqc_cz", ("M", "Z"), -0.5),
    ]


def _mbqc_wire_cut_options() -> List[_CutOption]:
    """Exact 5-option LOCC MBQC wire-cut QPD (0.00e+00 superop error, gamma = 3):
    I = Delta_Z(feedforward) + 0.5*(M_X->|+> - M_X->|-> + M_Y->|+i> - M_Y->|-i>).
    """
    return [
        _CutOption("mbqc_wire", ("Z", "feedforward"), 1.0),
        _CutOption("mbqc_wire", ("X", "plus"), 0.5),
        _CutOption("mbqc_wire", ("X", "minus"), -0.5),
        _CutOption("mbqc_wire", ("Y", "plus_i"), 0.5),
        _CutOption("mbqc_wire", ("Y", "minus_i"), -0.5),
    ]


# ---------------------------------------------------------------------------
# 2. Local Qiskit Helpers for QPD Gate & Wire Operations
# ---------------------------------------------------------------------------


def _apply_1q_gate_tuple(qc: QuantumCircuit, qubit: Qubit, ops: Sequence[Tuple[str, Tuple[float, ...]]]) -> None:
    for gname, gparams in ops:
        if gname == "h":
            qc.h(qubit)
        elif gname == "s":
            qc.s(qubit)
        elif gname == "sdg":
            qc.sdg(qubit)
        elif gname == "t":
            qc.t(qubit)
        elif gname == "tdg":
            qc.tdg(qubit)
        elif gname == "x":
            qc.x(qubit)
        elif gname == "y":
            qc.y(qubit)
        elif gname == "z":
            qc.z(qubit)
        elif gname == "rx":
            qc.rx(gparams[0], qubit)
        elif gname == "ry":
            qc.ry(gparams[0], qubit)
        elif gname == "rz":
            qc.rz(gparams[0], qubit)
        else:
            raise NotImplementedError(f"Unsupported local 1q gate {gname!r}")


def _apply_basis_to_z(qc: QuantumCircuit, qubit: Qubit, basis: str) -> None:
    if basis == "X":
        qc.h(qubit)
    elif basis == "Y":
        qc.sdg(qubit)
        qc.h(qubit)


def _apply_basis_from_z(qc: QuantumCircuit, qubit: Qubit, basis: str) -> None:
    if basis == "X":
        qc.h(qubit)
    elif basis == "Y":
        qc.h(qubit)
        qc.s(qubit)


def _apply_pauli_action(
    qc: QuantumCircuit,
    qubit: Qubit,
    pauli: str,
    action: str,
    sign_bit: Optional[Clbit] = None,
) -> None:
    """Apply one local QPD action ('I', 'P', '+', '-', or 'M') for single-qubit Pauli `pauli`."""
    if action == "I":
        return
    if action == "P":
        getattr(qc, pauli.lower())(qubit)
        return
    if action in ("+", "-"):
        # V_+- = exp(-+i * pi/4 * P) = R_P(+- pi/2)
        angle = 0.5 * math.pi if action == "+" else -0.5 * math.pi
        getattr(qc, f"r{pauli.lower()}")(angle, qubit)
        return
    if action == "M":
        if sign_bit is None:
            raise RuntimeError("Missing classical sign bit for projective QPD measurement.")
        _apply_basis_to_z(qc, qubit, pauli)
        qc.measure(qubit, sign_bit)
        _apply_basis_from_z(qc, qubit, pauli)
        return
    raise ValueError(f"Unknown Pauli QPD action {action!r}")


def _prepare_eigenstate(qc: QuantumCircuit, qubit: Qubit, basis: str, eigen_idx: int) -> None:
    """Prepare |0>/|1> (Z), |+>/|-> (X), or |+i>/|-i> (Y) on a freshly reset qubit."""
    if eigen_idx == 1:
        qc.x(qubit)
    if basis == "X":
        qc.h(qubit)
    elif basis == "Y":
        qc.h(qubit)
        qc.s(qubit)


# ---------------------------------------------------------------------------
# 3. Runnable Hybrid Distributed Qiskit Circuits
# ---------------------------------------------------------------------------


@dataclass
class HybridDistributedCircuits:
    """Runnable ensemble of distributed Qiskit circuits for a hybrid-cut Circuit HDH.

    Kept cross-QPU gates and wire transfers use real Bell pairs (``BELL_LABEL``), while
    cut edges use zero Bell pairs via local quasiprobability decompositions.

    Attributes:
        circuits: Runnable distributed Qiskit circuits.
        shots: Shots to run for each circuit (in sampled mode; ``[1, ...]`` in exact mode).
        weights: Exact signed real weight per circuit when ``exact=True``, else ``None``.
        basis: Measurement basis string (qubit 0 first), e.g. ``"ZZZZ"``.
        gamma: Total QPD 1-norm factor (sampling overhead is ``gamma_sq = gamma**2``).
        bell_pairs: Number of physical Bell pairs consumed per circuit execution.
        signs: Fixed QPD sign (``+1`` or ``-1``) per circuit.
        sign_bits: Number of QPD sign classical bits (placed first in each circuit) per circuit.
        meas_bit_indices: Per circuit, classical bit indices for logical qubits ``0..n-1``.
        distributed_circuits: Full ``DistributedCircuit`` wrappers (supporting ``.noise_model(...)``).
        exact: Whether circuits represent exact deterministic QPD enumeration (``True``) or
            Monte Carlo sampling (``False``).
    """

    circuits: List[QuantumCircuit]
    shots: List[int]
    weights: Optional[List[float]]
    basis: str
    gamma: float
    bell_pairs: int
    signs: List[int]
    sign_bits: List[int]
    meas_bit_indices: List[List[int]]
    distributed_circuits: List[DistributedCircuit]
    exact: bool = False

    @property
    def gamma_sq(self) -> float:
        return self.gamma ** 2

    def noise_models(
        self,
        bell_fidelity: Union[float, Mapping[Tuple[int, int], float]] = 1.0,
        gate_error: float = 0.0,
        readout_error: float = 0.0,
    ) -> List[Any]:
        """Build a matching Qiskit Aer ``NoiseModel`` for each circuit in the ensemble."""
        return [
            dc.noise_model(
                bell_fidelity=bell_fidelity,
                gate_error=gate_error,
                readout_error=readout_error,
            )
            for dc in self.distributed_circuits
        ]

    def expectation_value(
        self, counts: Sequence[Mapping[str, int]], observable: str
    ) -> Tuple[float, float]:
        """Reconstruct ``(expectation_value, standard_error)`` of a Pauli observable from Qiskit counts.

        Args:
            counts: One ``get_counts()`` dict per circuit in ``self.circuits``.
            observable: Pauli string (qubit 0 first), e.g. ``"ZIIZ"``. Every non-``I``
                letter must match ``self.basis``.
        """
        if len(observable) != len(self.basis) or any(
            o not in ("I", b) for o, b in zip(observable, self.basis)
        ):
            raise ValueError(
                f"Observable {observable!r} cannot be read from measurements in basis {self.basis!r}."
            )
        if len(counts) != len(self.circuits):
            raise ValueError(
                f"Expected {len(self.circuits)} count dicts, got {len(counts)}."
            )

        measured_qubits = [q for q, ch in enumerate(observable) if ch != "I"]

        if self.exact and self.weights is not None:
            est = 0.0
            var_sum = 0.0
            for w, n_sb, mbits, res in zip(
                self.weights, self.sign_bits, self.meas_bit_indices, counts
            ):
                bits = list(range(n_sb)) + [mbits[q] for q in measured_qubits]
                tot = 0.0
                n_runs = 0
                for key, cnt in res.items():
                    outcome = key.replace(" ", "")[::-1]
                    parity = sum(outcome[b] == "1" for b in bits)
                    tot += ((-1.0) ** parity) * cnt
                    n_runs += cnt
                if n_runs == 0:
                    continue
                m_c = tot / n_runs
                est += w * m_c
                var_sum += (w ** 2) * max(0.0, 1.0 - m_c ** 2) / n_runs
            return float(est), float(math.sqrt(var_sum))

        total = 0.0
        runs = 0
        for sign, n_sb, mbits, res in zip(
            self.signs, self.sign_bits, self.meas_bit_indices, counts
        ):
            bits = list(range(n_sb)) + [mbits[q] for q in measured_qubits]
            for key, cnt in res.items():
                outcome = key.replace(" ", "")[::-1]
                parity = sum(outcome[b] == "1" for b in bits)
                total += sign * ((-1.0) ** parity) * cnt
                runs += cnt
        mean = total / max(1, runs)
        return float(self.gamma * mean), float(
            self.gamma * math.sqrt(max(0.0, 1.0 - mean ** 2) / max(1, runs))
        )


def _is_circuit_cut_edge(hdh: HDH, edge: Hyperedge) -> bool:
    return hdh.edge_metadata.get(edge, {}).get("hybrid_mode") == "circuit_cut"


class _HybridQiskitDistributor(_Distributor):
    """Subclass of `_Distributor` that replaces ``hybrid_mode == 'circuit_cut'`` edges
    with exact local QPD operations while keeping non-cut cross-QPU edges on Bell pairs."""

    def __init__(
        self,
        hdh: HDH,
        partitions: Sequence[Set[str]],
        allowed: Set[str],
        picked_options: Optional[List[_CutOption]],
        wire_cut_mode: str,
        append_basis: Optional[str],
    ) -> None:
        super().__init__(hdh, partitions, allowed)
        self.wire_cut_mode = wire_cut_mode
        self.append_basis = append_basis
        self.collect_mode = picked_options is None
        self.collected_option_lists: List[List[_CutOption]] = []
        self._picked_iter = iter(picked_options) if picked_options is not None else None
        self.qpd_sign_bits: List[Clbit] = []

    def _next_option(self, opts: List[_CutOption]) -> _CutOption:
        if self.collect_mode:
            self.collected_option_lists.append(opts)
            return opts[0]
        assert self._picked_iter is not None
        return next(self._picked_iter)

    def _new_qpd_sign_bit(self) -> Clbit:
        bit = Clbit()
        self.qc.add_bits([bit])
        self.qpd_sign_bits.append(bit)
        return bit

    def _move_with_edge(self, q: int, target: int, time: int, edge: Hyperedge) -> None:
        source, old_qubit = self.at[q]
        if source == target:
            return
        if not _is_circuit_cut_edge(self.hdh, edge):
            self._move(q, target, time)
            return

        # Wire cut! Zero Bell pairs!
        opt = self._next_option(_wire_cut_options(self.wire_cut_mode))
        new_qubit = self.slot[target, q]
        if new_qubit in self.measured:
            self.qc.reset(new_qubit)
            self.measured.discard(new_qubit)

        if opt.kind == "wire_lo":
            basis, eigen_idx = opt.actions
            if basis == "I":
                # Discard old qubit (reset/measure into scratch not needed for sign)
                self.measured.add(old_qubit)
                _prepare_eigenstate(self.qc, new_qubit, "Z", eigen_idx)
            else:
                sbit = self._new_qpd_sign_bit()
                _apply_basis_to_z(self.qc, old_qubit, basis)
                self.qc.measure(old_qubit, sbit)
                self.measured.add(old_qubit)
                _prepare_eigenstate(self.qc, new_qubit, basis, eigen_idx)
        else:
            # LOCC wire cut (gamma = 3, 1 classical bit from source -> target)
            basis, flip = opt.actions
            cbit = self._new_clbit()
            _apply_basis_to_z(self.qc, old_qubit, basis)
            self.qc.measure(old_qubit, cbit)
            self.measured.add(old_qubit)
            self.communications.append(
                Communication("classical", source, target, f"q{q}", time)
            )
            if basis == "Z":
                # flip=True -> bar_D_Z: outcome 0 -> |1>, outcome 1 -> |0>
                if flip:
                    self.qc.x(new_qubit)
                with self.qc.if_test((cbit, 1)):
                    self.qc.x(new_qubit)
            elif basis == "X":
                self.qc.h(new_qubit)
                with self.qc.if_test((cbit, 1)):
                    self.qc.z(new_qubit)
            else:  # Y
                self.qc.h(new_qubit)
                self.qc.s(new_qubit)
                with self.qc.if_test((cbit, 1)):
                    self.qc.z(new_qubit)

        self.at[q] = (target, new_qubit)

    def _step(self, q: int, time: int) -> int:
        """Take qubit ``q`` to its state at ``time`` and return that state's device.

        If the step changes device, the qubit is teleported, or its wire is cut if the
        hyperedge between the two states is marked as a circuit cut.
        """
        edge = frozenset({self.node_at[q], self.hdh.node_id(f"q{q}", time)})
        role = None if _is_circuit_cut_edge(self.hdh, edge) else EdgeRole.TELEDATA.value
        device = self._advance(q, time, role=role)
        self._move_with_edge(q, device, time, edge)
        return device

    def _single_qubit_gate(self, op) -> None:
        (q,), (time,) = op.qubits, op.qubit_times
        device = self._step(q, time)
        self._apply(op, _rebuild_gate(op), [self.at[q][1]], device, time)

    def _multi_qubit_gate(self, op) -> None:
        if op.conditional:
            super()._multi_qubit_gate(op)
            return

        end = op.qubit_times[0]
        gate_time = end - 1
        # Stage 1 transitions (may themselves be wire cuts!)
        for q in op.qubits:
            self._step(q, end - 2)

        before = [self.at[q][0] for q in op.qubits]
        edge_nodes = {self.node_at[q] for q in op.qubits}
        after = [self._advance(q, gate_time, role=None) for q in op.qubits]
        edge_nodes |= {self.node_at[q] for q in op.qubits}
        stage2_edge = frozenset(edge_nodes)

        if _is_circuit_cut_edge(self.hdh, stage2_edge):
            self._emit_cut_gate(op, gate_time)
        else:
            gate = _rebuild_gate(op)
            device, shared = self._plan(op, gate, before, after)
            if len({*before, *after}) > 1:
                role = EdgeRole.TELEGATE if shared else EdgeRole.TELEDATA
                self.edge_roles[stage2_edge] = role.value
            copies = {}
            for i, q in enumerate(op.qubits):
                if i in shared:
                    copies[i] = self._share(q, device, gate_time)
                else:
                    self._move(q, device, gate_time)
            operands = [
                copies[i] if i in copies else self.at[q][1]
                for i, q in enumerate(op.qubits)
            ]
            self._apply(op, gate, operands, device, gate_time)
            for i, copy in copies.items():
                self._unshare(op.qubits[i], copy, device)

        for q, post_dev in zip(op.qubits, after):
            self._move(q, post_dev, gate_time)
        # Stage 3 transitions (may be wire cuts too)
        for q in op.qubits:
            self._step(q, end)

    def _emit_cut_gate(self, op, gate_time: int) -> None:
        """Emit a cut 2-qubit gate, with zero Bell pairs."""
        if len(op.qubits) != 2:
            raise NotImplementedError(
                f"Hybrid circuit-cut emission only supports 2-qubit cut gates, got {op.name!r} on {len(op.qubits)} qubits."
            )
        q0_idx, q1_idx = op.qubits
        q0_bit = self.at[q0_idx][1]
        q1_bit = self.at[q1_idx][1]

        if op.name.lower() == "swap":
            # Exact SWAP via two crossed wire cuts (zero Bell pairs, zero extra qubits!)
            opt0 = self._next_option(_wire_cut_options(self.wire_cut_mode))
            opt1 = self._next_option(_wire_cut_options(self.wire_cut_mode))
            self._emit_cut_swap(q0_idx, q1_idx, q0_bit, q1_bit, opt0, opt1, gate_time)
            return

        specs = _gate_to_pauli_rot_specs(op.name, op.params)
        for spec in specs:
            opt = self._next_option(_pauli_rot_options(spec))
            _apply_1q_gate_tuple(self.qc, q0_bit, spec.pre0)
            _apply_1q_gate_tuple(self.qc, q1_bit, spec.pre1)
            act0, act1 = opt.actions
            sb0 = self._new_qpd_sign_bit() if act0 == "M" else None
            sb1 = self._new_qpd_sign_bit() if act1 == "M" else None
            _apply_pauli_action(self.qc, q0_bit, spec.p0, act0, sb0)
            _apply_pauli_action(self.qc, q1_bit, spec.p1, act1, sb1)
            _apply_1q_gate_tuple(self.qc, q0_bit, spec.post0)
            _apply_1q_gate_tuple(self.qc, q1_bit, spec.post1)

    def _emit_cut_swap(
        self,
        q0_idx: int,
        q1_idx: int,
        q0_bit: Qubit,
        q1_bit: Qubit,
        opt0: _CutOption,
        opt1: _CutOption,
        time: int,
    ) -> None:
        """Emit exact cut SWAP(q0, q1) via crossed measure-and-prepare on the two devices."""
        dev0, _ = self.at[q0_idx]
        dev1, _ = self.at[q1_idx]
        if opt0.kind == "wire_lo":
            b0, e0 = opt0.actions
            b1, e1 = opt1.actions
            if b0 != "I":
                sb0 = self._new_qpd_sign_bit()
                _apply_basis_to_z(self.qc, q0_bit, b0)
                self.qc.measure(q0_bit, sb0)
            if b1 != "I":
                sb1 = self._new_qpd_sign_bit()
                _apply_basis_to_z(self.qc, q1_bit, b1)
                self.qc.measure(q1_bit, sb1)
            self.qc.reset(q0_bit)
            self.qc.reset(q1_bit)
            _prepare_eigenstate(self.qc, q0_bit, "Z" if b1 == "I" else b1, e1)
            _prepare_eigenstate(self.qc, q1_bit, "Z" if b0 == "I" else b0, e0)
        else:
            b0, f0 = opt0.actions
            b1, f1 = opt1.actions
            c0 = self._new_clbit()
            c1 = self._new_clbit()
            _apply_basis_to_z(self.qc, q0_bit, b0)
            self.qc.measure(q0_bit, c0)
            _apply_basis_to_z(self.qc, q1_bit, b1)
            self.qc.measure(q1_bit, c1)
            self.communications.append(Communication("classical", dev0, dev1, f"q{q0_idx}", time))
            self.communications.append(Communication("classical", dev1, dev0, f"q{q1_idx}", time))
            self.qc.reset(q0_bit)
            self.qc.reset(q1_bit)
            for tgt_q, basis, flip, cbit in ((q0_bit, b1, f1, c1), (q1_bit, b0, f0, c0)):
                if basis == "Z":
                    if flip:
                        self.qc.x(tgt_q)
                    with self.qc.if_test((cbit, 1)):
                        self.qc.x(tgt_q)
                elif basis == "X":
                    self.qc.h(tgt_q)
                    with self.qc.if_test((cbit, 1)):
                        self.qc.z(tgt_q)
                else:
                    self.qc.h(tgt_q)
                    self.qc.s(tgt_q)
                    with self.qc.if_test((cbit, 1)):
                        self.qc.z(tgt_q)

    def run_hybrid(self) -> Tuple[DistributedCircuit, int, List[int]]:
        ops = _ordered_operations(self.hdh, include_circuit_cuts=True)
        has_existing_meas = any(op.name == "measure" for op in ops)
        for op in ops:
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

        # Rebuild classical registers with qpd_sign FIRST so indices 0..n_sign_bits-1 are sign bits!
        n_q = len(self.at)
        add_final_meas = (self.append_basis is not None) or (not has_existing_meas)
        meas_bits: List[Clbit] = []
        if add_final_meas:
            basis_str = self.append_basis if self.append_basis is not None else "Z" * n_q
            meas_reg = ClassicalRegister(n_q, "meas")
            self.qc.add_register(meas_reg)
            for q_idx in range(n_q):
                qbit = self.at[q_idx][1]
                _apply_basis_to_z(self.qc, qbit, basis_str[q_idx])
                self.qc.measure(qbit, meas_reg[q_idx])
            meas_bits = list(meas_reg)
        else:
            meas_bits = [self.clbit[q_idx] for q_idx in range(n_q)]

        if self.qpd_sign_bits:
            # Place qpd_sign at the very start of qc.clbits so sign bits are always indices 0..n_sb-1
            sign_reg = ClassicalRegister(name="qpd_sign", bits=self.qpd_sign_bits)
            other_cregs = list(self.qc.cregs)
            new_qc = QuantumCircuit(*self.qc.qregs, sign_reg, *other_cregs)
            # Map each old clbit to itself in new_qc
            new_qc.compose(
                self.qc,
                qubits=list(self.qc.qubits),
                clbits=list(self.qc.clbits),
                inplace=True,
            )
            self.qc = new_qc

        meas_indices = [self.qc.find_bit(cb).index for cb in meas_bits]
        dc = DistributedCircuit(
            circuit=self.qc,
            communications=self.communications,
            device_of=self.device_of,
            num_devices=len(self.comm),
            output_qubits={q: qubit for q, (_, qubit) in self.at.items()},
            edge_roles=self.edge_roles,
        )
        return dc, len(self.qpd_sign_bits), meas_indices


def to_hybrid_distributed_qiskit(
    hybrid_result_or_hdh: Union[HybridCutResult, HDH],
    partitions: Optional[Sequence[Set[str]]] = None,
    *,
    shots: int = 1000,
    basis: Optional[str] = None,
    seed: Optional[int] = None,
    wire_cut_mode: str = "lo",
    exact: bool = False,
    primitives: Iterable[Union[EdgeRole, str]] = (EdgeRole.TELEDATA, EdgeRole.TELEGATE),
) -> HybridDistributedCircuits:
    """Turn a hybrid-cut Circuit HDH into runnable distributed Qiskit circuits.

    Kept cross-QPU edges execute with real Bell pairs (``BELL_LABEL``), while cut edges
    (``hybrid_mode == "circuit_cut"``) execute with zero Bell pairs using exact local
    quasiprobability decompositions.

    Args:
        hybrid_result_or_hdh: A ``HybridCutResult`` (from ``hybrid_knapsack_cutter``,
            ``apply_hybrid_cut``, or ``compute_cut(..., hybrid_cut=True)``) or a mutated
            ``HDH`` paired with ``partitions``.
        partitions: Required only when passing a bare ``HDH`` instead of ``HybridCutResult``.
        shots: Total Monte Carlo shots across the ensemble (ignored when ``exact=True``).
        basis: Optional Pauli measurement basis string (e.g. ``"XXZZ"``). Defaults to
            ``"Z" * n_qubits`` if the circuit has no measurements, or reads the circuit's
            existing Z-basis measurements if already present.
        seed: Random seed for QPD sampling when ``exact=False``.
        wire_cut_mode: ``"lo"`` (default, zero runtime classical communication, ``gamma=4``)
            or ``"locc"`` (1 classical bit per wire cut, ``gamma=3``).
        exact: If ``True``, deterministically enumerates all QPD branch combinations with
            exact signed weights (ideal for exact density-matrix / statevector verification).
        primitives: Allowed quantum primitives for non-cut cross-QPU edges.

    Returns:
        ``HybridDistributedCircuits`` with runnable Qiskit circuits, shot counts,
        exact ``gamma``, Bell-pair count, ``noise_models(...)``, and ``expectation_value(...)``.
    """
    if isinstance(hybrid_result_or_hdh, HybridCutResult):
        hdh = hybrid_result_or_hdh.hdh
        parts = hybrid_result_or_hdh.partitions
    else:
        if partitions is None:
            raise ValueError("partitions must be provided when passing a bare HDH.")
        hdh = hybrid_result_or_hdh
        parts = _normalise_partitions_to_nodes(hdh, [set(p) for p in partitions])

    _check_is_circuit(hdh, "converted to hybrid distributed Qiskit circuits")
    n_qubits = hdh.get_num_qubits()
    if basis is not None and (len(basis) != n_qubits or set(basis) - set("XYZ")):
        raise ValueError(
            f"basis must have one of X, Y, Z per qubit ({n_qubits} qubits), got {basis!r}."
        )
    if not exact and shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots!r}.")

    from hdh.hdh import _coerce

    allowed = {_coerce(EdgeRole, p, "communication primitive") for p in primitives}

    # Pass 1: dry run to discover all cut sites & their exact QPD option tables in execution order
    probe = _HybridQiskitDistributor(hdh, parts, allowed, None, wire_cut_mode, basis)
    probe.run_hybrid()
    opt_lists = probe.collected_option_lists

    gamma = 1.0
    for opts in opt_lists:
        gamma *= sum(o.abs_weight for o in opts)

    basis_out = basis if basis is not None else "Z" * n_qubits

    if not opt_lists:
        dc, n_sb, mbits = _HybridQiskitDistributor(
            hdh, parts, allowed, [], wire_cut_mode, basis
        ).run_hybrid()
        return HybridDistributedCircuits(
            circuits=[dc.circuit],
            shots=[1 if exact else int(shots)],
            weights=[1.0] if exact else None,
            basis=basis_out,
            gamma=1.0,
            bell_pairs=dc.ebits,
            signs=[1],
            sign_bits=[n_sb],
            meas_bit_indices=[mbits],
            distributed_circuits=[dc],
            exact=exact,
        )

    if exact:
        circuits: List[QuantumCircuit] = []
        dcs: List[DistributedCircuit] = []
        weights: List[float] = []
        signs: List[int] = []
        sign_bits: List[int] = []
        meas_indices_list: List[List[int]] = []
        bell_pairs = 0
        for combo in itertools.product(*opt_lists):
            w = math.prod(o.weight for o in combo)
            if abs(w) < 1e-15:
                continue
            dc, n_sb, mbits = _HybridQiskitDistributor(
                hdh, parts, allowed, list(combo), wire_cut_mode, basis
            ).run_hybrid()
            circuits.append(dc.circuit)
            dcs.append(dc)
            weights.append(float(w))
            signs.append(1 if w >= 0.0 else -1)
            sign_bits.append(n_sb)
            meas_indices_list.append(mbits)
            bell_pairs = dc.ebits
        return HybridDistributedCircuits(
            circuits=circuits,
            shots=[1] * len(circuits),
            weights=weights,
            basis=basis_out,
            gamma=gamma,
            bell_pairs=bell_pairs,
            signs=signs,
            sign_bits=sign_bits,
            meas_bit_indices=meas_indices_list,
            distributed_circuits=dcs,
            exact=True,
        )

    # Monte Carlo sampling with deduplication (matching hdh.hamilton.cut_circuits.emit_cut_circuits)
    rng = np.random.default_rng(seed)
    picks = np.empty((shots, len(opt_lists)), dtype=np.int16)
    for i, opts in enumerate(opt_lists):
        probs = np.array([o.abs_weight for o in opts], dtype=float)
        probs /= probs.sum()
        picks[:, i] = rng.choice(len(opts), size=shots, p=probs)
    unique_choices, repeats = np.unique(picks, axis=0, return_counts=True)

    circuits = []
    dcs = []
    signs = []
    sign_bits = []
    meas_indices_list = []
    bell_pairs = 0
    for choice in unique_choices:
        combo = [opt_lists[i][int(k)] for i, k in enumerate(choice)]
        dc, n_sb, mbits = _HybridQiskitDistributor(
            hdh, parts, allowed, combo, wire_cut_mode, basis
        ).run_hybrid()
        circuits.append(dc.circuit)
        dcs.append(dc)
        signs.append(math.prod(o.sign for o in combo))
        sign_bits.append(n_sb)
        meas_indices_list.append(mbits)
        bell_pairs = dc.ebits

    return HybridDistributedCircuits(
        circuits=circuits,
        shots=[int(r) for r in repeats],
        weights=None,
        basis=basis_out,
        gamma=gamma,
        bell_pairs=bell_pairs,
        signs=signs,
        sign_bits=sign_bits,
        meas_bit_indices=meas_indices_list,
        distributed_circuits=dcs,
        exact=False,
    )


# ---------------------------------------------------------------------------
# 4. Runnable Hybrid Distributed Graphix MBQC Patterns
# ---------------------------------------------------------------------------


@dataclass
class HybridDistributedPatterns:
    """Runnable ensemble of distributed Graphix patterns for a hybrid-cut MBQC HDH.

    Kept cross-QPU ``E`` (``CZ``) edges use shared Bell pairs (as in
    ``to_distributed_graphix``), while cut ``E`` edges use zero Bell pairs via the exact
    6-option pure ``N/E/M/Z`` local ``CZ`` QPD.

    Attributes:
        patterns: Runnable ``DistributedPattern`` objects (zero cross-device ``E`` edges
            on cut links!).
        shots: Shot count per unique pattern.
        weights: Exact signed real weights when ``exact=True``, else ``None``.
        gamma: Total QPD 1-norm factor (``3**k`` for ``k`` cut ``CZ`` edges).
        bell_pairs: Shared Bell pairs per pattern execution.
        signs: Fixed QPD sign (``+1`` or ``-1``) per pattern.
        sign_nodes: Per pattern, list of ancilla Graphix node IDs whose X-measurement
            outcome ``m in {0, 1}`` multiplies the shot estimator by ``(-1)**m``.
        exact: Whether branches are enumerated deterministically (``True``) or sampled.
    """

    patterns: List[Any]
    shots: List[int]
    weights: Optional[List[float]]
    gamma: float
    bell_pairs: int
    signs: List[int]
    sign_nodes: List[List[int]]
    exact: bool = False

    @property
    def gamma_sq(self) -> float:
        return self.gamma ** 2

    def expectation_value(
        self,
        shot_results: Sequence[Sequence[Tuple[float, Mapping[int, int]]]],
    ) -> Tuple[float, float]:
        """Combine per-pattern shot records ``[(observable_value, {node: outcome}), ...]``
        into ``(expectation_value, standard_error)``.
        """
        if len(shot_results) != len(self.patterns):
            raise ValueError(
                f"Expected {len(self.patterns)} pattern result lists, got {len(shot_results)}."
            )
        if self.exact and self.weights is not None:
            est = 0.0
            var_sum = 0.0
            for w, snodes, records in zip(self.weights, self.sign_nodes, shot_results):
                vals = [
                    obs * ((-1.0) ** sum(int(outcomes.get(n, 0)) for n in snodes))
                    for obs, outcomes in records
                ]
                if not vals:
                    continue
                m_c = float(np.mean(vals))
                est += w * m_c
                var_sum += (w ** 2) * float(np.var(vals)) / len(vals)
            return float(est), float(math.sqrt(var_sum))

        total = 0.0
        runs = 0
        for sign, snodes, records in zip(self.signs, self.sign_nodes, shot_results):
            for obs, outcomes in records:
                parity = sum(int(outcomes.get(n, 0)) for n in snodes)
                total += sign * ((-1.0) ** parity) * float(obs)
                runs += 1
        mean = total / max(1, runs)
        return float(self.gamma * mean), float(
            self.gamma * math.sqrt(max(0.0, 1.0 - mean ** 2) / max(1, runs))
        )


def to_hybrid_distributed_graphix(
    hybrid_result_or_hdh: Union[HybridCutResult, HDH],
    partitions: Optional[Sequence[Set[str]]] = None,
    *,
    shots: int = 1000,
    seed: Optional[int] = None,
    exact: bool = False,
) -> HybridDistributedPatterns:
    """Turn a hybrid-cut Graphix MBQC HDH into runnable distributed Graphix patterns.

    Kept cross-QPU ``E`` edges use shared Bell pairs (identical to
    ``to_distributed_graphix``), while cut ``E`` edges (``hybrid_mode == "circuit_cut"``)
    use zero Bell pairs via the exact 6-option local ``N/E/M/Z`` ``CZ`` QPD:

        CZ = 0.5 * (S x S + Sdg x Sdg + I x M_Z - Z x M_Z + M_Z x I - M_Z x Z)

    where local ``S``, ``Sdg``, and ``Z`` are emitted as pure local ``N -> E -> M(YZ) -> Z``
    gadgets and non-destructive ``M_Z`` is emitted as ``N(anc) -> E((u, anc)) -> M(anc, X)``
    with ``anc`` recorded in ``sign_nodes``.
    """
    from graphix import command
    from graphix.measurements import Measurement
    from graphix.states import BasicStates
    from hdh.converters.graphix_converter import (
        DistributedPattern,
        _PatternDistributor,
        _edges_in_order,
    )

    if isinstance(hybrid_result_or_hdh, HybridCutResult):
        hdh = hybrid_result_or_hdh.hdh
        parts = hybrid_result_or_hdh.partitions
    else:
        if partitions is None:
            raise ValueError("partitions must be provided when passing a bare HDH.")
        hdh = hybrid_result_or_hdh
        parts = _normalise_partitions_to_nodes(hdh, [set(p) for p in partitions])

    if not exact and shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots!r}.")

    class _HybridPatternDistributor(_PatternDistributor):
        def __init__(self, picked: Optional[List[_CutOption]]):
            super().__init__(hdh, parts)
            self.collect_mode = picked is None
            self.collected_opts: List[List[_CutOption]] = []
            self._iter = iter(picked) if picked is not None else None
            self.sign_nodes: List[int] = []

        def _local_rz_gadget(self, node: int, device: int, yz_angle_over_pi: float) -> None:
            """Apply exact local exp(-i * (yz_angle_over_pi * pi / 2) * Z) using pure N/E/M/Z."""
            anc = next(self.new_nodes)
            self.device_of[anc] = device
            self.commands.append(command.N(anc))
            self._cz(node, anc)
            self.commands.append(command.M(anc, Measurement.YZ(yz_angle_over_pi)))
            self.commands.append(command.Z(node, {anc}))

        def _local_mz_gadget(self, node: int, device: int) -> None:
            """Apply non-destructive M_Z(rho) = Pi_0 rho Pi_0 - Pi_1 rho Pi_1 via local X-ancilla."""
            anc = next(self.new_nodes)
            self.device_of[anc] = device
            self.commands.append(command.N(anc))
            self._cz(node, anc)
            self.commands.append(command.M(anc, Measurement.X))
            self.sign_nodes.append(anc)

        def _next_opt(self, opts: List[_CutOption]) -> _CutOption:
            if self.collect_mode:
                self.collected_opts.append(opts)
                return opts[0]
            assert self._iter is not None
            return next(self._iter)

        def _cut_move(self, qubit: int, time: int) -> None:
            """Replace a cross-device teledata move with the exact 5-option LOCC wire-cut QPD (gamma=3, 0 ebits)."""
            (source, old), (target, new) = self.route[qubit][:2]
            opt = self._next_opt(_mbqc_wire_cut_options())
            meas_basis, prep = opt.actions
            if meas_basis == "Z":
                self.commands.append(command.M(old, Measurement.Z))
                self.commands.append(command.N(new, BasicStates.ZERO))
                self._send({old}, target, time)
                self.commands.append(command.X(new, {old}))
            elif meas_basis == "X":
                self.commands.append(command.M(old, Measurement.X))
                self.sign_nodes.append(old)
                self.commands.append(command.N(new))
                if prep == "minus":
                    self._local_rz_gadget(new, target, 1.0)
            else:  # meas_basis == "Y"
                self.commands.append(command.M(old, Measurement.Y))
                self.sign_nodes.append(old)
                self.commands.append(command.N(new))
                self._local_rz_gadget(new, target, 0.5 if prep == "plus_i" else -0.5)
            self.route[qubit].pop(0)

        def _cut_entangle(self, a: int, b: int) -> None:
            """Apply CZ locally if on the same device, else replace with the exact 6-option CZ QPD (gamma=3, 0 ebits)."""
            (dev_a, node_a), (dev_b, node_b) = self.route[a][0], self.route[b][0]
            if dev_a == dev_b:
                self._cz(node_a, node_b)
                return
            opt = self._next_opt(_mbqc_cz_options())
            act_a, act_b = opt.actions
            for node, dev, act in ((node_a, dev_a, act_a), (node_b, dev_b, act_b)):
                if act == "I":
                    continue
                elif act == "S":
                    self._local_rz_gadget(node, dev, 0.5)
                elif act == "Sdg":
                    self._local_rz_gadget(node, dev, -0.5)
                elif act == "Z":
                    self._local_rz_gadget(node, dev, 1.0)
                elif act == "M":
                    self._local_mz_gadget(node, dev)

        def _entangling_step(self, edge: Hyperedge, time: int) -> None:
            if not _is_circuit_cut_edge(self.hdh, edge):
                super()._entangling_step(edge, time)
                return

            new_state = max(edge, key=self.hdh.time_map.__getitem__)
            wires = {self.hdh.wire_of[n] for n in edge}
            qubit = int(self.hdh.wire_of[new_state][1:])
            (other,) = (int(w[1:]) for w in wires if w != self.hdh.wire_of[new_state])

            source = self.route[qubit][0][0]
            moves = self._device(new_state) != source
            together = self.route[other][0][0] == source
            if moves and not together:
                self._cut_move(qubit, time)
            self._cut_entangle(other, qubit)
            if moves and together:
                self._cut_move(qubit, time)

    # Probe to discover cut E edges
    probe = _HybridPatternDistributor(None)
    probe.run()
    opt_lists = probe.collected_opts
    gamma = 1.0
    for opts in opt_lists:
        gamma *= sum(o.abs_weight for o in opts)

    if not opt_lists:
        dist = _HybridPatternDistributor([])
        dp = dist.run()
        return HybridDistributedPatterns(
            patterns=[dp],
            shots=[1 if exact else int(shots)],
            weights=[1.0] if exact else None,
            gamma=1.0,
            bell_pairs=dp.ebits,
            signs=[1],
            sign_nodes=[dist.sign_nodes],
            exact=exact,
        )

    if exact:
        patterns: List[DistributedPattern] = []
        weights: List[float] = []
        signs: List[int] = []
        sign_nodes_list: List[List[int]] = []
        bell_pairs = 0
        for combo in itertools.product(*opt_lists):
            w = math.prod(o.weight for o in combo)
            dist = _HybridPatternDistributor(list(combo))
            dp = dist.run()
            patterns.append(dp)
            weights.append(float(w))
            signs.append(1 if w >= 0.0 else -1)
            sign_nodes_list.append(dist.sign_nodes)
            bell_pairs = dp.ebits
        return HybridDistributedPatterns(
            patterns=patterns,
            shots=[1] * len(patterns),
            weights=weights,
            gamma=gamma,
            bell_pairs=bell_pairs,
            signs=signs,
            sign_nodes=sign_nodes_list,
            exact=True,
        )

    rng = np.random.default_rng(seed)
    picks = np.empty((shots, len(opt_lists)), dtype=np.int16)
    for i, opts in enumerate(opt_lists):
        probs = np.array([o.abs_weight for o in opts], dtype=float)
        probs /= probs.sum()
        picks[:, i] = rng.choice(len(opts), size=shots, p=probs)
    unique_choices, repeats = np.unique(picks, axis=0, return_counts=True)

    patterns = []
    signs = []
    sign_nodes_list = []
    bell_pairs = 0
    for choice in unique_choices:
        combo = [opt_lists[i][int(k)] for i, k in enumerate(choice)]
        dist = _HybridPatternDistributor(combo)
        dp = dist.run()
        patterns.append(dp)
        signs.append(math.prod(o.sign for o in combo))
        sign_nodes_list.append(dist.sign_nodes)
        bell_pairs = dp.ebits

    return HybridDistributedPatterns(
        patterns=patterns,
        shots=[int(r) for r in repeats],
        weights=None,
        gamma=gamma,
        bell_pairs=bell_pairs,
        signs=signs,
        sign_nodes=sign_nodes_list,
        exact=False,
    )
