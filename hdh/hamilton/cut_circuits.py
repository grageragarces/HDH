"""Circuits for a compiled plan in which some links between QPUs are cut.

A cut link is the rotation U = exp(-i*theta*P), where P = P_1 x ... x P_q has one
factor on each of q QPUs. Without a Bell pair, no single circuit can apply it. As
a map on density matrices, though, it is a weighted sum of local operations:

    U rho U^dag = cos^2(theta) rho + sin^2(theta) P rho P + sin(2*theta) K(rho)

    K = sum over the odd-sized subsets S of the QPUs of
            (-1)^((|S|-1)/2)  x_{k in S} K_k  x_{k not in S} M_k

    K_k(rho) = -i/2 [P_k, rho]  = (V+ rho V+^dag - V- rho V-^dag) / 2,
               where V+- = exp(-+i*pi/4*P_k): a random rotation, with a sign
    M_k(rho) = 1/2 {P_k, rho}: measure P_k and multiply by the outcome, +1 or -1

Picking one option at random for every cut rotation, with probability proportional
to the size of its weight, gives a circuit that needs no Bell pair for the cut
links. The average over many such circuits, with their signs and scaled by `gamma`,
is the expectation value of the full circuit. The sizes of the weights add up to
1 + 2^(q-1)*|sin(2*theta)| per rotation, which is `q_party_pauli_cut_gamma`, and
`gamma` is the product over all rotations.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import math

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .compiler import CompiledPlan
from .distributed import Partition
from .emitter import (
    _apply_basis_from_z,
    _apply_basis_to_z,
    _emit_block,
    _emit_local_pauli_rotation,
)
from .hybrid import HybridAllocation, q_party_pauli_cut_gamma
from .pauli import PauliString


@dataclass(frozen=True)
class _Option:
    """One way to replace a cut rotation by local operations.

    `actions` has one entry per QPU: "I" (nothing), "P" (apply P_k), "M" (measure
    P_k and multiply by the outcome), or "+" / "-" (rotate by V+ or V-).
    """

    actions: Tuple[str, ...]
    probability: float
    sign: int


def _cut_options(theta: float, n_qpus: int) -> List[_Option]:
    """The options for exp(-i*theta*P) with P split over `n_qpus` QPUs."""
    gamma = q_party_pauli_cut_gamma(theta, n_qpus)
    options = [
        _Option(("I",) * n_qpus, math.cos(theta) ** 2 / gamma, 1),
        _Option(("P",) * n_qpus, math.sin(theta) ** 2 / gamma, 1),
    ]
    s = math.sin(2.0 * theta)
    for size in range(1, n_qpus + 1, 2):
        for subset in combinations(range(n_qpus), size):
            for rotations in product("+-", repeat=size):
                actions = ["M"] * n_qpus
                for k, rotation in zip(subset, rotations):
                    actions[k] = rotation
                sign = (-1) ** ((size - 1) // 2 + rotations.count("-"))
                options.append(
                    _Option(tuple(actions), abs(s) / 2**size / gamma, sign if s >= 0 else -sign)
                )
    return [o for o in options if o.probability > 0.0]


def _restrict(p: PauliString, part: Partition, qpu: int) -> PauliString:
    """The part of `p` that acts on `qpu`."""
    return PauliString(
        "".join(ch if part.assignment[q] == qpu else "I" for q, ch in enumerate(p.paulis))
    )


def _emit_cut_rotation(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    part: Partition,
    p: PauliString,
    option: _Option,
    sign_bits: List,
    stats: Dict[str, int],
) -> None:
    """Emit one option for a cut rotation, taking a bit from `sign_bits` per measurement."""
    for qpu, action in zip(part.spanned_qpus(p), option.actions):
        local = _restrict(p, part, qpu)
        if action == "P":
            for q in local.support():
                getattr(qc, local.paulis[q].lower())(data_reg[q])
        elif action in "+-":
            # exp(-2*pi*i * coeff * P_k) with coeff = +-1/8 is V+-.
            _emit_local_pauli_rotation(qc, data_reg, local, 0.125 if action == "+" else -0.125, stats)
        elif action == "M":
            support = local.support()
            pairs = list(zip(support, support[1:]))
            for q in support:
                _apply_basis_to_z(qc, data_reg[q], local.paulis[q])
            for a, b in pairs:
                qc.cx(data_reg[a], data_reg[b])
            qc.measure(data_reg[support[-1]], sign_bits.pop(0))
            for a, b in reversed(pairs):
                qc.cx(data_reg[a], data_reg[b])
            for q in support:
                _apply_basis_from_z(qc, data_reg[q], local.paulis[q])


@dataclass
class CutCircuits:
    """Circuits that together simulate a plan with cut links. Run each of
    `circuits` for its number of `shots`, then pass the counts to
    `expectation_value`.

    Attributes:
        circuits: The circuits, each over the whole simulation and ending in a
            measurement of every qubit in `basis`.
        shots: How many times to run each circuit.
        basis: The basis each qubit is measured in, qubit 0 first.
        gamma: Factor that scales the averaged results.
        bell_pairs: Bell pairs each run of a circuit uses.
        signs: Sign of each circuit's results.
        sign_bits: For each circuit, how many of its classical bits carry a
            sign. They come first among the circuit's classical bits.
    """

    circuits: List[QuantumCircuit]
    shots: List[int]
    basis: str
    gamma: float
    bell_pairs: int
    signs: List[int]
    sign_bits: List[int]

    @property
    def gamma_sq(self) -> float:
        """How many times more runs are needed than without cutting."""
        return self.gamma**2

    def expectation_value(
        self, counts: Sequence[Mapping[str, int]], observable: str
    ) -> Tuple[float, float]:
        """Combine the results into the expectation value of a Pauli string.

        Args:
            counts: One dictionary per circuit, in order, as returned by
                Qiskit's ``get_counts()``. The runs must be independent: don't
                give every circuit the same simulator seed.
            observable: A letter per qubit, qubit 0 first, e.g. ``"ZIIZ"``. Each
                letter must be ``I`` or match `basis`.

        Returns:
            ``(value, standard_error)``.

        Raises:
            ValueError: If the observable can't be read from `basis`, or
                `counts` doesn't have one entry per circuit.
        """
        if len(observable) != len(self.basis) or any(
            o not in ("I", b) for o, b in zip(observable, self.basis)
        ):
            raise ValueError(f"{observable!r} can't be read from measurements in {self.basis!r}")
        if len(counts) != len(self.circuits):
            raise ValueError(f"got {len(counts)} counts for {len(self.circuits)} circuits")
        measured = [q for q, ch in enumerate(observable) if ch != "I"]
        total, runs = 0, 0
        for circuit, sign, n_sign_bits, results in zip(
            self.circuits, self.signs, self.sign_bits, counts
        ):
            first = circuit.num_clbits - len(self.basis)
            bits = list(range(n_sign_bits)) + [first + q for q in measured]
            for key, count in results.items():
                outcome = key.replace(" ", "")[::-1]
                total += sign * (-1) ** sum(outcome[b] == "1" for b in bits) * count
                runs += count
        mean = total / runs
        # Every run contributes +gamma or -gamma.
        return self.gamma * mean, self.gamma * math.sqrt(max(0.0, 1.0 - mean**2) / runs)


def emit_cut_circuits(
    plan: CompiledPlan,
    allocation: HybridAllocation,
    shots: int,
    level: int = 0,
    basis: Optional[str] = None,
    initial_state: Optional[QuantumCircuit] = None,
    seed: Optional[int] = None,
) -> CutCircuits:
    """Emit the circuits that simulate a plan with some of its links cut.

    Links in ``allocation.cut_block_indices`` use no Bell pairs and no messages
    between QPUs. All other links use Bell pairs, as in
    `emit_distributed_trotter_step`. Each circuit covers the whole simulation,
    ``2**level`` steps.

    For every run, each cut link is replaced by a random choice of local
    operations. Runs that happen to make the same choices share a circuit, so
    there are at most `shots` different circuits.

    Args:
        plan: The compiled plan.
        allocation: Which links to cut, from `compute_exact_hybrid_pareto`.
        shots: Number of runs in total. The standard error of a result is at
            most ``gamma / sqrt(shots)``.
        level: The simulation uses ``2**level`` steps.
        basis: The basis to measure each qubit in, qubit 0 first, e.g.
            ``"XXZZ"``. All ``Z`` by default.
        initial_state: Circuit that prepares the system's qubits. They start in
            zero by default.
        seed: Seeds the random choices.

    Returns:
        The circuits, with a method that combines their results.

    Note:
        The overhead is that of ``cutting_mode="lo"``. An allocation found with
        a joint mode also works, but needs more runs than its ``gamma_sq``:
        check the `gamma_sq` of the result.

    Examples:
        >>> from hdh.hamilton import (HamiltonProc, compile_hamilton_dqc,
        ...                           compute_exact_hybrid_pareto, emit_cut_circuits)
        >>> proc = HamiltonProc.from_pauli_list([("XI", 0.1), ("IX", 0.1), ("ZZ", 0.01)])
        >>> plan = compile_hamilton_dqc(proc, capacities=(1, 1))
        >>> choice = compute_exact_hybrid_pareto(plan).best_for_budget(10)
        >>> runs = emit_cut_circuits(plan, choice, shots=1000, seed=0)
        >>> sum(runs.shots), runs.bell_pairs, round(runs.gamma_sq, 2)
        (1000, 0, 1.56)
    """
    part = plan.partition
    n_qubits = plan.scheduled_proc.n_qubits
    basis = "Z" * n_qubits if basis is None else basis
    if len(basis) != n_qubits or set(basis) - set("XYZ"):
        raise ValueError(f"basis needs one of X, Y, Z for each of {n_qubits} qubits, got {basis!r}")
    if initial_state is not None and initial_state.num_qubits != n_qubits:
        raise ValueError(f"initial_state has {initial_state.num_qubits} qubits, not {n_qubits}")
    if shots < 1:
        raise ValueError("shots must be at least 1")

    steps = 1 << level
    scale = 1.0 / steps
    cut = set(allocation.cut_block_indices)
    # One entry per cut rotation in a step, in the order they are applied.
    options: List[List[_Option]] = []
    gamma = 1.0
    for index in reversed(range(len(plan.blocks))):
        if index not in cut:
            continue
        for c, p in reversed(plan.blocks[index].terms):
            n_qpus = len(part.spanned_qpus(p))
            if n_qpus > 1:
                theta = 2.0 * math.pi * c.to_float() * scale
                options.append(_cut_options(theta, n_qpus))
                gamma *= q_party_pauli_cut_gamma(theta, n_qpus) ** steps

    rng = np.random.default_rng(seed)
    picks = np.empty((shots, steps, len(options)), dtype=np.int16)
    for i, opts in enumerate(options):
        weights = np.array([o.probability for o in opts])
        picks[:, :, i] = rng.choice(len(opts), size=(shots, steps), p=weights / weights.sum())
    if options:
        choices, repeats = np.unique(picks.reshape(shots, -1), axis=0, return_counts=True)
        choices = choices.reshape(len(choices), steps, len(options))
    else:
        choices, repeats = np.empty((1, steps, 0), dtype=np.int16), np.array([shots])

    circuits, signs, sign_bits = [], [], []
    bell_pairs = 0
    for choice in choices:
        picked = [[options[i][k] for i, k in enumerate(step)] for step in choice]
        n_sign_bits = sum(o.actions.count("M") for step in picked for o in step)
        qc, bell_pairs = _emit_run(plan, cut, picked, n_sign_bits, scale, basis, initial_state)
        circuits.append(qc)
        signs.append(math.prod(o.sign for step in picked for o in step))
        sign_bits.append(n_sign_bits)
    return CutCircuits(
        circuits, [int(r) for r in repeats], basis, gamma, bell_pairs, signs, sign_bits
    )


def _emit_run(
    plan: CompiledPlan,
    cut: set,
    picked: Sequence[Sequence[_Option]],
    n_sign_bits: int,
    scale: float,
    basis: str,
    initial_state: Optional[QuantumCircuit],
) -> Tuple[QuantumCircuit, int]:
    """The circuit for one set of choices, and the Bell pairs it uses."""
    part = plan.partition
    n_qubits = plan.scheduled_proc.n_qubits
    data = QuantumRegister(n_qubits, "q")
    n_links = max(1, part.n_qpus - 1)
    anc_a, anc_b = QuantumRegister(n_links, "bell_a"), QuantumRegister(n_links, "bell_b")
    sign_reg = ClassicalRegister(n_sign_bits, "sign")
    comm = ClassicalRegister(2 * n_links, "c_comm")
    meas = ClassicalRegister(n_qubits, "meas")
    qc = QuantumCircuit(data, anc_a, anc_b, *([sign_reg] if n_sign_bits else []), comm, meas)
    stats = dict.fromkeys(
        ("bell_pairs", "local_1q", "local_2q", "remote_bell_entanglers", "measurements"), 0
    )
    free_sign_bits = list(sign_reg)

    if initial_state is not None:
        qc.compose(initial_state, qubits=list(data), inplace=True)
    for step in picked:
        step = iter(step)
        for index in reversed(range(len(plan.blocks))):
            block = plan.blocks[index]
            if index not in cut:
                _emit_block(qc, data, part, block, scale, anc_a, anc_b, comm, True, stats)
                continue
            for c, p in reversed(block.terms):
                if part.is_local_pauli(p):
                    _emit_local_pauli_rotation(qc, data, p, c.to_float() * scale, stats)
                else:
                    _emit_cut_rotation(qc, data, part, p, next(step), free_sign_bits, stats)
    for q, ch in enumerate(basis):
        _apply_basis_to_z(qc, data[q], ch)
    qc.measure(data, meas)
    return qc, stats["bell_pairs"]
