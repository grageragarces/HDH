"""Turn a hybrid-cut HDH (Circuit or MBQC/Graphix) into runnable distributed subcircuits or patterns.

When `apply_hybrid_cut` or `hybrid_knapsack_cutter` marks some cross-QPU hyperedges
as classical quasiprobability cuts (``hybrid_mode == "circuit_cut"``,
``Realisation.PREDICTED``) while keeping heavier links on physical Bell pairs
(``EdgeRole.TELEGATE`` / ``EdgeRole.TELEDATA``), this module compiles the result into
executable distributed programs:

- **Qiskit (`to_hybrid_distributed_qiskit`):** kept cross-QPU gates and wire splits use
  real Bell pairs (as in `to_distributed_qiskit`), while cut 2-qubit gates, cut 3-qubit
  multi-QPU gates (``ccz``, ``ccx``/Toffoli, ``cswap``/Fredkin), and cut wire splits use
  zero Bell pairs via exact local quasiprobability decompositions. With
  ``joint_cutting=True`` (default), commuting/parallel cut gates across the same QPU
  pair are batched into exact Schmitt-Piveteau-Sutter Joint-LOCC groups (and pure
  ``CZ``/``CX``/``CY`` batches are further compressed by exact F2-rank factorization),
  achieving ``gamma = 2 * prod_k (1 + |sin(2*theta_k)|) - 1`` instead of ``prod_k (1 + 2|sin(2*theta_k)|)``.
- **Graphix MBQC (`to_hybrid_distributed_graphix`):** kept cross-QPU ``E`` (``CZ``)
  edges use shared Bell pairs (as in `to_distributed_graphix`), while cut ``E`` edges
  and cut teledata moves use zero Bell pairs via pure ``N/E/M/Z`` local QPDs. With
  ``joint_cutting=True`` (default), commuting cut ``E`` edges on each QPU pair are
  deferred, compressed via exact F2-rank factorization ``M = U_A V_B^T``, and cut
  jointly with ``gamma = 2^(r + 1) - 1`` instead of ``3^m``.

Both emitters support Monte Carlo sampling (``shots=N``, with ``O(r)`` analytic
sampling for large joint batches) and exact deterministic branch enumeration
(``exact=True``), and provide ``expectation_value`` reconstruction.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Clbit, Qubit

from hdh.converters._joint_qpd import (
    JointPauliTerm,
    bipartite_ccz_qpd,
    enumerate_joint_pauli_qpd,
    f2_factorize_bipartite,
    sample_joint_pauli_qpd,
    tripartite_ccz_qpd,
)
from hdh.converters.distributed_converter import (
    Communication,
    DistributedCircuit,
    _Distributor,
)
from hdh.converters.qiskit_converter import (
    _check_is_circuit,
    _ordered_operations,
    _rebuild_gate,
)
from hdh.hdh import EdgeRole, HDH, Hyperedge
from hdh.passes.hybrid_cut import HybridCutResult, _normalise_partitions_to_nodes


# ---------------------------------------------------------------------------
# 1. Exact Single-Gate, Wire, and Joint Cut Option Tables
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

    kind: str  # "pauli_rot", "wire_lo", "wire_locc", "mbqc_cz", "mbqc_wire", "ccz_2qpu", "ccz_3qpu"
    actions: Tuple[Any, ...]
    weight: float  # exact signed real QPD weight

    @property
    def sign(self) -> int:
        return 1 if self.weight >= 0.0 else -1

    @property
    def abs_weight(self) -> float:
        return abs(self.weight)


@dataclass(frozen=True)
class _JointSite:
    """One joint multi-gate QPD site: prod_k exp(-i * theta_k * Z_{u_k} x Z_{v_k})."""

    u_sets: Tuple[Tuple[int, ...], ...]
    v_sets: Tuple[Tuple[int, ...], ...]
    thetas: Tuple[float, ...]


_CutSite = Union[List[_CutOption], _JointSite]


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


@dataclass(frozen=True)
class _JointGateForm:
    """Canonical Z-frame representation of one 2-qubit gate for joint multi-gate batching.

    In the basis rotated by ``axis0`` (on ``q0``) and ``axis1`` (on ``q1``) to ``Z``,
    the gate equals ``post_z0 x post_z1 * exp(-i * theta * Z_0 x Z_1)``.
    When ``axis_i`` is ``None`` (``ch`` target or ``ecr`` control), ``pre_i`` / ``post_i``
    are used directly and that qubit cannot be shared with another gate in the same batch.
    """

    theta: float
    axis0: Optional[str]
    axis1: Optional[str]
    post_z0: Tuple[Tuple[str, Tuple[float, ...]], ...]
    post_z1: Tuple[Tuple[str, Tuple[float, ...]], ...]
    pre0: Tuple[Tuple[str, Tuple[float, ...]], ...]
    pre1: Tuple[Tuple[str, Tuple[float, ...]], ...]
    post0: Tuple[Tuple[str, Tuple[float, ...]], ...]
    post1: Tuple[Tuple[str, Tuple[float, ...]], ...]
    is_cz_equiv: bool


def _basis_to_z_ops(axis: str) -> Tuple[Tuple[str, Tuple[float, ...]], ...]:
    if axis == "Z":
        return ()
    if axis == "X":
        return (("h", ()),)
    if axis == "Y":
        return (("sdg", ()), ("h", ()))
    raise ValueError(axis)


def _basis_from_z_ops(axis: str) -> Tuple[Tuple[str, Tuple[float, ...]], ...]:
    if axis == "Z":
        return ()
    if axis == "X":
        return (("h", ()),)
    if axis == "Y":
        return (("h", ()), ("s", ()))
    raise ValueError(axis)


def _joint_gate_form(name: str, params: Optional[Tuple[float, ...]]) -> Optional[_JointGateForm]:
    """Return ``_JointGateForm`` for any single-rotation 2-qubit gate, else ``None``."""
    g = name.lower()
    if g in ("swap", "iswap"):
        return None
    theta = float(params[0]) if params else 0.0

    def _pure(ax0: str, ax1: str, th: float, pz0=(), pz1=(), cz_eq=False) -> _JointGateForm:
        return _JointGateForm(
            theta=th,
            axis0=ax0,
            axis1=ax1,
            post_z0=pz0,
            post_z1=pz1,
            pre0=_basis_to_z_ops(ax0),
            pre1=_basis_to_z_ops(ax1),
            post0=pz0 + _basis_from_z_ops(ax0),
            post1=pz1 + _basis_from_z_ops(ax1),
            is_cz_equiv=cz_eq,
        )

    if g in ("rzz", "zz"):
        return _pure("Z", "Z", 0.5 * theta)
    if g in ("rxx", "xx"):
        return _pure("X", "X", 0.5 * theta)
    if g in ("ryy", "yy"):
        return _pure("Y", "Y", 0.5 * theta)
    if g == "rzx":
        return _pure("Z", "X", 0.5 * theta)
    if g == "rxz":
        return _pure("X", "Z", 0.5 * theta)
    if g == "ryz":
        return _pure("Y", "Z", 0.5 * theta)
    if g == "rxy":
        return _pure("X", "Y", 0.5 * theta)
    if g in ("cp", "cphase", "cu1"):
        return _pure("Z", "Z", -0.25 * theta, (("rz", (0.5 * theta,)),), (("rz", (0.5 * theta,)),))
    if g == "cz":
        return _pure("Z", "Z", -0.25 * math.pi, (("s", ()),), (("s", ()),), cz_eq=True)
    if g in ("cx", "cnot"):
        return _pure("Z", "X", -0.25 * math.pi, (("s", ()),), (("s", ()),), cz_eq=True)
    if g == "cy":
        return _pure("Z", "Y", -0.25 * math.pi, (("s", ()),), (("s", ()),), cz_eq=True)
    if g == "cs":
        return _pure("Z", "Z", -0.125 * math.pi, (("t", ()),), (("t", ()),))
    if g == "csdg":
        return _pure("Z", "Z", 0.125 * math.pi, (("tdg", ()),), (("tdg", ()),))
    if g == "csx":
        return _pure("Z", "X", -0.125 * math.pi, (("t", ()),), (("t", ()),))
    if g == "crz":
        return _pure("Z", "Z", -0.25 * theta, (), (("rz", (0.5 * theta,)),))
    if g == "crx":
        return _pure("Z", "X", -0.25 * theta, (), (("rz", (0.5 * theta,)),))
    if g == "cry":
        return _pure("Z", "Y", -0.25 * theta, (), (("rz", (0.5 * theta,)),))
    if g == "ch":
        return _JointGateForm(
            theta=-0.25 * math.pi,
            axis0="Z",
            axis1=None,
            post_z0=(("s", ()),),
            post_z1=(),
            pre0=(),
            pre1=(("ry", (-0.25 * math.pi,)),),
            post0=(("s", ()),),
            post1=(("s", ()), ("ry", (0.25 * math.pi,))),
            is_cz_equiv=False,
        )
    if g == "ecr":
        return _JointGateForm(
            theta=0.25 * math.pi,
            axis0=None,
            axis1="X",
            post_z0=(),
            post_z1=(),
            pre0=(),
            pre1=(("h", ()),),
            post0=(("x", ()),),
            post1=(("h", ()),),
            is_cz_equiv=False,
        )
    return None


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


def _ccz_2qpu_options() -> List[_CutOption]:
    return [
        _CutOption("ccz_2qpu", (pair_act, lone_act), w)
        for w, pair_act, lone_act in bipartite_ccz_qpd()
    ]


def _ccz_3qpu_options() -> List[_CutOption]:
    return [
        _CutOption("ccz_3qpu", (a0, a1, a2), w)
        for w, a0, a1, a2 in tripartite_ccz_qpd()
    ]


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


def _enumerate_sites(
    sites: Sequence[_CutSite],
) -> Tuple[List[List[Any]], List[float], float]:
    """Deterministically enumerate all combinations across mixed discrete & joint sites."""
    per_site: List[List[Tuple[Any, float]]] = []
    gamma = 1.0
    for site in sites:
        if isinstance(site, _JointSite):
            terms = enumerate_joint_pauli_qpd(site.u_sets, site.v_sets, site.thetas)
            per_site.append([(t, t.weight) for t in terms])
            gamma *= sum(abs(t.weight) for t in terms)
        else:
            per_site.append([(o, o.weight) for o in site])
            gamma *= sum(o.abs_weight for o in site)

    combos: List[List[Any]] = []
    weights: List[float] = []
    for prod in itertools.product(*per_site):
        w = math.prod(item_w for _, item_w in prod)
        if abs(w) < 1e-15:
            continue
        combos.append([item for item, _ in prod])
        weights.append(float(w))
    return combos, weights, float(gamma)


def _sample_sites(
    sites: Sequence[_CutSite],
    shots: int,
    rng: np.random.Generator,
) -> Tuple[List[List[Any]], List[int], List[float], float]:
    """Sample ``shots`` combinations across mixed discrete & joint sites with deduplication.

    Uses ``O(r)``-per-shot analytic rejection sampling for large joint sites (``r > 4``).
    Returns ``(unique_combos, repeat_counts, estimator_scales, total_gamma)``.
    """
    per_site_draws: List[List[Tuple[Any, float]]] = []
    gamma = 1.0
    for site in sites:
        if isinstance(site, _JointSite):
            u_terms, u_cnts, s_gamma = sample_joint_pauli_qpd(
                site.u_sets, site.v_sets, site.thetas, shots, rng
            )
            gamma *= s_gamma
            expanded: List[Tuple[Any, float]] = []
            for t, c in zip(u_terms, u_cnts):
                expanded.extend([(t, float(t.weight))] * c)
            perm = rng.permutation(shots)
            per_site_draws.append([expanded[int(idx)] for idx in perm])
        else:
            abs_w = np.array([o.abs_weight for o in site], dtype=float)
            s_gamma = float(abs_w.sum())
            gamma *= s_gamma
            picks = rng.choice(len(site), size=shots, p=abs_w / s_gamma)
            per_site_draws.append([(site[int(k)], float(site[int(k)].sign)) for k in picks])

    combo_counts: Counter = Counter()
    combo_scales: Dict[Tuple[Any, ...], float] = {}
    for s_idx in range(shots):
        items = tuple(per_site_draws[m][s_idx][0] for m in range(len(sites)))
        scale = math.prod(per_site_draws[m][s_idx][1] for m in range(len(sites)))
        combo_counts[items] += 1
        combo_scales[items] = float(scale)

    unique_combos = [list(k) for k in combo_counts]
    repeats = [int(combo_counts[k]) for k in combo_counts]
    scales = [combo_scales[k] for k in combo_counts]
    return unique_combos, repeats, scales, float(gamma)


# ---------------------------------------------------------------------------
# 2. Local Qiskit Helpers for QPD Gate, Multi-Qubit Parity, & Wire Operations
# ---------------------------------------------------------------------------


def _apply_1q_gate_tuple(
    qc: QuantumCircuit, qubit: Qubit, ops: Sequence[Tuple[str, Tuple[float, ...]]]
) -> None:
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


def _apply_local_pauli_z_rot(qc: QuantumCircuit, qubits: Sequence[Qubit], sign: int) -> None:
    """Apply local ``exp(sign * i * pi/4 * Z_{qubits})`` using zero ancillas.

    ``sign = +1`` -> ``exp(+i * pi/4 * Z_S)`` (``rz(-pi/2)``);
    ``sign = -1`` -> ``exp(-i * pi/4 * Z_S)`` (``rz(+pi/2)``).
    """
    if not qubits:
        return
    phi = -0.5 * math.pi if sign > 0 else 0.5 * math.pi
    if len(qubits) == 1:
        qc.rz(phi, qubits[0])
        return
    for i in range(len(qubits) - 1):
        qc.cx(qubits[i], qubits[i + 1])
    qc.rz(phi, qubits[-1])
    for i in range(len(qubits) - 2, -1, -1):
        qc.cx(qubits[i], qubits[i + 1])


def _prepare_eigenstate(qc: QuantumCircuit, qubit: Qubit, basis: str, eigen_idx: int) -> None:
    """Prepare the ``eigen_idx`` (0 -> +1, 1 -> -1) eigenstate of ``basis`` starting from ``|0>``."""
    if eigen_idx == 1:
        qc.x(qubit)
    if basis == "X":
        qc.h(qubit)
    elif basis == "Y":
        qc.h(qubit)
        qc.s(qubit)


def _apply_tripartite_ccz_1q_action(
    qc: QuantumCircuit, qubit: Qubit, action: str, sign_bit: Optional[Clbit] = None
) -> None:
    """Apply one single-qubit action from ``tripartite_ccz_qpd``."""
    if action == "I":
        return
    if action == "Z":
        qc.z(qubit)
    elif action == "S":
        qc.s(qubit)
    elif action == "Sdg":
        qc.sdg(qubit)
    elif action == "T":
        qc.t(qubit)
    elif action == "Tdg":
        qc.tdg(qubit)
    elif action == "T_Z":
        qc.t(qubit); qc.z(qubit)
    elif action == "Tdg_Z":
        qc.tdg(qubit); qc.z(qubit)
    elif action == "T_S":
        qc.t(qubit); qc.s(qubit)
    elif action == "T_Sdg":
        qc.t(qubit); qc.sdg(qubit)
    elif action == "Tdg_S":
        qc.tdg(qubit); qc.s(qubit)
    elif action == "Tdg_Sdg":
        qc.tdg(qubit); qc.sdg(qubit)
    elif action == "M_Z":
        assert sign_bit is not None
        qc.measure(qubit, sign_bit)
    elif action == "T_M_Z":
        assert sign_bit is not None
        qc.t(qubit); qc.measure(qubit, sign_bit)
    elif action == "Tdg_M_Z":
        assert sign_bit is not None
        qc.tdg(qubit); qc.measure(qubit, sign_bit)
    else:
        raise ValueError(f"Unknown 3-QPU CCZ 1q action {action!r}")


# ---------------------------------------------------------------------------
# 3. Runnable Hybrid Distributed Qiskit Circuits
# ---------------------------------------------------------------------------


@dataclass
class HybridDistributedCircuits:
    """Runnable ensemble of distributed Qiskit circuits for a hybrid-cut Circuit HDH.

    Kept cross-QPU gates and wire transfers use real Bell pairs (``BELL_LABEL``), while
    cut edges use zero Bell pairs via local quasiprobability decompositions (including
    joint multi-gate LOCC groups, F2-rank compression, and 2-/3-QPU 3-qubit gates).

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
        sample_scales: Optional per-circuit real estimator scales in sampled mode (defaults to ``signs``).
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
    sample_scales: Optional[List[float]] = None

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

        scales = (
            self.sample_scales
            if self.sample_scales is not None
            else [float(s) for s in self.signs]
        )
        total = 0.0
        total_sq = 0.0
        runs = 0
        for scale, n_sb, mbits, res in zip(
            scales, self.sign_bits, self.meas_bit_indices, counts
        ):
            bits = list(range(n_sb)) + [mbits[q] for q in measured_qubits]
            for key, cnt in res.items():
                outcome = key.replace(" ", "")[::-1]
                parity = sum(outcome[b] == "1" for b in bits)
                val = scale * ((-1.0) ** parity)
                total += val * cnt
                total_sq += (val * val) * cnt
                runs += cnt
        n_eff = max(1, runs)
        mean = total / n_eff
        var = max(0.0, (total_sq / n_eff) - mean * mean)
        return float(self.gamma * mean), float(self.gamma * math.sqrt(var / n_eff))


def _is_circuit_cut_edge(hdh: HDH, edge: Hyperedge) -> bool:
    return hdh.edge_metadata.get(edge, {}).get("hybrid_mode") == "circuit_cut"


@dataclass
class _PendingQiskitGate:
    op: Any
    q_lo: int
    q_hi: int
    form: _JointGateForm
    swapped: bool  # True if op.qubits[0] was on dev_hi and op.qubits[1] on dev_lo
    time: int

    @property
    def axis_lo(self) -> Optional[str]:
        return self.form.axis1 if self.swapped else self.form.axis0

    @property
    def axis_hi(self) -> Optional[str]:
        return self.form.axis0 if self.swapped else self.form.axis1

    @property
    def pre_lo(self) -> Tuple[Tuple[str, Tuple[float, ...]], ...]:
        return self.form.pre1 if self.swapped else self.form.pre0

    @property
    def pre_hi(self) -> Tuple[Tuple[str, Tuple[float, ...]], ...]:
        return self.form.pre0 if self.swapped else self.form.pre1

    @property
    def post_lo(self) -> Tuple[Tuple[str, Tuple[float, ...]], ...]:
        return self.form.post1 if self.swapped else self.form.post0

    @property
    def post_hi(self) -> Tuple[Tuple[str, Tuple[float, ...]], ...]:
        return self.form.post0 if self.swapped else self.form.post1

    @property
    def post_z_lo(self) -> Tuple[Tuple[str, Tuple[float, ...]], ...]:
        return self.form.post_z1 if self.swapped else self.form.post_z0

    @property
    def post_z_hi(self) -> Tuple[Tuple[str, Tuple[float, ...]], ...]:
        return self.form.post_z0 if self.swapped else self.form.post_z1


class _PendingQiskitGroup:
    def __init__(self, pair: Tuple[int, int]) -> None:
        self.pair = pair
        self.entries: List[_PendingQiskitGate] = []
        self.qubit_axis: Dict[int, Optional[str]] = {}

    def can_accept(self, gate: _PendingQiskitGate) -> bool:
        for q, ax in ((gate.q_lo, gate.axis_lo), (gate.q_hi, gate.axis_hi)):
            if q in self.qubit_axis:
                if ax is None or self.qubit_axis[q] is None or self.qubit_axis[q] != ax:
                    return False
        return True

    def add(self, gate: _PendingQiskitGate) -> None:
        self.entries.append(gate)
        self.qubit_axis[gate.q_lo] = gate.axis_lo
        self.qubit_axis[gate.q_hi] = gate.axis_hi


class _HybridQiskitDistributor(_Distributor):
    """Subclass of `_Distributor` replacing ``hybrid_mode == 'circuit_cut'`` edges with
    exact local QPD operations (including joint multi-gate LOCC groups and 2-/3-QPU
    3-qubit gates) while keeping non-cut cross-QPU edges on Bell pairs."""

    def __init__(
        self,
        hdh: HDH,
        partitions: Sequence[Set[str]],
        allowed: Set[str],
        picked_items: Optional[List[Any]],
        wire_cut_mode: str,
        append_basis: Optional[str],
        joint_cutting: bool = True,
        exact_chunk_size: Optional[int] = None,
    ) -> None:
        super().__init__(hdh, partitions, allowed)
        self.wire_cut_mode = wire_cut_mode
        self.append_basis = append_basis
        self.joint_cutting = joint_cutting
        self.exact_chunk_size = exact_chunk_size
        self.collect_mode = picked_items is None
        self.collected_sites: List[_CutSite] = []
        self._picked_iter = iter(picked_items) if picked_items is not None else None
        self.qpd_sign_bits: List[Clbit] = []
        self.local_qpd_ancilla: Dict[int, Qubit] = {}
        self.pending_joint: Dict[Tuple[int, int], _PendingQiskitGroup] = {}

    def _next_option(self, opts: List[_CutOption]) -> _CutOption:
        if self.collect_mode:
            self.collected_sites.append(opts)
            return opts[0]
        assert self._picked_iter is not None
        return next(self._picked_iter)

    def _next_joint_term(self, site: _JointSite) -> JointPauliTerm:
        if self.collect_mode:
            self.collected_sites.append(site)
            return JointPauliTerm((), (), ("I", ()), ("I", ()), 1.0)
        assert self._picked_iter is not None
        return next(self._picked_iter)

    def _new_qpd_sign_bit(self) -> Clbit:
        bit = Clbit()
        self.qc.add_bits([bit])
        self.qpd_sign_bits.append(bit)
        return bit

    def _get_local_ancilla(self, device: int) -> Qubit:
        """Return a reusable local |0> ancilla qubit on ``device`` (zero Bell pairs)."""
        anc = self.local_qpd_ancilla.get(device)
        if anc is None:
            anc = Qubit()
            self.qc.add_bits([anc])
            self.device_of.append(device)
            self.local_qpd_ancilla[device] = anc
        return anc

    def _apply_local_parity_mz(self, qbits: Sequence[Qubit], device: int) -> None:
        """Apply non-destructive ``M_{Z_S}`` on ``device`` (zero ancillas if ``|S|==1``)."""
        if not qbits:
            return
        sbit = self._new_qpd_sign_bit()
        if len(qbits) == 1:
            self.qc.measure(qbits[0], sbit)
            return
        anc = self._get_local_ancilla(device)
        for qb in qbits:
            self.qc.cx(qb, anc)
        self.qc.measure(anc, sbit)
        self.qc.reset(anc)

    def _apply_joint_side_op(
        self,
        op: Tuple[str, Tuple[int, ...]],
        device: int,
    ) -> None:
        kind, q_indices = op
        if kind == "I" or not q_indices:
            return
        qbits = [self.at[q][1] for q in q_indices]
        if kind == "Rz_pos":
            _apply_local_pauli_z_rot(self.qc, qbits, +1)
        elif kind == "Rz_neg":
            _apply_local_pauli_z_rot(self.qc, qbits, -1)
        elif kind == "M":
            self._apply_local_parity_mz(qbits, device)
        else:
            raise ValueError(f"Unknown joint QPD side op {kind!r}")

    def _emit_joint_site(
        self,
        u_sets: Sequence[Tuple[int, ...]],
        v_sets: Sequence[Tuple[int, ...]],
        thetas: Sequence[float],
        dev_lo: int,
        dev_hi: int,
    ) -> None:
        r = len(thetas)
        if r == 0:
            return
        chunk = self.exact_chunk_size if (self.exact_chunk_size is not None and r > self.exact_chunk_size) else r
        for start in range(0, r, chunk):
            end = min(r, start + chunk)
            site = _JointSite(
                tuple(u_sets[start:end]),
                tuple(v_sets[start:end]),
                tuple(thetas[start:end]),
            )
            term = self._next_joint_term(site)
            for q in term.z_a:
                self.qc.z(self.at[q][1])
            for q in term.z_b:
                self.qc.z(self.at[q][1])
            self._apply_joint_side_op(term.op_a, dev_lo)
            self._apply_joint_side_op(term.op_b, dev_hi)

    def _emit_single_cut_2q(self, op) -> None:
        q0_idx, q1_idx = op.qubits
        q0_bit = self.at[q0_idx][1]
        q1_bit = self.at[q1_idx][1]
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

    def _flush_pair(self, pair: Tuple[int, int]) -> None:
        grp = self.pending_joint.pop(pair, None)
        if grp is None or not grp.entries:
            return
        if len(grp.entries) == 1:
            self._emit_single_cut_2q(grp.entries[0].op)
            return

        dev_lo, dev_hi = pair
        all_cz_equiv = all(e.form.is_cz_equiv for e in grp.entries) and all(
            ax is not None for ax in grp.qubit_axis.values()
        )
        if all_cz_equiv:
            # Rotate each qubit once to Z, apply exact F2-rank compressed CZ QPD, rotate back!
            for q, ax in sorted(grp.qubit_axis.items()):
                assert ax is not None
                _apply_basis_to_z(self.qc, self.at[q][1], ax)
            u_sets, v_sets = f2_factorize_bipartite([(e.q_lo, e.q_hi) for e in grp.entries])
            for u, v in zip(u_sets, v_sets):
                _apply_local_pauli_z_rot(self.qc, [self.at[q][1] for q in u], -1)
                _apply_local_pauli_z_rot(self.qc, [self.at[q][1] for q in v], -1)
            self._emit_joint_site(
                u_sets, v_sets, [-0.25 * math.pi] * len(u_sets), dev_lo, dev_hi
            )
            for q, ax in sorted(grp.qubit_axis.items()):
                assert ax is not None
                _apply_basis_from_z(self.qc, self.at[q][1], ax)
            return

        # General commuting batch of 2-qubit Pauli rotations across (dev_lo, dev_hi)
        # Apply pre-rotations once per shared axis qubit (or directly for unshared non-diagonal gates)
        handled_pre: Set[int] = set()
        for q, ax in sorted(grp.qubit_axis.items()):
            if ax is not None:
                _apply_basis_to_z(self.qc, self.at[q][1], ax)
                handled_pre.add(q)
        for e in grp.entries:
            if e.q_lo not in handled_pre:
                _apply_1q_gate_tuple(self.qc, self.at[e.q_lo][1], e.pre_lo)
            if e.q_hi not in handled_pre:
                _apply_1q_gate_tuple(self.qc, self.at[e.q_hi][1], e.pre_hi)

        u_sets = [(e.q_lo,) for e in grp.entries]
        v_sets = [(e.q_hi,) for e in grp.entries]
        thetas = [e.form.theta for e in grp.entries]
        self._emit_joint_site(u_sets, v_sets, thetas, dev_lo, dev_hi)

        for e in grp.entries:
            if e.q_lo in handled_pre:
                _apply_1q_gate_tuple(self.qc, self.at[e.q_lo][1], e.post_z_lo)
            else:
                _apply_1q_gate_tuple(self.qc, self.at[e.q_lo][1], e.post_lo)
            if e.q_hi in handled_pre:
                _apply_1q_gate_tuple(self.qc, self.at[e.q_hi][1], e.post_z_hi)
            else:
                _apply_1q_gate_tuple(self.qc, self.at[e.q_hi][1], e.post_hi)
        for q, ax in sorted(grp.qubit_axis.items()):
            if ax is not None:
                _apply_basis_from_z(self.qc, self.at[q][1], ax)

    def _flush_touching(self, qubits: Iterable[int], exclude_pair: Optional[Tuple[int, int]] = None) -> None:
        qset = set(qubits)
        to_flush = [
            pair
            for pair in sorted(self.pending_joint)
            if pair != exclude_pair and (qset & set(self.pending_joint[pair].qubit_axis))
        ]
        for pair in to_flush:
            self._flush_pair(pair)

    def _flush_all(self) -> None:
        for pair in sorted(list(self.pending_joint)):
            self._flush_pair(pair)

    def _emit_wire_cut_transfer(
        self,
        src_bit: Qubit,
        src_dev: int,
        dst_bit: Qubit,
        dst_dev: int,
        wire_label: str,
        time: int,
        reset_src: bool = False,
    ) -> None:
        """Execute one wire-cut QPD transfer from ``src_bit`` to ``dst_bit`` (which starts in ``|0>``)."""
        opt = self._next_option(_wire_cut_options(self.wire_cut_mode))
        if opt.kind == "wire_lo":
            basis, eigen_idx = opt.actions
            if basis == "I":
                if reset_src:
                    self.qc.reset(src_bit)
                _prepare_eigenstate(self.qc, dst_bit, "Z", eigen_idx)
            else:
                sbit = self._new_qpd_sign_bit()
                _apply_basis_to_z(self.qc, src_bit, basis)
                self.qc.measure(src_bit, sbit)
                if reset_src:
                    self.qc.reset(src_bit)
                _prepare_eigenstate(self.qc, dst_bit, basis, eigen_idx)
        else:
            basis, flip = opt.actions
            cbit = self._new_clbit()
            _apply_basis_to_z(self.qc, src_bit, basis)
            self.qc.measure(src_bit, cbit)
            if reset_src:
                self.qc.reset(src_bit)
            self.communications.append(
                Communication("classical", src_dev, dst_dev, wire_label, time)
            )
            if basis == "Z":
                if flip:
                    self.qc.x(dst_bit)
                with self.qc.if_test((cbit, 1)):
                    self.qc.x(dst_bit)
            elif basis == "X":
                self.qc.h(dst_bit)
                with self.qc.if_test((cbit, 1)):
                    self.qc.z(dst_bit)
            else:  # Y
                self.qc.h(dst_bit)
                self.qc.s(dst_bit)
                with self.qc.if_test((cbit, 1)):
                    self.qc.z(dst_bit)

    def _move_with_edge(self, q: int, target: int, time: int, edge: Hyperedge) -> None:
        source, old_qubit = self.at[q]
        if source == target:
            return
        self._flush_touching([q])
        if not _is_circuit_cut_edge(self.hdh, edge):
            self._move(q, target, time)
            return

        new_qubit = self.slot[target, q]
        if new_qubit in self.measured:
            self.qc.reset(new_qubit)
            self.measured.discard(new_qubit)
        self._emit_wire_cut_transfer(old_qubit, source, new_qubit, target, f"q{q}", time)
        self.measured.add(old_qubit)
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

    def _measure(self, op) -> None:
        self._flush_touching(op.qubits)
        super()._measure(op)

    def _single_qubit_gate(self, op) -> None:
        (q,), (time,) = op.qubits, op.qubit_times
        self._flush_touching([q])
        device = self._step(q, time)
        self._apply(op, _rebuild_gate(op), [self.at[q][1]], device, time)

    def _emit_cut_ccz(self, q0: int, q1: int, q2: int) -> None:
        """Emit exact zero-Bell-pair QPD for 2-QPU (gamma=3) or 3-QPU (gamma=5.5+sqrt(2)) CCZ."""
        devs = [self.at[q][0] for q in (q0, q1, q2)]
        qbits = [self.at[q][1] for q in (q0, q1, q2)]
        unique_devs = sorted(set(devs))
        if len(unique_devs) == 1:
            self.qc.ccz(qbits[0], qbits[1], qbits[2])
            return
        if len(unique_devs) == 2:
            # Find the device owning 2 qubits and the device owning 1 qubit
            if devs[0] == devs[1]:
                p0, p1, lone, dev_pair = qbits[0], qbits[1], qbits[2], devs[0]
            elif devs[0] == devs[2]:
                p0, p1, lone, dev_pair = qbits[0], qbits[2], qbits[1], devs[0]
            else:
                p0, p1, lone, dev_pair = qbits[1], qbits[2], qbits[0], devs[1]
            opt = self._next_option(_ccz_2qpu_options())
            pair_act, lone_act = opt.actions
            if pair_act == "CS":
                self.qc.cs(p0, p1)
            elif pair_act == "CSdg":
                self.qc.csdg(p0, p1)
            elif pair_act == "CZ":
                self.qc.cz(p0, p1)
            elif pair_act == "M_CZ":
                sbit = self._new_qpd_sign_bit()
                anc = self._get_local_ancilla(dev_pair)
                self.qc.ccx(p0, p1, anc)
                self.qc.measure(anc, sbit)
                self.qc.reset(anc)
            if lone_act == "S":
                self.qc.s(lone)
            elif lone_act == "Sdg":
                self.qc.sdg(lone)
            elif lone_act == "Z":
                self.qc.z(lone)
            elif lone_act == "M_Z":
                sbit = self._new_qpd_sign_bit()
                self.qc.measure(lone, sbit)
            return

        # 3-QPU CCZ: exact 35-option nested QPD (gamma = 5.5 + sqrt(2)), pure 1q per QPU!
        opt = self._next_option(_ccz_3qpu_options())
        for qb, act in zip(qbits, opt.actions):
            sbit = self._new_qpd_sign_bit() if "M_Z" in act else None
            _apply_tripartite_ccz_1q_action(self.qc, qb, act, sbit)

    def _emit_cut_3q_gate(self, op, time: int) -> None:
        g = op.name.lower()
        q0, q1, q2 = op.qubits
        if g == "ccz":
            self._emit_cut_ccz(q0, q1, q2)
            return
        if g in ("ccx", "toffoli"):
            t_bit = self.at[q2][1]
            self.qc.h(t_bit)
            self._emit_cut_ccz(q0, q1, q2)
            self.qc.h(t_bit)
            return
        if g in ("cswap", "fredkin"):
            dev_c, c_bit = self.at[q0]
            dev_t1, t1_bit = self.at[q1]
            dev_t2, t2_bit = self.at[q2]
            if dev_t1 == dev_t2 == dev_c:
                self.qc.cswap(c_bit, t1_bit, t2_bit)
                return
            if dev_t1 == dev_t2:
                # Targets co-located: local CX + bipartite CCX + local CX (gamma = 3)
                self.qc.cx(t2_bit, t1_bit)
                self.qc.h(t2_bit)
                self._emit_cut_ccz(q0, q1, q2)
                self.qc.h(t2_bit)
                self.qc.cx(t2_bit, t1_bit)
                return
            if dev_c == dev_t1 or dev_c == dev_t2:
                # 2 QPUs with targets split: wire-cut lone target to pair QPU, run local CSWAP, wire-cut back
                other_t_bit = t1_bit if dev_c == dev_t1 else t2_bit
                lone_idx, lone_dev, lone_bit = (
                    (q2, dev_t2, t2_bit) if dev_c == dev_t1 else (q1, dev_t1, t1_bit)
                )
                anc = self._get_local_ancilla(dev_c)
                self._emit_wire_cut_transfer(
                    lone_bit, lone_dev, anc, dev_c, f"q{lone_idx}", time, reset_src=True
                )
                self.qc.cswap(c_bit, other_t_bit, anc)
                self._emit_wire_cut_transfer(
                    anc, dev_c, lone_bit, lone_dev, f"q{lone_idx}", time, reset_src=True
                )
                return
            # 3 QPUs: cut CX(t2, t1) + 3-QPU cut CCX(c, t1, t2) + cut CX(t2, t1)
            for _ in range(1):
                spec = _gate_to_pauli_rot_specs("cx", None)[0]
                opt = self._next_option(_pauli_rot_options(spec))
                _apply_1q_gate_tuple(self.qc, t2_bit, spec.pre0)
                _apply_1q_gate_tuple(self.qc, t1_bit, spec.pre1)
                a0, a1 = opt.actions
                _apply_pauli_action(self.qc, t2_bit, spec.p0, a0, self._new_qpd_sign_bit() if a0 == "M" else None)
                _apply_pauli_action(self.qc, t1_bit, spec.p1, a1, self._new_qpd_sign_bit() if a1 == "M" else None)
                _apply_1q_gate_tuple(self.qc, t2_bit, spec.post0)
                _apply_1q_gate_tuple(self.qc, t1_bit, spec.post1)
            self.qc.h(t2_bit)
            self._emit_cut_ccz(q0, q1, q2)
            self.qc.h(t2_bit)
            for _ in range(1):
                spec = _gate_to_pauli_rot_specs("cx", None)[0]
                opt = self._next_option(_pauli_rot_options(spec))
                _apply_1q_gate_tuple(self.qc, t2_bit, spec.pre0)
                _apply_1q_gate_tuple(self.qc, t1_bit, spec.pre1)
                a0, a1 = opt.actions
                _apply_pauli_action(self.qc, t2_bit, spec.p0, a0, self._new_qpd_sign_bit() if a0 == "M" else None)
                _apply_pauli_action(self.qc, t1_bit, spec.p1, a1, self._new_qpd_sign_bit() if a1 == "M" else None)
                _apply_1q_gate_tuple(self.qc, t2_bit, spec.post0)
                _apply_1q_gate_tuple(self.qc, t1_bit, spec.post1)
            return
        raise NotImplementedError(
            f"Hybrid circuit-cut emission does not support 3-qubit gate {op.name!r}."
        )

    def _multi_qubit_gate(self, op) -> None:
        if op.conditional:
            self._flush_touching(op.qubits)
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
            self._emit_cut_gate(op, gate_time, before, after)
        else:
            self._flush_touching(op.qubits)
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
            if self.at[q][0] != post_dev:
                self._flush_touching([q])
            self._move(q, post_dev, gate_time)
        # Stage 3 transitions (may be wire cuts too)
        for q in op.qubits:
            self._step(q, end)

    def _emit_cut_gate(
        self, op, gate_time: int, before: List[int], after: List[int]
    ) -> None:
        """Emit a cut 2- or 3-qubit gate with zero Bell pairs (joint-batched when eligible)."""
        if len(op.qubits) == 3:
            self._flush_touching(op.qubits)
            self._emit_cut_3q_gate(op, gate_time)
            return

        if len(op.qubits) != 2:
            raise NotImplementedError(
                f"Hybrid circuit-cut emission only supports 2- and 3-qubit cut gates, got {op.name!r} on {len(op.qubits)} qubits."
            )

        q0_idx, q1_idx = op.qubits
        dev0, q0_bit = self.at[q0_idx]
        dev1, q1_bit = self.at[q1_idx]

        if op.name.lower() == "swap":
            self._flush_touching(op.qubits)
            opt0 = self._next_option(_wire_cut_options(self.wire_cut_mode))
            opt1 = self._next_option(_wire_cut_options(self.wire_cut_mode))
            self._emit_cut_swap(q0_idx, q1_idx, q0_bit, q1_bit, opt0, opt1, gate_time)
            return

        # Try batching into a Joint Multi-Gate LOCC group when enabled and devices are fixed!
        form = _joint_gate_form(op.name, op.params) if self.joint_cutting else None
        if form is not None and dev0 != dev1 and after == before:
            pair = (dev0, dev1) if dev0 < dev1 else (dev1, dev0)
            swapped = dev0 > dev1
            q_lo, q_hi = (q1_idx, q0_idx) if swapped else (q0_idx, q1_idx)
            pending_gate = _PendingQiskitGate(op, q_lo, q_hi, form, swapped, gate_time)
            self._flush_touching(op.qubits, exclude_pair=pair)
            grp = self.pending_joint.get(pair)
            if grp is not None and not grp.can_accept(pending_gate):
                self._flush_pair(pair)
                grp = None
            if grp is None:
                grp = _PendingQiskitGroup(pair)
                self.pending_joint[pair] = grp
            grp.add(pending_gate)
            return

        self._flush_touching(op.qubits)
        self._emit_single_cut_2q(op)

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
        self._flush_all()

        for d, qubits in enumerate(self.comm):
            if qubits:
                self.qc.add_register(QuantumRegister(name=f"qpu{d}_comm", bits=qubits))
        for d, anc in sorted(self.local_qpd_ancilla.items()):
            self.qc.add_register(QuantumRegister(name=f"qpu{d}_qpd", bits=[anc]))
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

        device_of_map = {q: d for q, d in zip(self.qc.qubits, self.device_of)}
        if self.qpd_sign_bits:
            sign_reg = ClassicalRegister(name="qpd_sign", bits=self.qpd_sign_bits)
            other_cregs = list(self.qc.cregs)
            new_qc = QuantumCircuit(*self.qc.qregs, sign_reg, *other_cregs)
            new_qc.compose(
                self.qc,
                qubits=list(self.qc.qubits),
                clbits=list(self.qc.clbits),
                inplace=True,
            )
            self.qc = new_qc

        final_device_of = [device_of_map[q] for q in self.qc.qubits]
        meas_indices = [self.qc.find_bit(cb).index for cb in meas_bits]
        dc = DistributedCircuit(
            circuit=self.qc,
            communications=self.communications,
            device_of=final_device_of,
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
    joint_cutting: bool = True,
    max_joint_group_size: int = 4,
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
        joint_cutting: If ``True`` (default), batches commuting/parallel cut gates on each
            QPU pair into Schmitt-Piveteau-Sutter Joint-LOCC groups (and compresses pure
            ``CZ``/``CX``/``CY`` batches via exact F2-rank factorization). Set ``False`` to
            cut every gate independently.
        max_joint_group_size: Maximum rank per joint group when ``exact=True`` (default ``4``;
            larger batches are split cleanly into chunks of this size). Ignored in sampled
            mode (``exact=False``), which uses ``O(r)`` analytic rejection sampling for any rank.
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
    if max_joint_group_size < 1:
        raise ValueError(f"max_joint_group_size must be >= 1, got {max_joint_group_size!r}.")

    from hdh.hdh import _coerce

    allowed = {_coerce(EdgeRole, p, "communication primitive") for p in primitives}
    exact_chunk = max_joint_group_size if exact else None

    # Pass 1: dry run to discover all cut sites (discrete & joint) in execution order
    probe = _HybridQiskitDistributor(
        hdh, parts, allowed, None, wire_cut_mode, basis, joint_cutting, exact_chunk
    )
    probe.run_hybrid()
    sites = probe.collected_sites
    basis_out = basis if basis is not None else "Z" * n_qubits

    if not sites:
        dc, n_sb, mbits = _HybridQiskitDistributor(
            hdh, parts, allowed, [], wire_cut_mode, basis, joint_cutting, exact_chunk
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
        combos, weights, gamma = _enumerate_sites(sites)
        circuits: List[QuantumCircuit] = []
        dcs: List[DistributedCircuit] = []
        signs: List[int] = []
        sign_bits: List[int] = []
        meas_indices_list: List[List[int]] = []
        bell_pairs = 0
        for combo, w in zip(combos, weights):
            dc, n_sb, mbits = _HybridQiskitDistributor(
                hdh, parts, allowed, combo, wire_cut_mode, basis, joint_cutting, exact_chunk
            ).run_hybrid()
            circuits.append(dc.circuit)
            dcs.append(dc)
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

    rng = np.random.default_rng(seed)
    unique_combos, repeats, scales, gamma = _sample_sites(sites, int(shots), rng)
    circuits = []
    dcs = []
    signs = []
    sign_bits = []
    meas_indices_list = []
    bell_pairs = 0
    for combo, sc in zip(unique_combos, scales):
        dc, n_sb, mbits = _HybridQiskitDistributor(
            hdh, parts, allowed, combo, wire_cut_mode, basis, joint_cutting, exact_chunk
        ).run_hybrid()
        circuits.append(dc.circuit)
        dcs.append(dc)
        signs.append(1 if sc >= 0.0 else -1)
        sign_bits.append(n_sb)
        meas_indices_list.append(mbits)
        bell_pairs = dc.ebits

    need_scales = any(abs(abs(sc) - 1.0) > 1e-9 for sc in scales)
    return HybridDistributedCircuits(
        circuits=circuits,
        shots=repeats,
        weights=None,
        basis=basis_out,
        gamma=gamma,
        bell_pairs=bell_pairs,
        signs=signs,
        sign_bits=sign_bits,
        meas_bit_indices=meas_indices_list,
        distributed_circuits=dcs,
        exact=False,
        sample_scales=scales if need_scales else None,
    )


# ---------------------------------------------------------------------------
# 4. Runnable Hybrid Distributed Graphix MBQC Patterns
# ---------------------------------------------------------------------------


@dataclass
class HybridDistributedPatterns:
    """Runnable ensemble of distributed Graphix patterns for a hybrid-cut MBQC HDH.

    Kept cross-QPU ``E`` (``CZ``) edges use shared Bell pairs (as in
    ``to_distributed_graphix``), while cut ``E`` edges and cut teledata moves use zero
    Bell pairs via exact pure ``N/E/M/Z`` local QPDs (with joint multi-gate F2-rank
    compression across each QPU pair when ``joint_cutting=True``).

    Attributes:
        patterns: Runnable ``DistributedPattern`` objects (zero cross-device ``E`` edges
            on cut links!).
        shots: Shot count per unique pattern.
        weights: Exact signed real weights when ``exact=True``, else ``None``.
        gamma: Total QPD 1-norm factor (e.g. ``2^(r + 1) - 1`` per rank-``r`` cut seam).
        bell_pairs: Shared Bell pairs per pattern execution.
        signs: Fixed QPD sign (``+1`` or ``-1``) per pattern.
        sign_nodes: Per pattern, list of ancilla/measured Graphix node IDs whose outcome
            ``m in {0, 1}`` multiplies the shot estimator by ``(-1)**m``.
        exact: Whether branches are enumerated deterministically (``True``) or sampled.
        sample_scales: Optional per-pattern real estimator scales in sampled mode.
    """

    patterns: List[Any]
    shots: List[int]
    weights: Optional[List[float]]
    gamma: float
    bell_pairs: int
    signs: List[int]
    sign_nodes: List[List[int]]
    exact: bool = False
    sample_scales: Optional[List[float]] = None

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

        scales = (
            self.sample_scales
            if self.sample_scales is not None
            else [float(s) for s in self.signs]
        )
        total = 0.0
        total_sq = 0.0
        runs = 0
        for scale, snodes, records in zip(scales, self.sign_nodes, shot_results):
            for obs, outcomes in records:
                parity = sum(int(outcomes.get(n, 0)) for n in snodes)
                val = scale * ((-1.0) ** parity) * float(obs)
                total += val
                total_sq += val * val
                runs += 1
        n_eff = max(1, runs)
        mean = total / n_eff
        var = max(0.0, (total_sq / n_eff) - mean * mean)
        return float(self.gamma * mean), float(self.gamma * math.sqrt(var / n_eff))


def to_hybrid_distributed_graphix(
    hybrid_result_or_hdh: Union[HybridCutResult, HDH],
    partitions: Optional[Sequence[Set[str]]] = None,
    *,
    shots: int = 1000,
    seed: Optional[int] = None,
    exact: bool = False,
    joint_cutting: bool = True,
    max_joint_group_size: int = 4,
) -> HybridDistributedPatterns:
    """Turn a hybrid-cut Graphix MBQC HDH into runnable distributed Graphix patterns.

    Kept cross-QPU ``E`` edges use shared Bell pairs (identical to
    ``to_distributed_graphix``), while cut ``E`` edges (``hybrid_mode == "circuit_cut"``)
    use zero Bell pairs via pure local ``N/E/M/Z`` gadgets.

    When ``joint_cutting=True`` (default), commuting cut ``E`` edges across each QPU
    pair ``(A, B)`` are deferred until needed, factored over F2 as ``M = U_A V_B^T`` of
    minimal rank ``r``, and emitted with the exact Joint-LOCC QPD achieving
    ``gamma = 2^(r + 1) - 1`` (instead of ``3^m`` for ``m`` independent ``CZ`` edges).
    """
    from graphix import Pattern, command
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
    if max_joint_group_size < 1:
        raise ValueError(f"max_joint_group_size must be >= 1, got {max_joint_group_size!r}.")

    exact_chunk = max_joint_group_size if exact else None

    class _HybridPatternDistributor(_PatternDistributor):
        def __init__(self, picked: Optional[List[Any]]):
            super().__init__(hdh, parts)
            self.collect_mode = picked is None
            self.collected_sites: List[_CutSite] = []
            self._iter = iter(picked) if picked is not None else None
            self.sign_nodes: List[int] = []
            self.pending_cut_cz: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

        def _next_opt(self, opts: List[_CutOption]) -> _CutOption:
            if self.collect_mode:
                self.collected_sites.append(opts)
                return opts[0]
            assert self._iter is not None
            return next(self._iter)

        def _next_joint_term(self, site: _JointSite) -> JointPauliTerm:
            if self.collect_mode:
                self.collected_sites.append(site)
                return JointPauliTerm((), (), ("I", ()), ("I", ()), 1.0)
            assert self._iter is not None
            return next(self._iter)

        def _local_pauli_rz_gadget(
            self, nodes: Sequence[int], device: int, yz_angle_over_pi: float
        ) -> None:
            """Apply exact local ``exp(-i * (yz_angle_over_pi * pi / 2) * Z_{nodes})`` via pure N/E/M/Z."""
            if not nodes:
                return
            anc = next(self.new_nodes)
            self.device_of[anc] = device
            self.commands.append(command.N(anc))
            for node in nodes:
                self._cz(node, anc)
            self.commands.append(command.M(anc, Measurement.YZ(yz_angle_over_pi)))
            for node in nodes:
                self.commands.append(command.Z(node, {anc}))

        def _local_pauli_mz_gadget(self, nodes: Sequence[int], device: int) -> None:
            """Apply non-destructive ``M_{Z_{nodes}}`` via a single local X-ancilla."""
            if not nodes:
                return
            anc = next(self.new_nodes)
            self.device_of[anc] = device
            self.commands.append(command.N(anc))
            for node in nodes:
                self._cz(node, anc)
            self.commands.append(command.M(anc, Measurement.X))
            self.sign_nodes.append(anc)

        def _apply_joint_mbqc_side(self, op: Tuple[str, Tuple[int, ...]], device: int) -> None:
            kind, nodes = op
            if kind == "I" or not nodes:
                return
            if kind == "Rz_neg":
                self._local_pauli_rz_gadget(nodes, device, 0.5)
            elif kind == "Rz_pos":
                self._local_pauli_rz_gadget(nodes, device, -0.5)
            elif kind == "M":
                self._local_pauli_mz_gadget(nodes, device)
            else:
                raise ValueError(f"Unknown joint MBQC side op {kind!r}")

        def _emit_single_cz_cut(self, node_a: int, dev_a: int, node_b: int, dev_b: int) -> None:
            opt = self._next_opt(_mbqc_cz_options())
            act_a, act_b = opt.actions
            for node, dev, act in ((node_a, dev_a, act_a), (node_b, dev_b, act_b)):
                if act == "I":
                    continue
                elif act == "S":
                    self._local_pauli_rz_gadget((node,), dev, 0.5)
                elif act == "Sdg":
                    self._local_pauli_rz_gadget((node,), dev, -0.5)
                elif act == "Z":
                    self._local_pauli_rz_gadget((node,), dev, 1.0)
                elif act == "M":
                    self._local_pauli_mz_gadget((node,), dev)

        def _flush_pair(self, pair: Tuple[int, int]) -> None:
            edges_list = self.pending_cut_cz.pop(pair, None)
            if not edges_list:
                return
            dev_lo, dev_hi = pair
            if len(edges_list) == 1:
                na, nb = edges_list[0]
                self._emit_single_cz_cut(na, dev_lo, nb, dev_hi)
                return

            u_sets, v_sets = f2_factorize_bipartite(edges_list)
            r = len(u_sets)
            if r == 0:
                return  # Duplicate CZ edges cancelled identically to I!

            # Apply local phase gadgets prod_l exp(-i pi/4 Z_{u_l}) x exp(-i pi/4 Z_{v_l})
            for u, v in zip(u_sets, v_sets):
                self._local_pauli_rz_gadget(u, dev_lo, 0.5)
                self._local_pauli_rz_gadget(v, dev_hi, 0.5)

            # Emit joint QPD of prod_l exp(+i pi/4 Z_{u_l} x Z_{v_l}) (theta = -pi/4)
            thetas = [-0.25 * math.pi] * r
            chunk = exact_chunk if (exact_chunk is not None and r > exact_chunk) else r
            for start in range(0, r, chunk):
                end = min(r, start + chunk)
                site = _JointSite(
                    tuple(u_sets[start:end]),
                    tuple(v_sets[start:end]),
                    tuple(thetas[start:end]),
                )
                term = self._next_joint_term(site)
                if term.z_a:
                    self._local_pauli_rz_gadget(term.z_a, dev_lo, 1.0)
                if term.z_b:
                    self._local_pauli_rz_gadget(term.z_b, dev_hi, 1.0)
                self._apply_joint_mbqc_side(term.op_a, dev_lo)
                self._apply_joint_mbqc_side(term.op_b, dev_hi)

        def _flush_touching_nodes(self, target_nodes: Iterable[int]) -> None:
            tset = set(target_nodes)
            to_flush = [
                pair
                for pair in sorted(self.pending_cut_cz)
                if any((a in tset or b in tset) for a, b in self.pending_cut_cz[pair])
            ]
            for pair in to_flush:
                self._flush_pair(pair)

        def _flush_all(self) -> None:
            for pair in sorted(list(self.pending_cut_cz)):
                self._flush_pair(pair)

        def _cut_move(self, qubit: int, time: int) -> None:
            """Replace a cross-device teledata move with the exact 5-option LOCC wire-cut QPD (gamma=3, 0 ebits)."""
            (source, old), (target, new) = self.route[qubit][:2]
            self._flush_touching_nodes([old])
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
                    self._local_pauli_rz_gadget((new,), target, 1.0)
            else:  # meas_basis == "Y"
                self.commands.append(command.M(old, Measurement.Y))
                self.sign_nodes.append(old)
                self.commands.append(command.N(new))
                self._local_pauli_rz_gadget((new,), target, 0.5 if prep == "plus_i" else -0.5)
            self.route[qubit].pop(0)

        def _cut_entangle(self, a: int, b: int) -> None:
            """Apply CZ locally if on the same device, else defer/emit cut CZ QPD (0 ebits)."""
            (dev_a, node_a), (dev_b, node_b) = self.route[a][0], self.route[b][0]
            if dev_a == dev_b:
                self._cz(node_a, node_b)
                return
            if joint_cutting:
                if dev_a < dev_b:
                    pair, edge_pair = (dev_a, dev_b), (node_a, node_b)
                else:
                    pair, edge_pair = (dev_b, dev_a), (node_b, node_a)
                self.pending_cut_cz.setdefault(pair, []).append(edge_pair)
            else:
                self._emit_single_cz_cut(node_a, dev_a, node_b, dev_b)

        def _entangling_step(self, edge: Hyperedge, time: int) -> None:
            new_state = max(edge, key=self.hdh.time_map.__getitem__)
            wires = {self.hdh.wire_of[n] for n in edge}
            qubit = int(self.hdh.wire_of[new_state][1:])
            (other,) = (int(w[1:]) for w in wires if w != self.hdh.wire_of[new_state])

            if not _is_circuit_cut_edge(self.hdh, edge):
                source, q_node = self.route[qubit][0]
                other_dev, o_node = self.route[other][0]
                moves = self._device(new_state) != source
                if moves or other_dev != source:
                    self._flush_touching_nodes([q_node, o_node])
                super()._entangling_step(edge, time)
                return

            source = self.route[qubit][0][0]
            moves = self._device(new_state) != source
            together = self.route[other][0][0] == source
            if moves and not together:
                self._cut_move(qubit, time)
            self._cut_entangle(other, qubit)
            if moves and together:
                self._cut_move(qubit, time)

        def run(self) -> DistributedPattern:
            input_nodes = [self.route[qubit][0][1] for qubit in self.original.input_nodes]
            edges = [
                edge
                for edge in _edges_in_order(self.hdh)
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
                    self._flush_touching_nodes([name])
                    self._send(cmd.s_domain | cmd.t_domain, device, time)
                    self.commands.append(cmd)
                else:
                    if isinstance(cmd, command.X):
                        self._flush_touching_nodes([name])
                    self._send(cmd.domain, device, time)
                    self.commands.append(type(cmd)(name, cmd.domain))
            self._flush_all()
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

    # Pass 1: probe to discover all cut sites (discrete & joint F2-compressed)
    probe = _HybridPatternDistributor(None)
    probe.run()
    sites = probe.collected_sites

    if not sites:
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
        combos, weights, gamma = _enumerate_sites(sites)
        patterns: List[DistributedPattern] = []
        signs: List[int] = []
        sign_nodes_list: List[List[int]] = []
        bell_pairs = 0
        for combo, w in zip(combos, weights):
            dist = _HybridPatternDistributor(combo)
            dp = dist.run()
            patterns.append(dp)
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
    unique_combos, repeats, scales, gamma = _sample_sites(sites, int(shots), rng)
    patterns = []
    signs = []
    sign_nodes_list = []
    bell_pairs = 0
    for combo, sc in zip(unique_combos, scales):
        dist = _HybridPatternDistributor(combo)
        dp = dist.run()
        patterns.append(dp)
        signs.append(1 if sc >= 0.0 else -1)
        sign_nodes_list.append(dist.sign_nodes)
        bell_pairs = dp.ebits

    need_scales = any(abs(abs(sc) - 1.0) > 1e-9 for sc in scales)
    return HybridDistributedPatterns(
        patterns=patterns,
        shots=repeats,
        weights=None,
        gamma=gamma,
        bell_pairs=bell_pairs,
        signs=signs,
        sign_nodes=sign_nodes_list,
        exact=False,
        sample_scales=scales if need_scales else None,
    )
