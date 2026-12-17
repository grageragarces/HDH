"""Hybrid entanglement + circuit-cutting (quasiprobability knitting) pass for HDH.

Combines physical quantum links (``EdgeRole.TELEGATE`` / ``EdgeRole.TELEDATA`` Bell pairs)
with classical quasiprobability cutting (``Realisation.PREDICTED``) via an exact
``O(R * E_tot)`` 0-1 Knapsack dynamic program over cross-partition quantum hyperedges.

Model compatibility:
  - ``HamiltonModel``: fully compatible (Hamiltonian-level, Trotter-depth independent ``Gamma^2``).
  - ``Circuit``: compatible for supported 2-qubit gates (``cx``, ``cz``, ``swap``, ``rzz``, ``rxx``,
    ``ryy``, ``crz``, ``cp``, etc.) and wire cuts (gate-level ``Gamma^2``).
  - ``MBQC``: compatible for ``E`` (``CZ``) entangling edges and wire splits.
  - ``QW`` and ``QCA``: explicitly reported incompatible until unitary/angle metadata is provided.

Theoretical foundation:
  - Dragois, Gragera Garces, & Pira (2026), *Structural Conditions for Distributed Quantum
    Advantage*, arXiv:2610.04393 (criteria C1-C3, LO/Joint-LOCC bounds, seam Renyi-1/2 limits).
  - Piveteau & Sutter (2024), IEEE Trans. Inf. Theory 70(4), 2734-2745;
    Schmitt, Piveteau, & Sutter (2025), Quantum 9, 1634 (arXiv:2312.11638).
  - Jing et al. (2024), arXiv:2404.03619 (entanglement-cost lower bound on knitting overhead).
  - Hu, Liu, & Wu (2025), arXiv:2510.26789; Gupta et al. (2025), arXiv:2510.08894.
"""

from __future__ import annotations

import copy
import math
import numbers
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from hdh.hdh import EdgeRole, HDH, Hyperedge, NodeType, Realisation
from hdh.hamilton.hybrid import (
    joint_locc_log_schmidt_sq,
    q_party_log_gamma_sq,
)
from hdh.hamilton.pauli import PauliString


# ---------------------------------------------------------------------------
# Gate-level cutting overhead tables (Piveteau-Sutter 2024; Schmitt et al. 2025)
# ---------------------------------------------------------------------------

# Maximally entangling 2-qubit gates: 1 ebit, LO gamma = 3, Joint-LOCC alpha = ln(2)
_CLIFFORD_1EBIT_2Q_GATES: Set[str] = {
    "cx",
    "cnot",
    "cz",
    "cy",
    "ch",
    "ecr",
    "e",  # MBQC entangling CZ edge
}

# Quarter-turn controlled 2-qubit gates (locally equivalent to rzz(pi/4)):
# 1 ebit, |sin(pi/4)| = 1/sqrt(2) -> LO gamma = 1 + sqrt(2), Joint-LOCC alpha = ln(1 + 1/sqrt(2))
_QUARTER_TURN_2Q_GATES: Set[str] = {
    "cs",
    "csdg",
    "csx",
    "csxdg",
}

# 2-ebit 2-qubit entangling gates: SWAP / iSWAP / DCX (Schmidt rank 4 -> alpha = 2*ln(2), gamma_LO = 9, gamma_LOCC = 7)
_TWO_EBIT_2Q_GATES: Set[str] = {
    "swap",
    "iswap",
    "dcx",
}

# 3-qubit multi-QPU gates: CCZ / CCX (Toffoli) and CSWAP (Fredkin)
_TOFFOLI_3Q_GATES: Set[str] = {
    "ccz",
    "ccx",
    "toffoli",
}

_FREDKIN_3Q_GATES: Set[str] = {
    "cswap",
    "fredkin",
}

# Parameterized 2-qubit Pauli rotations exp(-i * (theta / 2) * P1 x P2): effective angle = theta
_PAULI_ROT_2Q_GATES: Set[str] = {
    "rzz",
    "rxx",
    "ryy",
    "rzx",
    "rxz",
    "ryz",
    "rxy",
    "zz",
    "xx",
    "yy",
}

# Controlled single-qubit rotations (locally equivalent to exp(-i * (theta / 4) * Z x P)): effective angle = theta / 2
_CTRL_ROT_2Q_GATES: Set[str] = {
    "crz",
    "crx",
    "cry",
    "cp",
    "cphase",
    "cu1",
    "cu",
}

# Single-qubit / wire-continuity gates (when cut across partitions -> wire cut: 1 ebit, gamma_LO = 4, alpha_LOCC = ln(2))
_SINGLE_QUBIT_GATES: Set[str] = {
    "i",
    "id",
    "x",
    "y",
    "z",
    "h",
    "s",
    "sdg",
    "t",
    "tdg",
    "sx",
    "sxdg",
    "rx",
    "ry",
    "rz",
    "p",
    "u",
    "u1",
    "u2",
    "u3",
    "reset",
    "n",  # MBQC prepare
}

# Known incompatible model-specific quantum hyperedge names
_QW_QUANTUM_GATES: Set[str] = {"k", "r"}
_QCA_QUANTUM_GATES: Set[str] = {"update"}


def _base_gate_name(raw_name: str) -> Tuple[str, str]:
    """Strip Circuit's ``_stage1`` / ``_stage2`` / ``_stage3`` suffix.

    Returns ``(base_name, stage)`` where ``stage`` is ``"stage1"``, ``"stage2"``,
    ``"stage3"``, or ``""``.
    """
    low = (raw_name or "").strip().lower()
    for suf in ("_stage1", "_stage2", "_stage3"):
        if low.endswith(suf):
            return low[: -len(suf)], suf[1:]
    return low, ""


def _distinct_quantum_wires(hdh: HDH, edge: Hyperedge) -> Set[str]:
    wires: Set[str] = set()
    for node in edge:
        if hdh.node_types.get(node) == NodeType.QUANTUM:
            w = hdh.wire_of.get(node)
            if w is not None:
                wires.add(w)
    return wires


def _parse_hamilton_coeff(raw_coeff: Any) -> float:
    """Parse dyadic string ``'a/2^k'`` or float into a float."""
    if isinstance(raw_coeff, (int, float)):
        return float(raw_coeff)
    s = str(raw_coeff).strip()
    if "/" in s:
        num, den = s.split("/", 1)
        if "^" in den:
            base, exp = den.split("^", 1)
            return float(num) / (float(base) ** int(exp))
        return float(num) / float(den)
    return float(s)


@dataclass(frozen=True)
class HybridCutEdgeInfo:
    """Exact cutting and entanglement cost profile of one cross-partition quantum hyperedge."""

    edge: Hyperedge
    gate_name: str
    spanned_partitions: Tuple[int, ...]
    ebits: int
    weighted_ebits: float
    log_gamma_sq_lo: float
    alpha_locc: float
    is_wire_cut: bool
    is_m_independent: bool


@dataclass
class HybridCutResult:
    """Result of hybrid entanglement + circuit-cutting allocation on an HDH."""

    hdh: HDH
    partitions: List[Set[str]]
    total_ebits: int
    remaining_ebits: int
    ebits_saved: int
    weighted_ebits_saved: float
    gamma_sq: float
    log_gamma_sq: float
    cutting_mode: str
    model_kind: str
    is_m_independent: bool
    selected_by: str
    cut_edges: Tuple[Hyperedge, ...]
    entangled_edges: Tuple[Hyperedge, ...]
    pareto_frontier: List[Tuple[int, float]]
    edge_profiles: List[HybridCutEdgeInfo]

    @property
    def ebit_reduction_pct(self) -> float:
        if self.total_ebits <= 0:
            return 0.0
        return 100.0 * float(self.ebits_saved) / float(self.total_ebits)

    def summary(self) -> str:
        """Return a concise human-readable summary of the hybrid allocation."""
        depth_note = (
            "m-independent (Hamiltonian level)"
            if self.is_m_independent
            else "gate/edge level"
        )
        return (
            f"HybridCutResult(model={self.model_kind}, mode={self.cutting_mode}, "
            f"selected_by={self.selected_by})\n"
            f"  Bell pairs : {self.total_ebits} -> {self.remaining_ebits} "
            f"(-{self.ebits_saved} ebits, -{self.ebit_reduction_pct:.1f}%)\n"
            f"  Cut / Kept : {len(self.cut_edges)} cut, {len(self.entangled_edges)} entangled\n"
            f"  Overhead   : Gamma^2 = {self.gamma_sq:.3f} [{depth_note}]"
        )


def _extract_hdh_and_hint(model_or_hdh: Any) -> Tuple[HDH, Optional[str]]:
    """Return ``(hdh_graph, model_class_hint)`` from an ``HDH`` or ``Model`` object."""
    if isinstance(model_or_hdh, HDH):
        return model_or_hdh, None
    cls_name = type(model_or_hdh).__name__
    if hasattr(model_or_hdh, "build_hdh") and callable(model_or_hdh.build_hdh):
        return model_or_hdh.build_hdh(), cls_name
    raise TypeError(
        f"Expected an HDH instance or a Model implementing build_hdh(), got {cls_name!r}."
    )


def _edge_cutting_profile(
    hdh: HDH,
    edge: Hyperedge,
    spanned_parts: Tuple[int, ...],
    dist_weight: float = 1.0,
    node_to_part: Optional[Dict[str, int]] = None,
) -> Tuple[Optional[HybridCutEdgeInfo], Optional[str]]:
    """Compute ``(HybridCutEdgeInfo, None)`` for a quantum hyperedge, or ``(None, error_reason)``."""
    raw_name = hdh.gate_name.get(edge, "")
    base_name, stage = _base_gate_name(raw_name)
    meta = hdh.edge_metadata.get(edge, {})
    wires = _distinct_quantum_wires(hdh, edge)
    n_wires = len(wires)
    n_parts = len(spanned_parts)

    # 0. Explicit custom metadata opt-in (model-agnostic extensibility hook)
    if "cut_log_gamma_sq" in meta:
        eb = int(meta.get("cat_ebits", getattr(hdh, "edge_weight", {}).get(edge, 1)))
        eb = max(1, eb)
        lg_lo = float(meta["cut_log_gamma_sq"])
        a_locc = float(meta.get("cut_alpha_locc", 0.5 * lg_lo))
        return (
            HybridCutEdgeInfo(
                edge=edge,
                gate_name=raw_name or "custom",
                spanned_partitions=spanned_parts,
                ebits=eb,
                weighted_ebits=float(eb) * dist_weight,
                log_gamma_sq_lo=lg_lo,
                alpha_locc=a_locc,
                is_wire_cut=(n_wires <= 1),
                is_m_independent=bool(meta.get("m_independent", False)),
            ),
            None,
        )

    # 1. HamiltonModel blocks (ham_* with terms or raw pauli_* with coeff): m-independent!
    if raw_name.startswith("ham_") or "terms" in meta:
        terms = meta.get("terms", [])
        eb = int(meta.get("cat_ebits", getattr(hdh, "edge_weight", {}).get(edge, 1)))
        eb = max(1, eb)
        lg_lo = 0.0
        a_locc = 0.0
        for _p_str, c_raw in terms:
            c_val = _parse_hamilton_coeff(c_raw)
            lg_lo += q_party_log_gamma_sq(c_val, num_qpus=max(2, n_parts), level=None)
            if n_parts == 2:
                a_locc += joint_locc_log_schmidt_sq(c_val, level=None)
        # Cap bipartite block cutting cost by its exact Cat-entangler Schmidt rank 2^eb
        if n_parts == 2:
            a_locc = min(a_locc, float(eb) * math.log(2.0))
        else:
            a_locc = 0.5 * lg_lo
        return (
            HybridCutEdgeInfo(
                edge=edge,
                gate_name=raw_name,
                spanned_partitions=spanned_parts,
                ebits=eb,
                weighted_ebits=float(eb) * dist_weight,
                log_gamma_sq_lo=lg_lo,
                alpha_locc=a_locc,
                is_wire_cut=False,
                is_m_independent=True,
            ),
            None,
        )

    if raw_name.startswith("pauli_") or ("pauli" in meta and "coeff" in meta):
        c_val = _parse_hamilton_coeff(meta["coeff"])
        eb = max(1, n_parts - 1)
        lg_lo = q_party_log_gamma_sq(c_val, num_qpus=max(2, n_parts), level=None)
        a_locc = (
            joint_locc_log_schmidt_sq(c_val, level=None)
            if n_parts == 2
            else 0.5 * lg_lo
        )
        return (
            HybridCutEdgeInfo(
                edge=edge,
                gate_name=raw_name,
                spanned_partitions=spanned_parts,
                ebits=eb,
                weighted_ebits=float(eb) * dist_weight,
                log_gamma_sq_lo=lg_lo,
                alpha_locc=a_locc,
                is_wire_cut=False,
                is_m_independent=True,
            ),
            None,
        )

    # 2. Explicitly incompatible models: QW ('k', 'r') and QCA ('update')
    if base_name in _QW_QUANTUM_GATES:
        return (
            None,
            f"QW (Quantum Walk) hyperedge {raw_name!r} lacks explicit unitary/coupling "
            f"parameters needed for exact quasiprobability cutting overhead.",
        )
    if base_name in _QCA_QUANTUM_GATES:
        return (
            None,
            f"QCA (Quantum Cellular Automata) hyperedge {raw_name!r} lacks explicit unitary "
            f"decomposition metadata needed for exact quasiprobability cutting overhead.",
        )

    # 3. Single-wire temporal split (wire cut / TeleData): Circuit stage1/stage3 or 1q gate or MBQC 'n'
    if n_wires == 1 and (stage in ("stage1", "stage3") or base_name in _SINGLE_QUBIT_GATES or not base_name):
        # Brenner-Piveteau-Sutter: wire cut has gamma_LO = 4 (gamma^2 = 16), gamma_LOCC = 3 (alpha = ln 2)
        return (
            HybridCutEdgeInfo(
                edge=edge,
                gate_name=raw_name or "wire",
                spanned_partitions=spanned_parts,
                ebits=1,
                weighted_ebits=1.0 * dist_weight,
                log_gamma_sq_lo=2.0 * math.log(4.0),
                alpha_locc=math.log(2.0),
                is_wire_cut=True,
                is_m_independent=False,
            ),
            None,
        )

    # 4. Two-qubit gates (Circuit stage2 / bare gate, or MBQC 'e' CZ edge)
    if stage == "stage2" and hdh.hyperedge_realisation.get(edge) == Realisation.PREDICTED:
        return (
            None,
            f"Gate {base_name!r} depends on a measurement. Circuit cutting isn't supported for "
            f"conditional gates on several qubits, because the cut would ignore the condition.",
        )
    if n_wires == 2:
        if base_name in _CLIFFORD_1EBIT_2Q_GATES:
            return (
                HybridCutEdgeInfo(
                    edge=edge,
                    gate_name=raw_name,
                    spanned_partitions=spanned_parts,
                    ebits=1,
                    weighted_ebits=1.0 * dist_weight,
                    log_gamma_sq_lo=2.0 * math.log(3.0),
                    alpha_locc=math.log(2.0),
                    is_wire_cut=False,
                    is_m_independent=False,
                ),
                None,
            )
        if base_name in _QUARTER_TURN_2Q_GATES:
            sin_val = math.sqrt(0.5)
            return (
                HybridCutEdgeInfo(
                    edge=edge,
                    gate_name=raw_name,
                    spanned_partitions=spanned_parts,
                    ebits=1,
                    weighted_ebits=1.0 * dist_weight,
                    log_gamma_sq_lo=2.0 * math.log(1.0 + 2.0 * sin_val),
                    alpha_locc=math.log(1.0 + sin_val),
                    is_wire_cut=False,
                    is_m_independent=False,
                ),
                None,
            )
        if base_name in _TWO_EBIT_2Q_GATES:
            return (
                HybridCutEdgeInfo(
                    edge=edge,
                    gate_name=raw_name,
                    spanned_partitions=spanned_parts,
                    ebits=2,
                    weighted_ebits=2.0 * dist_weight,
                    log_gamma_sq_lo=2.0 * math.log(9.0),
                    alpha_locc=2.0 * math.log(2.0),
                    is_wire_cut=False,
                    is_m_independent=False,
                ),
                None,
            )
        if base_name in _PAULI_ROT_2Q_GATES or base_name in _CTRL_ROT_2Q_GATES:
            params = hdh.gate_params.get(edge)
            if not params:
                return (
                    None,
                    f"Parameterized 2-qubit gate {raw_name!r} is missing gate_params angle "
                    f"required to compute cutting overhead.",
                )
            theta = float(params[0])
            # rzz(theta) = exp(-i*(theta/2)*ZZ) -> |sin(theta)|; cp/crz(theta) -> |sin(theta/2)|
            sin_val = abs(math.sin(theta)) if base_name in _PAULI_ROT_2Q_GATES else abs(math.sin(0.5 * theta))
            lg_lo = 2.0 * math.log(1.0 + 2.0 * sin_val)
            a_locc = math.log(1.0 + sin_val)
            return (
                HybridCutEdgeInfo(
                    edge=edge,
                    gate_name=raw_name,
                    spanned_partitions=spanned_parts,
                    ebits=1,
                    weighted_ebits=1.0 * dist_weight,
                    log_gamma_sq_lo=lg_lo,
                    alpha_locc=a_locc,
                    is_wire_cut=False,
                    is_m_independent=False,
                ),
                None,
            )

    # 5. Three-qubit multi-QPU gates (CCZ, CCX/Toffoli, CSWAP/Fredkin)
    if n_wires == 3:
        if base_name in _TOFFOLI_3Q_GATES:
            if n_parts <= 2:
                # Bipartite CCZ/CCX has Schmidt rank 2 (1 ebit, gamma = 3, alpha = ln 2).
                return (
                    HybridCutEdgeInfo(
                        edge=edge,
                        gate_name=raw_name,
                        spanned_partitions=spanned_parts,
                        ebits=1,
                        weighted_ebits=1.0 * dist_weight,
                        log_gamma_sq_lo=2.0 * math.log(3.0),
                        alpha_locc=math.log(2.0),
                        is_wire_cut=False,
                        is_m_independent=False,
                    ),
                    None,
                )
            # 3-QPU nested QPD: gamma = 5.5 + sqrt(2) ~= 6.9142, saving 2 Bell pairs.
            gamma_3 = 5.5 + math.sqrt(2.0)
            return (
                HybridCutEdgeInfo(
                    edge=edge,
                    gate_name=raw_name,
                    spanned_partitions=spanned_parts,
                    ebits=2,
                    weighted_ebits=2.0 * dist_weight,
                    log_gamma_sq_lo=2.0 * math.log(gamma_3),
                    alpha_locc=math.log(gamma_3),
                    is_wire_cut=False,
                    is_m_independent=False,
                ),
                None,
            )
        if base_name in _FREDKIN_3Q_GATES:
            targets_colocated = False
            if n_parts <= 2 and node_to_part is not None and edge in hdh.edge_args:
                qargs = hdh.edge_args[edge][0]
                if len(qargs) == 3:
                    t1_wire, t2_wire = f"q{qargs[1][0]}", f"q{qargs[2][0]}"
                    t1_parts = {node_to_part[n] for n in edge if hdh.wire_of.get(n) == t1_wire and n in node_to_part}
                    t2_parts = {node_to_part[n] for n in edge if hdh.wire_of.get(n) == t2_wire and n in node_to_part}
                    if t1_parts and t1_parts == t2_parts:
                        targets_colocated = True
            if n_parts <= 2 and targets_colocated:
                # Targets co-located: local CX + bipartite CCX + local CX -> 1 ebit, gamma = 3.
                return (
                    HybridCutEdgeInfo(
                        edge=edge,
                        gate_name=raw_name,
                        spanned_partitions=spanned_parts,
                        ebits=1,
                        weighted_ebits=1.0 * dist_weight,
                        log_gamma_sq_lo=2.0 * math.log(3.0),
                        alpha_locc=math.log(2.0),
                        is_wire_cut=False,
                        is_m_independent=False,
                    ),
                    None,
                )
            if n_parts <= 2:
                # Targets split across 2 QPUs: bounce lone target via two LOCC wire cuts -> 2 ebits, gamma = 9.
                return (
                    HybridCutEdgeInfo(
                        edge=edge,
                        gate_name=raw_name,
                        spanned_partitions=spanned_parts,
                        ebits=2,
                        weighted_ebits=2.0 * dist_weight,
                        log_gamma_sq_lo=2.0 * math.log(9.0),
                        alpha_locc=2.0 * math.log(2.0),
                        is_wire_cut=False,
                        is_m_independent=False,
                    ),
                    None,
                )
            # 3-QPU CSWAP via CX(t2, t1) * CCX(c, t1, t2) * CX(t2, t1): 2 ebits, gamma = 9 * (5.5 + sqrt(2)).
            gamma_3 = 9.0 * (5.5 + math.sqrt(2.0))
            return (
                HybridCutEdgeInfo(
                    edge=edge,
                    gate_name=raw_name,
                    spanned_partitions=spanned_parts,
                    ebits=2,
                    weighted_ebits=2.0 * dist_weight,
                    log_gamma_sq_lo=2.0 * math.log(gamma_3),
                    alpha_locc=math.log(gamma_3),
                    is_wire_cut=False,
                    is_m_independent=False,
                ),
                None,
            )

    return (
        None,
        f"Unsupported quantum hyperedge {raw_name!r} touching {n_wires} wire(s): "
        f"only HamiltonModel blocks, MBQC 'E' edges, supported 2-/3-qubit Circuit gates, "
        f"wire cuts, or edges with explicit edge_metadata['cut_log_gamma_sq'] are supported.",
    )


def is_hybrid_cut_compatible(model_or_hdh: Any) -> Tuple[bool, str]:
    """Check whether a ``Model`` or ``HDH`` is compatible with hybrid entanglement + circuit cutting.

    Returns:
        ``(True, model_kind)`` when compatible (where ``model_kind`` is one of
        ``"hamilton"``, ``"circuit"``, ``"mbqc"``, or ``"custom"``), or
        ``(False, reason)`` explaining why hybrid cutting cannot be applied.

    Examples:
        >>> from hdh.models.circuit import Circuit
        >>> from hdh.models.qw import QW
        >>> c = Circuit()
        >>> c.add_instruction("rzz", [0, 1], params=[0.1])
        >>> is_hybrid_cut_compatible(c)
        (True, 'circuit')
        >>> w = QW()
        >>> _ = w.add_coin("q0")
        >>> is_hybrid_cut_compatible(w)[0]
        False
    """
    hdh, hint = _extract_hdh_and_hint(model_or_hdh)

    if hint == "QW":
        return (
            False,
            "QW (Quantum Walk) models do not expose explicit unitary/coupling parameters "
            "on HDH hyperedges required for exact quasiprobability cutting overhead.",
        )
    if hint == "QCA":
        return (
            False,
            "QCA (Quantum Cellular Automata) models do not expose explicit unitary "
            "decompositions on HDH 'update' hyperedges required for hybrid cutting.",
        )

    has_ham = False
    has_mbqc = False
    has_circuit = False
    has_custom = False

    for edge in sorted(hdh.hyperedges, key=lambda e: sorted(e)):
        if hdh.hyperedge_types.get(edge, NodeType.QUANTUM) != NodeType.QUANTUM:
            continue
        raw_name = hdh.gate_name.get(edge, "")
        base_name, stage = _base_gate_name(raw_name)
        meta = hdh.edge_metadata.get(edge, {})

        # Local-only single-wire edges (like 1q gates, stage1/stage3) are always compatible
        info, err = _edge_cutting_profile(hdh, edge, spanned_parts=(0, 1))
        if err is not None:
            return False, err

        if "cut_log_gamma_sq" in meta:
            has_custom = True
        elif raw_name.startswith("ham_") or raw_name.startswith("pauli_") or "terms" in meta:
            has_ham = True
        elif base_name in ("e", "n") and stage == "":
            has_mbqc = True
        else:
            has_circuit = True

    if hint == "HamiltonModel" or has_ham:
        return True, "hamilton"
    if hint == "MBQC" or (has_mbqc and not has_circuit and not has_custom):
        return True, "mbqc"
    if hint == "Circuit" or (has_circuit and not has_custom):
        return True, "circuit"
    return True, "custom"


def _pair_distance_weight(
    spanned_parts: Tuple[int, ...],
    dist: Optional[Sequence[Sequence[float]]],
) -> float:
    if dist is None or len(spanned_parts) < 2:
        return 1.0
    parts = list(spanned_parts)
    if len(parts) == 2:
        return float(dist[parts[0]][parts[1]])
    # Minimum spanning tree weight across spanned partitions
    in_tree = {parts[0]}
    rem = set(parts[1:])
    total = 0.0
    while rem:
        best_d = float("inf")
        best_p = -1
        for u in in_tree:
            for v in rem:
                d = float(dist[u][v])
                if d < best_d:
                    best_d = d
                    best_p = v
        total += best_d
        in_tree.add(best_p)
        rem.remove(best_p)
    return total / float(len(parts) - 1)


def _normalise_partitions_to_nodes(hdh: HDH, partitions: List[Set[str]]) -> List[Set[str]]:
    """Accept either node-ID partitions (from compute_cut/kahypar) or wire-label bins
    (from metis_telegate) and normalize them to node-ID partition sets."""
    if not partitions:
        return []
    any_node_match = any(item in hdh.nodes for part in partitions for item in part)
    if any_node_match:
        return [set(p) for p in partitions]

    # Wire-level bins: lift each wire label to all its HDH nodes and attach classical nodes
    wire_to_bin: Dict[str, int] = {}
    for b_idx, wire_set in enumerate(partitions):
        for w in wire_set:
            wire_to_bin[w] = b_idx

    lifted: List[Set[str]] = [set() for _ in range(len(partitions))]
    classical_nodes: List[str] = []
    for nid in sorted(hdh.nodes):
        if hdh.node_types.get(nid) == NodeType.QUANTUM:
            w = hdh.wire_of.get(nid)
            if w in wire_to_bin:
                lifted[wire_to_bin[w]].add(nid)
        else:
            classical_nodes.append(nid)

    if classical_nodes:
        from hdh.passes.cut import _attach_classical

        for nid, b_idx in _attach_classical(hdh, classical_nodes, wire_to_bin).items():
            if 0 <= b_idx < len(lifted):
                lifted[b_idx].add(nid)
    return lifted


def apply_hybrid_cut(
    hdh_or_model: Union[HDH, Any],
    partitions: List[Set[str]],
    *,
    max_gamma_sq: float = 100.0,
    cutting_mode: str = "joint_locc",
    bell_fidelity: Optional[float] = None,
    n_shots: Optional[int] = None,
    dist: Optional[Sequence[Sequence[float]]] = None,
    inplace: bool = False,
) -> HybridCutResult:
    """Apply exact 0-1 Knapsack hybrid entanglement + circuit cutting to an already-partitioned HDH.

    This is the composable pass that works *beyond* any base partitioner
    (``compute_cut``, ``kahypar_cutter``, ``metis_telegate``, or ``HamiltonModel``):
    it checks model compatibility, profiles every cross-partition quantum hyperedge,
    solves the exact ``O(R * E_tot)`` 0-1 Knapsack Pareto frontier under ``LO`` or
    ``Joint-LOCC``, converts cut edges into ``NodeType.CLASSICAL`` /
    ``Realisation.PREDICTED`` correlation hyperedges, and tags retained quantum links
    with ``EdgeRole.TELEGATE`` (or ``EdgeRole.TELEDATA`` for wire splits).

    Args:
        hdh_or_model: An ``HDH`` graph or a compatible ``Model`` (``HamiltonModel``,
            ``Circuit``, ``MBQC``).
        partitions: Partition list of node-ID sets returned by any HDH cutter.
        max_gamma_sq: Hard upper bound on sampling overhead ``Gamma^2`` (``1.0``
            disables cutting and keeps pure entanglement).
        cutting_mode: ``"joint_locc"`` (default, Schmitt-Piveteau-Sutter per-pair
            joint cutting) or ``"lo"`` (independent local-operations cutting).
        bell_fidelity: Optional physical Bell-pair fidelity ``F in (0, 1]``. When
            paired with ``n_shots``, selects the noisy-RMSE-optimal point on the
            exact Pareto frontier inside ``max_gamma_sq``.
        n_shots: Optional measurement shot budget ``N`` used with ``bell_fidelity``.
        dist: Optional symmetric ``k x k`` network-distance matrix weighting Bell-pair
            value across heterogeneous QPU links.
        inplace: If ``True``, mutates the passed ``HDH`` directly; otherwise returns
            an updated deep copy (default ``False``).

    Returns:
        ``HybridCutResult`` containing the updated ``HDH``, exact remaining Bell pairs
        (matching ``hdh.passes.cut.cost``), ``gamma_sq``, cut/entangled edge lists,
        and full Pareto frontier.

    Raises:
        ValueError: If the model/HDH is incompatible with hybrid cutting or arguments
            are invalid.
    """
    if cutting_mode not in ("lo", "joint_locc"):
        raise ValueError(
            f"Unknown cutting_mode={cutting_mode!r}; expected 'joint_locc' or 'lo'."
        )
    if max_gamma_sq < 1.0:
        raise ValueError(f"max_gamma_sq must be >= 1.0, got {max_gamma_sq!r}.")
    if (bell_fidelity is None) != (n_shots is None):
        raise ValueError("Specify both bell_fidelity and n_shots together, or neither.")
    if bell_fidelity is not None and not (0.0 < float(bell_fidelity) <= 1.0):
        raise ValueError(f"bell_fidelity must lie in (0, 1], got {bell_fidelity!r}.")
    if n_shots is not None and int(n_shots) <= 0:
        raise ValueError(f"n_shots must be > 0, got {n_shots!r}.")

    compatible, kind_or_reason = is_hybrid_cut_compatible(hdh_or_model)
    if not compatible:
        raise ValueError(f"Incompatible with hybrid cutting: {kind_or_reason}")
    model_kind = kind_or_reason

    src_hdh, _ = _extract_hdh_and_hint(hdh_or_model)
    work_hdh = src_hdh if inplace else copy.deepcopy(src_hdh)
    if not hasattr(work_hdh, "edge_weight"):
        work_hdh.edge_weight = {}

    node_partitions = _normalise_partitions_to_nodes(work_hdh, partitions)
    node_to_part: Dict[str, int] = {}
    for p_idx, p_nodes in enumerate(node_partitions):
        for nid in p_nodes:
            node_to_part[nid] = p_idx

    # Profile every cross-partition quantum hyperedge
    cross_profiles: List[HybridCutEdgeInfo] = []
    for edge in sorted(work_hdh.hyperedges, key=lambda e: sorted(e)):
        if work_hdh.hyperedge_types.get(edge, NodeType.QUANTUM) != NodeType.QUANTUM:
            continue
        spanned = tuple(sorted({node_to_part[n] for n in edge if n in node_to_part}))
        if len(spanned) <= 1:
            continue
        d_weight = _pair_distance_weight(spanned, dist)
        info, err = _edge_cutting_profile(
            work_hdh, edge, spanned, dist_weight=d_weight, node_to_part=node_to_part
        )
        if err is not None or info is None:
            raise ValueError(f"Incompatible cross-partition hyperedge: {err}")
        cross_profiles.append(info)

    E_tot = sum(p.ebits for p in cross_profiles)
    is_m_indep = (model_kind == "hamilton") and all(p.is_m_independent for p in cross_profiles)

    if E_tot == 0:
        return HybridCutResult(
            hdh=work_hdh,
            partitions=node_partitions,
            total_ebits=0,
            remaining_ebits=0,
            ebits_saved=0,
            weighted_ebits_saved=0.0,
            gamma_sq=1.0,
            log_gamma_sq=0.0,
            cutting_mode=cutting_mode,
            model_kind=model_kind,
            is_m_independent=is_m_indep,
            selected_by="budget",
            cut_edges=(),
            entangled_edges=(),
            pareto_frontier=[(0, 1.0)],
            edge_profiles=[],
        )

    def _eval_subset_log_gamma_sq(idxs: Sequence[int]) -> float:
        if not idxs:
            return 0.0
        if cutting_mode == "lo":
            return sum(cross_profiles[i].log_gamma_sq_lo for i in idxs)
        pair_alpha: Dict[Tuple[int, int], float] = {}
        qgt2_lg = 0.0
        for i in idxs:
            prof = cross_profiles[i]
            if len(prof.spanned_partitions) == 2:
                pr = (prof.spanned_partitions[0], prof.spanned_partitions[1])
                pair_alpha[pr] = pair_alpha.get(pr, 0.0) + prof.alpha_locc
            else:
                qgt2_lg += prof.log_gamma_sq_lo
        lg = qgt2_lg
        for av in pair_alpha.values():
            if av <= 0.0:
                continue
            if av > 350.0:
                lg += 2.0 * (av + math.log(2.0))
            else:
                lg += 2.0 * math.log(2.0 * math.exp(av) - 1.0)
        return lg

    # Exact O(R * E_tot) 0-1 Knapsack DP indexed by integer saved ebits E in [0..E_tot]
    # Note: when `dist` is provided, break ties toward higher weighted_ebits_saved.
    def _run_dp(weights: List[float]) -> Dict[int, Tuple[float, float, Tuple[int, ...]]]:
        INF = float("inf")
        dp = [INF] * (E_tot + 1)
        dp_w = [-1.0] * (E_tot + 1)
        dp[0] = 0.0
        dp_w[0] = 0.0
        choice = [[False] * (E_tot + 1) for _ in range(len(cross_profiles))]
        max_e = 0
        for i, prof in enumerate(cross_profiles):
            eb = prof.ebits
            w_i = weights[i]
            val_w = prof.weighted_ebits
            row = choice[i]
            for e in range(max_e, -1, -1):
                if dp[e] == INF:
                    continue
                cand = dp[e] + w_i
                cand_w = dp_w[e] + val_w
                if cand + 1e-13 < dp[e + eb] or (
                    abs(cand - dp[e + eb]) <= 1e-13 and cand_w > dp_w[e + eb] + 1e-13
                ):
                    dp[e + eb] = cand
                    dp_w[e + eb] = cand_w
                    row[e + eb] = True
            max_e += eb

        out: Dict[int, Tuple[float, float, Tuple[int, ...]]] = {}
        for e in range(E_tot + 1):
            if dp[e] == INF:
                continue
            sub: List[int] = []
            rem = e
            for i in range(len(cross_profiles) - 1, -1, -1):
                if choice[i][rem]:
                    sub.append(i)
                    rem -= cross_profiles[i].ebits
            sub.reverse()
            out[e] = (_eval_subset_log_gamma_sq(sub), dp_w[e], tuple(sub))
        return out

    if cutting_mode == "lo":
        best_by_e = _run_dp([p.log_gamma_sq_lo for p in cross_profiles])
    else:
        # Run DP under both Joint-LOCC linear proxy (2*alpha) and LO proxy, taking exact min per E
        c1 = _run_dp(
            [
                2.0 * p.alpha_locc if len(p.spanned_partitions) == 2 else p.log_gamma_sq_lo
                for p in cross_profiles
            ]
        )
        c2 = _run_dp([p.log_gamma_sq_lo for p in cross_profiles])
        best_by_e = dict(c1)
        for e, (lg2, w2, sub2) in c2.items():
            if e not in best_by_e or lg2 + 1e-13 < best_by_e[e][0]:
                best_by_e[e] = (lg2, w2, sub2)

    pareto_frontier: List[Tuple[int, float]] = [
        (e, math.exp(min(best_by_e[e][0], 700.0))) for e in sorted(best_by_e)
    ]

    max_log = math.log(max_gamma_sq) + 1e-12
    feasible_es = [e for e in sorted(best_by_e) if best_by_e[e][0] <= max_log]

    if bell_fidelity is not None and n_shots is not None:
        selected_by = "noisy_rmse"
        F = float(bell_fidelity)
        N = float(n_shots)
        best_e = 0
        best_rmse = float("inf")
        for e in feasible_es:
            lg, _w_saved, _sub = best_by_e[e]
            g2 = math.exp(min(lg, 700.0))
            rem_e = E_tot - e
            bias = 1.0 - (F ** rem_e)
            shot_var = g2 / N
            rmse = math.sqrt(bias * bias + shot_var)
            if rmse < best_rmse - 1e-15:
                best_rmse = rmse
                best_e = e
    else:
        selected_by = "budget"
        best_e = max(feasible_es) if feasible_es else 0

    best_lg, best_w_saved, best_sub = best_by_e[best_e]
    best_g2 = math.exp(min(best_lg, 700.0))
    cut_idx_set = set(best_sub)

    cut_edges: List[Hyperedge] = []
    entangled_edges: List[Hyperedge] = []

    for i, prof in enumerate(cross_profiles):
        edge = prof.edge
        meta = dict(work_hdh.edge_metadata.get(edge, {}))
        if i in cut_idx_set:
            cut_edges.append(edge)
            work_hdh.tau[edge] = NodeType.CLASSICAL.value
            work_hdh.phi[edge] = Realisation.PREDICTED.value
            work_hdh.edge_role.pop(edge, None)
            work_hdh.edge_weight[edge] = 1
            meta.update(
                {
                    "hybrid_mode": "circuit_cut",
                    "cutting_mode": cutting_mode,
                    "saved_ebits": prof.ebits,
                    "log_gamma_sq_lo": round(prof.log_gamma_sq_lo, 6),
                    "alpha_locc": round(prof.alpha_locc, 6),
                }
            )
            work_hdh.edge_metadata[edge] = meta
        else:
            entangled_edges.append(edge)
            role = EdgeRole.TELEDATA.value if prof.is_wire_cut else EdgeRole.TELEGATE.value
            work_hdh.tau[edge] = NodeType.QUANTUM.value
            work_hdh.phi[edge] = Realisation.ACTUAL.value
            work_hdh.edge_role[edge] = role
            if prof.ebits != 1 or edge in work_hdh.edge_weight:
                work_hdh.edge_weight[edge] = prof.ebits
            meta.update(
                {
                    "hybrid_mode": role,
                    "ebits": prof.ebits,
                }
            )
            work_hdh.edge_metadata[edge] = meta

    return HybridCutResult(
        hdh=work_hdh,
        partitions=node_partitions,
        total_ebits=E_tot,
        remaining_ebits=E_tot - best_e,
        ebits_saved=best_e,
        weighted_ebits_saved=float(best_w_saved),
        gamma_sq=best_g2,
        log_gamma_sq=best_lg,
        cutting_mode=cutting_mode,
        model_kind=model_kind,
        is_m_independent=is_m_indep,
        selected_by=selected_by,
        cut_edges=tuple(cut_edges),
        entangled_edges=tuple(entangled_edges),
        pareto_frontier=pareto_frontier,
        edge_profiles=cross_profiles,
    )


def hybrid_knapsack_cutter(
    hdh_or_model: Union[HDH, Any],
    k: int,
    cap: Union[int, Sequence[int]],
    *,
    base_cutter: str = "compute_cut",
    max_gamma_sq: float = 100.0,
    cutting_mode: str = "joint_locc",
    bell_fidelity: Optional[float] = None,
    n_shots: Optional[int] = None,
    dist: Optional[Sequence[Sequence[float]]] = None,
    inplace: bool = False,
    **cutter_kwargs: Any,
) -> HybridCutResult:
    """First-class HDH hybrid entanglement + circuit-cutting partitioner.

    Verifies model/HDH compatibility upfront, partitions qubits across ``k`` devices
    with capacity ``cap`` using ``base_cutter``, and solves the exact ``O(R * E_tot)``
    0-1 Knapsack hybrid allocation (``LO`` or ``Joint-LOCC``).

    Args:
        hdh_or_model: A compatible ``HDH`` or ``Model`` (``HamiltonModel``, ``Circuit``,
            ``MBQC``).
        k: Number of devices (QPUs).
        cap: Per-device qubit capacity (int or sequence of length ``k``).
        base_cutter: Underlying partitioner: ``"compute_cut"`` (default),
            ``"metis_telegate"``, ``"kahypar"``, or ``"kahypar_nodebalanced"``.
        max_gamma_sq: Maximum allowed sampling overhead ``Gamma^2``.
        cutting_mode: ``"joint_locc"`` (default) or ``"lo"``.
        bell_fidelity: Optional Bell-pair fidelity for noisy-RMSE selection.
        n_shots: Optional shot budget paired with ``bell_fidelity``.
        dist: Optional ``k x k`` device distance matrix.
        inplace: Whether to mutate the input ``HDH`` in place.
        **cutter_kwargs: Extra keyword arguments forwarded to ``base_cutter``.

    Returns:
        ``HybridCutResult`` with the updated ``HDH``, partitions, remaining Bell pairs,
        ``gamma_sq``, and exact Pareto frontier.
    """
    compatible, reason = is_hybrid_cut_compatible(hdh_or_model)
    if not compatible:
        raise ValueError(f"Incompatible with hybrid cutting: {reason}")

    hdh, _ = _extract_hdh_and_hint(hdh_or_model)

    from hdh.passes import cut as cut_mod

    if base_cutter == "hamilton":
        from hdh.models.hamilton import HamiltonModel, partition_to_hdh_sets
        from hdh.hamilton import compile_hamilton_dqc

        if not isinstance(hdh_or_model, HamiltonModel):
            raise ValueError(
                "base_cutter='hamilton' requires a HamiltonModel instance."
            )
        is_scalar_cap = isinstance(cap, numbers.Integral) and not isinstance(cap, bool)
        caps_list = [int(cap)] * k if is_scalar_cap else [int(c) for c in cap]
        if hdh_or_model.partition is not None and hdh_or_model.partition.n_qpus == k:
            hdh = hdh_or_model.build_hdh()
            partitions = partition_to_hdh_sets(hdh, hdh_or_model.partition)
        else:
            plan = compile_hamilton_dqc(
                hdh_or_model.proc,
                capacities=tuple(caps_list),
                **cutter_kwargs,
            )
            hm_compiled = HamiltonModel.from_compiled_plan(plan)
            hdh = hm_compiled.build_hdh()
            partitions = partition_to_hdh_sets(hdh, plan.partition)
    elif base_cutter == "compute_cut":
        partitions, _ = cut_mod.compute_cut(hdh, k, cap, dist=dist, **cutter_kwargs)
    elif base_cutter == "kahypar":
        partitions, _ = cut_mod.kahypar_cutter(hdh, k, cap, **cutter_kwargs)
    elif base_cutter == "kahypar_nodebalanced":
        partitions, _ = cut_mod.kahypar_cutter_nodebalanced(hdh, k, **cutter_kwargs)
    elif base_cutter == "metis_telegate":
        if not (isinstance(cap, numbers.Integral) and not isinstance(cap, bool)):
            raise ValueError("base_cutter='metis_telegate' requires an integer cap.")
        partitions, _, _, _ = cut_mod.metis_telegate(hdh, k, int(cap))
    else:
        raise ValueError(
            f"Unknown base_cutter={base_cutter!r}; expected 'compute_cut', "
            f"'hamilton', 'metis_telegate', 'kahypar', or 'kahypar_nodebalanced'."
        )

    return apply_hybrid_cut(
        hdh,
        partitions,
        max_gamma_sq=max_gamma_sq,
        cutting_mode=cutting_mode,
        bell_fidelity=bell_fidelity,
        n_shots=n_shots,
        dist=dist,
        inplace=inplace,
    )
