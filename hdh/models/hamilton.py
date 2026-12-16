"""Native ``hdh.models.base.Model`` implementation for symbolic Hamilton programs.

``HamiltonModel`` lifts HDH above circuit-level Trotterization by representing
symbolic Pauli Hamiltonians (and certified compiled hybrid plans) directly as
compact k-local hypergraphs that satisfy the ``hdh.models.base.Model`` Protocol.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from hdh.hdh import EdgeRole, HDH, NodeType, Realisation
from hdh.models.circuit import Circuit
from hdh.hamilton.compiler import CompiledBlock, CompiledPlan
from hdh.hamilton.distributed import Partition
from hdh.hamilton.hybrid import HybridAllocation, q_party_log_gamma_sq
from hdh.hamilton.pauli import HamiltonProc


class HamiltonModel:
    """Native HDH ``Model`` for a symbolic Hamilton process or compiled plan.

    Satisfies ``hdh.models.base.Model`` (runtime-checkable Protocol) and all
    HDH model invariants: every node is created via ``HDH.add_node``, wires are
    named ``q<i>``, each wire keeps a single type, and quantum hyperedges hold
    no classical nodes.

    Examples:
        >>> from hdh.models.base import Model
        >>> from hdh.models.hamilton import HamiltonModel
        >>> from hdh.hamilton import Dyadic, HamiltonProc
        >>> proc = HamiltonProc(4, [(Dyadic(1, 2), "XXII"), (Dyadic(1, 3), "IIZZ"), (Dyadic(1, 4), "IXXI")])
        >>> model = HamiltonModel(proc)
        >>> isinstance(model, Model)
        True
        >>> graph = model.build_hdh()
        >>> len(graph.hyperedges)
        3
    """

    def __init__(
        self,
        proc: HamiltonProc,
        blocks: Optional[Sequence[CompiledBlock]] = None,
        multirate_delta: int = 0,
        partition: Optional[Partition] = None,
        cut_block_indices: Optional[Sequence[int]] = None,
    ) -> None:
        self.proc = proc
        self.blocks = list(blocks) if blocks is not None else None
        self.multirate_delta = multirate_delta
        self.partition = partition
        self.cut_block_indices = (
            set(cut_block_indices) if cut_block_indices is not None else set()
        )

    @classmethod
    def from_compiled_plan(cls, plan: CompiledPlan) -> "HamiltonModel":
        """Build a ``HamiltonModel`` from a certified ``CompiledPlan``."""
        return cls(
            proc=plan.scheduled_proc,
            blocks=plan.blocks,
            multirate_delta=int(plan.multirate_o2["delta_star"]),
            partition=plan.partition,
            cut_block_indices=(),
        )

    @classmethod
    def from_hybrid_plan(
        cls,
        plan: CompiledPlan,
        allocation: HybridAllocation,
    ) -> "HamiltonModel":
        """Build a native hybrid ``HamiltonModel`` encoding both entangled
        TeleGate blocks and quasiprobabilistically cut blocks.

        Entangled cross-cut blocks become ``NodeType.QUANTUM`` hyperedges with
        ``role=EdgeRole.TELEGATE`` and ``edge_weight=block.cat_ebits``. Cut
        blocks become purely local per-QPU ``NodeType.QUANTUM`` hyperedges
        paired with a ``NodeType.CLASSICAL`` (``Realisation.PREDICTED``)
        correlation hyperedge carrying ``gamma_sq_bound`` metadata, so
        ``hdh.passes.cut.cost(graph, partition_sets)`` returns exact
        ``(remaining_cat_ebits, n_cut_blocks)``.
        """
        return cls(
            proc=plan.scheduled_proc,
            blocks=plan.blocks,
            multirate_delta=int(plan.multirate_o2["delta_star"]),
            partition=plan.partition,
            cut_block_indices=allocation.cut_block_indices,
        )

    def build_hdh(self, hdh_cls=HDH) -> HDH:
        """Translate the Hamilton process or compiled plan into an ``HDH``."""
        hdh = hdh_cls()
        qubit_time: Dict[int, int] = {q: 0 for q in range(self.proc.n_qubits)}
        if not hasattr(hdh, "edge_weight"):
            hdh.edge_weight = {}

        for q in range(self.proc.n_qubits):
            hdh.add_node(f"q{q}", 0, NodeType.QUANTUM)

        if self.blocks is not None:
            for b_idx, block in enumerate(self.blocks):
                supp = sorted({q for _, p in block.terms for q in p.support()})
                if not supp:
                    continue
                t_start = max(qubit_time[q] for q in supp)
                t_end = t_start + 1

                is_pauli_cut = (
                    b_idx in self.cut_block_indices
                    and self.partition is not None
                    and block.cat_ebits > 0
                )

                if is_pauli_cut and self.partition is not None:
                    by_qpu: Dict[int, List[int]] = {}
                    for q in supp:
                        by_qpu.setdefault(self.partition.assignment[q], []).append(q)

                    cut_corr_nodes = set()
                    log_g = 0.0
                    for c, p in block.terms:
                        nq = len(self.partition.spanned_qpus(p))
                        if nq >= 2:
                            log_g += q_party_log_gamma_sq(
                                c.to_float(), num_qpus=nq, level=None
                            )
                    gamma_sq = math.exp(min(log_g, 700.0))

                    for qpu_id, q_list in sorted(by_qpu.items()):
                        loc_nodes = set()
                        for q in q_list:
                            n_in = hdh.add_node(
                                f"q{q}", qubit_time[q], NodeType.QUANTUM
                            )
                            n_out = hdh.add_node(f"q{q}", t_end, NodeType.QUANTUM)
                            loc_nodes.add(n_in)
                            loc_nodes.add(n_out)
                            qubit_time[q] = t_end
                        loc_edge = hdh.add_hyperedge(
                            loc_nodes,
                            NodeType.QUANTUM,
                            name=f"ham_cut_loc_b{b_idx}_qpu{qpu_id}",
                        )
                        hdh.edge_metadata[loc_edge] = {
                            "block_kind": block.kind,
                            "hybrid_mode": "pauli_cut_local_fragment",
                            "qpu": qpu_id,
                            "cat_ebits": 0,
                        }
                        cut_corr_nodes.add(f"q{q_list[0]}_t{t_end}")

                    c_edge = hdh.add_hyperedge(
                        cut_corr_nodes,
                        NodeType.CLASSICAL,
                        name=f"ham_qpd_cut_{b_idx}",
                        node_real=Realisation.PREDICTED,
                    )
                    hdh.edge_weight[c_edge] = 1
                    hdh.gate_params[c_edge] = [
                        round(2.0 * math.pi * c.to_float(), 6)
                        for c, _ in block.terms
                    ]
                    hdh.edge_metadata[c_edge] = {
                        "block_kind": block.kind,
                        "hybrid_mode": "pauli_cut",
                        "terms": [(str(p), str(c)) for c, p in block.terms],
                        "saved_cat_ebits": block.cat_ebits,
                        "cat_ebits": 0,
                        "gamma_sq_bound": round(gamma_sq, 6),
                        "log_gamma_sq_bound": round(log_g, 6),
                        "multirate_delta": self.multirate_delta,
                    }
                else:
                    node_ids = set()
                    for q in supp:
                        t_in = qubit_time[q]
                        n_in = hdh.add_node(f"q{q}", t_in, NodeType.QUANTUM)
                        n_out = hdh.add_node(f"q{q}", t_end, NodeType.QUANTUM)
                        node_ids.add(n_in)
                        node_ids.add(n_out)
                        qubit_time[q] = t_end

                    op_name = f"ham_{block.kind}_{b_idx}"
                    role = EdgeRole.TELEGATE if block.cat_ebits > 0 else None
                    edge = hdh.add_hyperedge(
                        node_ids, NodeType.QUANTUM, name=op_name, role=role
                    )
                    if block.cat_ebits > 0:
                        hdh.edge_weight[edge] = block.cat_ebits
                    hdh.gate_params[edge] = [
                        round(2.0 * math.pi * c.to_float(), 6)
                        for c, _ in block.terms
                    ]
                    hdh.edge_metadata[edge] = {
                        "block_kind": block.kind,
                        "hybrid_mode": "telegate" if block.cat_ebits > 0 else "local",
                        "terms": [(str(p), str(c)) for c, p in block.terms],
                        "cat_ebits": block.cat_ebits,
                        "cnot_ebits": block.cnot_ebits,
                        "bipartite_cut_rank": block.bipartite_cut_rank,
                        "multirate_delta": self.multirate_delta,
                    }
        else:
            for c, p in self.proc.terms:
                if c.is_zero():
                    continue
                supp = list(p.support())
                if not supp:
                    continue
                t_start = max(qubit_time[q] for q in supp)
                t_end = t_start + 1
                node_ids = set()
                for q in supp:
                    n_in = hdh.add_node(f"q{q}", qubit_time[q], NodeType.QUANTUM)
                    n_out = hdh.add_node(f"q{q}", t_end, NodeType.QUANTUM)
                    node_ids.add(n_in)
                    node_ids.add(n_out)
                    qubit_time[q] = t_end

                edge = hdh.add_hyperedge(
                    node_ids, NodeType.QUANTUM, name=f"pauli_{str(p).lower()}"
                )
                hdh.gate_params[edge] = [round(2.0 * math.pi * c.to_float(), 6)]
                hdh.edge_metadata[edge] = {
                    "pauli": str(p),
                    "coeff": str(c),
                    "multirate_delta": self.multirate_delta,
                }

        return hdh


def partition_to_hdh_sets(hdh_graph: HDH, partition: Partition) -> List[set]:
    """Map a ``Partition`` to ``hdh.passes.cut.cost``-compatible node partition sets."""
    bins: List[set] = [set() for _ in range(partition.n_qpus)]
    for node in hdh_graph.nodes:
        wire = hdh_graph.wire_of.get(node, "")
        if wire.startswith("q") and wire[1:].isdigit():
            q = int(wire[1:])
            if q < len(partition.assignment):
                bins[partition.assignment[q]].add(node)
    return bins


def trotter_step_to_hdh_circuit(proc: HamiltonProc, level: int = 0) -> Circuit:
    """Lower one Trotter step of a ``HamiltonProc`` into a gate-level
    ``hdh.models.circuit.Circuit`` using CNOT-ladder Pauli gadgets.
    """
    circ = Circuit()
    scale = 1.0 / float(1 << level)
    for c, p in proc.terms:
        if c.is_zero():
            continue
        supp = list(p.support())
        if not supp:
            continue
        theta = 4.0 * math.pi * c.to_float() * scale
        for q in supp:
            ch = p.paulis[q]
            if ch == "X":
                circ.add_instruction("h", [q])
            elif ch == "Y":
                circ.add_instruction("sdg", [q])
                circ.add_instruction("h", [q])
        for i in range(len(supp) - 1):
            circ.add_instruction("cx", [supp[i], supp[i + 1]])
        circ.add_instruction("rz", [supp[-1]], params=[theta])
        for i in range(len(supp) - 2, -1, -1):
            circ.add_instruction("cx", [supp[i], supp[i + 1]])
        for q in supp:
            ch = p.paulis[q]
            if ch == "X":
                circ.add_instruction("h", [q])
            elif ch == "Y":
                circ.add_instruction("h", [q])
                circ.add_instruction("s", [q])
    return circ
