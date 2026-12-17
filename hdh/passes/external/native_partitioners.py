"""Native HDH-compatible classical hypergraph, graph, and exact ILP partitioners.

Every backend in this module operates directly on an ``HDH`` object via
``extract_qubit_hypergraph`` / ``extract_qubit_interaction_graph`` (reading
``hdh.wire_of`` rather than circuit-specific node names), so every backend here
works across **all** HDH models (``Circuit``, ``MBQC``, ``QW``, ``QCA``,
``HamiltonModel``).
"""

from __future__ import annotations

import importlib.metadata
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from hdh.hdh import HDH
from .runner import CutterSpec, register_cutter
from .schema import (
    ComparisonResult,
    CutterCategory,
    HardwareSpec,
    audit_partition_capacity,
    extract_qubit_hypergraph,
    extract_qubit_interaction_graph,
    qubit_assignment_to_hdh_partitions,
    score_hdh_partitions,
)


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except Exception:
        return "installed"


def _check_import(module_name: str, dist_name: Optional[str] = None) -> Tuple[bool, str]:
    try:
        __import__(module_name)
        return True, f"installed ({_pkg_version(dist_name or module_name)})"
    except Exception as exc:
        return False, f"{module_name} not installed ({exc})"


def _build_native_result(
    *,
    backend: str,
    display_name: str,
    version: str,
    hdh: HDH,
    spec: HardwareSpec,
    wire_to_block: Dict[str, int],
    runtime_s: float,
    heterogeneous_caps_supported: bool,
    topology_aware: bool,
    caveats: Optional[List[str]] = None,
    metadata: Optional[Dict] = None,
) -> ComparisonResult:
    caps = spec.normalised_caps()
    partitions = qubit_assignment_to_hdh_partitions(hdh, wire_to_block, spec.k)
    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)

    notes = list(caveats or [])
    if overflow > 0:
        notes.append(f"Violated per-QPU qubit caps {caps} by {overflow} total qubit slots (used={used}).")

    return ComparisonResult(
        backend=backend,
        display_name=display_name,
        version=version,
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"telegate": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=heterogeneous_caps_supported,
        topology_aware=topology_aware,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=runtime_s,
        caveats=notes,
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# 1. Mt-KaHyPar (hypergraph partitioner, supports heterogeneous caps + target graph)
# ---------------------------------------------------------------------------

_MTKAHYPAR_INSTANCE = None


def _get_mtkahypar_instance():
    global _MTKAHYPAR_INSTANCE
    if _MTKAHYPAR_INSTANCE is None:
        import mtkahypar

        _MTKAHYPAR_INSTANCE = mtkahypar.initialize(1)
    return _MTKAHYPAR_INSTANCE


def run_mtkahypar(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    import mtkahypar

    caps = spec.normalised_caps()
    wires, edges, weights = extract_qubit_hypergraph(hdh, quantum_only=True)
    n = len(wires)
    if n == 0:
        return _build_native_result(
            backend="mtkahypar",
            display_name="Mt-KaHyPar (hypergraph)",
            version=_pkg_version("mtkahypar"),
            hdh=hdh,
            spec=spec,
            wire_to_block={},
            runtime_s=0.0,
            heterogeneous_caps_supported=True,
            topology_aware=spec.dist is not None,
        )
    if sum(caps) < n:
        raise RuntimeError(f"Total capacity {sum(caps)} < number of qubits {n}.")

    caveats: List[str] = []
    t0 = time.perf_counter()

    if not edges or spec.k == 1:
        wire_to_block = {}
        idx = 0
        for p, c in enumerate(caps):
            for _ in range(c):
                if idx < n:
                    wire_to_block[wires[idx]] = p
                    idx += 1
        elapsed = time.perf_counter() - t0
    else:
        mt = _get_mtkahypar_instance()
        mtkahypar.set_seed(spec.seed)
        ctx = mt.context_from_preset(mtkahypar.PresetType.DEFAULT)
        ctx.set_partitioning_parameters(spec.k, 0.03, mtkahypar.Objective.CUT)
        ctx.set_individual_target_block_weights(caps)
        ctx.logging = False

        node_weights = [1] * n
        hg = mt.create_hypergraph(ctx, n, len(edges), edges, node_weights, weights)

        used_target_graph = False
        if spec.dist is not None and spec.k > 1 and hasattr(hg, "map_onto_graph"):
            t_edges = []
            t_weights = []
            for i in range(spec.k):
                for j in range(i + 1, spec.k):
                    d = float(spec.dist[i][j])
                    if d > 0:
                        t_edges.append((i, j))
                        t_weights.append(max(1, int(round(d * 100))))
            if t_edges:
                target_graph = mt.create_target_graph(ctx, spec.k, len(t_edges), t_edges, t_weights)
                part_hg = hg.map_onto_graph(target_graph, ctx)
                used_target_graph = True
            else:
                part_hg = hg.partition(ctx)
        else:
            part_hg = hg.partition(ctx)

        wire_to_block = {wires[i]: int(part_hg.block_id(i)) for i in range(n)}
        elapsed = time.perf_counter() - t0
        if spec.dist is not None and not used_target_graph:
            caveats.append("Mt-KaHyPar target-graph mapping unavailable; ran unweighted hypergraph cut.")

    return _build_native_result(
        backend="mtkahypar",
        display_name="Mt-KaHyPar (hypergraph)",
        version=_pkg_version("mtkahypar"),
        hdh=hdh,
        spec=spec,
        wire_to_block=wire_to_block,
        runtime_s=elapsed,
        heterogeneous_caps_supported=True,
        topology_aware=spec.dist is not None,
        caveats=caveats,
        metadata={"n_wires": n, "n_hyperedges": len(edges)},
    )


# ---------------------------------------------------------------------------
# 2. PyMetis (bundled METIS graph partitioner on qubit interaction graph)
# ---------------------------------------------------------------------------

def run_pymetis(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    import pymetis

    caps = spec.normalised_caps()
    wires, weighted_edges = extract_qubit_interaction_graph(hdh, quantum_only=True)
    n = len(wires)
    if sum(caps) < n:
        raise RuntimeError(f"Total capacity {sum(caps)} < number of qubits {n}.")

    caveats: List[str] = []
    if spec.dist is not None:
        caveats.append("PyMetis does not use network distance matrix `dist`.")

    t0 = time.perf_counter()
    if n == 0 or spec.k == 1 or not weighted_edges:
        wire_to_block = {}
        idx = 0
        for p, c in enumerate(caps):
            for _ in range(c):
                if idx < n:
                    wire_to_block[wires[idx]] = p
                    idx += 1
        raw_cut = 0
    else:
        adj_lists: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
        for u, v, w in weighted_edges:
            adj_lists[u].append((v, w))
            adj_lists[v].append((u, w))

        xadj = [0]
        adjncy: List[int] = []
        eweights: List[int] = []
        for nbrs in adj_lists:
            for v, w in nbrs:
                adjncy.append(v)
                eweights.append(w)
            xadj.append(len(adjncy))

        total_cap = float(sum(caps))
        tpwgts = [float(c) / total_cap for c in caps] if spec.is_heterogeneous() else None
        options = pymetis.Options(seed=spec.seed)
        csr = pymetis.CSRAdjacency(adj_starts=xadj, adjacent=adjncy)
        raw_cut, membership = pymetis.part_graph(
            spec.k,
            adjacency=csr,
            eweights=eweights,
            tpwgts=tpwgts,
            options=options,
        )
        wire_to_block = {wires[i]: int(membership[i]) for i in range(n)}
    elapsed = time.perf_counter() - t0

    return _build_native_result(
        backend="pymetis",
        display_name="PyMetis (qubit graph)",
        version=_pkg_version("pymetis"),
        hdh=hdh,
        spec=spec,
        wire_to_block=wire_to_block,
        runtime_s=elapsed,
        heterogeneous_caps_supported=True,
        topology_aware=False,
        caveats=caveats,
        metadata={"raw_graph_edge_cut": int(raw_cut), "n_wires": n},
    )


# ---------------------------------------------------------------------------
# 3. KaMinPar (parallel deep multilevel graph partitioner with exact max block weights)
# ---------------------------------------------------------------------------

def run_kaminpar(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    from pathlib import Path
    import tempfile
    import kaminpar

    caps = spec.normalised_caps()
    wires, weighted_edges = extract_qubit_interaction_graph(hdh, quantum_only=True)
    n = len(wires)
    if sum(caps) < n:
        raise RuntimeError(f"Total capacity {sum(caps)} < number of qubits {n}.")

    caveats: List[str] = []
    if spec.dist is not None:
        caveats.append("KaMinPar does not use network distance matrix `dist`.")

    t0 = time.perf_counter()
    if n == 0 or spec.k == 1 or not weighted_edges:
        wire_to_block = {}
        idx = 0
        for p, c in enumerate(caps):
            for _ in range(c):
                if idx < n:
                    wire_to_block[wires[idx]] = p
                    idx += 1
    else:
        adj_lists: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
        for u, v, w in weighted_edges:
            adj_lists[u].append((v, w))
            adj_lists[v].append((u, w))

        # Write METIS graph format (fmt=001 -> edge weights only, 1-indexed vertices).
        lines = [f"{n} {len(weighted_edges)} 001"]
        for nbrs in adj_lists:
            tokens = []
            for v, w in nbrs:
                tokens.append(f"{v + 1} {w}")
            lines.append(" ".join(tokens))

        with tempfile.TemporaryDirectory(prefix="hdh_kaminpar_") as tmpdir:
            gpath = Path(tmpdir) / "qubit.graph"
            gpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
            kaminpar.reseed(spec.seed)
            ctx = kaminpar.default_context()
            graph = kaminpar.load_graph(str(gpath), kaminpar.GraphFileFormat.METIS)
            partitioner = kaminpar.KaMinPar(1, ctx)
            membership = partitioner.compute_partition(graph, [int(c) for c in caps])

        wire_to_block = {wires[i]: int(membership[i]) for i in range(n)}
    elapsed = time.perf_counter() - t0

    return _build_native_result(
        backend="kaminpar",
        display_name="KaMinPar (qubit graph)",
        version=_pkg_version("kaminpar"),
        hdh=hdh,
        spec=spec,
        wire_to_block=wire_to_block,
        runtime_s=elapsed,
        heterogeneous_caps_supported=True,
        topology_aware=False,
        caveats=caveats,
        metadata={"n_wires": n},
    )


# ---------------------------------------------------------------------------
# 4. Exact Static Qubit-Level Hypergraph MILP (SciPy / HiGHS — license-free)
# ---------------------------------------------------------------------------

def run_exact_ilp(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    caps = spec.normalised_caps()
    wires, edges, weights = extract_qubit_hypergraph(hdh, quantum_only=True)
    n = len(wires)
    k = spec.k
    m = len(edges)
    if sum(caps) < n:
        raise RuntimeError(f"Total capacity {sum(caps)} < number of qubits {n}.")

    caveats: List[str] = []
    if spec.dist is not None:
        caveats.append("exact_ilp currently optimizes unweighted hyperedge cut count (ignores `dist`).")

    t0 = time.perf_counter()
    if n == 0 or k == 1 or m == 0:
        wire_to_block = {}
        idx = 0
        for p, c in enumerate(caps):
            for _ in range(c):
                if idx < n:
                    wire_to_block[wires[idx]] = p
                    idx += 1
        elapsed = time.perf_counter() - t0
        return _build_native_result(
            backend="exact_ilp",
            display_name="Exact ILP (HiGHS, static qubit)",
            version=_pkg_version("scipy"),
            hdh=hdh,
            spec=spec,
            wire_to_block=wire_to_block,
            runtime_s=elapsed,
            heterogeneous_caps_supported=True,
            topology_aware=False,
            caveats=caveats,
            metadata={"optimal": True},
        )

    # Variables:
    #   x[v, p] in {0, 1} for v in 0..n-1, p in 0..k-1   (indices 0 .. n*k - 1)
    #   a[e, p] in [0, 1] : 1 if ALL vertices of hyperedge e are in block p
    #                       (indices n*k .. n*k + m*k - 1)
    # Hyperedge e is UNCUT iff sum_p a[e, p] == 1, so cut_e = 1 - sum_p a[e, p].
    # Minimizing sum_e w_e * (1 - sum_p a[e, p]) == maximizing sum_{e,p} w_e * a[e, p].
    num_x = n * k
    num_a = m * k
    num_vars = num_x + num_a

    c_obj = np.zeros(num_vars, dtype=float)
    for e_idx, w in enumerate(weights):
        for p in range(k):
            c_obj[num_x + e_idx * k + p] = -float(w)

    integrality = np.zeros(num_vars, dtype=int)
    integrality[:num_x] = 1  # a[e,p] automatically takes {0, 1} at optimum!

    lb = np.zeros(num_vars, dtype=float)
    ub = np.ones(num_vars, dtype=float)
    # Symmetry breaking when caps are uniform: pin wire 0 to partition 0.
    if not spec.is_heterogeneous():
        lb[0] = 1.0
        for p in range(1, k):
            ub[p] = 0.0

    # Count constraints:
    #   n assignment equalities: sum_p x[v, p] == 1
    #   k capacity inequalities: sum_v x[v, p] <= cap[p]
    #   sum_e len(e) * k uncut-link inequalities: a[e, p] - x[v, p] <= 0
    n_link = sum(len(e) for e in edges) * k
    n_rows = n + k + n_link
    A = lil_matrix((n_rows, num_vars), dtype=float)
    c_lb = np.full(n_rows, -np.inf, dtype=float)
    c_ub = np.zeros(n_rows, dtype=float)

    row = 0
    for v in range(n):
        for p in range(k):
            A[row, v * k + p] = 1.0
        c_lb[row] = 1.0
        c_ub[row] = 1.0
        row += 1

    for p in range(k):
        for v in range(n):
            A[row, v * k + p] = 1.0
        c_ub[row] = float(caps[p])
        row += 1

    for e_idx, verts in enumerate(edges):
        for p in range(k):
            a_col = num_x + e_idx * k + p
            for v in verts:
                A[row, a_col] = 1.0
                A[row, v * k + p] = -1.0
                c_ub[row] = 0.0
                row += 1

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A.tocsc(), c_lb, c_ub),
        options={"time_limit": min(float(spec.timeout_s), 30.0)},
    )
    elapsed = time.perf_counter() - t0

    if res.x is None:
        raise RuntimeError(f"HiGHS MILP failed to find a feasible partition: {res.message}")

    x_sol = res.x[:num_x].reshape(n, k)
    wire_to_block = {wires[v]: int(np.argmax(x_sol[v])) for v in range(n)}
    is_opt = bool(res.status == 0)
    if not is_opt:
        caveats.append(f"HiGHS MILP reached limit before proving optimality ({res.message}).")

    return _build_native_result(
        backend="exact_ilp",
        display_name="Exact ILP (HiGHS, static qubit)",
        version=_pkg_version("scipy"),
        hdh=hdh,
        spec=spec,
        wire_to_block=wire_to_block,
        runtime_s=elapsed,
        heterogeneous_caps_supported=True,
        topology_aware=False,
        caveats=caveats,
        metadata={"optimal": is_opt, "milp_status": int(res.status)},
    )


# ---------------------------------------------------------------------------
# 5. KaHIP KaFFPa (Karlsruhe High Quality Partitioning, MIT)
# ---------------------------------------------------------------------------

def run_kahip_kaffpa(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    import kahip

    caps = spec.normalised_caps()
    wires, weighted_edges = extract_qubit_interaction_graph(hdh, quantum_only=True)
    n = len(wires)
    if sum(caps) < n:
        raise RuntimeError(f"Total capacity {sum(caps)} < number of qubits {n}.")

    caveats: List[str] = []
    if spec.is_heterogeneous():
        caveats.append("KaHIP KaFFPa targets uniform block balance rather than heterogeneous per-QPU capacities.")
    if spec.dist is not None:
        caveats.append("KaHIP KaFFPa does not use network distance matrix `dist`.")

    t0 = time.perf_counter()
    if n == 0 or spec.k == 1 or not weighted_edges:
        wire_to_block = {}
        idx = 0
        for p, c in enumerate(caps):
            for _ in range(c):
                if idx < n:
                    wire_to_block[wires[idx]] = p
                    idx += 1
        raw_cut = 0
    else:
        adj_lists: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
        for u, v, w in weighted_edges:
            w_int = max(1, int(w))
            adj_lists[u].append((v, w_int))
            adj_lists[v].append((u, w_int))

        vwgt = [1] * n
        xadj = [0]
        adjncy: List[int] = []
        adjcwgt: List[int] = []
        for nbrs in adj_lists:
            for v, w_int in nbrs:
                adjncy.append(v)
                adjcwgt.append(w_int)
            xadj.append(len(adjncy))

        raw_cut, blocks = kahip.kaffpa(
            vwgt,
            xadj,
            adjcwgt,
            adjncy,
            int(spec.k),
            0.03,
            True,
            int(spec.seed),
            kahip.STRONG,
        )
        wire_to_block = {wires[i]: int(blocks[i]) for i in range(n)}
    elapsed = time.perf_counter() - t0

    return _build_native_result(
        backend="kahip_kaffpa",
        display_name="KaHIP KaFFPa (qubit graph)",
        version=_pkg_version("kahip"),
        hdh=hdh,
        spec=spec,
        wire_to_block=wire_to_block,
        runtime_s=elapsed,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        caveats=caveats,
        metadata={"raw_graph_edge_cut": int(raw_cut), "n_wires": n, "mode": "STRONG"},
    )


def register_native_partitioners() -> None:
    register_cutter(
        CutterSpec(
            name="mtkahypar",
            display_name="Mt-KaHyPar (hypergraph)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="Multithreaded hypergraph partitioner supporting heterogeneous block weights and target graphs.",
            runner=run_mtkahypar,
            availability=lambda: _check_import("mtkahypar"),
        )
    )
    register_cutter(
        CutterSpec(
            name="pymetis",
            display_name="PyMetis (qubit graph)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="Bundled METIS multilevel graph partitioner on HDH qubit interaction graph.",
            runner=run_pymetis,
            availability=lambda: _check_import("pymetis"),
        )
    )
    register_cutter(
        CutterSpec(
            name="kaminpar",
            display_name="KaMinPar (qubit graph)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="Parallel deep multilevel graph partitioner with exact max block weights.",
            runner=run_kaminpar,
            availability=lambda: _check_import("kaminpar"),
        )
    )
    register_cutter(
        CutterSpec(
            name="exact_ilp",
            display_name="Exact ILP (HiGHS, static qubit)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="License-free SciPy/HiGHS MILP solving static qubit-level hypergraph min-cut with hard capacities.",
            runner=run_exact_ilp,
            availability=lambda: _check_import("scipy.optimize", "scipy"),
        )
    )
    register_cutter(
        CutterSpec(
            name="kahip_kaffpa",
            display_name="KaHIP KaFFPa (qubit graph)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="Karlsruhe High Quality Partitioning (KaHIP KaFFPa STRONG, MIT) over HDH qubit interaction graph.",
            runner=run_kahip_kaffpa,
            availability=lambda: _check_import("kahip"),
        )
    )
