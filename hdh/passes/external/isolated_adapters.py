"""Tier 2 isolated-environment adapters for external SOTA DQC compilers and
user-supplied classical hypergraph binaries.

Each adapter invokes an isolated Python environment under
``benchmarks/external/<tool>/.venv`` (or ``HDH_EXT_ENV_<TOOL>``) across a
clean JSON/OpenQASM subprocess boundary so conflicting Python/Qiskit pins
never touch HDH's core dependency tree.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from hdh.hdh import HDH
from .runner import (
    CutterSpec,
    build_circuit_worker_payload,
    register_cutter,
    resolve_isolated_env_python,
    resolve_worker_script,
    run_isolated_worker,
)
from .schema import (
    ComparisonResult,
    CutterCategory,
    HardwareSpec,
    audit_partition_capacity,
    ensure_circuit_hdh,
    export_freight_netl,
    export_hdh_dag_dot,
    export_hdh_dhgr,
    export_hgr,
    export_patoh,
    export_scotch_arch,
    export_scotch_graph,
    extract_qubit_interaction_graph,
    qubit_assignment_to_hdh_partitions,
    score_hdh_partitions,
)


def _check_isolated_env(env_name: str, extra_path: Optional[str] = None) -> Tuple[bool, str]:
    py = resolve_isolated_env_python(env_name)
    if py is None:
        return (
            False,
            f"Isolated env '{env_name}' not provisioned. "
            f"Run `bash benchmarks/external/{env_name}/setup.sh`.",
        )
    worker = resolve_worker_script(env_name)
    if not worker.is_file():
        return False, f"Worker script missing: {worker}"
    if extra_path is not None:
        p = worker.parent / extra_path
        if not p.exists():
            return (
                False,
                f"Upstream source missing at {p}. "
                f"Run `bash benchmarks/external/{env_name}/setup.sh`.",
            )
    return True, f"isolated env ready ({py})"


# ---------------------------------------------------------------------------
# 1 & 2. DISQCO (MLFM & FGP-rOEE) — Isolated env (qiskit==1.2.4)
# ---------------------------------------------------------------------------

def _run_disqco(hdh: HDH, spec: HardwareSpec, *, variant: str, backend_name: str) -> ComparisonResult:
    ensure_circuit_hdh(hdh, backend_name)
    py = resolve_isolated_env_python("disqco")
    if py is None:
        raise RuntimeError(
            "DISQCO isolated environment not found. Run `bash benchmarks/external/disqco/setup.sh`."
        )
    worker = resolve_worker_script("disqco")
    payload, _ = build_circuit_worker_payload(
        hdh,
        spec,
        variant=variant,
        strip_measurements=True,
    )
    return run_isolated_worker(
        python_exe=py,
        worker_script=worker,
        payload=payload,
        timeout_s=spec.timeout_s,
    )


def run_disqco_mlfm(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_disqco(hdh, spec, variant="mlfm", backend_name="disqco_mlfm")


def run_disqco_fgp_roee(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_disqco(hdh, spec, variant="fgp_roee", backend_name="disqco_fgp_roee")


# ---------------------------------------------------------------------------
# 3 & 4. AutoComm (MICRO 2022) — Burst-comm aggregation with documented initial placer
# ---------------------------------------------------------------------------

def _initial_qubit_mapping(hdh: HDH, spec: HardwareSpec, placer: str) -> Tuple[List[int], str]:
    """Compute a static ``qubit_idx -> qpu_id`` list for AutoComm."""
    caps = spec.normalised_caps()
    wires, weighted_edges = extract_qubit_interaction_graph(hdh, quantum_only=True)
    # Sort numerically by circuit qubit index (q0, q1, ...).
    ordered_wires = sorted(wires, key=lambda w: int(w[1:]))
    n = len(ordered_wires)
    if sum(caps) < n:
        raise RuntimeError(f"Total capacity {sum(caps)} < number of qubits {n}.")

    if placer == "sequential":
        mapping: List[int] = []
        for qpu_id, c in enumerate(caps):
            mapping.extend([qpu_id] * c)
        return mapping[:n], "sequential"

    if placer == "pymetis":
        try:
            import pymetis

            idx_of = {w: i for i, w in enumerate(ordered_wires)}
            orig_wire_of = {i: w for i, w in enumerate(wires)}
            adj_lists: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
            for u, v, w_val in weighted_edges:
                iu = idx_of[orig_wire_of[u]]
                iv = idx_of[orig_wire_of[v]]
                adj_lists[iu].append((iv, w_val))
                adj_lists[iv].append((iu, w_val))
            xadj = [0]
            adjncy: List[int] = []
            eweights: List[int] = []
            for nbrs in adj_lists:
                for v_i, w_val in nbrs:
                    adjncy.append(v_i)
                    eweights.append(w_val)
                xadj.append(len(adjncy))
            total_cap = float(sum(caps))
            tpwgts = [float(c) / total_cap for c in caps] if spec.is_heterogeneous() else None
            csr = pymetis.CSRAdjacency(adj_starts=xadj, adjacent=adjncy)
            _cut, membership = pymetis.part_graph(
                spec.k,
                adjacency=csr,
                eweights=eweights,
                tpwgts=tpwgts,
                options=pymetis.Options(seed=spec.seed),
            )
            return [int(m) for m in membership], "pymetis"
        except Exception:
            # Fall back to HDH's built-in metis_telegate if pymetis isn't installed.
            from hdh.passes.cut import metis_telegate

            bins, _, _, _ = metis_telegate(hdh, spec.k, max(caps))
            wire_to_b = {w: idx for idx, b in enumerate(bins) for w in b}
            return [int(wire_to_b[w]) for w in ordered_wires], "hdh_metis_telegate"

    raise ValueError(f"Unknown AutoComm initial placer: {placer}")


def _run_autocomm(hdh: HDH, spec: HardwareSpec, *, placer: str, backend_name: str) -> ComparisonResult:
    ensure_circuit_hdh(hdh, backend_name)
    py = resolve_isolated_env_python("autocomm")
    if py is None:
        raise RuntimeError(
            "AutoComm isolated environment not found. Run `bash benchmarks/external/autocomm/setup.sh`."
        )
    worker = resolve_worker_script("autocomm")
    payload, _ = build_circuit_worker_payload(
        hdh,
        spec,
        variant=placer,
        strip_measurements=True,
    )
    mapping, used_placer = _initial_qubit_mapping(hdh, spec, placer)
    payload["qubit_node_mapping"] = mapping
    payload["initial_placer"] = used_placer
    return run_isolated_worker(
        python_exe=py,
        worker_script=worker,
        payload=payload,
        timeout_s=spec.timeout_s,
    )


def run_autocomm_pymetis(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_autocomm(hdh, spec, placer="pymetis", backend_name="autocomm_pymetis")


def run_autocomm_sequential(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_autocomm(hdh, spec, placer="sequential", backend_name="autocomm_sequential")


# ---------------------------------------------------------------------------
# 5, 6, 7. memQ DQC — Isolated env (qiskit>=2.3.0)
# ---------------------------------------------------------------------------

def _run_memq_dqc(hdh: HDH, spec: HardwareSpec, *, variant: str, backend_name: str) -> ComparisonResult:
    ensure_circuit_hdh(hdh, backend_name)
    py = resolve_isolated_env_python("memq_dqc")
    if py is None:
        raise RuntimeError(
            "memQ DQC isolated environment not found. Run `bash benchmarks/external/memq_dqc/setup.sh`."
        )
    worker = resolve_worker_script("memq_dqc")
    payload, _ = build_circuit_worker_payload(
        hdh,
        spec,
        variant=variant,
        strip_measurements=True,
    )
    return run_isolated_worker(
        python_exe=py,
        worker_script=worker,
        payload=payload,
        timeout_s=spec.timeout_s,
    )


def run_memq_dqc_hypergraph(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_memq_dqc(hdh, spec, variant="hypergraph", backend_name="memq_dqc_hypergraph")


def run_memq_dqc_interaction(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_memq_dqc(hdh, spec, variant="interaction", backend_name="memq_dqc_interaction")


def run_memq_dqc_interaction_static(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_memq_dqc(
        hdh,
        spec,
        variant="interaction_static",
        backend_name="memq_dqc_interaction_static",
    )


# ---------------------------------------------------------------------------
# 8. Quantinuum pytket-dqc — Isolated env (pytket + pygraphviz + kahypar)
# ---------------------------------------------------------------------------

def run_pytket_dqc_annealing(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    ensure_circuit_hdh(hdh, "pytket_dqc_annealing")
    py = resolve_isolated_env_python("pytket_dqc")
    if py is None:
        raise RuntimeError(
            "pytket-dqc isolated environment not found. Run `bash benchmarks/external/pytket_dqc/setup.sh`."
        )
    worker = resolve_worker_script("pytket_dqc")
    payload, _ = build_circuit_worker_payload(
        hdh,
        spec,
        variant="annealing",
        strip_measurements=True,
    )
    return run_isolated_worker(
        python_exe=py,
        worker_script=worker,
        payload=payload,
        timeout_s=spec.timeout_s,
    )


# ---------------------------------------------------------------------------
# 8b. MSRG/Q-DICE — Boundary-aware distributed routing (isolated env)
# ---------------------------------------------------------------------------

def run_qdice_pymetis(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    ensure_circuit_hdh(hdh, "qdice_pymetis")
    py = resolve_isolated_env_python("qdice")
    if py is None:
        raise RuntimeError(
            "MSRG/Q-DICE isolated environment not found. Run `bash benchmarks/external/qdice/setup.sh`."
        )
    worker = resolve_worker_script("qdice")
    payload, _ = build_circuit_worker_payload(
        hdh,
        spec,
        variant="pymetis",
        strip_measurements=True,
    )
    mapping, used_placer = _initial_qubit_mapping(hdh, spec, "pymetis")
    payload["qubit_node_mapping"] = mapping
    payload["initial_placer"] = used_placer
    payload["num_iterations"] = 6
    return run_isolated_worker(
        python_exe=py,
        worker_script=worker,
        payload=payload,
        timeout_s=spec.timeout_s,
    )


# ---------------------------------------------------------------------------
# 9. dagP (GT-TDAlab/dagP, LGPL-3.0) — Native HDH Acyclic DAG Partitioner
# ---------------------------------------------------------------------------

def _resolve_dagp_binary() -> Optional[Path]:
    override = os.environ.get("HDH_DAGP_BIN")
    if override:
        p = Path(override)
        return p if p.is_file() else None
    default_bin = resolve_worker_script("dagp", "src_upstream/exe/rMLGP")
    return default_bin if default_bin.is_file() else None


def _check_dagp_bin() -> Tuple[bool, str]:
    bin_path = _resolve_dagp_binary()
    if bin_path is not None:
        return True, f"dagP rMLGP ready ({bin_path})"
    return (
        False,
        "dagP rMLGP binary not built. Run `bash benchmarks/external/dagp/setup.sh` "
        "or set HDH_DAGP_BIN=/path/to/rMLGP.",
    )


def run_dagp_acyclic(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    bin_path = _resolve_dagp_binary()
    if bin_path is None:
        raise RuntimeError(
            "dagP rMLGP binary not found. Run `bash benchmarks/external/dagp/setup.sh`."
        )

    caps = spec.normalised_caps()
    dot_text, ordered_nodes = export_hdh_dag_dot(hdh)
    n_nodes = len(ordered_nodes)
    k = spec.k

    caveats = [
        "dagP (rMLGP) enforces acyclic quotient graphs over HDH causal DAG nodes "
        "and balances DAG node counts rather than hard logical-qubit capacities."
    ]
    if spec.dist is not None:
        caveats.append("dagP does not use network distance matrix `dist`.")

    if n_nodes == 0 or k == 1:
        partitions = [set(ordered_nodes)] + [set() for _ in range(k - 1)]
        elapsed = 0.0
    else:
        # dagP uses --seed 0 to mean time-based seed; map 0 -> 1 for reproducibility.
        dagp_seed = int(spec.seed) if int(spec.seed) > 0 else 1
        with tempfile.TemporaryDirectory(prefix="hdh_dagp_") as td:
            dot_path = Path(td) / "hdh.dot"
            dot_path.write_text(dot_text, encoding="utf-8")
            cmd = [
                str(bin_path),
                str(dot_path),
                str(k),
                "--seed",
                str(dagp_seed),
                "--ratio",
                "1.05",
                "--use_binary_input",
                "0",
                "--write_parts",
                "1",
                "--print",
                "0",
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=spec.timeout_s,
                check=False,
            )
            elapsed = time.perf_counter() - t0

            part_files = sorted(Path(td).glob("hdh.dot.partsfile.part_*"))
            if proc.returncode != 0 or not part_files:
                raise RuntimeError(
                    f"dagP rMLGP failed (rc={proc.returncode}).\n"
                    f"STDOUT: {proc.stdout[-500:]}\nSTDERR: {proc.stderr[-500:]}"
                )
            raw_parts = [
                int(line.strip())
                for line in part_files[0].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        if len(raw_parts) != n_nodes:
            raise RuntimeError(
                f"dagP returned {len(raw_parts)} assignments for {n_nodes} HDH nodes."
            )
        # Normalise 1-indexed vs 0-indexed part labels if needed.
        min_p = min(raw_parts)
        offset = 1 if min_p == 1 and max(raw_parts) == k else 0
        partitions = [set() for _ in range(k)]
        for nid, p_val in zip(ordered_nodes, raw_parts):
            blk = max(0, min(k - 1, p_val - offset))
            partitions[blk].add(nid)

    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)
    if overflow > 0:
        caveats.append(f"Violated per-QPU qubit caps {caps} by {overflow} total qubit slots (used={used}).")

    # Capture short git SHA if built from upstream clone.
    ver = "LGPL-3.0"
    upstream_dir = bin_path.parents[1]
    if (upstream_dir / ".git").exists():
        try:
            sha = subprocess.check_output(
                ["git", "-C", str(upstream_dir), "rev-parse", "--short", "HEAD"],
                text=True,
            ).strip()
            ver = f"git-{sha}"
        except Exception:
            pass

    return ComparisonResult(
        backend="dagp_acyclic",
        display_name="dagP (acyclic DAG)",
        version=ver,
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=True,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"hdh_quantum_cut": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={"n_dag_nodes": n_nodes},
    )


# ---------------------------------------------------------------------------
# 10. mlDHGP (DanielSeemaier/kahypar DHGP branch, GPLv3) — Directed Acyclic Hypergraphs
# ---------------------------------------------------------------------------

def _resolve_mldhgp_binary() -> Optional[Path]:
    override = os.environ.get("HDH_MLDHGP_BIN")
    if override:
        p = Path(override)
        return p if p.is_file() else None
    default_bin = resolve_worker_script("mldhgp", "src_upstream/build/kahypar/application/KaHyPar")
    return default_bin if default_bin.is_file() else None


def _resolve_mldhgp_config() -> Optional[Path]:
    override = os.environ.get("HDH_MLDHGP_CONFIG")
    if override:
        p = Path(override)
        return p if p.is_file() else None
    default_cfg = resolve_worker_script("mldhgp", "src_upstream/config/km1_dhgp.ini")
    return default_cfg if default_cfg.is_file() else None


def _check_mldhgp_bin() -> Tuple[bool, str]:
    bin_path = _resolve_mldhgp_binary()
    cfg_path = _resolve_mldhgp_config()
    if bin_path is not None and cfg_path is not None:
        return True, f"mlDHGP ready ({bin_path})"
    return (
        False,
        "mlDHGP binary not built. Run `bash benchmarks/external/mldhgp/setup.sh` "
        "or set HDH_MLDHGP_BIN and HDH_MLDHGP_CONFIG.",
    )


def run_mldhgp_acyclic(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    bin_path = _resolve_mldhgp_binary()
    cfg_path = _resolve_mldhgp_config()
    if bin_path is None or cfg_path is None:
        raise RuntimeError(
            "mlDHGP binary/config not found. Run `bash benchmarks/external/mldhgp/setup.sh`."
        )

    caps = spec.normalised_caps()
    dhgr_text, ordered_nodes = export_hdh_dhgr(hdh)
    n_nodes = len(ordered_nodes)
    k = spec.k
    n_edges = int(dhgr_text.splitlines()[0].split()[0])

    caveats = [
        "mlDHGP (DanielSeemaier/kahypar DHGP, GPLv3 external CLI) partitions HDH's "
        "multi-head/multi-tail directed hyperedges with an acyclic quotient graph, "
        "balancing HDH node counts rather than hard logical-qubit capacities."
    ]
    if spec.dist is not None:
        caveats.append("mlDHGP does not use network distance matrix `dist`.")

    if n_nodes == 0 or k == 1 or n_edges == 0:
        partitions = [set(ordered_nodes)] + [set() for _ in range(k - 1)]
        elapsed = 0.0
    else:
        with tempfile.TemporaryDirectory(prefix="hdh_mldhgp_") as td:
            dhgr_path = Path(td) / "hdh.dhgr"
            dhgr_path.write_text(dhgr_text, encoding="utf-8")
            # Keep upstream km1_dhgp.ini's coarsening (`ml_style`), `acyclic_topord`
            # initial partitioning, and `acyclic_twoway_fm`/`acyclic_kway_fm`
            # refinement, switching legacy `mode=acyclic` to `mode=direct` and
            # scaling contraction limit for smaller HDHs.
            ct = min(160, max(10, n_nodes // max(1, 4 * k)))
            ini_text = (
                cfg_path.read_text(encoding="utf-8")
                .replace("mode=acyclic", "mode=direct")
                .replace("c-t=160", f"c-t={ct}")
                .replace("i-c-t=150", f"i-c-t={ct}")
            )
            ini_path = Path(td) / "km1_dhgp.ini"
            ini_path.write_text(ini_text, encoding="utf-8")
            cmd = [
                str(bin_path),
                "-h",
                str(dhgr_path),
                "-k",
                str(k),
                "-e",
                "0.05",
                "-o",
                "km1",
                "-m",
                "direct",
                "-p",
                str(ini_path),
                "--seed",
                str(int(spec.seed)),
                "-w",
                "1",
                "-q",
                "1",
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=spec.timeout_s,
                check=False,
            )
            elapsed = time.perf_counter() - t0

            part_files = sorted(Path(td).glob("hdh.dhgr.part*.KaHyPar"))
            if proc.returncode != 0 or not part_files:
                raise RuntimeError(
                    f"mlDHGP failed (rc={proc.returncode}).\n"
                    f"STDOUT: {proc.stdout[-500:]}\nSTDERR: {proc.stderr[-500:]}"
                )
            raw_parts = [
                int(line.strip())
                for line in part_files[0].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        if len(raw_parts) != n_nodes:
            raise RuntimeError(
                f"mlDHGP returned {len(raw_parts)} assignments for {n_nodes} HDH nodes."
            )
        if any(p < 0 or p >= k for p in raw_parts):
            raise RuntimeError(
                f"mlDHGP left unassigned vertices (min={min(raw_parts)}, max={max(raw_parts)})."
            )
        partitions = [set() for _ in range(k)]
        for nid, p_val in zip(ordered_nodes, raw_parts):
            partitions[p_val].add(nid)

    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)
    if overflow > 0:
        caveats.append(f"Violated per-QPU qubit caps {caps} by {overflow} total qubit slots (used={used}).")

    ver = "GPLv3"
    upstream_dir = bin_path.parents[3]
    if (upstream_dir / ".git").exists():
        try:
            sha = subprocess.check_output(
                ["git", "-C", str(upstream_dir), "rev-parse", "--short", "HEAD"],
                text=True,
            ).strip()
            ver = f"git-{sha}"
        except Exception:
            pass

    return ComparisonResult(
        backend="mldhgp_acyclic",
        display_name="mlDHGP (directed hypergraph)",
        version=ver,
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=True,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"hdh_quantum_cut": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={"n_dhgr_nodes": n_nodes, "n_dhgr_edges": n_edges},
    )


# ---------------------------------------------------------------------------
# 11. User-Supplied hMETIS Binary Adapter (non-commercial binary, never bundled)
# ---------------------------------------------------------------------------

def _check_hmetis_bin() -> Tuple[bool, str]:
    bin_path = os.environ.get("HDH_HMETIS_BIN")
    if bin_path and Path(bin_path).is_file():
        return True, f"user binary at {bin_path}"
    return False, "Set HDH_HMETIS_BIN=/path/to/shmetis (non-commercial external binary, not bundled)."


def run_hmetis_cli(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    bin_path = os.environ.get("HDH_HMETIS_BIN")
    if not bin_path or not Path(bin_path).is_file():
        raise RuntimeError(
            "HDH_HMETIS_BIN is not set or does not point to an executable shmetis/hmetis binary."
        )
    caps = spec.normalised_caps()
    hgr_text, wires = export_hgr(hdh, quantum_only=True)
    with tempfile.TemporaryDirectory(prefix="hdh_hmetis_") as td:
        hgr_path = Path(td) / "workload.hgr"
        hgr_path.write_text(hgr_text, encoding="utf-8")
        ubfactor = 5
        t0 = time.perf_counter()
        proc = subprocess.run(
            [bin_path, str(hgr_path), str(spec.k), str(ubfactor)],
            capture_output=True,
            text=True,
            timeout=spec.timeout_s,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        part_file = Path(f"{hgr_path}.part.{spec.k}")
        if proc.returncode != 0 or not part_file.is_file():
            raise RuntimeError(f"hMETIS failed (rc={proc.returncode}): {proc.stderr[-500:]}")
        membership = [int(line.strip()) for line in part_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    wire_to_block = {wires[i]: membership[i] for i in range(len(wires))}
    partitions = qubit_assignment_to_hdh_partitions(hdh, wire_to_block, spec.k)
    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)

    return ComparisonResult(
        backend="hmetis_cli",
        display_name="hMETIS (external binary)",
        version="user-binary",
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=True,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"telegate": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=["Invoked user-supplied non-commercial hMETIS binary via .hgr file interchange."],
    )


# ---------------------------------------------------------------------------
# 12. SCOTCH gmap (INRIA, CeCILL-C) — Topology- & Capacity-Aware Graph Mapper
# ---------------------------------------------------------------------------

def _resolve_scotch_binary() -> Optional[Path]:
    override = os.environ.get("HDH_SCOTCH_GMAP_BIN")
    if override:
        p = Path(override)
        return p if p.is_file() else None
    default_bin = resolve_worker_script("scotch", "src_upstream/build/bin/gmap")
    return default_bin if default_bin.is_file() else None


def _check_scotch_bin() -> Tuple[bool, str]:
    bin_path = _resolve_scotch_binary()
    if bin_path is not None:
        return True, f"SCOTCH gmap ready ({bin_path})"
    return (
        False,
        "SCOTCH gmap binary not built. Run `bash benchmarks/external/scotch/setup.sh` "
        "or set HDH_SCOTCH_GMAP_BIN=/path/to/gmap.",
    )


def run_scotch_gmap(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    bin_path = _resolve_scotch_binary()
    if bin_path is None:
        raise RuntimeError(
            "SCOTCH gmap binary not found. Run `bash benchmarks/external/scotch/setup.sh`."
        )

    caps = spec.normalised_caps()
    k = spec.k
    grf_text, wires = export_scotch_graph(hdh, quantum_only=True)
    n_wires = len(wires)
    tgt_text = export_scotch_arch(caps, dist=spec.dist)

    caveats = [
        "SCOTCH gmap performs static dual-recursive-bipartitioning mapping over the "
        "clique-expanded HDH qubit interaction graph (telegate-only, no dynamic teledata)."
    ]
    if spec.dist is not None:
        caveats.append("Mapped onto custom pairwise QPU distance topology via SCOTCH `deco 0`.")
    elif spec.is_heterogeneous():
        caveats.append("Mapped onto heterogeneous QPU capacities via SCOTCH `cmpltw`.")

    if n_wires == 0 or k == 1:
        wire_to_block = {w: 0 for w in wires}
        elapsed = 0.0
    else:
        with tempfile.TemporaryDirectory(prefix="hdh_scotch_") as td:
            grf_path = Path(td) / "hdh.grf"
            tgt_path = Path(td) / "arch.tgt"
            map_path = Path(td) / "out.map"
            grf_path.write_text(grf_text, encoding="utf-8")
            tgt_path.write_text(tgt_text, encoding="utf-8")
            cmd = [
                str(bin_path),
                str(grf_path),
                str(tgt_path),
                str(map_path),
                "-Cd",
                "-b0.0",
                "-cbq",
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=spec.timeout_s,
                check=False,
            )
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0 or not map_path.is_file():
                raise RuntimeError(
                    f"SCOTCH gmap failed (rc={proc.returncode}).\n"
                    f"STDOUT: {proc.stdout[-500:]}\nSTDERR: {proc.stderr[-500:]}"
                )
            lines = [ln.strip() for ln in map_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            n_entries = int(lines[0])
            if n_entries != n_wires or len(lines) < n_wires + 1:
                raise RuntimeError(
                    f"SCOTCH gmap returned {n_entries} mapping entries for {n_wires} qubits."
                )
            wire_to_block: Dict[str, int] = {}
            for line in lines[1 : n_wires + 1]:
                v_str, p_str = line.split()
                wire_to_block[wires[int(v_str)]] = int(p_str)

    partitions = qubit_assignment_to_hdh_partitions(hdh, wire_to_block, k)
    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)
    if overflow > 0:
        caveats.append(f"Violated per-QPU qubit caps {caps} by {overflow} total qubit slots (used={used}).")

    ver = "CeCILL-C"
    try:
        v_proc = subprocess.run([str(bin_path), "-V"], capture_output=True, text=True, timeout=5)
        first = (v_proc.stdout + "\n" + v_proc.stderr).strip().splitlines()[0]
        if "version" in first:
            ver = first.split("version", 1)[1].strip().split()[0]
    except Exception:
        pass

    return ComparisonResult(
        backend="scotch_gmap",
        display_name="SCOTCH gmap (topology-aware)",
        version=ver,
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=True,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"telegate": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=True,
        topology_aware=True,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={"arch_mode": "deco" if spec.dist is not None else "cmpltw"},
    )


# ---------------------------------------------------------------------------
# 13. User-Supplied PaToH Binary Adapter (non-commercial binary, never bundled)
# ---------------------------------------------------------------------------

def _check_patoh_bin() -> Tuple[bool, str]:
    bin_path = os.environ.get("HDH_PATOH_BIN")
    if bin_path and Path(bin_path).is_file():
        return True, f"user binary at {bin_path}"
    return False, "Set HDH_PATOH_BIN=/path/to/patoh (non-commercial external binary, not bundled)."


def run_patoh_cli(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    bin_path = os.environ.get("HDH_PATOH_BIN")
    if not bin_path or not Path(bin_path).is_file():
        raise RuntimeError(
            "HDH_PATOH_BIN is not set or does not point to an executable PaToH binary."
        )
    caps = spec.normalised_caps()
    patoh_text, wires = export_patoh(hdh, quantum_only=True)
    with tempfile.TemporaryDirectory(prefix="hdh_patoh_") as td:
        in_path = Path(td) / "workload.patoh"
        in_path.write_text(patoh_text, encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [bin_path, str(in_path), str(spec.k), "FI=0.05", f"SD={int(spec.seed)}"],
            capture_output=True,
            text=True,
            timeout=spec.timeout_s,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        part_file = Path(f"{in_path}.part.{spec.k}")
        if proc.returncode != 0 or not part_file.is_file():
            raise RuntimeError(f"PaToH failed (rc={proc.returncode}): {proc.stderr[-500:]}")
        membership = [int(tok) for tok in part_file.read_text(encoding="utf-8").split()]

    wire_to_block = {wires[i]: membership[i] for i in range(len(wires))}
    partitions = qubit_assignment_to_hdh_partitions(hdh, wire_to_block, spec.k)
    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)

    return ComparisonResult(
        backend="patoh_cli",
        display_name="PaToH (external binary)",
        version="user-binary",
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=True,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"telegate": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=["Invoked user-supplied non-commercial PaToH binary via .patoh file interchange."],
    )


# ---------------------------------------------------------------------------
# 14. FREIGHT (KaHIP/FREIGHT, MIT, SEA 2023) — Streaming Hypergraph Partitioner
# ---------------------------------------------------------------------------

def _resolve_freight_binary() -> Optional[Path]:
    override = os.environ.get("HDH_FREIGHT_BIN")
    if override:
        p = Path(override)
        return p if p.is_file() else None
    default_bin = resolve_worker_script("freight", "src_upstream/build/freight_con")
    return default_bin if default_bin.is_file() else None


def _check_freight_bin() -> Tuple[bool, str]:
    bin_path = _resolve_freight_binary()
    if bin_path is not None:
        return True, f"FREIGHT freight_con ready ({bin_path})"
    return (
        False,
        "FREIGHT binary not built. Run `bash benchmarks/external/freight/setup.sh` "
        "or set HDH_FREIGHT_BIN=/path/to/freight_con.",
    )


def run_freight_streaming(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    bin_path = _resolve_freight_binary()
    if bin_path is None:
        raise RuntimeError(
            "FREIGHT binary not found. Run `bash benchmarks/external/freight/setup.sh`."
        )

    caps = spec.normalised_caps()
    k = spec.k
    netl_text, wires = export_freight_netl(hdh, quantum_only=True)
    n_wires = len(wires)
    n_nets = int(netl_text.splitlines()[0].split()[1])

    caveats = [
        "FREIGHT (KaHIP/FREIGHT, SEA 2023) is a fast single/multi-pass streaming "
        "hypergraph partitioner optimizing connectivity (km1) with uniform balance constraints."
    ]
    if spec.is_heterogeneous():
        caveats.append("FREIGHT targets uniform block balance rather than heterogeneous per-QPU capacities.")
    if spec.dist is not None:
        caveats.append("FREIGHT does not use network distance matrix `dist`.")

    if n_wires == 0 or k == 1 or n_nets == 0:
        wire_to_block = {w: i % k for i, w in enumerate(wires)}
        elapsed = 0.0
    else:
        with tempfile.TemporaryDirectory(prefix="hdh_freight_") as td:
            in_path = Path(td) / "hdh.netl"
            out_path = Path(td) / "hdh.part"
            in_path.write_text(netl_text, encoding="utf-8")
            cmd = [
                str(bin_path),
                str(in_path),
                f"--k={k}",
                f"--seed={int(spec.seed)}",
                "--imbalance=3",
                "--num_streams_passes=3",
                "--ram_stream",
                "--output_filename",
                str(out_path),
                "--suppress_output",
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=spec.timeout_s,
                check=False,
            )
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0 or not out_path.is_file():
                raise RuntimeError(
                    f"FREIGHT failed (rc={proc.returncode}).\n"
                    f"STDOUT: {proc.stdout[-500:]}\nSTDERR: {proc.stderr[-500:]}"
                )
            membership = [
                int(line.strip())
                for line in out_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if len(membership) != n_wires:
            raise RuntimeError(
                f"FREIGHT returned {len(membership)} assignments for {n_wires} qubits."
            )
        wire_to_block = {wires[i]: int(membership[i]) for i in range(n_wires)}

    partitions = qubit_assignment_to_hdh_partitions(hdh, wire_to_block, k)
    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)
    if overflow > 0:
        caveats.append(f"Violated per-QPU qubit caps {caps} by {overflow} total qubit slots (used={used}).")

    ver = "MIT"
    upstream_dir = bin_path.parents[1]
    if (upstream_dir / ".git").exists():
        try:
            sha = subprocess.check_output(
                ["git", "-C", str(upstream_dir), "rev-parse", "--short", "HEAD"],
                text=True,
            ).strip()
            ver = f"git-{sha}"
        except Exception:
            pass

    return ComparisonResult(
        backend="freight_streaming",
        display_name="FREIGHT (streaming hypergraph)",
        version=ver,
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=True,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"telegate": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={"n_nets": n_nets, "stream_passes": 3},
    )


def register_isolated_adapters() -> None:
    register_cutter(
        CutterSpec(
            name="disqco_mlfm",
            display_name="DISQCO MLFM (hypergraph)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="DISQCO multilevel Fiduccia-Mattheyses temporal hypergraph partitioner (isolated qiskit==1.2.4 env).",
            runner=run_disqco_mlfm,
            availability=lambda: _check_isolated_env("disqco"),
        )
    )
    register_cutter(
        CutterSpec(
            name="disqco_fgp_roee",
            display_name="DISQCO FGP-rOEE",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="DISQCO FGP-rOEE temporal circuit partitioner (isolated qiskit==1.2.4 env).",
            runner=run_disqco_fgp_roee,
            availability=lambda: _check_isolated_env("disqco"),
        )
    )
    register_cutter(
        CutterSpec(
            name="autocomm_pymetis",
            display_name="AutoComm (PyMetis init)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="AutoComm (MICRO 2022) Cat-comm/TP-comm burst aggregation paired with PyMetis initial qubit mapping.",
            runner=run_autocomm_pymetis,
            availability=lambda: _check_isolated_env("autocomm", "src_upstream/autocomm.py"),
        )
    )
    register_cutter(
        CutterSpec(
            name="autocomm_sequential",
            display_name="AutoComm (sequential init)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="AutoComm (MICRO 2022) Cat-comm/TP-comm burst aggregation paired with sequential block qubit mapping.",
            runner=run_autocomm_sequential,
            availability=lambda: _check_isolated_env("autocomm", "src_upstream/autocomm.py"),
        )
    )
    register_cutter(
        CutterSpec(
            name="memq_dqc_hypergraph",
            display_name="memQ DQC (hypergraph)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="memQ DQC hypergraph partitioner + router (isolated qiskit>=2.3 env).",
            runner=run_memq_dqc_hypergraph,
            availability=lambda: _check_isolated_env("memq_dqc"),
        )
    )
    register_cutter(
        CutterSpec(
            name="memq_dqc_interaction",
            display_name="memQ DQC (interaction)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="memQ DQC windowed interaction partitioner + router (isolated qiskit>=2.3 env).",
            runner=run_memq_dqc_interaction,
            availability=lambda: _check_isolated_env("memq_dqc"),
        )
    )
    register_cutter(
        CutterSpec(
            name="memq_dqc_interaction_static",
            display_name="memQ DQC (interaction static)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="memQ DQC static interaction partitioner + router (isolated qiskit>=2.3 env).",
            runner=run_memq_dqc_interaction_static,
            availability=lambda: _check_isolated_env("memq_dqc"),
        )
    )
    register_cutter(
        CutterSpec(
            name="pytket_dqc_annealing",
            display_name="pytket-dqc (Annealing)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="Quantinuum pytket-dqc PartitioningAnnealing distributor (isolated pytket/Graphviz env).",
            runner=run_pytket_dqc_annealing,
            availability=lambda: _check_isolated_env("pytket_dqc"),
        )
    )
    register_cutter(
        CutterSpec(
            name="qdice_pymetis",
            display_name="Q-DICE (PyMetis + routing)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=True,
            description="MSRG/Q-DICE (arXiv:2606.11340) boundary-aware distributed layout & routing over stitched QPUs.",
            runner=run_qdice_pymetis,
            availability=lambda: _check_isolated_env("qdice"),
        )
    )
    register_cutter(
        CutterSpec(
            name="dagp_acyclic",
            display_name="dagP (acyclic DAG)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=True,
            description="Multilevel acyclic DAG partitioner (GT-TDAlab/dagP, LGPL-3.0) over HDH causal DAG across all models.",
            runner=run_dagp_acyclic,
            availability=_check_dagp_bin,
        )
    )
    register_cutter(
        CutterSpec(
            name="mldhgp_acyclic",
            display_name="mlDHGP (directed hypergraph)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=True,
            description="Multilevel directed acyclic hypergraph partitioner (DanielSeemaier/kahypar DHGP, GPLv3 external CLI).",
            runner=run_mldhgp_acyclic,
            availability=_check_mldhgp_bin,
        )
    )
    register_cutter(
        CutterSpec(
            name="hmetis_cli",
            display_name="hMETIS (external binary)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=True,
            description="User-supplied non-commercial hMETIS binary via HDH .hgr export (set HDH_HMETIS_BIN).",
            runner=run_hmetis_cli,
            availability=_check_hmetis_bin,
        )
    )
    register_cutter(
        CutterSpec(
            name="scotch_gmap",
            display_name="SCOTCH gmap (topology-aware)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=True,
            description="INRIA SCOTCH gmap (CeCILL-C) dual-recursive-bipartitioning mapper with native heterogeneous capacities and QPU distance topology.",
            runner=run_scotch_gmap,
            availability=_check_scotch_bin,
        )
    )
    register_cutter(
        CutterSpec(
            name="patoh_cli",
            display_name="PaToH (external binary)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=True,
            description="User-supplied non-commercial PaToH binary via HDH .patoh export (set HDH_PATOH_BIN).",
            runner=run_patoh_cli,
            availability=_check_patoh_bin,
        )
    )
    register_cutter(
        CutterSpec(
            name="freight_streaming",
            display_name="FREIGHT (streaming hypergraph)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=True,
            description="KaHIP/FREIGHT (MIT, SEA 2023) fast streaming hypergraph partitioner optimizing connectivity over HDH.",
            runner=run_freight_streaming,
            availability=_check_freight_bin,
        )
    )
