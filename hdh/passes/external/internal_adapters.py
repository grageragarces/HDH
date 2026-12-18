"""Adapters wrapping HDH's built-in internal cutters into the unified
``ComparisonResult`` schema so internal and external cutters are evaluated
side-by-side under identical accounting.
"""

from __future__ import annotations

import importlib.metadata
import time
from typing import Tuple

from hdh.hdh import HDH
from hdh.passes.comm_schedule import aggregate_comm_bursts, communication_metrics
from hdh.passes.cut import (
    compute_cut,
    kahypar_cutter,
    kahypar_cutter_nodebalanced,
    metis_telegate,
)
from .runner import CutterSpec, register_cutter
from .schema import (
    ComparisonResult,
    CutterCategory,
    HardwareSpec,
    audit_partition_capacity,
    audit_wire_bins_capacity,
    qubit_assignment_to_hdh_partitions,
    score_hdh_partitions,
)


def _hdh_version() -> str:
    try:
        return importlib.metadata.version("hdh")
    except Exception:
        return "dev"


def _avail_always() -> Tuple[bool, str]:
    return True, "built-in"


def _avail_kahypar() -> Tuple[bool, str]:
    try:
        import kahypar  # noqa: F401
        return True, "installed"
    except Exception as exc:
        return False, f"kahypar not installed ({exc})"


def run_hdh_compute_cut(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    caps = spec.normalised_caps()
    t0 = time.perf_counter()
    partitions, raw_cost = compute_cut(hdh, spec.k, caps, dist=spec.dist)
    elapsed = time.perf_counter() - t0

    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)

    return ComparisonResult(
        backend="hdh_compute_cut",
        display_name="HDH compute_cut (greedy)",
        version=_hdh_version(),
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"hdh_quantum_cut": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=True,
        topology_aware=spec.dist is not None,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        metadata={"raw_cut_cost": float(raw_cost), "aux_comm_qubits_per_qpu": 0},
    )


def run_hdh_compute_cut_agg(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    """HDH ``compute_cut`` followed by HDH-native Cat-comm / TP-comm burst aggregation.

    Uses the same 2 auxiliary communication qubits per QPU budget as AutoComm
    so burst-aggregated e-bit counts are strictly apples-to-apples, while
    running natively on any HDH model (Circuit, MBQC, QW, QCA, Hamilton).
    """
    caps = spec.normalised_caps()
    t0 = time.perf_counter()
    partitions, raw_cost = compute_cut(hdh, spec.k, caps, dist=spec.dist)
    agg = aggregate_comm_bursts(hdh, partitions, comm_qubits_per_qpu=2)
    elapsed = time.perf_counter() - t0

    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)
    agg_ebits = float(agg["aggregated_ebits"])

    return ComparisonResult(
        backend="hdh_compute_cut_agg",
        display_name="HDH compute_cut + Cat/TP-agg",
        version=_hdh_version(),
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
        feasible=ok,
        ebits=agg_ebits,
        primitive_breakdown={
            "cat_comm_bursts": float(agg["cat_comm_bursts"]),
            "tp_comm_bursts": float(agg["tp_comm_bursts"]),
            "single_telegates": float(agg["single_telegates"]),
            "teledata_cuts": float(agg["teledata_cuts"]),
            "hdh_classical_cut": c_cost,
        },
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=True,
        topology_aware=spec.dist is not None,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=[
            "Applies HDH-native Cat-comm / TP-comm burst aggregation on top of compute_cut "
            "with a budget of 2 auxiliary communication qubits per QPU (matching AutoComm)."
        ],
        metadata={
            "raw_cut_cost": float(raw_cost),
            "raw_ebits": int(agg["raw_ebits"]),
            "ebits_saved": int(agg["ebits_saved"]),
            "aux_comm_qubits_per_qpu": 2,
            "peak_comm_qubits_per_qpu": agg["peak_comm_qubits_per_qpu"],
        },
    )


def run_hdh_kahypar(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    caps = spec.normalised_caps()
    t0 = time.perf_counter()
    partitions, raw_cost = kahypar_cutter(hdh, spec.k, caps, seed=spec.seed)
    elapsed = time.perf_counter() - t0

    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)

    try:
        ver = importlib.metadata.version("kahypar")
    except Exception:
        ver = "installed"

    caveats = []
    if spec.dist is not None:
        caveats.append("kahypar_cutter does not use network distance matrix `dist`.")

    return ComparisonResult(
        backend="hdh_kahypar",
        display_name="HDH KaHyPar (qubit-level)",
        version=ver,
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
        feasible=ok,
        ebits=q_cost,
        primitive_breakdown={"telegate": q_cost, "hdh_classical_cut": c_cost},
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=True,
        topology_aware=False,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={"raw_cut_cost": float(raw_cost), "aux_comm_qubits_per_qpu": 0},
    )


def run_hdh_kahypar_agg(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    """HDH ``kahypar_cutter`` followed by HDH-native Cat-comm / TP-comm burst aggregation."""
    caps = spec.normalised_caps()
    t0 = time.perf_counter()
    partitions, raw_cost = kahypar_cutter(hdh, spec.k, caps, seed=spec.seed)
    agg = aggregate_comm_bursts(hdh, partitions, comm_qubits_per_qpu=2)
    elapsed = time.perf_counter() - t0

    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)
    agg_ebits = float(agg["aggregated_ebits"])

    try:
        ver = importlib.metadata.version("kahypar")
    except Exception:
        ver = "installed"

    caveats = [
        "Applies HDH-native Cat-comm / TP-comm burst aggregation on top of kahypar_cutter "
        "with a budget of 2 auxiliary communication qubits per QPU (matching AutoComm)."
    ]
    if spec.dist is not None:
        caveats.append("kahypar_cutter does not use network distance matrix `dist`.")

    return ComparisonResult(
        backend="hdh_kahypar_agg",
        display_name="HDH KaHyPar + Cat/TP-agg",
        version=ver,
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
        feasible=ok,
        ebits=agg_ebits,
        primitive_breakdown={
            "cat_comm_bursts": float(agg["cat_comm_bursts"]),
            "tp_comm_bursts": float(agg["tp_comm_bursts"]),
            "single_telegates": float(agg["single_telegates"]),
            "teledata_cuts": float(agg["teledata_cuts"]),
            "hdh_classical_cut": c_cost,
        },
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=True,
        topology_aware=False,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={
            "raw_cut_cost": float(raw_cost),
            "raw_ebits": int(agg["raw_ebits"]),
            "ebits_saved": int(agg["ebits_saved"]),
            "aux_comm_qubits_per_qpu": 2,
            "peak_comm_qubits_per_qpu": agg["peak_comm_qubits_per_qpu"],
        },
    )


def run_hdh_kahypar_nodebalanced(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    caps = spec.normalised_caps()
    t0 = time.perf_counter()
    partitions, raw_cost = kahypar_cutter_nodebalanced(hdh, spec.k, seed=spec.seed)
    elapsed = time.perf_counter() - t0

    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)

    try:
        ver = importlib.metadata.version("kahypar")
    except Exception:
        ver = "installed"

    caveats = [
        "kahypar_cutter_nodebalanced balances HDH nodes rather than enforcing hard per-QPU qubit caps."
    ]
    if overflow > 0:
        caveats.append(f"Violated per-QPU qubit caps by {overflow} total qubit slots.")

    return ComparisonResult(
        backend="hdh_kahypar_nodebalanced",
        display_name="HDH KaHyPar (node-balanced)",
        version=ver,
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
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
        metadata={"raw_cut_cost": float(raw_cost), "aux_comm_qubits_per_qpu": 0},
    )


def run_hdh_metis_telegate(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    caps = spec.normalised_caps()
    uniform_cap = max(caps)
    caveats = []
    if spec.is_heterogeneous():
        caveats.append(
            f"metis_telegate only accepts a single scalar cap; ran with max(cap)={uniform_cap} "
            f"and audited against true heterogeneous caps {caps}."
        )
    if spec.dist is not None:
        caveats.append("metis_telegate does not use network distance matrix `dist`.")

    t0 = time.perf_counter()
    wire_bins, raw_cost, used_metis, msg = metis_telegate(hdh, spec.k, uniform_cap)
    elapsed = time.perf_counter() - t0

    # Project wire bins back to HDH node-level partitions for apples-to-apples HDH cost.
    wire_to_block = {w: idx for idx, b in enumerate(wire_bins) for w in b}
    partitions = qubit_assignment_to_hdh_partitions(hdh, wire_to_block, spec.k)
    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_wire_bins_capacity(wire_bins, caps)
    if not used_metis:
        caveats.append(f"METIS library unavailable; used KL fallback ({msg}).")

    return ComparisonResult(
        backend="hdh_metis_telegate",
        display_name="HDH METIS/KL (telegate)",
        version=_hdh_version(),
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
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
        metadata={"raw_telegate_graph_cut": int(raw_cost), "used_metis": bool(used_metis)},
    )


def register_internal_cutters() -> None:
    register_cutter(
        CutterSpec(
            name="hdh_compute_cut",
            display_name="HDH compute_cut (greedy)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="HDH built-in capacity-aware temporal greedy partitioner (combined teledata + telegate).",
            runner=run_hdh_compute_cut,
            availability=_avail_always,
        )
    )
    register_cutter(
        CutterSpec(
            name="hdh_compute_cut_agg",
            display_name="HDH compute_cut + Cat/TP-agg",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="HDH compute_cut + native causal Cat-comm/TP-comm burst aggregation (2 aux comm qubits/QPU, matching AutoComm).",
            runner=run_hdh_compute_cut_agg,
            availability=_avail_always,
        )
    )
    register_cutter(
        CutterSpec(
            name="hdh_kahypar",
            display_name="HDH KaHyPar (qubit-level)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="HDH qubit-level KaHyPar hypergraph partitioner.",
            runner=run_hdh_kahypar,
            availability=_avail_kahypar,
        )
    )
    register_cutter(
        CutterSpec(
            name="hdh_kahypar_agg",
            display_name="HDH KaHyPar + Cat/TP-agg",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="HDH qubit-level KaHyPar + native causal Cat-comm/TP-comm burst aggregation (2 aux comm qubits/QPU, matching AutoComm).",
            runner=run_hdh_kahypar_agg,
            availability=_avail_kahypar,
        )
    )
    register_cutter(
        CutterSpec(
            name="hdh_kahypar_nodebalanced",
            display_name="HDH KaHyPar (node-balanced)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="HDH node-balanced KaHyPar hypergraph partitioner (no hard qubit caps).",
            runner=run_hdh_kahypar_nodebalanced,
            availability=_avail_kahypar,
        )
    )
    register_cutter(
        CutterSpec(
            name="hdh_metis_telegate",
            display_name="HDH METIS/KL (telegate)",
            category=CutterCategory.HDH_NATIVE.value,
            ran_on_hdh=True,
            isolated_env=False,
            description="HDH qubit interaction graph METIS/KL partitioner.",
            runner=run_hdh_metis_telegate,
            availability=_avail_always,
        )
    )
