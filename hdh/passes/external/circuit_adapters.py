"""Tier 1 in-process adapters for external circuit-only DQC compilers and
classical circuit-cutting libraries.

Every backend in this module operates strictly on a **translated quantum
circuit** (Qiskit ``QuantumCircuit``, OpenQASM 2.0, or PennyLane tape), NOT on
an ``HDH`` directed hypergraph. All backends are guarded by
``ensure_circuit_hdh`` and record ``ran_on_hdh=False``.
"""

from __future__ import annotations

import importlib.metadata
import time
from typing import Dict, List, Optional, Tuple

from hdh.hdh import HDH
from .runner import CutterSpec, register_cutter
from .schema import (
    ComparisonResult,
    CutterCategory,
    HardwareSpec,
    ensure_circuit_hdh,
    hdh_to_qasm2,
    hdh_to_qiskit_circuit,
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


# ---------------------------------------------------------------------------
# 1 & 2. Qevedo Multicore (HQA & FGP-rOEE) — Entanglement-based DQC
# ---------------------------------------------------------------------------

def _infer_qevedo_topology(spec: HardwareSpec) -> Tuple[str, List[str]]:
    """Map ``spec.dist`` (if any) to a Qevedo topology string."""
    if spec.dist is None:
        return "all-to-all", []
    k = spec.k
    # Detect nearest-neighbor line (dist[i][j] == |i - j|).
    is_line = all(
        abs(float(spec.dist[i][j]) - abs(i - j)) < 1e-9
        for i in range(k)
        for j in range(k)
    )
    if is_line:
        return "line", []
    return "all-to-all", [
        "Qevedo multicore supports named topologies ('all-to-all', 'line', 'ring', 'grid'); "
        "custom distance matrix fell back to 'all-to-all'."
    ]


def _run_qevedo(hdh: HDH, spec: HardwareSpec, *, method: str, backend_name: str, display_name: str) -> ComparisonResult:
    import qevedo.compiler.multicore as qmc

    ensure_circuit_hdh(hdh, backend_name)
    caps = spec.normalised_caps()
    uniform_cap = max(caps)
    topo, topo_caveats = _infer_qevedo_topology(spec)

    # Transpile to {rx, ry, rz, cx} so multi-qubit gates (e.g. ccx) become 2-qubit gates.
    qasm2, prep_caveats = hdh_to_qasm2(
        hdh,
        basis_gates=["rx", "ry", "rz", "cx"],
        strip_measurements=True,
    )
    caveats = list(prep_caveats) + list(topo_caveats)
    if spec.is_heterogeneous():
        caveats.append(
            f"Qevedo `{method}` accepts uniform `qubits_per_core` only; ran with max(cap)={uniform_cap} "
            f"and audited against heterogeneous caps {caps}."
        )

    t0 = time.perf_counter()
    cm = qmc.map_to_cores(
        qasm2,
        cores=spec.k,
        qubits_per_core=uniform_cap,
        method=method,
        topology=topo,
    )
    elapsed = time.perf_counter() - t0

    # Audit max qubits used on each core across all timeslices.
    max_used = [0] * spec.k
    all_slices = [cm.initial] + list(cm.assignments)
    for sl in all_slices:
        counts = [0] * spec.k
        for core_id in sl:
            if 0 <= core_id < spec.k:
                counts[core_id] += 1
        for c_idx in range(spec.k):
            if counts[c_idx] > max_used[c_idx]:
                max_used[c_idx] = counts[c_idx]

    overflow = sum(max(0, u - c) for u, c in zip(max_used, caps))
    feasible = overflow == 0
    if overflow > 0:
        caveats.append(f"Peak per-core qubit usage {max_used} exceeded caps {caps} (overflow={overflow}).")

    return ComparisonResult(
        backend=backend_name,
        display_name=display_name,
        version=_pkg_version("qevedo-compiler"),
        category=CutterCategory.DQC_ENTANGLEMENT.value,
        ran_on_hdh=False,
        isolated_env=False,
        feasible=feasible,
        ebits=float(cm.communications),
        primitive_breakdown={"teledata_moves": float(cm.communications)},
        capacities_enforced=feasible,
        max_qpu_qubits_used=max_used,
        capacity_overflow=int(overflow),
        heterogeneous_caps_supported=False,
        topology_aware=(topo != "all-to-all"),
        matching_rounds=len(cm.timeslices),
        runtime_s=elapsed,
        caveats=caveats,
        metadata={
            "method": method,
            "topology": topo,
            "moved_qubits": int(cm.moved_qubits),
            "n_timeslices": len(cm.timeslices),
            "internal_seconds": float(cm.seconds),
        },
    )


def run_qevedo_hqa(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_qevedo(
        hdh,
        spec,
        method="hqa",
        backend_name="qevedo_hqa",
        display_name="Qevedo HQA (Hungarian)",
    )


def run_qevedo_fgp_roee(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    return _run_qevedo(
        hdh,
        spec,
        method="fgp-roee",
        backend_name="qevedo_fgp_roee",
        display_name="Qevedo FGP-rOEE",
    )


# ---------------------------------------------------------------------------
# 3. Qiskit Addon Cutting — Classical Wire & Gate Cutting (IBM Qiskit)
# ---------------------------------------------------------------------------

def run_qiskit_addon_cutting(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    from qiskit_addon_cutting.automated_cut_finding import (
        DeviceConstraints,
        OptimizationParameters,
        find_cuts,
    )

    ensure_circuit_hdh(hdh, "qiskit_addon_cutting")
    caps = spec.normalised_caps()
    max_sub_qubits = max(caps)
    qc, caveats = hdh_to_qiskit_circuit(
        hdh,
        basis_gates=["rx", "ry", "rz", "cx", "cz"],
        strip_measurements=True,
    )
    if spec.is_heterogeneous():
        caveats.append(
            f"qiskit-addon-cutting DeviceConstraints accepts one scalar `qubits_per_subcircuit`; "
            f"ran with max(cap)={max_sub_qubits}."
        )

    opt = OptimizationParameters(seed=spec.seed, max_gamma=1e9, max_backjumps=10000)
    constraints = DeviceConstraints(qubits_per_subcircuit=max_sub_qubits)

    t0 = time.perf_counter()
    _cut_qc, meta = find_cuts(qc, opt, constraints)
    elapsed = time.perf_counter() - t0

    cuts = meta.get("cuts", [])
    # Each entry in `meta["cuts"]` is a `(cut_type_label, instruction_index)` pair.
    n_gate_cuts = sum(1 for label, _idx in cuts if "gate" in str(label).lower())
    n_wire_cuts = sum(1 for label, _idx in cuts if "wire" in str(label).lower())
    gamma_sq = float(meta.get("sampling_overhead", 1.0))
    feasible = bool(meta.get("minimum_reached", True)) or (n_gate_cuts + n_wire_cuts > 0) or (qc.num_qubits <= max_sub_qubits)
    if not meta.get("minimum_reached", True):
        caveats.append("qiskit-addon-cutting did not prove global optimality within max_backjumps.")

    return ComparisonResult(
        backend="qiskit_addon_cutting",
        display_name="Qiskit Addon Cutting",
        version=_pkg_version("qiskit-addon-cutting"),
        category=CutterCategory.CIRCUIT_CUTTING.value,
        ran_on_hdh=False,
        isolated_env=False,
        feasible=feasible,
        n_wire_cuts=n_wire_cuts,
        n_gate_cuts=n_gate_cuts,
        gamma_sq=gamma_sq,
        capacities_enforced=True,
        max_qpu_qubits_used=[],
        capacity_overflow=0,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={
            "raw_cuts": [(str(lbl), int(cnt)) for lbl, cnt in cuts],
            "minimum_reached": bool(meta.get("minimum_reached", False)),
        },
    )


# ---------------------------------------------------------------------------
# 4. FiQCI QCut — Gate & Resetless Wire Cutting (CSC Finland)
# ---------------------------------------------------------------------------

def run_qcut_fiqci(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    import QCut

    ensure_circuit_hdh(hdh, "qcut_fiqci")
    caps = spec.normalised_caps()
    qc, caveats = hdh_to_qiskit_circuit(
        hdh,
        basis_gates=["rx", "ry", "rz", "cx", "cz"],
        strip_measurements=True,
    )

    opts = QCut.CutOptions(
        finder_max_qubits=caps if spec.is_heterogeneous() else caps[0],
        finder_num_partitions=spec.k,
        seed=spec.seed,
    )

    t0 = time.perf_counter()
    cut_circ = QCut.find_cuts(qc, options=opts)
    elapsed = time.perf_counter() - t0

    used = [int(q) for q in getattr(cut_circ, "num_qubits", [])]
    padded_used = used + [0] * max(0, spec.k - len(used))
    overflow = sum(max(0, u - c) for u, c in zip(sorted(padded_used, reverse=True), sorted(caps, reverse=True)))
    gamma = float(getattr(cut_circ, "gamma", 1.0))
    gamma_sq = gamma * gamma

    locs = list(getattr(cut_circ, "cut_locations", []))
    n_wire_cuts = sum(1 for loc in locs if "wire" in type(loc).__name__.lower() or "wire" in str(loc).lower())
    n_gate_cuts = len(locs) - n_wire_cuts

    return ComparisonResult(
        backend="qcut_fiqci",
        display_name="FiQCI QCut",
        version=_pkg_version("qcut"),
        category=CutterCategory.CIRCUIT_CUTTING.value,
        ran_on_hdh=False,
        isolated_env=False,
        feasible=(overflow == 0),
        n_wire_cuts=n_wire_cuts,
        n_gate_cuts=n_gate_cuts,
        gamma_sq=gamma_sq,
        n_subcircuits=int(getattr(cut_circ, "num_subcircuits", len(used))),
        capacities_enforced=(overflow == 0),
        max_qpu_qubits_used=used,
        capacity_overflow=int(overflow),
        heterogeneous_caps_supported=True,
        topology_aware=False,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={"gamma": gamma, "n_cut_locations": len(locs)},
    )


# ---------------------------------------------------------------------------
# 5. Qdislib — HPC Distributed Circuit Cutting (BSC)
# ---------------------------------------------------------------------------

def run_qdislib(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    import Qdislib

    ensure_circuit_hdh(hdh, "qdislib")
    caps = spec.normalised_caps()
    max_qubits = max(caps)
    qc, caveats = hdh_to_qiskit_circuit(
        hdh,
        basis_gates=["rx", "ry", "rz", "cx", "cz"],
        strip_measurements=True,
    )
    if spec.is_heterogeneous():
        caveats.append(
            f"Qdislib.find_cut takes a single scalar `max_qubits`; ran with max(cap)={max_qubits}."
        )

    t0 = time.perf_counter()
    cuts = Qdislib.find_cut(
        qc,
        max_qubits=max_qubits,
        wire_cut=True,
        gate_cut=True,
        seed=spec.seed,
        time_limit=min(float(spec.timeout_s), 30.0),
    )
    overhead = Qdislib.cutting_overhead(qc, cuts)
    elapsed = time.perf_counter() - t0

    n_wire_cuts = sum(1 for c in cuts if str(c).upper().startswith("W") or "WIRE" in str(c).upper())
    n_gate_cuts = len(cuts) - n_wire_cuts
    gamma = float(overhead.get("gamma", 1.0))
    gamma_sq = gamma * gamma

    return ComparisonResult(
        backend="qdislib",
        display_name="Qdislib (BSC)",
        version=_pkg_version("qdislib"),
        category=CutterCategory.CIRCUIT_CUTTING.value,
        ran_on_hdh=False,
        isolated_env=False,
        feasible=True,
        n_wire_cuts=n_wire_cuts,
        n_gate_cuts=n_gate_cuts,
        gamma_sq=gamma_sq,
        n_subcircuits=int(overhead.get("fragments", 0)),
        capacities_enforced=True,
        max_qpu_qubits_used=[],
        capacity_overflow=0,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        runtime_s=elapsed,
        caveats=caveats,
        metadata={
            "cuts": [str(c) for c in cuts],
            "gamma": gamma,
            "configurations": int(overhead.get("configurations", 0)),
            "total_subcircuits": int(overhead.get("subcircuits", 0)),
        },
    )


# ---------------------------------------------------------------------------
# 6. PennyLane qml.qcut — Automatic Wire Cutting (existing HDH optional extra)
# ---------------------------------------------------------------------------

def run_pennylane_qcut(hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    import pennylane as qml
    from hdh.converters.pennylane_converter import to_pennylane

    ensure_circuit_hdh(hdh, "pennylane_qcut")
    caps = spec.normalised_caps()
    max_qubits = max(caps)
    caveats: List[str] = []
    if spec.is_heterogeneous():
        caveats.append(
            f"PennyLane qcut uses a scalar max_free_wires; ran with max(cap)={max_qubits}."
        )

    tape = to_pennylane(hdh)
    measurements = list(tape.measurements)
    if not measurements:
        measurements = [qml.expval(qml.PauliZ(w)) for w in tape.wires]
        caveats.append("Appended terminal PauliZ observables so PennyLane qcut tracks all wires.")
    script = qml.tape.QuantumScript(tape.operations, measurements)

    t0 = time.perf_counter()
    graph = qml.qcut.tape_to_graph(script)
    n_wires = max(2, len(tape.wires))
    k_lo = max(2, spec.k)
    k_hi = min(n_wires, max(k_lo + 4, 2 * spec.k))
    probed = list(range(k_lo, k_hi + 1))
    try:
        cut_graph = qml.qcut.find_and_place_cuts(
            graph=graph,
            cut_strategy=qml.qcut.CutStrategy(
                max_free_wires=max_qubits,
                num_fragments_probed=probed,
                trials_per_probe=1,
            ),
            replace_wire_cuts=False,
        )
        n_wire_cuts = sum(
            1
            for node in cut_graph.nodes
            if getattr(getattr(node, "obj", node), "name", "") == "WireCut"
        )
        qml.qcut.replace_wire_cut_nodes(cut_graph)
        fragments, _comm_graph = qml.qcut.fragment_graph(cut_graph)
        elapsed = time.perf_counter() - t0
        feasible = True
        gamma_sq: Optional[float] = float(16.0 ** n_wire_cuts)
        n_subcircuits: Optional[int] = len(fragments)
    except ValueError as exc:
        elapsed = time.perf_counter() - t0
        feasible = False
        n_wire_cuts = None
        gamma_sq = None
        n_subcircuits = None
        caveats.append(f"PennyLane qcut could not satisfy wire-cut constraints: {exc}")

    return ComparisonResult(
        backend="pennylane_qcut",
        display_name="PennyLane qcut",
        version=_pkg_version("pennylane"),
        category=CutterCategory.CIRCUIT_CUTTING.value,
        ran_on_hdh=False,
        isolated_env=False,
        feasible=feasible,
        n_wire_cuts=n_wire_cuts,
        n_gate_cuts=0 if feasible else None,
        gamma_sq=gamma_sq,
        n_subcircuits=n_subcircuits,
        capacities_enforced=feasible,
        max_qpu_qubits_used=[],
        capacity_overflow=0,
        heterogeneous_caps_supported=False,
        topology_aware=False,
        runtime_s=elapsed,
        caveats=caveats,
    )


def _check_pennylane_qcut() -> Tuple[bool, str]:
    ok_pl, msg_pl = _check_import("pennylane")
    if not ok_pl:
        return False, msg_pl
    ok_kh, _ = _check_import("kahypar")
    if not ok_kh:
        return False, "pennylane_qcut requires `kahypar` for `qml.qcut.find_and_place_cuts`."
    return True, "installed"


def register_circuit_adapters() -> None:
    register_cutter(
        CutterSpec(
            name="qevedo_hqa",
            display_name="Qevedo HQA (Hungarian)",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=False,
            description="Temporal Hungarian Qubit Assignment (Escofet et al., IEEE CAL 2023) on translated circuit.",
            runner=run_qevedo_hqa,
            availability=lambda: _check_import("qevedo.compiler.multicore", "qevedo-compiler"),
        )
    )
    register_cutter(
        CutterSpec(
            name="qevedo_fgp_roee",
            display_name="Qevedo FGP-rOEE",
            category=CutterCategory.DQC_ENTANGLEMENT.value,
            ran_on_hdh=False,
            isolated_env=False,
            description="Fine-Grained Partitioning rOEE (Baker et al.) via Qevedo multicore on translated circuit.",
            runner=run_qevedo_fgp_roee,
            availability=lambda: _check_import("qevedo.compiler.multicore", "qevedo-compiler"),
        )
    )
    register_cutter(
        CutterSpec(
            name="qiskit_addon_cutting",
            display_name="Qiskit Addon Cutting",
            category=CutterCategory.CIRCUIT_CUTTING.value,
            ran_on_hdh=False,
            isolated_env=False,
            description="IBM Qiskit automated wire & gate cutting (`find_cuts`) on translated Qiskit circuit.",
            runner=run_qiskit_addon_cutting,
            availability=lambda: _check_import("qiskit_addon_cutting", "qiskit-addon-cutting"),
        )
    )
    register_cutter(
        CutterSpec(
            name="qcut_fiqci",
            display_name="FiQCI QCut",
            category=CutterCategory.CIRCUIT_CUTTING.value,
            ran_on_hdh=False,
            isolated_env=False,
            description="CSC/FiQCI gate & resetless wire cutting (`QCut.find_cuts`) on translated Qiskit circuit.",
            runner=run_qcut_fiqci,
            availability=lambda: _check_import("QCut", "qcut"),
        )
    )
    register_cutter(
        CutterSpec(
            name="qdislib",
            display_name="Qdislib (BSC)",
            category=CutterCategory.CIRCUIT_CUTTING.value,
            ran_on_hdh=False,
            isolated_env=False,
            description="Barcelona Supercomputing Center distributed circuit cutting (`Qdislib.find_cut`).",
            runner=run_qdislib,
            availability=lambda: _check_import("Qdislib", "qdislib"),
        )
    )
    register_cutter(
        CutterSpec(
            name="pennylane_qcut",
            display_name="PennyLane qcut",
            category=CutterCategory.CIRCUIT_CUTTING.value,
            ran_on_hdh=False,
            isolated_env=False,
            description="PennyLane automatic graph-based wire cutting (`qml.qcut.find_and_place_cuts`).",
            runner=run_pennylane_qcut,
            availability=_check_pennylane_qcut,
        )
    )
