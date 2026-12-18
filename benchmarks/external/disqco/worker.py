"""Isolated Tier 2 worker for DISQCO (felix-burt/disqco).

Runs inside ``benchmarks/external/disqco/.venv`` (Python 3.11/3.12, qiskit==1.2.4)
so DISQCO's pinned Qiskit version does not conflict with HDH's main environment.

Protocol:
    python worker.py <input.json> <output.json>
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.qasm2 import loads as qasm2_loads

from disqco.graphs.quantum_network import QuantumNetwork
from disqco.parti.FM.fiduccia import FiducciaMattheyses
from disqco.parti.fgp.fgp_roee import main_algorithm as fgp_main_algorithm
from disqco.parti.fgp.fgp_roee import set_initial_partition_fgp


def _build_connectivity(k: int, dist):
    if dist is None:
        return None
    edges = []
    for i in range(k):
        for j in range(i + 1, k):
            if float(dist[i][j]) == 1.0:
                edges.append([i, j])
    return edges if edges else None


def _audit_temporal_assignment(assignment, caps):
    """Audit max qubits per QPU across all timesteps of a DISQCO assignment."""
    k = len(caps)
    arr = np.asarray(assignment)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    max_used = [0] * k
    for row in arr:
        counts = [0] * k
        for qpu in row:
            qpu_i = int(qpu)
            if 0 <= qpu_i < k:
                counts[qpu_i] += 1
        for i in range(k):
            if counts[i] > max_used[i]:
                max_used[i] = counts[i]
    overflow = sum(max(0, u - int(c)) for u, c in zip(max_used, caps))
    return max_used, int(overflow)


def main() -> None:
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    payload = json.loads(in_path.read_text(encoding="utf-8"))

    hw = payload["hardware"]
    k = int(hw["k"])
    caps = [int(c) for c in hw["cap"]]
    dist = hw.get("dist")
    seed = int(hw.get("seed", 0))
    variant = payload.get("variant", "mlfm")
    caveats = list(payload.get("prep_caveats", []))

    random.seed(seed)
    np.random.seed(seed)

    qc = qasm2_loads(payload["qasm2"])
    # DISQCO expects standard 1Q + CP/CZ/CX gates (transpile to u + cp/cx if needed).
    qc = transpile(qc, basis_gates=["u", "cp", "cz", "cx"], optimization_level=0)

    try:
        ver = importlib.metadata.version("disqco")
    except Exception:
        ver = "0.0.5"

    connectivity = _build_connectivity(k, dist)
    net = QuantumNetwork(caps, qpu_connectivity=connectivity)

    t0 = time.perf_counter()
    if variant == "mlfm":
        fm = FiducciaMattheyses(qc, net)
        res = fm.multilevel_partition()
        elapsed = time.perf_counter() - t0
        ebits = float(res["best_cost"])
        max_used, overflow = _audit_temporal_assignment(res["best_assignment"], caps)
        display_name = "DISQCO MLFM (hypergraph)"
        backend = "disqco_mlfm"
        topo_aware = connectivity is not None
        meta = {"n_levels": len(res.get("cost_list", []))}
    elif variant == "fgp_roee":
        init_part = set_initial_partition_fgp(caps, k)
        res = fgp_main_algorithm(qc, caps, init_part)
        elapsed = time.perf_counter() - t0
        # main_algorithm returns (assignments, total_cost) or (total_cost, assignments)
        if isinstance(res, tuple):
            if isinstance(res[0], (int, float, np.number)):
                ebits = float(res[0])
                assignments = res[1]
            else:
                assignments = res[0]
                ebits = float(res[1])
        else:
            ebits = float(res)
            assignments = [init_part]
        max_used, overflow = _audit_temporal_assignment(assignments, caps)
        display_name = "DISQCO FGP-rOEE"
        backend = "disqco_fgp_roee"
        topo_aware = False
        if dist is not None:
            caveats.append("DISQCO FGP-rOEE assumes all-to-all inter-QPU connectivity.")
        meta = {}
    else:
        raise ValueError(f"Unknown DISQCO variant: {variant}")

    if overflow > 0:
        caveats.append(f"DISQCO peak QPU usage {max_used} exceeded caps {caps} (overflow={overflow}).")

    output = {
        "backend": backend,
        "display_name": display_name,
        "version": ver,
        "category": "dqc_entanglement",
        "ran_on_hdh": False,
        "isolated_env": True,
        "feasible": overflow == 0,
        "ebits": ebits,
        "primitive_breakdown": {"disqco_ebits": ebits},
        "n_wire_cuts": None,
        "n_gate_cuts": None,
        "gamma_sq": None,
        "n_subcircuits": None,
        "capacities_enforced": overflow == 0,
        "max_qpu_qubits_used": max_used,
        "capacity_overflow": overflow,
        "heterogeneous_caps_supported": True,
        "topology_aware": topo_aware,
        "matching_rounds": None,
        "hdh_projected_quantum_cost": None,
        "hdh_projected_classical_cost": None,
        "runtime_s": elapsed,
        "caveats": caveats,
        "metadata": meta,
    }
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
