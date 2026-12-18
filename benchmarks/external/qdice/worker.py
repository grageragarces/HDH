"""Isolated Tier 2 worker for MSRG/Q-DICE (qdice-emulator, MIT, arXiv:2606.11340).

Q-DICE stitches heterogeneous QPU backends via designated inter-QPU nonlocal
links and performs boundary-aware layout search & routing
(``distributed_aware_mapping``) on top of a given virtual-qubit-to-QPU
partition. This worker reports the resulting physical nonlocal two-qubit gate
count (including any SWAP decompositions crossing nonlocal links) and compiled
circuit depth.

Protocol:
    python worker.py <input.json> <output.json>
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import sys
import time

from qiskit.qasm2 import loads as qasm2_loads
from qdice import QPUBackend, distributed_aware_mapping, stitch_qpus


def _build_stitched_backend(caps, dist):
    k = len(caps)
    qpus = {}
    for i, c in enumerate(caps):
        # All-to-all intra-QPU connectivity so nonlocal count isolates inter-QPU links.
        cmap = [(u, v) for u in range(c) for v in range(c) if u != v]
        qpus[f"qpu{i}"] = QPUBackend(num_qubits=c, coupling_map=cmap)

    stitch_links = []
    for i in range(k):
        for j in range(i + 1, k):
            connected = True if dist is None else (float(dist[i][j]) == 1.0)
            if connected:
                # Connect last qubit of qpu i to first qubit of qpu j as port pair.
                stitch_links.append((f"qpu{i}", caps[i] - 1, f"qpu{j}", 0))
    if not stitch_links and k > 1:
        for i in range(k - 1):
            stitch_links.append((f"qpu{i}", caps[i] - 1, f"qpu{i + 1}", 0))

    return stitch_qpus(qpus, stitch_links=stitch_links)


def main() -> None:
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    payload = json.loads(in_path.read_text(encoding="utf-8"))

    hw = payload["hardware"]
    k = int(hw["k"])
    caps = [int(c) for c in hw["cap"]]
    dist = hw.get("dist")
    seed = int(hw.get("seed", 0))
    qubit_node_mapping = [int(x) for x in payload["qubit_node_mapping"]]
    placer_label = payload.get("initial_placer", "pymetis")
    num_iterations = int(payload.get("num_iterations", 8))
    caveats = list(payload.get("prep_caveats", []))
    caveats.append(
        f"Q-DICE performs boundary-aware layout & routing over stitched QPUs given "
        f"initial qubit-to-QPU assignment from '{placer_label}'; reported e-bits count "
        f"physical nonlocal 2-qubit gates crossing inter-QPU links (incl. routed SWAPs)."
    )

    qc = qasm2_loads(payload["qasm2"])
    used = [0] * k
    for p in qubit_node_mapping:
        if 0 <= p < k:
            used[p] += 1
    overflow = sum(max(0, u - c) for u, c in zip(used, caps))

    dist_backend = _build_stitched_backend(caps, dist)
    vpart = {q_idx: f"qpu{qpu_id}" for q_idx, qpu_id in enumerate(qubit_node_mapping)}

    try:
        ver = importlib.metadata.version("qdice-emulator")
    except Exception:
        ver = "0.1.0"

    t0 = time.perf_counter()
    res = distributed_aware_mapping(
        qc,
        dist_backend,
        virtual_qubit_partitions=vpart,
        communication_ancillas={},
        num_iterations=num_iterations,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0

    nonlocal_set = {frozenset(e) for e in dist_backend.nonlocal_edges}
    nonlocal_2q = 0
    for inst in res.circuit.data:
        if inst.operation.num_qubits == 2:
            qpair = frozenset(res.circuit.qubits.index(q) for q in inst.qubits)
            if qpair in nonlocal_set:
                nonlocal_2q += 1

    output = {
        "backend": "qdice_pymetis",
        "display_name": f"Q-DICE ({placer_label} + routing)",
        "version": ver,
        "category": "dqc_entanglement",
        "ran_on_hdh": False,
        "isolated_env": True,
        "feasible": overflow == 0,
        "ebits": float(nonlocal_2q),
        "primitive_breakdown": {"nonlocal_2q_gates": float(nonlocal_2q)},
        "n_wire_cuts": None,
        "n_gate_cuts": None,
        "gamma_sq": None,
        "n_subcircuits": None,
        "capacities_enforced": overflow == 0,
        "max_qpu_qubits_used": used,
        "capacity_overflow": int(overflow),
        "heterogeneous_caps_supported": True,
        "topology_aware": dist is not None,
        "matching_rounds": None,
        "hdh_projected_quantum_cost": None,
        "hdh_projected_classical_cost": None,
        "runtime_s": elapsed,
        "caveats": caveats,
        "metadata": {
            "initial_placer": placer_label,
            "compiled_depth": int(res.depth),
            "iterations_run": int(res.iterations_run),
        },
    }
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
