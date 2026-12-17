"""Isolated Tier 2 worker for Quantinuum pytket-dqc (Quantinuum/pytket-dqc).

Runs inside ``benchmarks/external/pytket_dqc/.venv`` (pytket + pyzx + pygraphviz
+ kahypar). Note that KaHyPar PyPI wheels (1.3.7+) reject weight-0 gate vertices
used by ``PartitioningHeterogeneous`` (which requires KaHyPar v1.3.2 built from
source), whereas ``PartitioningAnnealing`` runs cleanly with standard wheels.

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
from pytket.qasm import circuit_from_qasm_str
from pytket_dqc import DQCPass
from pytket_dqc.distributors import (
    CoverEmbeddingSteiner,
    PartitioningAnnealing,
    PartitioningHeterogeneous,
)
from pytket_dqc.networks import NISQNetwork


def _build_nisq_network(k: int, caps, dist):
    edges = []
    if dist is None:
        for i in range(k):
            for j in range(i + 1, k):
                edges.append([i, j])
    else:
        for i in range(k):
            for j in range(i + 1, k):
                if float(dist[i][j]) == 1.0:
                    edges.append([i, j])
        if not edges:
            for i in range(k):
                for j in range(i + 1, k):
                    edges.append([i, j])

    qubit_map = {}
    q_idx = 0
    for server_id, cap in enumerate(caps):
        qubit_map[server_id] = list(range(q_idx, q_idx + int(cap)))
        q_idx += int(cap)
    return NISQNetwork(edges, qubit_map)


def main() -> None:
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    payload = json.loads(in_path.read_text(encoding="utf-8"))

    hw = payload["hardware"]
    k = int(hw["k"])
    caps = [int(c) for c in hw["cap"]]
    dist = hw.get("dist")
    seed = int(hw.get("seed", 0))
    variant = payload.get("variant", "annealing")
    caveats = list(payload.get("prep_caveats", []))

    random.seed(seed)
    np.random.seed(seed)

    circ = circuit_from_qasm_str(payload["qasm2"])
    DQCPass().apply(circ)
    caveats.append("Rebased circuit with pytket_dqc.DQCPass() before distribution.")

    net = _build_nisq_network(k, caps, dist)

    try:
        ver = importlib.metadata.version("pytket-dqc")
    except Exception:
        ver = "0.0.1"

    dist_map = {
        "annealing": ("pytket_dqc_annealing", "pytket-dqc (Annealing)", PartitioningAnnealing),
        "heterogeneous": (
            "pytket_dqc_heterogeneous",
            "pytket-dqc (Heterogeneous)",
            PartitioningHeterogeneous,
        ),
        "embed_steiner": (
            "pytket_dqc_embed_steiner",
            "pytket-dqc (EmbedSteiner)",
            CoverEmbeddingSteiner,
        ),
    }
    if variant not in dist_map:
        raise ValueError(f"Unknown pytket-dqc variant: {variant}")

    backend, display_name, dist_cls = dist_map[variant]
    t0 = time.perf_counter()
    distribution = dist_cls().distribute(circ, net)
    elapsed = time.perf_counter() - t0

    ebits = float(distribution.cost())
    valid = bool(distribution.is_valid())

    # Audit qubit counts per server from placement.
    server_counts = [0] * k
    placement = getattr(distribution, "placement", None)
    if placement is not None and hasattr(placement, "placement"):
        for _v, s_id in placement.placement.items():
            # placement maps both qubit and gate vertices; count only qubit vertices (< n_qubits).
            if isinstance(s_id, int) and 0 <= s_id < k and isinstance(_v, int) and _v < circ.n_qubits:
                server_counts[s_id] += 1
    overflow = sum(max(0, u - c) for u, c in zip(server_counts, caps)) if any(server_counts) else 0

    output = {
        "backend": backend,
        "display_name": display_name,
        "version": ver,
        "category": "dqc_entanglement",
        "ran_on_hdh": False,
        "isolated_env": True,
        "feasible": valid and (overflow == 0),
        "ebits": ebits,
        "primitive_breakdown": {"pytket_dqc_ebits": ebits},
        "n_wire_cuts": None,
        "n_gate_cuts": None,
        "gamma_sq": None,
        "n_subcircuits": None,
        "capacities_enforced": valid and (overflow == 0),
        "max_qpu_qubits_used": server_counts if any(server_counts) else [],
        "capacity_overflow": int(overflow),
        "heterogeneous_caps_supported": True,
        "topology_aware": dist is not None,
        "matching_rounds": None,
        "hdh_projected_quantum_cost": None,
        "hdh_projected_classical_cost": None,
        "runtime_s": elapsed,
        "caveats": caveats,
        "metadata": {"variant": variant, "is_valid": valid},
    }
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
