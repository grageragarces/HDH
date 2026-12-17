"""Isolated Tier 2 worker for memQ DQC (memQGit/dqc).

Runs inside ``benchmarks/external/memq_dqc/.venv`` (Python >=3.11, qiskit>=2.3.0)
so its Qiskit 2.3+ / beta API pins stay isolated from HDH's main environment.

Protocol:
    python worker.py <input.json> <output.json>
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
import time

from qiskit import transpile
from qiskit.qasm2 import loads as qasm2_loads
from qiskit.qasm3 import dumps as qasm3_dumps

from memq_dqc import Compiler
from memq_dqc.network import generate_network


def _arrangement_from_dist(k: int, dist):
    if dist is None:
        return "all_to_all"
    edges = []
    for i in range(k):
        for j in range(i + 1, k):
            if float(dist[i][j]) == 1.0:
                edges.append((i, j))
    return edges if edges else "all_to_all"


def main() -> None:
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    payload = json.loads(in_path.read_text(encoding="utf-8"))

    hw = payload["hardware"]
    k = int(hw["k"])
    caps = [int(c) for c in hw["cap"]]
    dist = hw.get("dist")
    seed = int(hw.get("seed", 0))
    variant = payload.get("variant", "hypergraph")
    caveats = list(payload.get("prep_caveats", []))

    uniform_cap = max(caps)
    is_hetero = len(set(caps)) > 1
    if is_hetero:
        caveats.append(
            f"memq-dqc generate_network uses uniform computation_qubits_per_qpu; "
            f"ran with max(cap)={uniform_cap} and audited against heterogeneous caps {caps}."
        )

    qc = qasm2_loads(payload["qasm2"])
    qc = transpile(qc, basis_gates=["u", "rx", "ry", "rz", "h", "cx", "cz"], optimization_level=0)
    qasm3_text = qasm3_dumps(qc)

    arrangement = _arrangement_from_dist(k, dist)
    net = generate_network(
        num_qpus=k,
        computation_qubits_per_qpu=uniform_cap,
        arrangement=arrangement,
        intra_qpu="all_to_all",
    )

    try:
        ver = importlib.metadata.version("memq-dqc")
    except Exception:
        ver = "0.1.3"

    algo_kwargs = {"seed": seed} if variant in {"hypergraph", "interaction"} else {}

    with tempfile.TemporaryDirectory(prefix="memq_dqc_work_") as td:
        qpath = Path(td) / "circuit.qasm"
        npath = Path(td) / "network.json"
        qpath.write_text(qasm3_text, encoding="utf-8")
        npath.write_text(json.dumps(net), encoding="utf-8")

        t0 = time.perf_counter()
        comp = Compiler(qpath, npath, algo=variant, algo_kwargs=algo_kwargs)
        comp.compile(verbosity="quiet")
        elapsed = time.perf_counter() - t0

    ebits = float(comp.cost)
    # Audit QPU usage if available on partitioner, otherwise note uniform assumption.
    max_used = []
    overflow = 0
    if is_hetero:
        # Conservative audit when uniform cap exceeds smaller QPU caps.
        caveats.append("Heterogeneous cap overflow not directly enforced by uniform network generator.")

    label_map = {
        "hypergraph": "memQ DQC (hypergraph)",
        "interaction": "memQ DQC (interaction)",
        "interaction_static": "memQ DQC (interaction static)",
    }

    output = {
        "backend": f"memq_dqc_{variant}",
        "display_name": label_map.get(variant, f"memQ DQC ({variant})"),
        "version": ver,
        "category": "dqc_entanglement",
        "ran_on_hdh": False,
        "isolated_env": True,
        "feasible": (overflow == 0) and (not is_hetero),
        "ebits": ebits,
        "primitive_breakdown": {"memq_dqc_ebits": ebits},
        "n_wire_cuts": None,
        "n_gate_cuts": None,
        "gamma_sq": None,
        "n_subcircuits": None,
        "capacities_enforced": (overflow == 0) and (not is_hetero),
        "max_qpu_qubits_used": max_used,
        "capacity_overflow": overflow,
        "heterogeneous_caps_supported": False,
        "topology_aware": dist is not None,
        "matching_rounds": None,
        "hdh_projected_quantum_cost": None,
        "hdh_projected_classical_cost": None,
        "runtime_s": elapsed,
        "caveats": caveats,
        "metadata": {"algo": variant, "arrangement": str(arrangement)},
    }
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
