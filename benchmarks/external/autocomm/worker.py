"""Isolated Tier 2 worker for AutoComm (anbangw/AutoComm, MICRO 2022).

AutoComm is a burst-communication aggregation & Cat-comm/TP-comm scheduling
pass that operates on a ``(gate_list, qubit_node_mapping)`` pair rather than
computing the initial qubit placement itself. This worker accepts the initial
qubit-to-QPU mapping in the input payload (explicitly documented in caveats and
metadata) and runs ``autocomm_full`` from the upstream MIT reference code.

Protocol:
    python worker.py <input.json> <output.json>
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

from qiskit import transpile
from qiskit.qasm2 import loads as qasm2_loads

UPSTREAM_DIR = Path(__file__).resolve().parent / "src_upstream"
if str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from autocomm import autocomm_full  # noqa: E402
from gate_util import build_gate  # noqa: E402
from merge_func import is_comm_block  # noqa: E402


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(UPSTREAM_DIR), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
        return f"git-{out}"
    except Exception:
        return "upstream-MIT"


def _qiskit_to_autocomm_gates(qc):
    """Transpile to {rx, rz, h, x, z, cx} and convert to AutoComm's gate_list."""
    tqc = transpile(qc, basis_gates=["rx", "rz", "h", "x", "z", "cx"], optimization_level=0)
    gate_list = []
    name_map = {
        "cx": "CX",
        "cz": "CZ",
        "crz": "CRZ",
        "rx": "RX",
        "rz": "RZ",
        "h": "H",
        "x": "X",
        "z": "Z",
    }
    for inst in tqc.data:
        op_name = inst.operation.name.lower()
        if op_name in {"barrier", "measure", "reset", "id"}:
            continue
        mapped = name_map.get(op_name)
        if mapped is None:
            continue
        qidx = [tqc.qubits.index(q) for q in inst.qubits]
        params = [float(p) for p in getattr(inst.operation, "params", [])]
        gate_list.append(build_gate(mapped, qidx, params))
    return gate_list


def main() -> None:
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    payload = json.loads(in_path.read_text(encoding="utf-8"))

    hw = payload["hardware"]
    k = int(hw["k"])
    caps = [int(c) for c in hw["cap"]]
    variant = payload.get("variant", "metis")
    qubit_node_mapping = [int(x) for x in payload["qubit_node_mapping"]]
    placer_label = payload.get("initial_placer", variant)
    caveats = list(payload.get("prep_caveats", []))
    caveats.append(
        f"AutoComm is a burst-communication aggregation pass (Cat-comm/TP-comm) "
        f"paired with initial static qubit placement from '{placer_label}'; "
        f"assumes 2 auxiliary communication qubits per QPU outside data capacity."
    )
    if hw.get("dist") is not None:
        caveats.append("AutoComm assumes all-to-all inter-QPU links (ignores `dist`).")

    qc = qasm2_loads(payload["qasm2"])
    gate_list = _qiskit_to_autocomm_gates(qc)

    # Audit initial static qubit assignment against caps.
    used = [0] * k
    for node_id in qubit_node_mapping:
        if 0 <= node_id < k:
            used[node_id] += 1
    overflow = sum(max(0, u - c) for u, c in zip(used, caps))

    t0 = time.perf_counter()
    if not gate_list:
        epr_cnt = 0
        all_latency = 0.0
        scheduled = []
    else:
        epr_cnt, all_latency, scheduled = autocomm_full(
            gate_list,
            qubit_node_mapping,
            allow_gate_pattern=True,
            allow_test_merge=False,
            aggregate_iter_cnt=1,
            schedule_iter_cnt=1,
        )
    elapsed = time.perf_counter() - t0

    cat_blocks = 0
    tp_blocks = 0
    for gb in scheduled:
        if is_comm_block(gb):
            if gb[0][1] == 0:
                cat_blocks += 1
            else:
                tp_blocks += 1

    backend = f"autocomm_{variant}"
    display_name = f"AutoComm ({placer_label} init)"

    output = {
        "backend": backend,
        "display_name": display_name,
        "version": _git_sha(),
        "category": "dqc_entanglement",
        "ran_on_hdh": False,
        "isolated_env": True,
        "feasible": overflow == 0,
        "ebits": float(epr_cnt),
        "primitive_breakdown": {
            "cat_comm_blocks": float(cat_blocks),
            "tp_comm_blocks": float(tp_blocks),
            "total_epr_pairs": float(epr_cnt),
        },
        "n_wire_cuts": None,
        "n_gate_cuts": None,
        "gamma_sq": None,
        "n_subcircuits": None,
        "capacities_enforced": overflow == 0,
        "max_qpu_qubits_used": used,
        "capacity_overflow": int(overflow),
        "heterogeneous_caps_supported": True,
        "topology_aware": False,
        "matching_rounds": None,
        "hdh_projected_quantum_cost": None,
        "hdh_projected_classical_cost": None,
        "runtime_s": elapsed,
        "caveats": caveats,
        "metadata": {
            "initial_placer": placer_label,
            "n_gates": len(gate_list),
            "autocomm_latency": float(all_latency),
            "cat_comm_blocks": cat_blocks,
            "tp_comm_blocks": tp_blocks,
            "aux_comm_qubits_per_qpu": 2,
        },
    }
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
