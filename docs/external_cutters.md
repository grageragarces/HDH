# Comparing HDH Against External Cutters & Compilers

HDH includes a unified comparison framework (`hdh.passes.external`) and isolated benchmark environments (`benchmarks/external/`) so researchers can benchmark HDH's internal cutters side-by-side against state-of-the-art Distributed Quantum Computing (DQC) compilers, classical circuit-cutting libraries, and modern hypergraph/graph/ILP partitioners.

---

## Crucial Distinction: What Runs on HDH vs. What Runs Outside HDH

> **Important:** External DQC compilers and circuit-cutting libraries (**DISQCO**, **AutoComm**, **pytket-dqc**, **memQ DQC**, **Qevedo HQA/FGP-rOEE**, **Qiskit Addon Cutting**, **FiQCI QCut**, **Qdislib**, and **PennyLane `qml.qcut`**) **do not operate on `HDH` directed hypergraphs**.

- **HDH-Native Cutters (`ran_on_hdh=True`):** HDH's built-in cutters (`compute_cut`, `kahypar_cutter`, `kahypar_cutter_nodebalanced`, `metis_telegate`) and the native hypergraph/graph/DAG/ILP adapters (`mtkahypar`, `pymetis`, `kaminpar`, `kahip_kaffpa`, `scotch_gmap`, `freight_streaming`, `exact_ilp`, `dagp_acyclic`, `mldhgp_acyclic`, `hmetis_cli`, `patoh_cli`) operate directly on `HDH` via `hdh.wire_of` or HDH's causal hypergraph. They work across **all** HDH computation models (`Circuit`, `MBQC`, `QW`, `QCA`, `HamiltonModel`).
- **External Circuit-Only Cutters (`ran_on_hdh=False`):** External DQC and circuit-cutting frameworks operate strictly on a **translated quantum circuit** (Qiskit `QuantumCircuit`, OpenQASM 2/3, `pytket.Circuit`, or PennyLane tape), often inside a **separate isolated Python environment** (`isolated_env=True`). They are guarded by `ensure_circuit_hdh()` and raise `ValueError` if passed an `MBQC`, `QW`, `QCA`, or `HamiltonModel` HDH.

This separation ensures fair, apples-to-apples comparisons on circuit workloads without distorting HDH's model-agnostic IR or polluting `pip install hdh` with conflicting SDK pins.

---

## Integrated Cutter Matrix

| Registry Key | Library / Tool | Category | Runs on HDH | Env Tier | Heterogeneous Caps | Topology Aware | Notes & Requirements |
|---|---|---|---|---|---|---|---|
| `hdh_commhg_kahypar` | HDH CommHG-KaHyPar + König | HDH Native | Yes | Optional extra (`kahypar`) | Yes | No | Multi-pin commuting-block hypergraph (`km1` = Cat e-bits) + phase-gadget fusion + exact König MVC pair sharing |
| `hdh_compute_cut_koenig` | HDH `compute_cut` + König | HDH Native | Yes | Built-in | Yes | Yes | Pure-Python `compute_cut` + phase-gadget fusion + exact König MVC pair sharing (zero external deps) |
| `hdh_compute_cut` | HDH `compute_cut` | HDH Native | Yes | Built-in | Yes | Yes | Capacity-aware temporal greedy (combined teledata + telegate, 0 aux comm qubits) |
| `hdh_compute_cut_agg` | HDH `compute_cut` + Cat/TP-agg | HDH Native | Yes | Built-in | Yes | Yes | `compute_cut` + HDH causal Cat-comm/TP-comm burst aggregation (+2 aux comm qubits/QPU) |
| `hdh_kahypar` | HDH `kahypar_cutter` | HDH Native | Yes | Optional extra (`kahypar`) | Yes | No | Qubit-level KaHyPar hypergraph partitioning (0 aux comm qubits) |
| `hdh_kahypar_agg` | HDH `kahypar_cutter` + Cat/TP-agg | HDH Native | Yes | Optional extra (`kahypar`) | Yes | No | `kahypar_cutter` + HDH causal Cat-comm/TP-comm burst aggregation (+2 aux comm qubits/QPU) |
| `hdh_kahypar_nodebalanced` | HDH `kahypar_cutter_nodebalanced` | HDH Native | Yes | Optional extra (`kahypar`) | No | No | Node-balanced KaHyPar (soft qubit counts; overflow audited) |
| `hdh_metis_telegate` | HDH `metis_telegate` | HDH Native | Yes | Built-in / `metis` | No | No | Scalar-cap qubit interaction graph METIS/KL |
| `mtkahypar` | Mt-KaHyPar | HDH Native | Yes | Tier 1 (`mtkahypar`) | Yes | Yes | Multithreaded hypergraph partitioning + target-graph mapping |
| `pymetis` | PyMetis | HDH Native | Yes | Tier 1 (`pymetis`) | Yes | No | Bundled METIS (no external `libmetis` needed) |
| `kaminpar` | KaMinPar | HDH Native | Yes | Tier 1 (`kaminpar`) | Yes | No | Parallel deep multilevel graph partitioner with exact max block weights |
| `kahip_kaffpa` | KaHIP `KaFFPa` (MIT) | HDH Native | Yes | Tier 1 (`kahip`) | No | No | Karlsruhe High Quality Partitioning (`STRONG` mode) over qubit interaction graph |
| `scotch_gmap` | SCOTCH `gmap` (CeCILL-C) | HDH Native | Yes | Tier 2 (`benchmarks/external/scotch`) | Yes | Yes | Dual-recursive-bipartitioning mapper with `cmpltw` capacities and `deco 0` distance matrix |
| `freight_streaming` | FREIGHT (MIT, SEA 2023) | HDH Native | Yes | Tier 2 (`benchmarks/external/freight`) | No | No | Fast multi-pass streaming hypergraph partitioner (`freight_con` over `export_freight_netl`) |
| `exact_ilp` | SciPy / HiGHS MILP | HDH Native | Yes | Tier 1 (`scipy`) | Yes | No | License-free exact static qubit-level hypergraph min-cut |
| `dagp_acyclic` | `dagP` (`rMLGP`, LGPL-3.0) | HDH Native | Yes | Tier 2 (`benchmarks/external/dagp`) | No | No | Multilevel acyclic DAG partitioner over HDH causal DAG (balances DAG nodes; qubit overflow audited) |
| `mldhgp_acyclic` | `mlDHGP` (`DHGP`, GPLv3) | HDH Native | Yes | Tier 2 (`benchmarks/external/mldhgp`) | No | No | Multilevel directed acyclic hypergraph partitioner (`export_hdh_dhgr`, external GPLv3 CLI; balances nodes) |
| `hmetis_cli` | hMETIS binary | HDH Native | Yes | External binary (`HDH_HMETIS_BIN`) | No | No | User-supplied non-commercial binary via `.hgr` export (never bundled) |
| `patoh_cli` | PaToH binary | HDH Native | Yes | External binary (`HDH_PATOH_BIN`) | No | No | User-supplied non-commercial binary via `.patoh` export (never bundled) |
| `disqco_mlfm` | DISQCO MLFM | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/disqco`) | Yes | Yes | Isolated `qiskit==1.2.4` env; temporal hypergraph multilevel FM |
| `disqco_fgp_roee` | DISQCO FGP-rOEE | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/disqco`) | Yes | No | Isolated `qiskit==1.2.4` env; Baker et al. FGP-rOEE |
| `autocomm_pymetis` | AutoComm (PyMetis init) | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/autocomm`) | Yes | No | MICRO 2022 Cat-comm/TP-comm burst aggregation on PyMetis static placement |
| `autocomm_sequential` | AutoComm (seq init) | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/autocomm`) | Yes | No | AutoComm burst aggregation on sequential block placement |
| `pytket_dqc_annealing` | Quantinuum `pytket-dqc` | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/pytket_dqc`) | Yes | Yes | Isolated `pytket` + Graphviz + KaHyPar env (`PartitioningAnnealing`) |
| `memq_dqc_hypergraph` | memQ DQC (`hypergraph`) | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/memq_dqc`) | No | Yes | Isolated `qiskit>=2.3` env; hypergraph partitioner + router |
| `memq_dqc_interaction` | memQ DQC (`interaction`) | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/memq_dqc`) | No | Yes | Isolated `qiskit>=2.3` env; windowed interaction partitioner |
| `memq_dqc_interaction_static` | memQ DQC (`interaction_static`) | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/memq_dqc`) | No | Yes | Isolated `qiskit>=2.3` env; static interaction partitioner |
| `qevedo_hqa` | Qevedo HQA | DQC Entanglement | No (circuit) | Tier 1 (`qevedo`) | No | Yes | Rust+Python Hungarian Qubit Assignment (*IEEE CAL* 2023) |
| `qevedo_fgp_roee` | Qevedo FGP-rOEE | DQC Entanglement | No (circuit) | Tier 1 (`qevedo`) | No | Yes | Rust+Python FGP-rOEE |
| `qdice_pymetis` | MSRG Q-DICE | DQC Entanglement | No (circuit) | Tier 2 (`benchmarks/external/qdice`) | Yes | Yes | Boundary-aware distributed layout & SWAP routing over stitched QPUs (reports physical nonlocal 2Q gates) |
| `qiskit_addon_cutting` | Qiskit Addon Cutting | Circuit Cutting ($\Gamma^2$) | No (circuit) | Tier 1 (`qiskit-cutting`) | No | No | IBM automated wire & gate cutting (`find_cuts`) |
| `qcut_fiqci` | FiQCI QCut | Circuit Cutting ($\Gamma^2$) | No (circuit) | Tier 1 (`qcut`) | Yes | No | CSC/FiQCI gate & resetless wire cutting |
| `qdislib` | Qdislib (BSC) | Circuit Cutting ($\Gamma^2$) | No (circuit) | Tier 1 (`qdislib`) | No | No | BSC distributed wire & gate cutting (`find_cut`) |
| `pennylane_qcut` | PennyLane `qml.qcut` | Circuit Cutting ($\Gamma^2$) | No (circuit) | Optional extra (`pennylane`) | No | No | Automatic graph-based wire cutting |

---

## Why Tier 2 Tools Use Isolated Environments

External DQC libraries carry mutually incompatible version pins and native build requirements that cannot coexist in a single Python environment:

- **DISQCO** pins `qiskit==1.2.4` and `python>=3.11,<3.13`.
- **Qiskit Addon Cutting** requires `qiskit>=1.3.1,<3`.
- **memQ DQC** requires `qiskit>=2.3.0`.
- **pytket-dqc** requires system Graphviz C headers (`graphviz/cgraph.h` for `pygraphviz`) and note that `PartitioningHeterogeneous` requires KaHyPar v1.3.2 built from source (PyPI `kahypar==1.3.7` rejects weight-0 gate vertices, whereas `PartitioningAnnealing` runs cleanly with standard wheels).
- **AutoComm** is distributed as standalone MIT Python scripts without a PyPI package.

Each Tier 2 environment lives under `benchmarks/external/<tool>/` with a one-command `setup.sh` script (using `uv`) and a standalone `worker.py` invoked over a clean JSON + OpenQASM 2.0 subprocess boundary.

---

## Setup & Reproduction

### 1. Tier 1 Optional Extras (In-Process)

```bash
pip install "hdh[kahypar,pennylane,external-tier1]"
```

### 2. Tier 2 Isolated Environments (Subprocess Workers)

```bash
bash benchmarks/external/disqco/setup.sh
bash benchmarks/external/autocomm/setup.sh
bash benchmarks/external/memq_dqc/setup.sh
bash benchmarks/external/pytket_dqc/setup.sh   # requires system Graphviz headers (e.g. `brew install graphviz`)
bash benchmarks/external/dagp/setup.sh         # compiles GT-TDAlab/dagP rMLGP with scons + clang
bash benchmarks/external/mldhgp/setup.sh       # compiles DanielSeemaier/kahypar (DHGP, GPLv3) via cmake + minimal Boost
bash benchmarks/external/scotch/setup.sh       # compiles INRIA SCOTCH gmap/gpart (CeCILL-C) via cmake + make
bash benchmarks/external/freight/setup.sh      # compiles KaHIP/FREIGHT freight_con (MIT) via cmake
bash benchmarks/external/qdice/setup.sh        # installs MSRG/Q-DICE isolated environment
```

### Additional Ecosystem Tools & Platform Notes

Several related tools from the literature carry platform-specific or architectural prerequisites and are therefore documented rather than bundled into default local bring-up:

- **Zoltan / Zoltan2 (Trilinos, BSD-3):** Distributed-memory MPI hypergraph partitioner requiring an MPI toolchain (`mpicc`/Trilinos); consumes HDH's `.hgr` exporter (`export_hgr`) directly on HPC clusters.
- **HeiCut (KaHIP/HeiCut, MIT):** Hypergraph min-cut / partitioning library requiring system Intel `oneTBB` (`brew install tbb` / `libtbb-dev`).
- **FitCut:** Research DQC community-detection prototype relying on a precompiled 2008 Linux x86 binary (`CommunityDetectionExecutable`, Linux-only).
- **QSPLIT-MLFT (`qsplit_mlft`) & CutQC:** Fragment execution and maximum-likelihood / tensor-network recombination libraries that require externally supplied cut locations rather than providing an automated cut-finding algorithm.

You can also point any isolated environment to a custom Python path via `HDH_EXT_ENV_<NAME>` (for example, `HDH_EXT_ENV_DISQCO=/path/to/venv/bin/python`).

### 3. Run Per-Cutter Bring-Up & Contract Tests

```bash
pytest tests/test_external_cutters.py -v
```

This verifies every installed cutter across schema validation, small-circuit bring-up, heterogeneous capacity auditing, non-circuit model-gating (`MBQC`, `QW`, `QCA`), and an end-to-end comparison stage smoke test.

### 4. Run the MQT Bench Comparison Stage & Regenerate the Versus Figure

```bash
pip install mqt.bench==2.3.0
python -m benchmarks.external_vs_internal_comparison --suite
python -m benchmarks.external_vs_internal_comparison
```

The `--suite` run evaluates all 28 active entanglement-based cutters across **8 diverse MQT Bench circuits** (`cdkm_ripple_carry_adder`, `vbe_ripple_carry_adder`, `wstate`, `qft`, `qpeexact`, `ae`, `vqe_real_amp`, `qaoa`) under heterogeneous capacities and produces the headline suite-average figure (you can also run without `--suite` to inspect any single circuit including classical circuit-cutting $\Gamma^2$):

![Apples-to-apples 8-circuit MQT Bench entanglement suite](img/external_vs_internal_mqtbench_suite.svg)

### 5. Run the Scaled MQT Bench Suite ($n = 20\text{--}100$ & 5 Capacity Regimes)

```bash
python -m benchmarks.mqtbench_scaling_suite --sizes 20,30,40,50,75,100 --regime-n 40 --timeout 45
```

This evaluates 15 representative cutters across 6 MQT Bench families from $n = 20$ to $n = 100$ qubits (peak RSS ~630 MB) and 5 capacity regimes at $n \approx 40$ ($k = 4, 6, 8$ QPUs, tight vs. +25% loose slack), producing both summary and per-family editable vector figures:

![Scaled MQT Bench comparison across n=20-100 and 5 capacity regimes](img/external_vs_internal_mqtbench_scaling.svg)

![Per-circuit-family entanglement scaling across n=20-100](img/external_vs_internal_mqtbench_scaling_per_family.svg)

---

## Fairness & Metric Caveats

1. **Identical elementary circuit:** The comparison stage decomposes composite MQT Bench gates once into `["rx", "ry", "rz", "h", "x", "z", "cx"]` before constructing the `HDH`, so HDH and every external cutter receive the exact same elementary gate list.
2. **E-bits vs. Quasiprobability Overhead ($\Gamma^2$):** Entanglement-based DQC compilers (Panels A and B) report physical e-bits / cut quantum hyperedges, while classical circuit-cutting libraries (Panel C) report sampling overhead $\Gamma^2$ on a strictly separate logarithmic axis.
3. **Hard Capacity Auditing:** Any backend that assumes uniform QPU capacities or soft node balance is explicitly audited against the true heterogeneous `cap` vector and marked infeasible (`overflow > 0` or `uniform cap only`) rather than silently credited with an artificially low cut cost.
4. **AutoComm Two-Stage Pipeline:** AutoComm optimizes Cat-comm and TP-comm bursts on top of a *given* static qubit assignment and assumes 2 auxiliary communication qubits per QPU outside data capacity; both the initial placer (`pymetis` vs. `sequential`) and this assumption are recorded explicitly in `caveats` and `metadata`.

---

## Tutorial: Benchmarking Your Cutter Against SOTA

This walkthrough shows how to plug your own partitioning strategy into HDH's unified harness and compare it against HDH's built-in cutters and any installed external SOTA compilers across **capacity regimes**, **network topologies**, and **realistic noisy interconnects**.

### Step 1 — Plug In and Register Your Own Cutter

Wrap your partitioning algorithm so it accepts `(hdh, spec: HardwareSpec)` and returns a `ComparisonResult`. Using HDH's built-in auditing and scoring helpers guarantees identical accounting to every other cutter in the registry:

- `audit_partition_capacity(hdh, partitions, caps)` enforces hard per-QPU qubit caps (`overflow == 0`).
- `score_hdh_partitions(hdh, partitions)` computes raw 1-to-1 cut cost (`0c`) and matching rounds.
- `aggregate_koenig_pairs(hdh, partitions)` or `aggregate_comm_bursts(hdh, partitions, comm_qubits_per_qpu=2)` optionally scores Cat-copy sharing or bounded `+2c` burst aggregation.

```python
import time
from qiskit import QuantumCircuit

from hdh.converters import from_qiskit
from hdh.passes import aggregate_koenig_pairs
from hdh.passes.external import (
    ComparisonResult,
    CutterCategory,
    CutterSpec,
    HardwareSpec,
    audit_partition_capacity,
    cutter_status,
    qubit_assignment_to_hdh_partitions,
    register_cutter,
    run_cutter,
    score_hdh_partitions,
)


def my_round_robin_cutter(hdh, spec: HardwareSpec) -> ComparisonResult:
    """Example custom cutter: capacity-respecting round-robin qubit placement."""
    caps = spec.normalised_caps()
    t0 = time.perf_counter()

    # Model-agnostic: collect logical quantum wires directly from the HDH
    wires = sorted({hdh.wire_of[n] for n in hdh.nodes if hdh.node_types.get(n, "q") == "q"})
    wire_to_block = {}
    used_slots = [0] * spec.k
    cursor = 0
    for w in wires:
        for _ in range(spec.k):
            p = cursor % spec.k
            cursor += 1
            if used_slots[p] < caps[p]:
                wire_to_block[w] = p
                used_slots[p] += 1
                break

    partitions = qubit_assignment_to_hdh_partitions(hdh, wire_to_block, spec.k)
    agg = aggregate_koenig_pairs(hdh, partitions, quantum_only=True)
    elapsed = time.perf_counter() - t0

    q_cost, c_cost, rounds = score_hdh_partitions(hdh, partitions)
    used, overflow, ok = audit_partition_capacity(hdh, partitions, caps)

    return ComparisonResult(
        backend="my_round_robin",
        display_name="My Round-Robin + König",
        version="0.1",
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
        feasible=ok,
        ebits=float(agg["aggregated_ebits"]),
        capacities_enforced=ok,
        max_qpu_qubits_used=used,
        capacity_overflow=overflow,
        heterogeneous_caps_supported=True,
        topology_aware=False,
        matching_rounds=rounds,
        hdh_projected_quantum_cost=q_cost,
        hdh_projected_classical_cost=c_cost,
        runtime_s=elapsed,
    )


register_cutter(
    CutterSpec(
        name="my_round_robin",
        display_name="My Round-Robin + König",
        category=CutterCategory.HDH_NATIVE.value,
        ran_on_hdh=True,
        isolated_env=False,
        description="Custom capacity-respecting round-robin placement with König Cat-copy sharing.",
        runner=my_round_robin_cutter,
        availability=lambda: (True, "custom"),
    )
)
```

---

### Step 2 — Compare Across Capacity Regimes Against SOTA

Build a workload (or load one from MQT Bench via `benchmarks.external_vs_internal_comparison.load_mqtbench_circuit`) and sweep `HardwareSpec` across tight homogeneous, tight heterogeneous, loose slack, and higher-$k$ QPU counts. Filtering `candidates` through `cutter_status()` runs your cutter alongside every HDH and external SOTA backend available in your environment (including Tier 2 isolated compilers like `disqco_mlfm`, `pytket_dqc_annealing`, `autocomm_sequential`, and `scotch_gmap` once their `setup.sh` scripts have been run):

```python
# Build a 12-qubit entangled workload with phase gadgets + nearest-neighbor + long-range gates
qc = QuantumCircuit(12)
for q in range(12):
    qc.h(q)
for q in range(11):
    qc.cx(q, q + 1)
for u, v in [(0, 4), (1, 5), (2, 6), (3, 7), (4, 8), (5, 9), (6, 10), (7, 11)]:
    qc.cx(u, v)
    qc.rz(0.4, v)
    qc.cx(u, v)
hdh = from_qiskit(qc)

status = cutter_status()
candidates = [
    "my_round_robin",
    "hdh_commhg_kahypar",
    "hdh_compute_cut_koenig",
    "hdh_compute_cut",
    "hdh_kahypar_agg",
    "exact_ilp",
    # External SOTA backends run automatically when installed:
    "mtkahypar",
    "scotch_gmap",
    "autocomm_sequential",
    "disqco_mlfm",
    "pytket_dqc_annealing",
]
active = [b for b in candidates if status[b]["available"]]

capacity_regimes = {
    "tight_homog_k4": [3, 3, 3, 3],
    "tight_hetero_k4": [4, 3, 3, 2],
    "loose_hetero_k4": [5, 4, 4, 3],
    "tight_homog_k6": [2, 2, 2, 2, 2, 2],
}

for regime_name, caps in capacity_regimes.items():
    spec = HardwareSpec(k=len(caps), cap=caps, seed=0)
    rows = [run_cutter(b, hdh, spec) for b in active]
    rows.sort(key=lambda r: (not r.feasible, r.ebits if r.ebits is not None else 1e9))
    best = rows[0]
    print(
        f"{regime_name:16s} | best={best.backend:22s} "
        f"ebits={best.ebits:.0f} feas={best.feasible} ovf={best.capacity_overflow}"
    )
```

---

### Step 3 — Sweep Across Network Topologies (`dist`) & Communication Concurrency

Real modular QPU clusters rarely have uniform all-to-all links. Pass any $k \times k$ symmetric distance or latency matrix via `HardwareSpec(k=..., cap=..., dist=...)` to test topology-aware cutters (`hdh_compute_cut`, `hdh_compute_cut_koenig`, `mtkahypar`, `scotch_gmap`, `disqco_mlfm`, `pytket_dqc_annealing`, `qdice_pymetis`, `qevedo_hqa`), and pair them with `communication_metrics(hdh, partitions, round_capacity=...)` to inspect **weighted hop cost**, **concurrent link demand**, and **matching rounds**:

```python
from hdh.passes import communication_metrics, compute_cut


def topology_distances(k: int) -> dict:
    """Common k-QPU network distance matrices (for k=4)."""
    all_to_all = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    chain = [[float(abs(i - j)) for j in range(k)] for i in range(k)]
    ring = [[float(min(abs(i - j), k - abs(i - j))) for j in range(k)] for i in range(k)]
    # Star topology centered on hub QPU 0 (leaves are 2 hops apart)
    star = [
        [0.0 if i == j else (1.0 if 0 in (i, j) else 2.0) for j in range(k)]
        for i in range(k)
    ]
    # Two-rack heterogeneous cluster: fast intra-rack (1.0), slow optical inter-rack (3.5)
    two_rack = [
        [0.0 if i == j else (1.0 if (i // 2) == (j // 2) else 3.5) for j in range(k)]
        for i in range(k)
    ]
    return {
        "all_to_all": all_to_all,
        "chain": chain,
        "ring": ring,
        "star": star,
        "two_rack": two_rack,
    }


caps = [4, 3, 3, 2]
for topo_name, dist in topology_distances(4).items():
    partitions, weighted_cut = compute_cut(hdh, k=4, cap=caps, dist=dist)
    metrics = communication_metrics(hdh, partitions, round_capacity=2)
    hop_cost = sum(dist[u][v] * cnt for (u, v), cnt in metrics["pair_demand"].items())
    spec = HardwareSpec(k=4, cap=caps, dist=dist, seed=0)
    koenig_res = run_cutter("hdh_compute_cut_koenig", hdh, spec)
    print(
        f"{topo_name:10s} | raw_hops={hop_cost:5.1f} | "
        f"koenig_ebits={koenig_res.ebits:4.0f} | "
        f"rounds={metrics['matching_rounds']:2d} | cap2_rounds={metrics['rounds_at_capacity']:2d}"
    )
```

---

### Step 4 — Simulate Partitioned Workloads With Interconnect & Gate Noise

Raw e-bit counts alone do not show how different partitions behave when inter-QPU optical links have finite Bell-pair fidelity (or when different links have different fidelities across a chain/rack topology). Compile any cutter's partitions into a runnable distributed Qiskit circuit with `to_distributed_qiskit(..., share_pairs=True)`, attach a hardware-matched Qiskit Aer noise model via `distributed.noise_model(bell_fidelity=..., gate_error=..., readout_error=...)`, and measure the resulting execution fidelity:

```python
from qiskit import transpile
from qiskit_aer import AerSimulator

from hdh.converters import to_distributed_qiskit

# 6-qubit GHZ state preparation across 3 QPUs [2, 2, 2] on a linear chain 0 — 1 — 2
ghz = QuantumCircuit(6, 6)
ghz.h(0)
for q in range(5):
    ghz.cx(q, q + 1)
ghz.measure(range(6), range(6))
ghz_hdh = from_qiskit(ghz)

# Compare a topology-aware contiguous partition vs. a scattered round-robin partition
chain_dist = [[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]]
contiguous_parts, _ = compute_cut(ghz_hdh, k=3, cap=[2, 2, 2], dist=chain_dist)
scattered_parts = [
    {n for n in ghz_hdh.nodes if ghz_hdh.wire_of.get(n) in {"q0", "q3"}},
    {n for n in ghz_hdh.nodes if ghz_hdh.wire_of.get(n) in {"q1", "q4"}},
    {n for n in ghz_hdh.nodes if ghz_hdh.wire_of.get(n) in {"q2", "q5"}},
]

# Per-link Bell fidelities reflecting the linear chain: adjacent links 0.96, 2-hop link 0.88
link_fidelities = {(0, 1): 0.96, (1, 2): 0.96, (0, 2): 0.88}

for label, parts in [("contiguous (HDH)", contiguous_parts), ("scattered (bad)", scattered_parts)]:
    dist_circ = to_distributed_qiskit(ghz_hdh, parts, share_pairs=True)
    noise = dist_circ.noise_model(
        bell_fidelity=link_fidelities,
        gate_error=0.002,
        readout_error=0.005,
    )
    sim = AerSimulator(noise_model=noise, seed_simulator=0)
    compiled = transpile(dist_circ.circuit, sim, optimization_level=0)
    counts = sim.run(compiled, shots=2000).result().get_counts()
    # Extract the 6-bit classical register 'c' (rightmost token before the space)
    ghz_prob = sum(
        cnt for key, cnt in counts.items() if key.split()[-1] in {"000000", "111111"}
    ) / 2000.0
    print(f"{label:18s} | ebits={dist_circ.ebits:2d} | noisy_GHZ_prob={ghz_prob:.3f}")
```

> **Tip — When links are very noisy ($F \approx 0.90\text{--}0.96$):** You can also compare pure entanglement against **hybrid Bell-pair + circuit cutting** on the exact same partitions using `apply_hybrid_cut(hdh, partitions, max_gamma_sq=...)` followed by `to_hybrid_distributed_qiskit(res)` and `runs.noise_models(bell_fidelity=...)`. See [Hybrid Entanglement + Circuit-Cutting Partitioning](passes.md#hybrid-entanglement-circuit-cutting-partitioning) and `benchmarks/hybrid_noisy_link_benchmark.py` for full noisy-link RMSE sweeps across `Circuit`, `MBQC`, and `HamiltonModel`.

### Step 5 — Calling an Isolated Tier 2 SOTA Cutter Explicitly

Any Tier 2 cutter (such as DISQCO, AutoComm, `pytket-dqc`, SCOTCH, or Q-DICE) is invoked through the exact same `run_cutter` call once its isolated environment has been provisioned via `setup.sh`:

```py
# Provision once: bash benchmarks/external/disqco/setup.sh
disqco_res = run_cutter("disqco_mlfm", hdh, HardwareSpec(k=4, cap=[4, 3, 3, 2], dist=chain_dist))
hdh_res = run_cutter("hdh_commhg_kahypar", hdh, HardwareSpec(k=4, cap=[4, 3, 3, 2], dist=chain_dist))
print(hdh_res.ebits, disqco_res.ebits, disqco_res.feasible)
```
