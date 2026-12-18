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

## Programmatic Usage

```python
from qiskit import QuantumCircuit
from hdh.converters import from_qiskit
from hdh.passes.external import HardwareSpec, cutter_status, run_cutter

qc = QuantumCircuit(6)
qc.h(0)
for i in range(5):
    qc.cx(i, i + 1)
hdh = from_qiskit(qc)

# Inspect which internal, Tier 1, and Tier 2 isolated cutters are ready
print({k: v["available"] for k, v in cutter_status().items()})

spec = HardwareSpec(k=2, cap=[4, 2], seed=0)
hdh_res = run_cutter("hdh_compute_cut", hdh, spec)
print(hdh_res.ebits)  # 1.0
```

A cutter that runs in its own environment, such as DISQCO, is called the same way once that environment is set up with its `setup.sh` script (see above). Until then, `run_cutter` raises an error that names the script to run:

```py
# Needs: bash benchmarks/external/disqco/setup.sh
disqco_res = run_cutter("disqco_mlfm", hdh, spec)
print(hdh_res.ebits, disqco_res.ebits)
```
