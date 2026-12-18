# HDH Partitioning Utilities

Here is an overview of the partitioning utilities available in the HDH library. For benchmarking HDH's internal cutters against external DQC compilers, circuit-cutting libraries, and classical hypergraph partitioners (including isolated comparison environments), see [External Cutters & SOTA Benchmarks](external_cutters.md).

---

## Partitioning HDHs for Distribution

The `hdh/passes` directory provides both **built-in HDH partitioners** (in `hdh/passes/cut.py`) and a **unified external comparison layer** (in `hdh/passes/external/`) for evaluating HDH alongside classical hypergraph/DAG partitioners, external Distributed Quantum Computing (DQC) compilers, and classical circuit-cutting libraries.

### Built-in HDH Partitioners at a Glance

| Function / Registry Key | Operates On | Communication Model | Hard Qubit Caps | Heterogeneous Caps | Topology (`dist`) | Supported HDH Models |
|---|---|---|---|---|---|---|
| `compute_cut` (`hdh_compute_cut`) | HDH nodes (temporal frontier) | Combined teledata + telegate | Yes (guaranteed whenever $\sum \text{cap} \ge n$) | Yes | Yes | Circuit, MBQC, QW, QCA, Hamilton |
| `hdh_compute_cut_koenig` (`compute_cut` + `aggregate_koenig_pairs`) | HDH nodes + fused phase gadgets | Cat-embedding (exact König MVC, pure Python) | Yes | Yes | Yes | Circuit, MBQC, QW, QCA, Hamilton |
| `hdh_commhg_kahypar` (`extract_commuting_hypergraph` + KaHyPar + König) | Multi-pin commuting-block hypergraph | Cat-embedding (`km1` + exact König MVC) | Yes (uses fewest QPUs under slack) | Yes | No | Circuit, MBQC, QW, QCA, Hamilton |
| `kahypar_cutter` (`hdh_kahypar` / `hdh_kahypar_agg`) | Qubit-level HDH hypergraph | Telegate (`0c`) or Cat/TP bursts (`+2c`) | Via block-weight cap | Yes | No | Circuit, MBQC, QW, QCA, Hamilton |
| `kahypar_cutter_nodebalanced` | Node-level HDH hypergraph | Teledata + telegate (unconstrained qubits) | No (balances HDH node count only) | No | No | Circuit, MBQC, QW, QCA, Hamilton |
| `metis_telegate` | Qubit interaction graph (2-qubit edges) | Telegate (static qubit assignment) | Uniform scalar cap via overflow repair | No | No | Circuit, MBQC, QW, QCA, Hamilton |
| `hybrid_knapsack_cutter` / `apply_hybrid_cut` | HDH partition seam | Hybrid Bell pairs + Joint-LOCC / $\mathbb{F}_2$ circuit cutting | Preserves base partition caps | Yes | Via base partition | Circuit, MBQC, Hamilton |

> Looking to benchmark your own custom cutter against HDH and SOTA compilers across capacity regimes, network topologies, and noisy interconnects? See the step-by-step [Benchmarking Tutorial](external_cutters.md#tutorial-benchmarking-your-cutter-against-sota).

### Default cut algorithm

The main partitioning function is `compute_cut`, which implements the **Capacity-Aware Greedy HDH Partitioner** in `cut.py`. 


<!-- ### Core mechanics

* **Node-level assignment:** individual HDH nodes like `q7_t16` are assigned, not whole logical qubits. 
* **Capacity is in unique logical qubits:** each bin tracks the set of `q` indices present; adding a node only “costs capacity” if it introduces a new logical qubit into that bin. 
* **No automatic sibling co-location:** temporal siblings of the same qubit are *not* forced into the same bin (teledata-style cuts are therefore possible).
* **Temporal validity:** candidates are expanded through a time-respecting frontier (edges “activate” at the max time of their pins). -->

#### The three phases

The default capacity-aware HDH partitioning algorithm operates in three phases.

Before describing them, one piece of accounting governs all three. Capacity is charged **per (bin, qubit) pair**, so a qubit whose timeline is split across bins occupies a slot in *each* of them. Splitting is therefore budgeted rather than free: of the `k × cap` available slots, one is reserved for every qubit not yet placed anywhere, and only the surplus may be spent on splits. At zero slack (`k × cap == n_qubits`) no splits are affordable and the algorithm degenerates to qubit-level assignment, which is the only feasible shape; slack is what buys the freedom to cut a qubit's timeline. This budget is what guarantees `compute_cut` returns a complete assignment whenever `k × cap ≥ n_qubits`.

##### Phase 1: Greedy bin filling via temporal expansion

The algorithm opens a new bin for a target QPU and seeds it with the earliest unassigned node **whose qubit no bin owns yet**. Seeding on an already-placed qubit would open the bin with a split, and thus spend a slot before the bin has done any work; if only such nodes remain, they cost nothing to absorb into the bin that already holds them and are left to Phase 3.

The bin is then expanded forward in time: at each step, the algorithm identifies a frontier of unassigned nodes connected to the current bin via time-respecting HDH dependencies. From this frontier, it selects the node whose inclusion minimizes the incremental communication cost. A candidate is excluded if it would introduce a new qubit into a bin already at `cap`, or if it would create a split the remaining slot budget cannot cover.
Ties are broken in the following order: 
(1) nodes on the same qubit as the seed are preferred, 
(2) among remaining ties, earlier nodes are selected first. 
If an operation produces multiple successor nodes, each is evaluated independently.

##### Phase 2: Sequential bin construction

Expansion continues until the frontier holds no admissible candidate — **not** until the bin reaches `cap` distinct qubits. A bin at its qubit cap can still absorb further nodes of the qubits it already holds, because those cost no capacity, and stopping at the cap would leave exactly those nodes behind to be picked up as the next bin's seed, splitting a qubit that never needed splitting. Once no admissible expansion remains the bin is closed and the next is opened for the next available QPU. This repeats until all QPUs have been used or no unassigned nodes remain.

##### Phase 3: Residual assignment

If unassigned nodes remain after all bins have been instantiated, the algorithm places them by best fit, taking the next remaining node and assigning it at minimum incremental cost. A node may go to a bin only if doing so neither introduces a new qubit beyond that bin's remaining capacity nor creates a split the slot budget cannot cover. Among bins of equal incremental cost, one that already owns the node's qubit wins, since that placement is free where any other spends a slot.

Because the slot budget is maintained throughout, a node can only be left unplaced when the instance admits no assignment at all — that is, when `k × cap` is smaller than the number of distinct qubits in the workload. Rather than return a partial partition, which would silently under-report the cut cost, `compute_cut` raises `RuntimeError` in that case.

#### Devices of different sizes and network distances

`cap` is either one number shared by every device, or a list with one capacity per device. With unequal capacities, the number of available slots is their sum instead of `k × cap`, and the largest device is filled first.

By default all devices count as neighbours. If some are further apart than others, pass `dist`, a `k × k` matrix of distances such as the number of hops between devices:

```python
from hdh.models.circuit import Circuit
from hdh.passes.cut import compute_cut, partition_logical_qubit_size

circuit = Circuit()
for q in range(8):
    circuit.add_instruction("cx", [q, q + 1])
hdh = circuit.build_hdh()

# Three devices with 4, 3 and 2 qubits, connected in a line: 0 - 1 - 2
distances = [[0, 1, 2],
             [1, 0, 1],
             [2, 1, 0]]

partitions, cut_cost = compute_cut(hdh, k=3, cap=[4, 3, 2], dist=distances)
print(partition_logical_qubit_size(hdh, partitions))  # [4, 3, 2]
```

Cuts between distant devices then cost more. `compute_cut` tries several orders of filling the devices and keeps the partition with the lowest distance-weighted cost. The returned cost is still the plain number of cut hyperedges, so it can be compared with partitions made without `dist`.

`kahypar_cutter` also accepts one capacity per device, but not `dist`.

---

### Worked Example

The following walks through the greedy partitioner step by step on a small artificial computation, so you can see exactly how the three phases play out in practice.

> **Note on cost model:** This example uses a uniform cost of 1 for all hyperedge cuts, rather than the default weighted model (quantum = 10, classical = 1). This is just to keep the numbers easy to follow — the algorithm itself is identical regardless of the cost function supplied.

#### Inputs

The example uses a directed hypergraph representing the computational dependencies of a workload, distributed across a three-QPU network in a line topology. The QPUs have capacities of **1, 2, and 1 qubit** respectively. This is intentionally a tiny instance — the goal is clarity, not realism.

| ![Dependency hypergraph](img/bigalg/input1.svg) | ![Three-QPU network](img/bigalg/input2.svg) |
|:---:|:---:|
| Directed hypergraph of computational dependencies | Three-QPU line network with per-device capacities 1, 2, 1 |

---

#### Phase 1 — Filling QPU1 (capacity: 1 qubit)

![QPU1](img/bigalg/qpu1.svg)

**Seed:** The earliest unassigned node is selected as the seed: `q1t1`.

![Step 0](img/bigalg/qpu1s0.svg)

**Step 1:** The only node reachable from `q1t1` is `q1t3`. Adding it would not introduce a new qubit (it is still qubit 1), so capacity is respected. There are no other candidates, so `q1t3` is taken.

![Step 1](img/bigalg/qpu1s1.svg)

**Step 2:** Four nodes are now connected to the QPU1 bin: `q1t5`, `q2t3`, `q2t4`, and `q2t5`. Only `q1t5` is admissible — the others all belong to qubit 2, which would bring the bin over its 1-qubit capacity. Among candidates with equal incremental cost, nodes on the same qubit as the seed are preferred, so `q1t5` would be selected even if capacity were not a constraint. We take `q1t5`.

![Step 2](img/bigalg/qpu1s2v3.svg)

**Step 3:** The remaining frontier contains `q2t4` and `q2t5`. Neither can be assigned without introducing qubit 2 into a bin already at capacity. No admissible expansion remains — the QPU1 bin is closed.

![Step 3](img/bigalg/qpu1s3.svg)

---

#### Phase 2 — Filling QPU2 (capacity: 2 qubits)

![QPU2](img/bigalg/qpu2.svg)

**Seed:** The next earliest unassigned node is `q2t2`.

![Step 0](img/bigalg/qpu2s0.svg)

**Step 1:** Two nodes are reachable: `q1t3` (already assigned to QPU1) and `q3t3`. Since `q1t3` is unavailable, we take `q3t3`.

![Step 1](img/bigalg/qpu2s1v3.svg)

**Step 2:** Three candidates are now connected to the QPU2 bin: `q2t4`, `q3t1`, and `q4t4`. Adding `q4t4` would introduce a third qubit into a bin that can hold only two — it is excluded. Between `q2t4` and `q3t1`, adding `q3t1` incurs zero incremental communication cost (it is only connected to `q3t3`, which is already in this bin), so it is preferred. We take `q3t1`.

![Step 2](img/bigalg/qpu2s2.svg)

**Step 3:** The bin is now full (qubits 2 and 3). The only remaining viable candidate is `q2t4` — it belongs to qubit 2, which is already in the bin, so no new qubit is introduced. We take `q2t4`.

![Step 3](img/bigalg/qpu2s3v2.svg)

**Step 4:** Same reasoning — `q2t5` is the only viable candidate. We take it.

![Step 4](img/bigalg/qpu2s4v2.svg)

**Step 5:** The only node still connected to the QPU2 bin is `q3t3`, which is already assigned. No admissible expansion remains — the QPU2 bin is closed.

![Step 5](img/bigalg/qpu2s5v2.svg)

---

#### Phase 2 (continued) — Filling QPU3 (capacity: 1 qubit)

![QPU3](img/bigalg/qpu3.svg)

**Seed:** The next earliest unassigned node is `q4t3`.

![Step 0](img/bigalg/qpu3s0.svg)

**Step 1:** The only reachable node is `q4t5`, which belongs to qubit 4 — already in this bin. We take it.

![Step 1](img/bigalg/qpu3s1.svg)

**Step 2:** No further nodes are connected to the QPU3 bin. The bin is closed.

![Step 2](img/bigalg/qpu3s2.svg)

---

#### Phase 3 — Residual assignment

All nodes have been assigned by the end of Phase 2, so Phase 3 is skipped entirely.

The final partition assigns `{q1t1, q1t3, q1t5}` to QPU1, `{q2t2, q2t4, q2t5, q3t1, q3t3}` to QPU2, and `{q4t3, q4t5}` to QPU3 — each within the capacity of its device.

---

### METIS Telegate Partitioner

For an alternative partitioner, the library provides the `metis_telegate` function, which leverages the METIS algorithm (with a fallback to the Kernighan-Lin algorithm if METIS is not available) on a graph 
generated by interpreting workload qubits as nodes and operations as 
edges.

*Note: this method is not capable of representing operations implemented on more than 2 states, such as Toffoli gates & only interprets quantum correlations.*

#### Telegate Graph Construction

* **Graph transformation:** This method first converts the HDH into a "telegate" graph using the `telegate_hdh` function. In this representation:
    * **Nodes** are the qubits of the quantum circuit (labeled as `q{idx}`).
    * **Edges** represent quantum operations between qubits (i.e., their co-appearance in a quantum hyperedge).
    * **Edge weights** correspond to the multiplicity of interactions between two qubits.
* **Quantum operation filtering:** Only hyperedges marked as quantum operations (with `tau` attribute = "q") are considered when building the telegate graph.

#### Partitioning Process

* **METIS partitioning:** The telegate graph is partitioned using the [`metis`](https://pypi.org/project/metis/) package (a ctypes binding to the METIS C library — see the [installation notes](https://github.com/grageragarces/HDH#installation) for the system dependency it needs).
    * If METIS is unavailable, the algorithm automatically falls back to the Kernighan-Lin bisection algorithm from NetworkX.
    * METIS is run unconstrained (no target partition weights); capacity is enforced entirely by the overflow repair step below.
* **Overflow repair:** Since METIS does not guarantee perfectly balanced partitions, a greedy rebalancing algorithm (`_repair_overflow`) is used to adjust the partitions and ensure that no bin exceeds its qubit capacity.
    * The repair algorithm uses a heuristic gain function (`_best_move_for_node`) to choose which qubits to move between bins.
    * It prioritizes moving qubits that minimize the increase in cut edges.


#### Function Signature

```py
def metis_telegate(hdh: "HDH", partitions: int, capacities: int) -> Tuple[List[Set[str]], int, bool, str]
```

**Parameters:**

* `hdh`: The HDH graph to partition
* `partitions`: Number of partitions (k)
* `capacities`: Capacity per partition (in qubits)

**Returns:**

* A tuple of `(bins_qubits, cut_cost, respects_capacity, method)` where:
    * `bins_qubits` is a list of sets, each containing qubit IDs (as strings like `"q0"`, `"q1"`) in that partition
    * `cut_cost` is the number of edges crossing between partitions (unweighted)
    * `respects_capacity` is a boolean indicating whether all bins satisfy the capacity constraint
    * `method` is either `"metis"` or `"kl"` indicating which algorithm was used

### KaHyPar hypergraph partitioner 

`cut.py` also includes a KaHyPar-based partitioner, taken from the [KaHyPar library](https://kahypar.org).
Two versions are included (qubit and node based):

**`kahypar_cutter`**

* Vertices are *logical qubits*.
* Each HDH hyperedge contributes a hyperedge over the qubits that appear in it.
* KaHyPar then runs its multilevel hypergraph partitioning pipeline (coarsening → initial partition → refinement), configured by an INI file (e.g., `km1_kKaHyPar_sea20.ini`).
* With a single `cap`, capacity is expressed as a *balance constraint* via KaHyPar’s `epsilon` (derived from `cap` relative to the ideal target size `n/k`). With one capacity per device, each becomes the maximum weight of its block.
* This means the partitioner primarily “knows” about **balancing qubit counts**; it does not model HDH-specific capacity nuances (for example, time-expanded node effects), and any “capacity” notion lives inside the balance constraint.

**`kahypar_cutter_nodebalanced`:**

* Vertices are *HDH nodes* (time-expanded).
* Balance is therefore in **node count**, not in unique logical qubits.
* As a result, it can produce partitions that look well-balanced to KaHyPar but **do not respect logical-qubit capacity** (this is kind of not respected by the other version either, but this one is even more egregious as it doesn't know if a node would require a new active qubit in use).

---

### Overview of External & State-of-the-Art Partitioners

Beyond the four built-in partitioners in `cut.py`, `hdh.passes.external` integrates external hypergraph/DAG partitioners, DQC compilers, and classical circuit-cutting libraries under a single `ComparisonResult` schema so users can benchmark HDH directly against state-of-the-art alternatives.

> **Important distinction:** Only HDH's built-in cutters and the **HDH-native classical partitioners** below run directly on an `HDH` directed hypergraph across all computational models (Circuit, MBQC, QW, QCA, Hamilton). External DQC compilers and circuit-cutting libraries operate strictly on **translated quantum circuits** (often in separate isolated Python environments under `benchmarks/external/`) and raise `ValueError` on non-circuit HDHs. For full setup instructions and dependency requirements, see [External Cutters & SOTA Benchmarks](external_cutters.md).

#### 1. HDH-Native Classical Hypergraph, Graph, Acyclic DAG & Exact Backends

Every backend below operates directly on `HDH` (via `hdh.wire_of` or HDH's causal node DAG) and works across **all** HDH models:

* **Mt-KaHyPar** (`mtkahypar`, [GitHub](https://github.com/kahypar/mt-kahypar)) — Multithreaded multilevel hypergraph partitioner succeeding KaHyPar, supporting exact individual block weights (heterogeneous QPU capacities) and optional static mapping onto a target QPU network graph via `create_target_graph`. Reference: Schlag et al., *High-Quality Hypergraph Partitioning*, ACM JEA 27 (2023), [doi:10.1145/3529090](https://doi.org/10.1145/3529090).
* **PyMetis** (`pymetis`, [GitHub](https://github.com/inducer/pymetis)) — Maintained Python bindings bundling METIS directly (no external system `libmetis` required). Partitions HDH's weighted qubit interaction graph using recursive/k-way multilevel partitioning with optional heterogeneous target partition weights (`tpwgts`). Reference: Karypis & Kumar, *A Fast and High Quality Multilevel Scheme for Partitioning Irregular Graphs*, SIAM J. Sci. Comput. 20(1) (1998), [doi:10.1137/S1064827595287997](https://doi.org/10.1137/S1064827595287997).
* **KaMinPar** (`kaminpar`, [GitHub](https://github.com/KaHIP/KaMinPar)) — Parallel deep multilevel graph partitioner operating on HDH's weighted qubit interaction graph with exact per-block maximum weights. Reference: Gottesbüren et al., *Deep Multilevel Graph Partitioning*, ESA 2021, [arXiv:2105.02022](https://arxiv.org/abs/2105.02022).
* **KaHIP `KaFFPa`** (`kahip_kaffpa`, [GitHub](https://github.com/KaHIP/KaHIP), MIT) — Karlsruhe High Quality Partitioning multilevel graph partitioner (`STRONG` configuration) over HDH's weighted qubit interaction graph with uniform block balance. Reference: Sanders & Schulz, *Think Locally, Act Globally: Highly Balanced Graph Partitioning*, SEA 2013, [doi:10.1007/978-3-642-38527-8_16](https://doi.org/10.1007/978-3-642-38527-8_16).
* **SCOTCH `gmap`** (`scotch_gmap`, [Inria GitLab](https://gitlab.inria.fr/scotch/scotch), CeCILL-C isolated CLI) — Dual-recursive-bipartitioning static mapper that maps HDH's weighted qubit interaction graph natively onto **heterogeneous QPU capacities** (`cmpltw`) and arbitrary **pairwise QPU distance topologies** (`deco 0`), exported via `export_scotch_graph` and `export_scotch_arch`. Reference: Pellegrini, *SCOTCH and LIBSCOTCH 7.0 User's Guide*, Inria Bordeaux (2023); Pellegrini & Roman, *Scotch: A Software Package for Static Mapping by Dual Recursive Bipartitioning of Process and Architecture Graphs*, HPCN 1996, [doi:10.1007/3-540-61142-8_588](https://doi.org/10.1007/3-540-61142-8_588).
* **FREIGHT** (`freight_streaming`, [GitHub](https://github.com/KaHIP/FREIGHT), MIT isolated CLI) — Fast multi-pass streaming hypergraph partitioner optimizing connectivity (`km1`) over HDH's node-centric netlist (`export_freight_netl`) with uniform balance constraints. Reference: Faraj, Schlag, & Schulz, *FREIGHT: Fast Streaming Hypergraph Partitioning*, SEA 2023, [doi:10.4230/LIPIcs.SEA.2023.15](https://doi.org/10.4230/LIPIcs.SEA.2023.15).
* **Exact Static Qubit ILP** (`exact_ilp`, [SciPy / HiGHS](https://highs.dev/)) — License-free mixed-integer linear program (MILP) formulated directly over HDH's qubit-level hypergraph with exact hard per-QPU capacity constraints and symmetry breaking. Provides a proven optimal static-placement reference on small-to-medium workloads. Reference: Huangfu & Hall, *Parallelizing the dual revised simplex method*, Math. Prog. Comp. 10 (2018), [doi:10.1007/s12532-017-0130-5](https://doi.org/10.1007/s12532-017-0130-5).
* **dagP** (`dagp_acyclic`, [GitHub](https://github.com/GT-TDAlab/dagP), LGPL-3.0 isolated CLI) — Multilevel **acyclic DAG partitioner** (`rMLGP`) applied directly to HDH's causal node-level DAG (exported via `export_hdh_dag_dot`). Guarantees an acyclic quotient graph across partitions (preventing cyclic inter-QPU causal loops), while balancing DAG node counts rather than unique logical qubits — illustrating why HDH's logical-qubit capacity accounting is essential even for directed/acyclic partitioners. Reference: Herrmann, Özkaya, Uçar, Kaya, & Çatalyürek, *Multilevel Algorithms for Acyclic Partitioning of Directed Acyclic Graphs*, SIAM J. Sci. Comput. 41(4), A2117–A2145 (2019), [doi:10.1137/18M1176865](https://doi.org/10.1137/18M1176865).
* **mlDHGP** (`mldhgp_acyclic`, [GitHub `DHGP` branch](https://github.com/DanielSeemaier/kahypar/tree/DHGP), GPLv3 external CLI) — Multilevel **directed acyclic hypergraph partitioner** extending KaHyPar with multi-head/multi-tail directed hyperedges (exported natively from HDH via `export_hdh_dhgr`), `acyclic_topord` initial partitioning, and acyclic 2-way/k-way FM refinement. Like `dagP`, it balances node counts rather than unique logical qubits, and is invoked strictly as an external CLI outside MIT-licensed `hdh`. Reference: Popp, Schlag, Schulz, & Seemaier, *Multilevel Acyclic Hypergraph Partitioning*, ALENEX 2021, [arXiv:2002.02962](https://arxiv.org/abs/2002.02962).
* **hMETIS & PaToH** (`hmetis_cli`, `patoh_cli`, [UMN Karypis Lab](http://glaros.dtc.umn.edu/gkhome/metis/hmetis/overview)) — Optional subprocess wrappers around user-supplied non-commercial `shmetis`/`hmetis` (`HDH_HMETIS_BIN`) and `patoh` (`HDH_PATOH_BIN`) binaries using HDH's `.hgr` (`export_hgr`) and `.patoh` (`export_patoh`) exporters. Never bundled in `hdh`. References: Karypis et al., *Multilevel Hypergraph Partitioning: Application in VLSI Domain*, DAC 1997; Çatalyürek & Aykanat, *Hypergraph-Partitioning-Based Decomposition for Parallel Sparse-Matrix Vector Multiplication*, IEEE TPDS 10(7) (1999), [doi:10.1109/71.780863](https://doi.org/10.1109/71.780863).

#### 2. External Entanglement-Based DQC Compilers (Circuit-Only)

These frameworks minimize physical e-bits / remote gates across networked QPUs on a translated circuit (not on HDH):

* **DISQCO** (`disqco_mlfm`, `disqco_fgp_roee`, [GitHub](https://github.com/felix-burt/disqco), isolated `qiskit==1.2.4` env) — Constructs a temporally extended circuit hypergraph grouping consecutive shared-control gates, then optimizes qubit and gate teleportations via multilevel Fiduccia–Mattheyses refinement (`MLFM`) over heterogeneous QPU networks, alongside an implementation of Baker et al.'s `FGP-rOEE`. Reference: Burt, Chen, & Leung, *A multilevel framework for partitioning quantum circuits*, Quantum 10, 1984 (2026), [doi:10.22331/q-2026-01-22-1984](https://doi.org/10.22331/q-2026-01-22-1984); Baker et al., *Time-Sliced Quantum Circuit Partitioning for Modular Architectures*, ACM MICRO 2020.
* **AutoComm** (`autocomm_pymetis`, `autocomm_sequential`, [GitHub](https://github.com/anbangw/AutoComm), isolated env) — Communication-aggregation compiler pass that detects burst communication patterns on top of a given static qubit-to-QPU mapping and automatically selects between Cat-entangler (`Cat-comm`) and teleportation (`TP-comm`) protocols (assuming 2 auxiliary communication qubits per QPU). In HDH's harness it is paired explicitly with both a PyMetis initial placement and a sequential block placement. Reference: Wu et al., *AutoComm: A Framework for Enabling Efficient Communication in Distributed Quantum Programs*, MICRO 2022, [doi:10.1109/MICRO56248.2022.00074](https://doi.org/10.1109/MICRO56248.2022.00074).
* **Quantinuum `pytket-dqc`** (`pytket_dqc_annealing`, [GitHub](https://github.com/Quantinuum/pytket-dqc), isolated `pytket` + Graphviz env) — Rebases the circuit via `DQCPass` and embeds/partitions it across a heterogeneous `NISQNetwork` to minimize entanglement-assisted LOCC e-bits (`PartitioningAnnealing`, `PartitioningHeterogeneous`, `CoverEmbeddingSteiner`). Reference: Andrés-Martínez & Heunen, *Automated distribution of quantum circuits via hypergraph partitioning*, Phys. Rev. A 100, 032308 (2019), [doi:10.1103/PhysRevA.100.032308](https://doi.org/10.1103/PhysRevA.100.032308); Andrés-Martínez, Ghosh, & Heunen, *Distributing circuits over heterogeneous, modular quantum computing network architectures*, [arXiv:2305.14148](https://arxiv.org/abs/2305.14148) (2023).
* **memQ DQC (`memq-dqc`)** (`memq_dqc_hypergraph`, `memq_dqc_interaction`, `memq_dqc_interaction_static`, [GitHub](https://github.com/memQGit/dqc), isolated `qiskit>=2.3` env) — Modular, topology-aware DQC compiler supporting swappable hypergraph and windowed/static interaction partitioners followed by inter-QPU routing and distributed OpenQASM 3 extraction. Reference: *A Modular, Topology-Aware Software Stack for Entanglement-Based Distributed Quantum Computing*, [arXiv:2609.15728](https://arxiv.org/abs/2609.15728) (2026).
* **Qevedo Multicore (`HQA` & `FGP-rOEE`)** (`qevedo_hqa`, `qevedo_fgp_roee`, [GitHub](https://github.com/qevedo/qcc)) — Rust-backed Python compiler implementing temporal slice-by-slice **Hungarian Qubit Assignment (HQA)** via Kuhn–Munkres bipartite matching with two-qubit lookahead weights, as well as `FGP-rOEE`, over uniform-capacity multicore topologies. Reference: Escofet, Ovide, Almudever, Alarcón, & Abadal, *Hungarian Qubit Assignment for Optimized Mapping of Quantum Circuits on Multi-Core Architectures*, IEEE Computer Architecture Letters 22(2), 161–164 (2023), [doi:10.1109/LCA.2023.3318857](https://doi.org/10.1109/LCA.2023.3318857).
* **MSRG Q-DICE** (`qdice_pymetis`, [GitHub](https://github.com/MSRG/Q-DICE), isolated env) — Stitches heterogeneous QPU backends via designated inter-QPU nonlocal port links (`stitch_qpus`) and runs constrained boundary-aware layout search and SWAP routing (`distributed_aware_mapping`) on top of an initial qubit-to-QPU partition (`PyMetis`), reporting the resulting physical nonlocal two-qubit gate traversals (including routed SWAPs across links) and compiled circuit depth. Reference: Silver, Vernec, & Jacobsen, *Q-DICE: Quantum Distributed Interconnect Compiler and Emulator*, [arXiv:2606.11340](https://arxiv.org/abs/2606.11340) (2026).

#### 3. External Classical Circuit-Cutting Libraries (Circuit-Only, Separate $\Gamma^2$ Metric)

Rather than spending physical e-bits, these libraries decompose cross-partition gates or wires via quasiprobability sampling with classical overhead $\Gamma^2$ (evaluated strictly on a separate axis from e-bits):

* **Qiskit Addon Cutting** (`qiskit_addon_cutting`, [GitHub](https://github.com/Qiskit/qiskit-addon-cutting)) — IBM's official wire- and gate-cutting toolkit with automated cut finding (`find_cuts`) and quasiprobability reconstruction. Reference: Piveteau & Sutter, *Circuit knitting with classical communication*, IEEE Trans. Inf. Theory 70(4), 2734–2745 (2024), [doi:10.1109/TIT.2023.3310797](https://doi.org/10.1109/TIT.2023.3310797).
* **FiQCI QCut** (`qcut_fiqci`, [GitHub](https://github.com/FiQCI/QCut)) — CSC Finland's Qiskit-based gate-cutting and resetless wire-cutting toolkit supporting heterogeneous per-fragment qubit budgets (`finder_max_qubits`).
* **Qdislib** (`qdislib`, [GitHub](https://github.com/bsc-wdc/qdislib)) — Barcelona Supercomputing Center's HPC distributed circuit-cutting library (`find_cut`) supporting Qiskit, PennyLane, Qibo, and CUDA-Q with optional PyCOMPSs execution. Reference: Tejedor et al., *Orchestrating Quantum-HPC Workflows with Distributed Quantum Circuit Cutting*, SC'25 Workshops (2025), [doi:10.1145/3731599.3767547](https://doi.org/10.1145/3731599.3767547).
* **PennyLane `qml.qcut`** (`pennylane_qcut`, [Docs](https://docs.pennylane.ai/en/stable/code/qml_qcut.html)) — Automatic graph-based wire-cut placement (`find_and_place_cuts`) reusing HDH's existing `pennylane` optional extra. Reference: Bergholm et al., *PennyLane: Automatic differentiation of hybrid quantum-classical computations*, [arXiv:1811.04968](https://arxiv.org/abs/1811.04968).

---

### Burst Communication Aggregation & Commuting-Block König Pair Sharing

By default, `cost(hdh, partitions)` charges **1 e-bit per cut quantum hyperedge** (standard 1-to-1 telegate/teledata with zero auxiliary communication qubits). HDH provides two complementary HDH-native, model-agnostic communication-compression passes in `hdh.passes.comm_schedule` (re-exported from `hdh.passes`):

1. **Bounded-buffer Cat-comm / TP-comm burst aggregation (`aggregate_comm_bursts`):** Operates directly on HDH's per-wire causal DAG with an explicit communication-qubit budget (`comm_qubits_per_qpu=2`, matching AutoComm's hardware assumption):
   * **Cat-comm bursts (1 e-bit for $m \ge 2$ cut hyperedges):** Groups remote two-qubit hyperedges sharing a wire $w$ on QPU $p_s$ targeting QPU $p_t$ along the same Pauli axis ($Z$ for `cx`-control, `cz`, `crz`, `cp`, or MBQC `e` entanglement edges; $X$ for `cx`-target) whenever intervening operations on $w$ commute with that axis.
   * **TP-comm bursts (2 e-bits for $m \ge 3$ cut hyperedges):** Teleports wire $w$ to an auxiliary communication qubit on $p_t$ (1 e-bit), runs the contiguous burst of remote gates and arbitrary intervening single-qubit gates on $w$ locally on $p_t$, and teleports $w$ back to $p_s$ (1 e-bit) whenever $w$ has no intervening multi-qubit gates outside $p_t$.
   * Exposed in `hdh.passes.external` as `hdh_compute_cut_agg` and `hdh_kahypar_agg`.

2. **Phase-Gadget Fusion + Commuting-Block Hypergraph (`extract_commuting_hypergraph`) + Exact König MVC Pair Sharing (`aggregate_koenig_pairs`):** Models the same Cat-entangler embedding protocol used by `pytket-dqc` and `DISQCO` (where commuting Cat-copies execute sequentially on reusable communication qubits and disentangle cleanly back to $|0\rangle$), directly on `HDH`:
   * **`extract_fused_hdh_ops(hdh)`:** Fuses causally adjacent `CX(u, v) — Z_1Q(v)+ — CX(u, v)` phase gadgets into symmetric $Z \otimes Z$-diagonal `rzz` operations whenever wire `u` only undergoes $Z$-commuting operations in between, preserving exact unitary equivalence while exposing two-sided $Z$-commutativity.
   * **`extract_commuting_hypergraph(hdh)`:** Groups each maximal commuting $Z$-axis or $X$-axis fan $\{w\} \cup \text{partners}(w)$ into a single multi-pin hyperedge so KaHyPar's `km1` connectivity objective directly minimizes Cat-entangler e-bits (and under loose capacity slack, selects the fewest largest-capacity QPUs needed to hold all $n$ qubits).
   * **`aggregate_koenig_pairs(hdh, partitions)`:** Calls `hdh.converters._pair_sharing.choose_options` (exact König bipartite minimum vertex cover over every QPU pair) to select the minimum set of shared Bell-pair Cat-copies covering all remote two-qubit gates, while preserving teledata cuts and non-shareable multi-qubit cuts at 1 e-bit each.
   * Exposed in `hdh.passes.external` as `hdh_commhg_kahypar` (`HDH CommHG-KaHyPar + König`) and `hdh_compute_cut_koenig` (`HDH compute_cut + König`, pure Python with zero external dependencies). Both work across all HDH models (`Circuit`, `MBQC`, `QW`, `QCA`, `HamiltonModel`) and are verified to exact Qiskit `Statevector` fidelity `1.000000000000` in `tests/test_comm_schedule.py`.

---

### Comparison: Internal HDH Cutters vs. External Libraries

To avoid drawing conclusions from a single circuit, `benchmarks/external_vs_internal_comparison.py --suite` evaluates all 28 active entanglement-based cutters across **8 diverse real workloads** from **MQT Bench** ([Quetschlich, Burgholzer, & Wille, Quantum 2023](https://doi.org/10.22331/q-2023-07-20-1062)): `cdkm_ripple_carry_adder` ($n=16$), `vbe_ripple_carry_adder` ($n=16$), `wstate` ($n=16$) under heterogeneous capacities `[5, 4, 4, 3]`, and `qft`, `qpeexact`, `ae`, `vqe_real_amp`, `qaoa` ($n=12$) under `[4, 3, 3, 2]`. Backends using 2 auxiliary communication qubits per QPU are explicitly tagged `(+2c)` so protocol assumptions remain strictly apples-to-apples.

![Apples-to-apples 8-circuit MQT Bench entanglement suite](img/external_vs_internal_mqtbench_suite.svg)

| Cutter | Runs on HDH | Protocol / Comm Model | 8-Circuit Mean E-bits | Heterogeneous Feasibility | Mean Runtime |
|---|---|---|---|---|---|
| **HDH `CommHG-KaHyPar + König` (`hdh_commhg_kahypar`)** | **Yes** | **Cat-embedding (König)** | **14.88** | **8/8 (ovf=0)** | **6.1 ms** |
| **HDH `compute_cut + König` (`hdh_compute_cut_koenig`)** | **Yes** | **Cat-embedding (König)** | **19.12** | **8/8 (ovf=0)** | **7.1 ms** |
| **HDH `kahypar_cutter` + Cat/TP-agg (`hdh_kahypar_agg`)** | **Yes** | `+2c` | **24.25** | **8/8 (ovf=0)** | **7.0 ms** |
| Quantinuum `pytket-dqc` (Annealing) | No (circuit) | Cat-embedding | 25.38 | 8/8 (ovf=0) | 861 ms |
| DISQCO `MLFM` (temporal hypergraph) | No (circuit) | Temporal Cat/TP | 25.62 | 8/8 (ovf=0) | 1365 ms |
| **HDH `compute_cut` + Cat/TP-agg (`hdh_compute_cut_agg`)** | **Yes** | `+2c` | **26.62** | **8/8 (ovf=0)** | **8.8 ms** |
| AutoComm (`sequential` init) | No (circuit) | `+2c` | 47.50 | 8/8 (ovf=0) | 2.0 ms |
| **Exact ILP (HiGHS, static qubit)** | **Yes** | `0c` (1-to-1) | **60.75** (static opt.) | **8/8 (ovf=0)** | 1600 ms |
| **HDH `kahypar_cutter` / Mt-KaHyPar** | **Yes** | `0c` (1-to-1) | **61.25** | **8/8 (ovf=0)** | **4.5 ms** |
| **KaMinPar / SCOTCH `gmap`** | **Yes** | `0c` (1-to-1) | **61.62–62.50** | **8/8 (ovf=0)** | **1.9–10.0 ms** |
| **HDH `compute_cut` (greedy)** | **Yes** | `0c` (1-to-1) | **66.75** | **8/8 (ovf=0)** | **5.8 ms** |
| AutoComm (`PyMetis` init) | No (circuit) | `+2c` | 32.50 | **3/8** (5/8 overflow) | 1.4 ms |
| MSRG `Q-DICE` (`PyMetis` + routing) | No (circuit) | Routed links | 32.67 | **3/8** (5/8 err) | 34.7 ms |
| DISQCO `FGP-rOEE` | No (circuit) | Teledata | 50.40 | **5/8** (3/8 err) | 7.3 ms |
| Qevedo / memQ DQC / `dagP` / `mlDHGP` / KaHIP / FREIGHT | Mixed | — | 13.1–115.0 | **0/8** (uniform/node-bal.) | 1.3–528 ms |

**Key suite-wide takeaways:**

* **HDH leads across every circuit family:** Pairing HDH's commuting-block hypergraph with phase-gadget fusion and exact König MVC (`hdh_commhg_kahypar`) achieves **14.9 mean e-bits** with **8/8 heterogeneous feasibility** in **6.1 ms** — **41% fewer e-bits and 141× faster than `pytket-dqc`** (`25.4`, `861 ms`), and **42% fewer e-bits and 224× faster than `DISQCO MLFM`** (`25.6`, `1365 ms`), while running natively on `HDH`. Even pure-Python `hdh_compute_cut_koenig` (`19.1 e-bits`, `7.1 ms`, zero external dependencies) beats both `pytket-dqc` and `DISQCO MLFM` by 25%.
* **Strict apples-to-apples protocol transparency:** Under the strict bounded `+2c` hold-interval hardware model, both `hdh_kahypar_agg` (`24.25`) and `hdh_compute_cut_agg` (`26.62`) outperform `AutoComm (PyMetis)` (`32.50`, infeasible on 5/8 heterogeneous workloads) and `AutoComm (sequential)` (`47.50`). Under the zero-ancilla (`0c`, 1-to-1) static regime, `hdh_kahypar` averages `61.25` e-bits (`4.5 ms`) — within 0.8% of the proven `exact_ilp` static optimum (`60.75`, `1600 ms`).
* **Verified physical equivalence:** `tests/test_comm_schedule.py` and `tests/test_external_cutters.py` compile real MQT Bench circuits (`cdkm_ripple_carry_adder`, `vbe_ripple_carry_adder`, `wstate`, `vqe_real_amp`, `qaoa`, `qft`) using both `aggregate_koenig_pairs` and `aggregate_comm_bursts` into explicit physical distributed Qiskit circuits and verify exact e-bit counts and exact `Statevector` fidelity `1.000000000000`.
* **Classical circuit-cutting libraries (separate $\Gamma^2$ metric):** On deep arithmetic workloads such as `cdkm_ripple_carry_adder` ($n=16$, depth 170), all four classical circuit cutters (`PennyLane qcut`, `FiQCI QCut`, `Qdislib`, `Qiskit Addon Cutting`) incur quasiprobability sampling overhead $\Gamma^2 \in [2.81 \times 10^{14}, 3.09 \times 10^{31}]$.

To regenerate the 8-circuit suite figure or run a single-circuit breakdown (including classical circuit cutting $\Gamma^2$):

```bash
python -m benchmarks.external_vs_internal_comparison --suite
python -m benchmarks.external_vs_internal_comparison --circuit cdkm_ripple_carry_adder --n-qubits 16 --caps 5,4,4,3
```

#### Scaling Study: Larger Qubit Counts ($n = 20\text{--}100$) & Capacity Regimes ($k = 4, 6, 8$ QPUs)

To stress-test runtime scaling, solver timeouts, and capacity-regime sensitivity beyond $n = 16$, `benchmarks/mqtbench_scaling_suite.py` evaluates 15 representative internal and external cutters across **6 MQT Bench families** (`cdkm_ripple_carry_adder`, `vbe_ripple_carry_adder`, `wstate`, `vqe_real_amp`, `qaoa`, `qft`) from **$n = 20$ to $n = 100$ qubits** (up to 14,904 gates / 63,684 HDH nodes, 45 s per-cutter timeout, 15 s for `exact_ilp`, peak RSS 630 MB), and across **5 hardware capacity regimes at $n \approx 40$** (`tight_homog_k4`, `tight_hetero_k4`, `loose_hetero_k4` with +25% slack, `tight_hetero_k6`, and `tight_hetero_k8`):

![Scaled MQT Bench comparison across n=20-100 and 5 capacity regimes](img/external_vs_internal_mqtbench_scaling.svg)

![Per-circuit-family entanglement scaling across n=20-100](img/external_vs_internal_mqtbench_scaling_per_family.svg)

| Cutter | $n\approx 20$ e-bits (feas, ms) | $n\approx 40$ e-bits (feas, ms) | $n\approx 75$ e-bits (feas, ms) | $n\approx 100$ e-bits (feas, ms) | $n\approx 40$, $k=4$ loose (+25%) | $n\approx 40$, $k=8$ tight hetero |
|---|---|---|---|---|---|---|
| **HDH `CommHG-KaHyPar + König`** | **16.7 (6/6, 9 ms)** | **28.7 (6/6, 26 ms)** | **46.3 (6/6, 75 ms)** | **57.3 (6/6, 145 ms)** | **20.2 (6/6)** | **60.0 (6/6)** |
| **HDH `compute_cut + König`** | **22.5 (6/6, 18 ms)** | **32.5 (6/6, 57 ms)** | **51.8 (6/6, 146 ms)** | **64.2 (6/6, 271 ms)** | **23.0 (6/6)** | **75.0 (6/6)** |
| **HDH `kahypar_cutter` + agg (`+2c`)** | 46.5 (6/6, 15 ms) | 163.5 (6/6, 78 ms) | 572.3 (6/6, 309 ms) | 995.8 (6/6, 907 ms) | 159.2 (6/6) | 218.0 (6/6) |
| **HDH `compute_cut` + agg (`+2c`)** | 42.8 (6/6, 21 ms) | 157.0 (6/6, 119 ms) | 562.0 (6/6, 559 ms) | 1035.8 (6/6, 1.28 s) | 152.5 (6/6) | 181.3 (6/6) |
| **HDH `kahypar_cutter` (`0c`)** | 100.7 (6/6, 7 ms) | 307.0 (6/6, 24 ms) | 797.0 (6/6, 71 ms) | 1294.5 (6/6, 132 ms) | 291.2 (6/6) | 400.2 (6/6) |
| **SCOTCH `gmap` (`0c`)** | 101.2 (6/6, 14 ms) | 312.5 (6/6, 13 ms) | 806.7 (6/6, 16 ms) | 1305.0 (6/6, 17 ms) | 297.2 (6/6) | 402.5 (6/6) |
| Exact ILP (`HiGHS`, `0c`) | 101.2 (6/6, 5.6 s) | 334.7 (6/6, 8.8 s) | 1002.8 (6/6, 12.1 s) | 1658.5 (6/6, 11.4 s) | 318.2 (6/6) | 434.0 (6/6) |
| AutoComm (`seq`, `+2c`) | 66.5 (6/6, 3 ms) | 178.2 (6/6, 16 ms) | 479.5 (6/6, 86 ms) | 773.2 (6/6, 224 ms) | 159.5 (6/6) | 216.2 (6/6) |
| DISQCO `MLFM` | 31.7 (6/6, 2.8 s) | timeout (**4/6**, 28.2 s) | timeout (**1/6**, 39.4 s) | timeout (**1/6**, 43.0 s) | 24.0 (6/6, 8.1 s) | timeout (**2/6**, 36.8 s) |
| DISQCO `FGP-rOEE` | 87.2 (**5/6**, 7.5 s) | 199.0 (6/6, 121 ms) | 411.5 (6/6, 705 ms) | 620.0 (6/6, 1.8 s) | 173.8 (6/6) | 398.7 (6/6) |
| Quantinuum `pytket-dqc` | 34.3 (6/6, 0.9 s) | 69.7 (6/6, 1.2 s) | 322.5 (6/6, 2.6 s) | timeout (**5/6**, 9.3 s) | 79.7 (6/6) | 160.7 (6/6, 2.7 s) |

**Key scaling findings ($n = 20 \to 100$):**

* **HDH `CommHG-KaHyPar + König` dominates every qubit scale and every capacity regime:** It maintains **6/6 feasibility** across all scales from $n = 20$ to $n = 100$ and all 5 hardware regimes ($k = 4, 6, 8$), reducing mean e-bits from `322.5` (`pytket-dqc`) to **`46.3` at $n \approx 75$** (**7.0× fewer e-bits, 35× faster**), reaching **`57.3` e-bits in `145 ms` at $n \approx 100$** where `pytket-dqc` and `DISQCO MLFM` time out and `AutoComm (seq)` requires `773.2` e-bits (**13.5× higher**), and beating `DISQCO MLFM` even on its strongest `+25%` loose-slack regime (**`20.2` vs. `24.0` e-bits, >250× faster**).
* **Pure-Python HDH beats external DQC compilers too:** `hdh_compute_cut_koenig` (zero external dependencies) finishes all 60 workloads in `18–271 ms` with **6/6 feasibility** everywhere (`32.5` vs `69.7` at $n \approx 40$; `51.8` vs `322.5` at $n \approx 75$; `23.0` vs `24.0` on `loose_hetero_k4`; `75.0` vs `160.7` at $k = 8$).
* **Structured circuits stay $O(1)$ e-bits in HDH out to $n = 100$:** Across `CDKM adder` (`13` / `8` e-bits at $n=100$), `VBE adder` (`4` / `9` e-bits), `W-state` (`6` e-bits), and `VQE RealAmplitudes` (`9` e-bits), HDH maintains flat $O(1)$ entanglement cost while `pytket-dqc` and `AutoComm (seq)` grow linearly (`44–590` e-bits). On dense all-to-all `QAOA` (14,904 gates) and `QFT`, phase-gadget fusion and König pair sharing collapse `QAOA` at $n = 100$ from `5,342` (`+2c` strict buffer) / `3,432` (`AutoComm`) down to **`254` e-bits** and `QFT` down to **`58` e-bits**.
* **Clear external solver scaling walls:** Even with a 45 s timeout, `DISQCO MLFM` times out on 2/6 tight-capacity workloads at $n = 40$ and 5/6 by $n = 75\text{--}100$, `pytket-dqc` hits the 45 s timeout on 100-qubit `QAOA`, `AutoComm (PyMetis)` fails tight heterogeneous capacities on almost every circuit for $n \ge 40$, and `Exact ILP` degrades to `1658.5` mean e-bits at $n = 100$ (`11.4 s`) vs. `HDH KaHyPar (0c)`'s `1294.5` in `132 ms`.

```bash
python -m benchmarks.mqtbench_scaling_suite --sizes 20,30,40,50,75,100 --regime-n 40 --timeout 45
```

---

## Cut Cost Evaluation

The quality of a partition is determined by the number of cut hyperedges, that is, the number of hyperedges that span across multiple QPUs (bins). The library provides the following functions to evaluate this cost given a partitioning:

### `cost` and `weighted_cost`

`cost(hdh, partitions)` calculates the cost of a partition on an HDH graph. This function:

* Iterates through all hyperedges in the HDH
* Counts a hyperedge as "cut" if its pins (nodes) are distributed across 2 or more bins (nodes in no bin are ignored)
* Returns the cut counts separately, as `(quantum_cuts, classical_cuts)`

The number of Bell pairs a distributed circuit really uses can differ. It is higher for a swap, which takes two pairs, and lower when [gates share Bell pairs](models.md#sharing-bell-pairs-between-gates). `to_distributed_qiskit(...).ebits` gives the exact number.

`weighted_cost` combines that pair into a single number: quantum hyperedges count as 10 and classical hyperedges count as 1 (you can modify these values in the source code, but if you would like this to be adjustable please feel free to open an issue).

### `_cut_edges_unweighted`

Counts the number of edges that cross between different bins in a standard graph (used for evaluating telegate graph partitions). This function:

* Takes a NetworkX graph and a partition assignment
* Counts edges where the two endpoints are in different bins
* Returns an unweighted count (each cut edge counts as 1)

**Use case:** This is specifically used by `metis_telegate` to evaluate the quality of qubit-graph partitions.

---

## Temporal Communication Schedule & Traffic Metrics

Scalar cut counts measure *how many* cross-partition operations occur, but not *when* they happen, how many can execute concurrently, or whether the inter-device traffic pattern repeats across timesteps. The `hdh.passes.comm_schedule` module (re-exported from `hdh.passes`) extracts the temporal inter-partition communication schedule and summarizes its network-level demand profile:

* **`communication_layers(hdh, partitions, *, quantum_only=True)`**: maps each timestep to the sorted list of cross-partition pairs `(u, v)` (`u < v`) induced by cut hyperedges (assigning each cut hyperedge to the maximum timestep of its incident nodes, matching `parallelism()`). Cut hyperedges touching $k > 2$ partitions are decomposed into a star of $k - 1$ pairs anchored at the lowest-index touched partition. Accepts both **node-level partitions** (from `compute_cut` / `kahypar_cutter`) and **wire-level bins** (from `metis_telegate`).
* **`pack_matching_rounds(pairs)`**: greedily edge-colors a timestep's cross-partition pairs into vertex-disjoint matching rounds (`list[tuple[tuple[int, int], ...]]`), where every pair in a round involves distinct endpoint partitions and can execute concurrently without endpoint contention.
* **`communication_metrics(hdh, partitions, *, quantum_only=True, round_capacity=None)`**: returns a dictionary summarizing:
  * `total_cut_pairs` — total pairwise cross-partition demands across all timesteps,
  * `active_layers` — number of timesteps with at least one cut hyperedge,
  * `matching_rounds` — total vertex-disjoint matching rounds (communication depth),
  * `max_concurrent_pairs` / `avg_concurrent_pairs` — peak and average concurrent inter-partition pairs per round,
  * `unique_matchings` / `matching_reuse_ratio` — how many distinct matching patterns appear and how often they repeat (`0.0` when every round is unique, approaching `1.0` for static/repeating traffic),
  * `pair_demand` — total demand count per `(u, v)` partition pair,
  * `rounds_at_capacity` *(when `round_capacity` is given)* — total resource rounds required if each network/switch round serves at most `round_capacity` simultaneous pairs.

### Example

```python
from hdh.models.circuit import Circuit
from hdh.passes import (
    communication_layers,
    communication_metrics,
    compute_cut,
    pack_matching_rounds,
)
from hdh.passes.cut import metis_telegate

c = Circuit()
# Layer 1: three disjoint two-qubit gates
c.add_instruction("cx", [0, 1])
c.add_instruction("cx", [2, 3])
c.add_instruction("cx", [4, 5])
# Layer 2: shifted disjoint layer
c.add_instruction("cx", [1, 2])
c.add_instruction("cx", [3, 4])
c.add_instruction("cx", [5, 0])

hdh = c.build_hdh()

# Works with node-level partitions (compute_cut / kahypar_cutter)
partitions, _ = compute_cut(hdh, 3, 2)
layers = communication_layers(hdh, partitions)
for t, pairs in layers.items():
    print(f"t={t}: {pack_matching_rounds(pairs)}")

# Or wire-level bins (metis_telegate), with optional per-round capacity bound
wire_bins, _, _, _ = metis_telegate(hdh, 3, 2)
metrics = communication_metrics(hdh, wire_bins, round_capacity=2)
print(
    metrics["matching_rounds"],
    metrics["max_concurrent_pairs"],
    metrics["unique_matchings"],
    metrics["rounds_at_capacity"],
)
```

---

## Hybrid Entanglement + Circuit-Cutting Partitioning

Standard HDH partitioners (`compute_cut`, `kahypar_cutter`, `metis_telegate`) treat every cross-partition quantum hyperedge as physical quantum communication (`EdgeRole.TELEGATE` / `EdgeRole.TELEDATA` Bell pairs). On real modular hardware, that creates a sharp trade-off:

* **Pure entanglement** avoids extra measurement shots ($\Gamma^2 = 1$), but every remote operation consumes a noisy, slow photonic Bell pair.
* **Pure circuit cutting (gate/wire knitting)** uses zero Bell pairs, but simulating non-local gates purely via local operations and classical post-processing incurs an **exponential sampling overhead** ($\Gamma^2$) in the number of strong cuts.

The hybrid partitioning utilities in `hdh/passes/hybrid_cut.py` (re-exported in `hdh.passes.cut` and `hdh.passes`) let you combine both in one pass. Given a partition across QPUs, the algorithm profiles every cross-partition quantum hyperedge by its Bell-pair cost $e_b$ and its exact cutting overhead, then solves a fast `O(R * E_tot)` **0-1 Knapsack dynamic program** to build the exact Pareto frontier of `(ebits_saved, Gamma^2)`:

* **Strong cross-QPU links** stay on physical Bell pairs (`EdgeRole.TELEGATE` for multi-qubit gates, `EdgeRole.TELEDATA` for split wires, `Realisation.ACTUAL`).
* **Weak cross-QPU links** are converted to classical quasiprobability cuts (`NodeType.CLASSICAL`, `Realisation.PREDICTED`), saving noisy Bell pairs for only a modest shot-count increase.
* Live `hdh.passes.cut.cost(res.hdh, res.partitions)` and `hdh.passes.communication_metrics(res.hdh, res.partitions)` automatically reflect only the remaining physical Bell pairs.

Two cutting modes are supported:

* `cutting_mode="joint_locc"` *(default)*: uses exact per-QPU-pair joint classical-communication cutting (Schmitt–Piveteau–Sutter), where $k$ parallel `CX`/`CZ` cuts across a pair cost $\Gamma^2 = (2^{k+1}-1)^2$ instead of $3^{2k}$.
* `cutting_mode="lo"`: uses independent strictly local cutting with no inter-QPU classical communication during circuit execution.

---

### Worked Example

Consider a small 4-qubit circuit split across two 2-qubit QPUs — `QPU 0 = {q0, q1}` and `QPU 1 = {q2, q3}` — with two local `cx` gates and **three** cross-QPU gates of increasing strength:

1. `rzz(0.05)` between `q1` and `q2` *(very weak coupling)*
2. `rzz(0.15)` between `q0` and `q2` *(weak coupling)*
3. `cx` between `q1` and `q3` *(maximally entangling)*

Each cross-QPU gate costs `1` Bell pair (`total_ebits = 3`). Solving the exact 0-1 Knapsack over all `0..3` saved Bell pairs yields the Pareto frontier:

| Bell pairs saved | Remaining Bell pairs | Gates cut | `LO` overhead ($\Gamma^2$) | `Joint-LOCC` overhead ($\Gamma^2$) |
|---:|---:|---|---:|---:|
| `0` | `3` | *(none — pure entanglement)* | `1.000` | `1.000` |
| `1` | `2` | `rzz(0.05)` | `1.210` | `1.210` |
| `2` | `1` | `rzz(0.05)`, `rzz(0.15)` | `2.041` | `1.999` |
| `3` | `0` | `rzz(0.05)`, `rzz(0.15)`, `cx` | `18.371` | `14.650` |

From this single exact frontier, the cutter adapts cleanly to your hardware regime:

* **Shot-budget mode (`max_gamma_sq=10.0`):** cuts the two weak rotations and keeps the heavy `cx` entangled — cutting Bell pairs from **`3 -> 1`** (`-66.7%`) for only **`Gamma^2 = 1.999`**.
* **Noisy-link RMSE mode (`bell_fidelity=0.96`, `n_shots=100_000`):** physical Bell-pair error outweighs shot variance, so the selector cuts all 3 (`0` Bell pairs, `Gamma^2 = 14.650`).
* **Ultra-clean links (`bell_fidelity=0.999`, `n_shots=10_000`):** shot variance outweighs link noise, so the selector keeps all 3 gates entangled (`3` Bell pairs, `Gamma^2 = 1.000`).

---

### Model Compatibility & Explicit Checks

Computing exact quasiprobability overhead requires knowing the unitary gate or Hamiltonian coupling on each cross-partition hyperedge. Whenever hybrid cutting is requested, HDH runs `is_hybrid_cut_compatible(model_or_hdh)` upfront and raises a clear `ValueError` if the model is not supported:

| HDH Model | Compatible? | Overhead Scaling | Supported Operations & Notes |
|---|---|---|---|
| **`HamiltonModel`** | Yes (`"hamilton"`) | **$m$-independent $\Gamma^2$** | Cuts symbolic Pauli / Cat-burst blocks *above Trotterization*, so $\Gamma^2$ stays bounded uniformly for all Trotter depths $m \ge 0$. Supports `base_cutter="hamilton"`. |
| **`Circuit`** *(and `from_qiskit`)* | Yes (`"circuit"`) | Gate & wire level | Supports 2-qubit Cliffords (`cx`, `cz`, `cy`, `ch`, `ecr`), quarter-turn controlled gates (`cs`, `csdg`, `csx`, `csxdg`), 2-ebit gates (`swap`, `iswap`, `dcx`), parameterized rotations (`rzz`, `rxx`, `ryy`, `rzx`, `crz`, `crx`, `cry`, `cp` via `hdh.gate_params`), 3-qubit multi-QPU gates (`ccz`, `ccx`/Toffoli, `cswap`/Fredkin), single-qubit/reset ops, and wire splits. Rejects $>3$-qubit or opaque gates without explicit cutting metadata, and multi-qubit gates that depend on a measurement. |
| **`MBQC`** *(and `from_graphix`)* | Yes (`"mbqc"`) | `E`-edge & wire level | Cuts cross-QPU `E` (`CZ`) entangling edges ($\gamma_{\mathrm{LO}}=3$, $\gamma_{\mathrm{Joint\text{-}LOCC}} = 2^{k+1}-1$ per QPU pair), including measurement-dependent patterns and `from_graphix` HDHs (preserving `graphix` edge metadata). |
| **`QW`** | No (`ValueError`) | — | Coin (`K`) and shift (`R`) hyperedges do not carry explicit unitary coupling parameters. |
| **`QCA`** | No (`ValueError`) | — | Multi-neighbor `update` hyperedges do not carry explicit unitary decompositions. |
| **Custom `HDH`** | Opt-in (`"custom"`) | Custom metadata | Any model can opt in by storing `hdh.edge_metadata[edge]["cut_log_gamma_sq"]` (and optional `"cut_alpha_locc"`). |

---

### Examples

#### 1. Standalone hybrid cutter on a `Circuit`

```python
from hdh.models.circuit import Circuit
from hdh.passes.cut import cost, hybrid_knapsack_cutter, is_hybrid_cut_compatible

c = Circuit()
c.add_instruction("cx", [0, 1])
c.add_instruction("cx", [2, 3])
c.add_instruction("rzz", [1, 2], params=[0.05])
c.add_instruction("rzz", [0, 2], params=[0.15])
c.add_instruction("cx", [1, 3])

ok, kind = is_hybrid_cut_compatible(c)
assert ok and kind == "circuit"

res = hybrid_knapsack_cutter(
    c, k=2, cap=2, max_gamma_sq=10.0, cutting_mode="joint_locc"
)
print(res.summary())

# Live HDH cost matches the remaining Bell pairs and classical cuts identically
q_ebits, c_cuts = cost(res.hdh, res.partitions)
assert int(round(q_ebits)) == res.remaining_ebits
assert int(round(c_cuts)) == len(res.cut_edges)
```

#### 2. Option beyond existing cutters (`hybrid_cut=True` / `apply_hybrid_cut`)

Hybrid cutting composes directly with `compute_cut`, `kahypar_cutter`, `kahypar_cutter_nodebalanced`, and `metis_telegate` (automatically lifting wire-level bins to HDH nodes), as well as `communication_metrics`:

```python
from hdh.passes import communication_metrics
from hdh.passes.cut import apply_hybrid_cut, compute_cut, metis_telegate

# Option A: pass hybrid_cut=True directly to an existing cutter
hdh_graph = c.build_hdh()
partitions, hyb = compute_cut(
    hdh_graph, k=2, cap=[2, 2], hybrid_cut=True, max_gamma_sq=10.0
)

# Option B: apply as a post-partitioning pass with noisy-link RMSE selection
hdh_graph2 = c.build_hdh()
wire_bins, _, _, _ = metis_telegate(hdh_graph2, 2, 2)
hyb_noisy = apply_hybrid_cut(
    hdh_graph2,
    wire_bins,
    max_gamma_sq=100.0,
    bell_fidelity=0.96,
    n_shots=100_000,
)
# Quantum communication metrics only count the remaining physical Bell pairs
metrics = communication_metrics(hyb.hdh, hyb.partitions, quantum_only=True)
print(hyb_noisy.summary(), metrics["total_cut_pairs"])
```

#### 3. `MBQC` patterns, `HamiltonModel`, and compatibility checks

```python
from hdh.hamilton import Dyadic, HamiltonProc
from hdh.models.hamilton import HamiltonModel
from hdh.models.mbqc import MBQC
from hdh.models.qw import QW
from hdh.passes.cut import hybrid_knapsack_cutter, is_hybrid_cut_compatible

# MBQC: cuts cross-QPU E (CZ) edges under Joint-LOCC
m = MBQC()
for lbl in ("a0", "a1", "b0", "b1"):
    m.add_operation("N", [], lbl)
m.add_operation("E", ["a0", "a1"], "a1")
m.add_operation("E", ["b0", "b1"], "b1")
m.add_operation("E", ["a0", "b0"], "b0")
m.add_operation("E", ["a1", "b1"], "b1")
res_mbqc = hybrid_knapsack_cutter(m, k=2, cap=2, max_gamma_sq=100.0)
print(res_mbqc.summary())  # Bell pairs: 2 -> 0, Gamma^2 = 49

# HamiltonModel: pre-Trotter m-independent cutting via base_cutter="hamilton"
proc = HamiltonProc(
    4,
    [(Dyadic(1, 2), "ZZII"), (Dyadic(1, 2), "IIZZ"), (Dyadic(1, 3), "IZZI"), (Dyadic(1, 64), "IXXI")],
)
res_ham = hybrid_knapsack_cutter(
    HamiltonModel(proc), k=2, cap=2, base_cutter="hamilton", max_gamma_sq=100.0
)
assert res_ham.is_m_independent

# Incompatible models fail fast with an explicit explanation
w = QW()
_ = w.add_coin("q0")
ok, reason = is_hybrid_cut_compatible(w)
assert not ok
```

#### 4. End-to-end runnable hybrid circuits (`to_hybrid_distributed_qiskit` & `to_hybrid_distributed_graphix`)

Once `hybrid_knapsack_cutter` or `apply_hybrid_cut` has marked weak cross-QPU edges as classical cuts (`hybrid_mode="circuit_cut"`), you can compile the hybrid HDH straight into runnable Qiskit circuits or Graphix MBQC patterns — using real Bell pairs only for kept links and exact local quasiprobability decompositions (QPD) for cut links:

```python
from hdh.converters import to_hybrid_distributed_qiskit
from hdh.passes.cut import hybrid_knapsack_cutter

# Compile hybrid Circuit HDH into runnable distributed Qiskit subcircuits
res = hybrid_knapsack_cutter(c, k=2, cap=2, max_gamma_sq=10.0)
runs = to_hybrid_distributed_qiskit(res, shots=10_000, basis="ZZZZ", seed=0)
print(runs.bell_pairs, round(runs.gamma_sq, 2), len(runs.circuits))

# Run each circuit on Qiskit Aer (optionally with noisy Bell links via runs.noise_models(...))
# and reconstruct any Pauli expectation value:
#   value, std_err = runs.expectation_value(counts, "ZZZZ")
```

For Graphix MBQC patterns (`from_graphix(pattern)`), `to_hybrid_distributed_graphix(res, shots=1000)` similarly emits runnable `DistributedPattern` objects where cut `E` (`CZ`) edges and cut teledata moves use zero Bell pairs via pure local `N/E/M/Z` gadgets. Pass `exact=True` to either converter to enumerate all deterministic QPD branches with exact signed weights.

Both converters enable **joint multi-gate LOCC cutting** (`joint_cutting=True`, default) and **multi-QPU cutting**:

* **Joint multi-gate LOCC batching:** Commuting/parallel cut 2-qubit gates across the same QPU pair are automatically grouped into exact Schmitt–Piveteau–Sutter Joint-LOCC batches achieving $\gamma = 2\prod_k (1 + |\sin 2\theta_k|) - 1$ (e.g., $\gamma = 7$ vs. $9$ for two parallel `CX`/`CZ` gates, $\gamma = 15$ vs. $27$ for three). In sampled mode (`exact=False`), large batches ($r > 4$) use $O(r)$-per-shot analytic rejection sampling without enumerating $4^r$ branches. Pass `joint_cutting=False` to force independent per-gate cutting.
* **Exact $\mathbb{F}_2$-rank seam compression:** Pure commuting `CZ`/`CX`/`CY` batches in Qiskit and cut `E` (`CZ`) seams in Graphix MBQC are factored over $\mathbb{F}_2$ ($M = U_A V_B^T$ of minimal rank $r \le \min(|A|, |B|)$), compressing fans and complete bipartite cuts ($K_{m,n}$) to $\gamma = 2^{r+1} - 1$ (e.g., $\gamma = 3$ instead of $81$ on $K_{2,2}$).
* **Multi-QPU 3-qubit gates (`ccz`, `ccx`/Toffoli, `cswap`/Fredkin):** Supported both in `hybrid_knapsack_cutter`/`apply_hybrid_cut` and in `to_hybrid_distributed_qiskit`, with exact 2-QPU QPDs ($\gamma = 3$ for bipartite `ccz`/`ccx` and co-located-target `cswap`; $\gamma = 9$ for split-target `cswap`) and exact nested 3-QPU QPDs ($\gamma = 5.5 + \sqrt{2} \approx 6.91$ for 3-QPU `ccz`/`ccx`, compared to $3^6 = 729$ when decomposing into six CNOTs).

#### Head-to-Head Noisy-Link Benchmark (`Circuit`, `MBQC`, and `HamiltonModel`)

To compare pure Bell-pair distribution, independent LO cutting, and HDH's Joint-LOCC / $\mathbb{F}_2$-rank / 3-QPU hybrid cutting under realistic noisy interconnects ($F = 0.90\text{--}0.99$, $N = 10^5$ shots), run the reproducible benchmark script `python benchmarks/hybrid_noisy_link_benchmark.py`:

![Head-to-head noisy-link benchmark across Circuit, MBQC, and HamiltonModel](img/hybrid_noisy_link_benchmark.svg)

* **Panel (a) — `Circuit` (4-qubit 2-QPU QAOA-like workload, Qiskit Aer):** Keeping the single strong cross-QPU `CX` on one Bell pair while jointly cutting the two parallel weak `RZZ`/`RXX` layers cuts Bell pairs by **80%** (`5 → 1 ebit`). This lowers total RMSE by **2.6×** at $F = 0.90$ (`0.0874 → 0.0331`), **2.5×** at $F = 0.94$ (`0.0562 → 0.0226`), and **2.1×** at $F = 0.96$ (`0.0388 → 0.0181`). It also beats independent LO hybrid ($\Gamma^2 = 22.4 \to 18.1$) and pure cutting (`0 ebits`, $\Gamma^2 = 162.7$) at every fidelity shown.
    * **When not to cut:** with very clean links, pure Bell pairs are better (`0.0106` against `0.0138` at $F = 0.99$). Cutting then adds more shot noise than the link noise it avoids.
    * **With `share_pairs=True`:** letting gates [share Bell pairs](models.md#sharing-bell-pairs-between-gates) takes the circuit without cuts from 5 pairs to 4, but hardly changes its error (`0.0874 → 0.0850` at $F = 0.90$).
* **Panel (b) — `Circuit` & `MBQC` sampling-overhead collapse:** Joint multi-gate LOCC reduces $\Gamma^2$ by **1.7×** on 2 parallel `CX`/`E` gates (`81 → 49`) and **3.2×** on 3 parallel gates (`729 → 225`); exact $\mathbb{F}_2$-rank seam compression reduces a 3-`CX`/MBQC fan by **81×** (`729 → 9`) and a $K_{2,2}$ seam by **729×** (`6,561 → 9`); and nested 3-QPU cutting reduces a 3-QPU Toffoli (`ccx`/`ccz`) by **11,117×** (`531,441 → 47.8`) relative to a 6-CNOT decomposition.
* **Panel (c) — `HamiltonModel` (4-qubit clustered model, $m = 2$, 4 Trotter steps):** Cutting weak cross-QPU terms once above Trotterization with Joint-LOCC cuts total Bell pairs by **57%** (`28 → 12 ebits`, $\Gamma^2 = 80.8$) and beats both pure Bell pairs (`0.6937 → 0.5511` at $F = 0.96$) and independent LO hybrid (`16 ebits`), while pure cutting remains infeasible ($\Gamma^2 \approx 9.7 \times 10^8$).

| Benchmark / Model | Strategy | Bell Pairs | $\Gamma^2$ | RMSE ($F=0.90$) | RMSE ($F=0.96$) | RMSE ($F=0.99$) |
|---|---|---:|---:|---:|---:|---:|
| **Circuit** (4q QAOA-like) | Pure Bell pairs | 5 | 1.0 | 0.0874 | 0.0388 | **0.0106** |
| **Circuit** (4q QAOA-like) | Independent LO hybrid | 1 | 22.4 | 0.0338 | 0.0192 | 0.0152 |
| **Circuit** (4q QAOA-like) | **Joint-LOCC hybrid** | **1** | **18.1** | **0.0331** | **0.0181** | 0.0138 |
| **Circuit** (4q QAOA-like) | Pure cutting | 0 | 162.7 | 0.0403 | 0.0403 | 0.0403 |
| **HamiltonModel** (4q, $m=2$) | Pure Bell pairs | 28 | 1.0 | 0.7685 | 0.6937 | 0.4620 |
| **HamiltonModel** (4q, $m=2$) | LO hybrid | 16 | 83.4 | 0.7444 | 0.5966 | 0.3981 |
| **HamiltonModel** (4q, $m=2$) | **Joint-LOCC hybrid** | **12** | **80.8** | **0.7167** | **0.5511** | **0.3803** |

---

### Structural Limits & When to Use Hybrid Cutting

Hybrid cutting obeys well-defined theoretical boundaries; knowing when **not** to cut is just as important as knowing when to cut:

* **Shot-budget saturation on high-entanglement cuts:** Under `Joint-LOCC`, cutting $k$ maximally entangling `CX`/`CZ` gates across a QPU pair costs $\Gamma^2 = (2^{k+1}-1)^2$ (`9`, `49`, `225`, `961`, ...). On dense unweighted workloads with high seam Rényi-$1/2$ entropy ($S_{1/2} \gtrsim 2$ bits), a practical budget like $\Gamma^2 \le 100$ absorbs at most `2` full `CX`/`CZ` gates per pair. The Knapsack respects the hard budget and keeps the rest entangled rather than letting shot counts explode.
* **Noisy-link fidelity crossover:** Hybrid cutting wins clearly when photonic links are noisy ($F \approx 0.96\text{--}0.98$) and shot budgets are large ($N \ge 10^5$). When links are very clean ($F \gtrsim 0.995$) or shot budgets are tight, pure entanglement avoids unnecessary sampling variance.
* **Hamiltonian-level vs. gate-level depth scaling:** On Trotterized gate-level `Circuit` models, cutting overhead compounds exponentially with simulation depth $2^m$. For Hamiltonian simulation workloads, prefer `HamiltonModel` (see [Distributed Hamiltonian Compilation](hamilton.md)) so $\Gamma^2$ remains independent of $m$.

### Theoretical & Structural References

* **Drăgoi, Gragera Garcés, & Pira (2026)**, *Structural Conditions for Distributed Quantum Advantage*, [arXiv:2610.04393](https://arxiv.org/abs/2610.04393) — formalizes the structural criteria (C1–C3) connecting `LO` and `Joint-LOCC` cutting overhead, Bell-pair budgets, and seam Rényi-$1/2$ entropy $S_{1/2}$.
* **Piveteau & Sutter (2024)**, *Circuit knitting with classical communication*, IEEE Transactions on Information Theory 70(4), 2734–2745; and **Schmitt, Piveteau, & Sutter (2025)**, *Cutting circuits with multiple two-qubit unitaries*, Quantum 9, 1634 ([arXiv:2312.11638](https://arxiv.org/abs/2312.11638)) — exact optimal `LO` and `Joint-LOCC` multi-gate cutting overheads used inside the Knapsack DP.
* **Jing et al. (2024)**, *Circuit Knitting Faces Exponential Sampling Overhead Scaling Bounded by Entanglement Cost*, [arXiv:2404.03619](https://arxiv.org/abs/2404.03619) — entanglement-cost lower bound explaining shot-budget saturation on high-entanglement cuts.
* **Hu, Liu, & Wu (2025)**, *Entanglement-assisted circuit knitting: Distributed quantum computing using limited entanglement resources*, [arXiv:2510.26789](https://arxiv.org/abs/2510.26789); and **Gupta et al. (2025)**, *Gate Teleportation vs Circuit Cutting in Distributed Quantum Computing*, [arXiv:2510.08894](https://arxiv.org/abs/2510.08894) — hybrid limited-entanglement knitting and noisy-link break-even analyses.

---

## Helper Functions and Internal Components

The `cut.py` file contains helper utilities for the partitioners (note that some older helpers/classes remain in the file as legacy code paths).

### Temporal incidence + frontier utilities (greedy partitioner)

* `_build_temporal_incidence`: builds `inc[node] -> [(hyperedge, edge_time)]` and `pins[hyperedge] -> {nodes}`, where `edge_time = max(pin_times)`; used to enforce temporal validity. 
* `_push_next_valid_neighbors`: expands a node into the min-heap frontier, pushing only temporally valid neighbour candidates. 
* `_select_best_from_frontier_with_rejected`: takes the earliest `beam_k` frontier items (skipping rejected), evaluates delta cost, and returns the best candidate. 
* `_compute_delta_cost_simple`: delta in (unweighted) cut-hyperedge count if a node is added to a specific bin. 
* `_qubit_of`: returns the quantum wire a node is a state of (read from the HDH's `wire_of`, not parsed from the node ID), for capacity accounting. 

### METIS utilities

* `telegate_hdh`: converts the HDH to a qubit interaction graph (“telegate graph”). 
* `_repair_overflow`, `_best_move_for_node`, `_over_under`: post-processing used to fix capacity violations after METIS/KL.
* `_cut_edges_unweighted`: unweighted cut-edge count for the telegate graph. 

---

## Notes on Evaluating Partitioners on Random Circuits

*We would like to warn users and partitioning strategy developers that we have found partitioners to behave very differently on real quantum workloads (such as circuits) when compared to randomly generated ones. As such, we recommend **not testing partitioners on randomly generated workloads** unless that is specifically your goal.*

This empirical finding is analyzed in detail in:

> Maria Gragera Garces, **On the Distortion of Partitioning Performance by Random Quantum Circuits**, [arXiv:2605.01974](https://arxiv.org/abs/2605.01974) (2026).

**Key considerations:**

* **Distorted costs, scaling, and rankings:** As shown in [arXiv:2605.01974](https://arxiv.org/abs/2605.01974), evaluating hypergraph partitioners on fully random quantum circuits inflates cut/communication costs, alters scaling trends across circuit sizes and QPU counts, and can invert the relative performance rankings of partitioning strategies compared to real quantum algorithms.
* **Circuit structure matters:** Real quantum algorithms exhibit layered, modular, and locality-rich interaction structures (e.g., QFT, QPE, QAOA, VQE, arithmetic adders) that unstructured random circuits erase.
* **Prefer real benchmarks or structured generators:** When evaluating or tuning partitioners, benchmark on real algorithm suites (such as [MQT Bench](https://www.cda.cit.tum.de/mqtbench/), used in `benchmarks/mqtbench_sweep.py` and `benchmarks/external_vs_internal_comparison.py`) or structured synthetic circuit generators, which approximate real algorithmic partitioning behavior far more faithfully.