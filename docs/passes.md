# HDH Partitioning Utilities

Here is an overview of the partitioning utilities available in the HDH library. For benchmarking HDH's internal cutters against external DQC compilers, circuit-cutting libraries, and classical hypergraph partitioners (including isolated comparison environments), see [External Cutters & SOTA Benchmarks](external_cutters.md).

---

## Partitioning HDHs for Distribution

The `hdh/passes` directory contains scripts for partitioning and manipulating HDH graphs. The primary file for partitioning is `cut.py`, which offers two main approaches: a greedy, HDH-aware method and a METIS-based method operating on a qubit graph representation (telegate).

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

```python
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

## Cut Cost Evaluation

The quality of a partition is determined by the number of cut hyperedges, that is, the number of hyperedges that span across multiple QPUs (bins). The library provides the following functions to evaluate this cost given a partitioning:

### `cost` and `weighted_cost`

`cost(hdh, partitions)` calculates the cost of a partition on an HDH graph. This function:

* Iterates through all hyperedges in the HDH
* Counts a hyperedge as "cut" if its pins (nodes) are distributed across 2 or more bins (nodes in no bin are ignored)
* Returns the cut counts separately, as `(quantum_cuts, classical_cuts)`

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

**Key considerations:**

* **Circuit structure matters:** Real quantum algorithms often have characteristic patterns (e.g., layered structures, specific qubit interaction patterns) that random circuits lack.
* **Connectivity patterns:** Random circuits may not reflect the typical connectivity found in QAOA, VQE, quantum simulation, or other structured quantum algorithms.