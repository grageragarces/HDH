# HDH Partitioning Utilities

Here is an overview of the partitioning utilities available in the HDH library.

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
print(res_mbqc.summary())  # 2 -> 0 Bell pairs, Gamma^2 = 49.0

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

* **Panel (a) — `Circuit` (4-qubit 2-QPU QAOA-like workload, live Qiskit Aer):** Keeping the single strong cross-QPU `CX` on one Bell pair while jointly cutting the two parallel weak `RZZ`/`RXX` layers cuts Bell pairs by **80%** (`5 → 1 ebit`) and lowers total RMSE by **4.3×** at $F = 0.90$ (`0.1252 → 0.0293`), **4.2×** at $F = 0.94$ (`0.0839 → 0.0199`), and **3.7×** at $F = 0.96$ (`0.0603 → 0.0163`), while also beating both independent LO hybrid ($\Gamma^2 = 22.4 \to 18.1$) and pure cutting (`0 ebits`, $\Gamma^2 = 162.7$) across the entire fidelity range.
* **Panel (b) — `Circuit` & `MBQC` sampling-overhead collapse:** Joint multi-gate LOCC reduces $\Gamma^2$ by **1.7×** on 2 parallel `CX`/`E` gates (`81 → 49`) and **3.2×** on 3 parallel gates (`729 → 225`); exact $\mathbb{F}_2$-rank seam compression reduces a 3-`CX`/MBQC fan by **81×** (`729 → 9`) and a $K_{2,2}$ seam by **729×** (`6,561 → 9`); and nested 3-QPU cutting reduces a 3-QPU Toffoli (`ccx`/`ccz`) by **11,117×** (`531,441 → 47.8`) relative to a 6-CNOT decomposition.
* **Panel (c) — `HamiltonModel` (4-qubit clustered model, $m = 2$, 4 Trotter steps):** Cutting weak cross-QPU terms once above Trotterization with Joint-LOCC cuts total Bell pairs by **57%** (`28 → 12 ebits`, $\Gamma^2 = 80.8$) and beats both pure Bell pairs (`0.6937 → 0.5511` at $F = 0.96$) and independent LO hybrid (`16 ebits`), while pure cutting remains infeasible ($\Gamma^2 \approx 9.7 \times 10^8$).

| Benchmark / Model | Strategy | Bell Pairs | $\Gamma^2$ | RMSE ($F=0.90$) | RMSE ($F=0.96$) | RMSE ($F=0.99$) |
|---|---|---:|---:|---:|---:|---:|
| **Circuit** (4q QAOA-like) | Pure Bell pairs | 5 | 1.0 | 0.1252 | 0.0603 | 0.0151 |
| **Circuit** (4q QAOA-like) | Independent LO hybrid | 1 | 22.4 | 0.0301 | 0.0176 | 0.0150 |
| **Circuit** (4q QAOA-like) | **Joint-LOCC hybrid** | **1** | **18.1** | **0.0293** | **0.0163** | **0.0135** |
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

**Key considerations:**

* **Circuit structure matters:** Real quantum algorithms often have characteristic patterns (e.g., layered structures, specific qubit interaction patterns) that random circuits lack.
* **Connectivity patterns:** Random circuits may not reflect the typical connectivity found in QAOA, VQE, quantum simulation, or other structured quantum algorithms.