# Distributed Hamiltonian Compilation

`hdh.hamilton` helps you simulate a physical system, such as a molecule or a magnet, on several small quantum processors (QPUs) instead of one large one. It chooses which qubits go on which QPU, and keeps communication between the QPUs low, because that is the slow and noisy part.

This page explains the idea and walks through an example. It assumes you know what a qubit and a gate are, but not any quantum chemistry. If splitting a computation across QPUs is new to you, start with the [introduction to DQC](intro.md). The methods and benchmark results are at the end, under [technical details and benchmarks](#technical-details-and-benchmarks).

`hdh.hamilton` is included in the standard install, `pip install hdh`.

---

## The idea

**A Hamiltonian is a list of interactions.** It describes the energy of a system. Each entry says which qubits interact, in what way, and how strongly. For example, `("XXII", 0.5)` says that qubits 0 and 1 interact with strength 0.5. Each letter stands for one qubit: `X`, `Y` and `Z` are types of interaction, and `I` means the qubit is not involved.

**Simulating a system means applying its interactions over and over.** A quantum computer can't apply them all at once, so it applies each one briefly, in turn, and then repeats the whole list. One pass through the list is called a *step*. Many short steps give a more accurate result than a few long ones.

**Interactions between QPUs are expensive.** If two qubits are on the same QPU, ordinary gates are enough. If they are on different QPUs, the interaction needs a *Bell pair*: two entangled qubits, one on each QPU. Bell pairs are slow to make and often noisy, and using one destroys it, so every step needs new ones.

The goal is therefore to use as few Bell pairs per step as possible.

### Why not start from a circuit?

You can. HDH can [partition any circuit](passes.md), including one that simulates a Hamiltonian. But in a circuit, each interaction has already been turned into a sequence of gates, and it is hard to see which sequences could share a Bell pair.

`hdh.hamilton` works on the list of interactions instead, before any circuit exists. In the example below, partitioning the circuit that Qiskit builds for one step takes 8 Bell pairs. Starting from the Hamiltonian takes 4, or 2 if the weakest links are cut.

---

## What the compiler does

![Four qubits on two QPUs, with strong and weak links between them](img/hamilton/two_qpus.svg)

1. **Places the qubits.** Qubits that interact strongly go on the same QPU where possible, and no QPU gets more qubits than it can hold.
2. **Shares Bell pairs.** Interactions between the same two QPUs can often use the same Bell pair. For example, `ZIZI` and `ZIIZ` both involve qubit 0, so together they need one Bell pair instead of two.
3. **Chooses the order.** The order of the interactions affects how accurate each step is. The compiler looks for an order with a small error, which costs no extra Bell pairs.
4. **Cuts weak links, if you want.** See below.

It also checks that the reordered interactions still add up to exactly the Hamiltonian it started from.

### Cutting a link

A link between QPUs can also be *cut*. Each QPU then runs its own separate circuits, with no Bell pair, and the results are combined afterwards with ordinary statistics. The price is that you have to run the circuits more times to get an equally precise answer.

How many more times depends on the strength of the interaction. For a weak one, it is a small increase. For a strong one, it quickly becomes impossible. So it makes sense to spend Bell pairs on the strong links and cut only the weak ones.

---

## Example

This is the system in the picture above: four qubits, to be split across two QPUs that hold two qubits each.

### 1. Describe the Hamiltonian

```python
from hdh.hamilton import HamiltonProc

hamiltonian = HamiltonProc.from_pauli_list([
    ("XXII", 0.50), ("YYII", 0.50),    # qubits 0 and 1: strong
    ("IIXX", 0.50), ("IIZZ", 0.50),    # qubits 2 and 3: strong
    ("IXXI", 0.25), ("IYYI", 0.25),    # qubits 1 and 2: strong
    ("ZIIZ", 0.015), ("YIIY", 0.010),  # qubits 0 and 3: weak
])
```

The first letter is qubit 0. If you already have a Qiskit `SparsePauliOp`, use `HamiltonProc.from_qiskit_sparse_pauli_op(operator)`, which handles Qiskit's reversed order for you.

> **Simulated time:** the time to simulate is part of the strengths. HDH simulates $e^{-2\pi i H}$, so to simulate $e^{-iHt}$, multiply every strength by $t / 2\pi$.

### 2. Compile it

```python
from hdh.hamilton import compile_hamilton_dqc

plan = compile_hamilton_dqc(hamiltonian, capacities=(2, 2))

print(plan.partition.assignment)  # (0, 0, 1, 1): the QPU of each qubit
print(plan.cat_ebits_per_step)    # 4: Bell pairs per step
```

`capacities` is the number of qubits each QPU can hold.

### 3. Decide which links to cut

```python
from hdh.hamilton import compute_exact_hybrid_pareto

options = compute_exact_hybrid_pareto(plan)
for option in options.points:
    print(option.remaining_cat_ebits, option.gamma_sq)
```

This lists the best trade-offs between Bell pairs and extra runs:

| Links cut | Bell pairs per step | Runs needed |
|---|---|---|
| None | 4 | 1× |
| The weakest | 3 | 1.7× |
| Both weak ones | 2 | 3.5× |
| The strong ones and one weak | 1 | 136 billion × |
| All | 0 | 289 billion × |

Cutting the two weak links halves the number of Bell pairs for 3.5 times as many runs. Cutting the strong ones is out of the question. These figures are upper limits that hold however many steps you simulate.

To choose automatically, say how many times more runs you can afford:

```python
choice = options.best_for_budget(max_gamma_sq=100)
print(choice.remaining_cat_ebits)  # 2
```

### 4. Get a circuit

```python
from hdh.hamilton import emit_distributed_trotter_step

step = emit_distributed_trotter_step(plan, level=4)  # one of 2**4 = 16 steps
print(step.circuit.num_qubits)    # 6
print(step.bell_pairs_consumed)   # 4
```

`step.circuit` is a Qiskit circuit for a single step: the four qubits of the system, plus two that hold the Bell pairs and are reused. Run it 16 times in a row to simulate the whole evolution.

`level` sets the accuracy. Each extra level doubles the number of steps, and so the number of Bell pairs:

| `level` | Steps | Bell pairs in total | Match with the exact result |
|---|---|---|---|
| 0 | 1 | 4 | 23% |
| 2 | 4 | 16 | 86% |
| 4 | 16 | 64 | 99.6% |
| 6 | 64 | 256 | 99.98% |

The last column is the fidelity for one random starting state, without noise. On real hardware, noisy Bell pairs mean that more steps eventually make the result worse instead of better.

This circuit uses Bell pairs for every link between the QPUs. Cutting the links you chose in step 3 takes a set of circuits instead of one, as the next step shows.

### 5. Run it with cut links

`emit_cut_circuits` replaces every cut link with random operations that each QPU can do by itself. No single circuit gives the right answer any more, but their combined results do:

```python
from hdh.hamilton import emit_cut_circuits
from qiskit_aer import AerSimulator  # pip install 'hdh[aer]'

runs = emit_cut_circuits(plan, choice, shots=4000, level=4)
print(runs.bell_pairs)  # 32 in each run, instead of 64

simulator = AerSimulator()
counts = [simulator.run(circuit, shots=shots).result().get_counts()
          for circuit, shots in zip(runs.circuits, runs.shots)]

value, error = runs.expectation_value(counts, "ZIII")
print(f"{value:.2f} ± {error:.2f}")  # about -0.12 ± 0.03
```

`"ZIII"` asks for the average of a Z measurement on qubit 0. The circuit from step 4, with twice as many Bell pairs, also gives -0.12.

- **Precision:** four times as many shots halve the error.
- **Number of circuits:** the 4000 shots are spread over about 600 different circuits. Fewer steps or fewer cut links mean fewer circuits.
- **Starting state and measurement:** the qubits start in zero and are measured in Z. To change that, pass a Qiskit circuit as `initial_state`, or a `basis` such as `"XXZZ"`.
- **Simulator seeds:** if you set one, give each circuit a different random seed. With the same seed for all of them, the results are no longer independent, and the answer can be off by more than the error says. Seeds like 1, 2, 3 aren't enough either: Aer gives each shot the next seed, so circuits with neighbouring seeds reuse each other's random numbers.

### 6. Use it with the rest of HDH

The plan can also become an HDH, so that you can compare it with other partitions or plot it:

```python
from hdh.models.hamilton import HamiltonModel, partition_to_hdh_sets
from hdh.passes.cut import cost

hdh = HamiltonModel.from_hybrid_plan(plan, choice).build_hdh()
partitions = partition_to_hdh_sets(hdh, plan.partition)

print(cost(hdh, partitions))  # (2.0, 2.0): Bell pairs per step, links cut
```

---

## Circuits with adjustable angles

Algorithms such as QAOA and VQE run the same circuit many times while an optimiser adjusts its angles. Compiling from scratch each time would be wasteful, so `ParametricDistributedAnsatz` places the qubits once. When the angles change, it only decides again which links to cut, since a smaller angle makes a link cheaper to cut.

This example prepares QAOA for a graph of 16 nodes, across four QPUs:

```python
from hdh.hamilton import Partition, build_qaoa_parametric_ansatz

edges = [(i, i + 1, 0.9) for i in range(15)] + [(0, 4, 0.55), (1, 5, 0.05), (2, 6, 0.06)]
placement = Partition(tuple(q // 4 for q in range(16)))  # qubits 0-3 on QPU 0, and so on

qaoa = build_qaoa_parametric_ansatz(
    16, edges, p_layers=2, capacities=(4, 4, 4, 4), partition=placement)

print(qaoa.total_pure_cat_ebits)  # 10: Bell pairs without cutting

for angles in ([0.5, 0.4, 0.5, 0.4], [0.1, 0.4, 0.1, 0.4]):
    result = qaoa.reallocate_for_parameters(angles, max_gamma_sq=100)
    print(result.remaining_cat_ebits)  # 3, then 0
```

The circuit has two angles per layer, and the first of each pair controls the interactions. With the larger value, 3 of the 10 Bell pairs are still needed. With the smaller one, every link is weak enough to cut.

For chemistry, `build_uccsd_fermionic_pool` and `run_distributed_adapt_vqe` do the same for UCCSD and ADAPT-VQE. The second can also take communication into account when choosing which operation to add next.

---

## Other features

`hdh.hamilton` also has functions to:

- start from a molecule's integrals, for example from PySCF: `mo_integrals_to_mapped_hamilton_proc`
- compile large molecules (32 to 100 qubits): `compile_distributed_double_factorization`
- move qubits between QPUs during the simulation: `optimize_dynamic_teledata_telegate`
- find the best choice of cuts for noisy Bell pairs: `select_noisy_optimal_allocation`
- get a measurement-based (MBQC) pattern instead of a circuit: `emit_mbqc_trotter_step`
- see what links that make weakly entangled pairs would save: `evaluate_plan_rus_vs_cat_vs_hybrid`
- estimate the running time with photonic links: `benchmark_plan_photonic_wallclock`
- check results for systems too large to simulate in full: `BlockMPS`

Most are described in the [API reference](api.md), and their results in [technical details and benchmarks](#technical-details-and-benchmarks).

---

## Limits to know about

- **Cutting gives averages only.** With cut links you get expectation values, as in step 5, and not the individual measurement results of the whole system.
- **Some functions leave cut links out.** `emit_distributed_trotter_step` and `emit_mbqc_trotter_step` also accept your choice from step 3 as `allocation`, but then the cut links are simply missing from the result. Use `emit_cut_circuits` to simulate the whole system.
- **Very small strengths are dropped.** Strengths are rounded to a multiple of $2^{-16}$ (about 0.000015). For finer values, pass a larger `dyadic_bits` to `from_pauli_list`.
- **Savings depend on the system.** Cutting helps most when the links between QPUs are weak. If every interaction is strong, expect little benefit from it.

---

## Terms used in the code and papers

- **Pauli string:** one interaction, written with a letter per qubit, such as `XXII`
- **Trotter step, Trotterization:** one pass through the list of interactions, and the method of repeating it
- **Ebit:** one Bell pair
- **Cat-entangler, TeleGate:** the way to apply a gate between two QPUs with one Bell pair ([diagram](models.md#turning-a-partitioned-hdh-into-a-distributed-circuit))
- **TeleData:** moving a qubit to another QPU by teleportation
- **LO or LOCC cutting:** cutting a link, without (LO) or with (LOCC) classical messages between the QPUs
- **Sampling overhead, $\Gamma^2$, `gamma_sq`:** how many times more runs cutting requires
- **Pareto frontier:** the list of best trade-offs, as in step 3
- **Level, $m$:** sets the number of steps, $2^m$

---

## Papers behind this package

`hdh.hamilton` is named after Hamilton, the programming language for Hamiltonians introduced in this paper:

- J. Carette, C. Heunen, R. Kaarsgaard, N. J. Ross and A. Sabry, [A Complete Calculus for Hamiltonian Quantum Programming](https://arxiv.org/abs/2611.08675) (2026). It shows how to tell whether two programs describe the same Hamiltonian, without building large matrices. The compiler uses this to check that its changes keep your Hamiltonian the same.

It also uses methods from these papers:

**Cutting links**

- C. Piveteau and D. Sutter, [Circuit Knitting With Classical Communication](https://doi.org/10.1109/tit.2023.3310797) (2024), and L. Schmitt, C. Piveteau and D. Sutter, [Cutting circuits with multiple two-qubit unitaries](https://doi.org/10.22331/q-2025-02-18-1634) (2025): how many extra runs cutting takes.
- S. Drăgoi, M. Gragera Garcés and L. Pira, [Structural Conditions for Distributed Quantum Advantage](https://arxiv.org/abs/2610.04393) (2026): when cutting is worth it. The compiler uses its cost formulas, and its measure of entanglement between QPUs, for circuits with adjustable angles such as VQE and QAOA.

**Using fewer Bell pairs**

- T. Feng, J. Sun, Y. Xiao and Q. Zhao, [Distributed Trotterization with optimal time-scaling entanglement cost](https://arxiv.org/abs/2608.25896) (2026): applying small rotations between QPUs by repeating until one succeeds.
- J. Carette et al., [Free quantum computing](https://doi.org/10.1073/pnas.2510881123) (2026): the small set of basic operations that those repeated rotations are built from.
- A. Micciche et al., [Quantum Hamlets: Distributed Compilation of Large Algorithmic Graph States](https://arxiv.org/abs/2603.06387) (2026): counting the links between QPUs in a measurement pattern.

**Accuracy and molecules**

- A. M. Childs et al., [Theory of Trotter Error with Commutator Scaling](https://doi.org/10.1103/PhysRevX.11.011020) (2021): how far a number of steps is from the exact result.
- V. von Burg et al., [Quantum computing enhanced computational catalysis](https://doi.org/10.1103/PhysRevResearch.3.033055) (2021), and J. Lee et al., [Even More Efficient Quantum Computations of Chemistry Through Tensor Hypercontraction](https://doi.org/10.1103/PRXQuantum.2.030305) (2021): describing a molecule with fewer terms.

If you use `hdh.hamilton` in your research, please cite [HDH](literature.md) and the papers whose methods you rely on.

---

## Technical details and benchmarks

This part is for readers who already know Hamiltonian simulation and circuit cutting. It covers the methods behind `hdh.hamilton` and its benchmark results.

### Methods

`HDH` supports compiling continuous-time Hamiltonian simulation workloads $U(t) = e^{-2\pi i H t}$ directly at the symbolic Pauli-Hamiltonian level — **before Trotterization freezes the circuit into CNOT ladders**.

Lifting compilation above Trotterization via `hdh.models.hamilton.HamiltonModel` and `hdh.hamilton` unlocks:

- **Symbolic certification (Theorem 32 of the [Hamilton paper](https://arxiv.org/abs/2611.08675)):** Every rewrite, block compression, and schedule reordering is verified equivalent to the input Hamiltonian in $O(L)$ stabilizer-tableau time (up to 64 qubits / 8 QPUs in ~322 ms) without ever constructing $2^N \times 2^N$ matrices.
- **Accuracy-to-ebit optimization ($E_{\mathrm{tot}}(\varepsilon)$):** Matrix-free 1st- and 2nd-order Coherent $X$-Mask Fréchet BCH scheduling ($r = 0.991\text{–}0.999$) paired with automatic symbolic multi-rate local sub-stepping ($\Delta^*$) reduces Trotter error at **zero extra Bell pairs**.
- **Exact hybrid quantum + classical allocation:** An exact $O(R \cdot E_{\mathrm{tot}})$ 0-1 Knapsack solver mixes Cat-entangler TeleGates (`EdgeRole.TELEGATE`) on strong cross-cut blocks with $m$-independent $q$-party local-operations (LO) Pauli cutting (`Realisation.PREDICTED`) on weak blocks — natively understood by `hdh.passes.cut.cost`.
- **Multi-backend verified lowering:** Emits executable **Qiskit / OpenQASM 3** distributed circuits (verified to $< 6\times 10^{-14}$ L2 error), native **`hdh.models.mbqc.MBQC`** measurement patterns (1 cross-QPU `CZ` edge per Bell pair in the plan; `verify_emitted_mbqc_trotter_step` runs a pattern and compares it with the exact Trotter step), and certified **$\Pi_k^{\mathrm{meas}}$ Adaptive RUS** schedules.

![Certified Hybrid Hamiltonian Compilation Pipeline inside HDH](img/hamilton/fig0_architecture_pipeline.svg)

> **Scope of the hybrid lowering:** with an `allocation`, `emit_distributed_trotter_step` and `emit_mbqc_trotter_step` omit the cut blocks, and the exactness checks above apply to the pure-entanglement circuits and patterns. `emit_cut_circuits` emits the sampled quasiprobability circuits for Qiskit. It implements strictly-LO cutting (`cutting_mode="lo"`), with $\gamma_q(\theta) = 1 + 2^{q-1}|\sin 2\theta|$ per rotation. The joint LOCC modes are costed but not emitted. An allocation from a joint mode still runs, at the LO overhead.

### Compiler Options and Other Backends

```python
from hdh.hamilton import (
    HamiltonProc,
    compile_hamilton_dqc,
    compute_exact_hybrid_pareto,
    emit_distributed_trotter_step,
    emit_mbqc_trotter_step,
    evaluate_noisy_rus_crossover,
    evaluate_plan_rus_vs_cat_vs_hybrid,
    mbqc_wire_partitions_for_hdh,
    verify_emitted_mbqc_trotter_step,
    verify_emitted_trotter_step_unitary,
)
from hdh.passes.cut import cost
from qiskit import qasm3

proc = HamiltonProc.from_pauli_list([
    ("XXII", 0.50), ("YYII", 0.50), ("IIXX", 0.50), ("IIZZ", 0.50),
    ("IXXI", 0.25), ("IYYI", 0.25),    # strong cross-QPU bond: a 2-ebit KAK Bell-merged block
    ("ZIIZ", 0.015), ("YIIY", 0.010),  # weak cross-QPU couplings: candidates for LO cutting
])

# bch_order=1 targets 1st-order Lie-Trotter; bch_order=2 targets 2nd-order symmetric Strang
plan = compile_hamilton_dqc(proc, capacities=(2, 2), optimize_bch=True, bch_order=2)
assert plan.certified_equiv  # Theorem 32 symbolic equivalence check
print("Multi-rate Delta* (O1, O2):", plan.multirate_o1["delta_star"], plan.multirate_o2["delta_star"])

# level=None gives a frontier valid uniformly for all halving depths m >= 0
alloc = compute_exact_hybrid_pareto(plan, level=None).best_for_budget(max_gamma_sq=100.0)

# A. Qiskit / OpenQASM 3 (Bell ancillas + if_test feed-forward; cut blocks omitted)
em_qiskit = emit_distributed_trotter_step(plan, level=2, allocation=alloc, dynamic_feedforward=True)
qasm_str = qasm3.dumps(em_qiskit.circuit)
assert em_qiskit.bell_pairs_consumed == alloc.remaining_cat_ebits

# Unitary exactness of the pure-entanglement circuit, with ancillas disentangled
assert verify_emitted_trotter_step_unitary(plan, level=2)["state_l2_error"] < 1e-12

# B. Measurement-based (MBQC) pattern: 1 cross-QPU CZ per Bell pair; cut blocks omitted
em_mbqc = emit_mbqc_trotter_step(plan, level=2, allocation=alloc)
mbqc_hdh = em_mbqc.mbqc.build_hdh()
q_cz, _ = cost(mbqc_hdh, mbqc_wire_partitions_for_hdh(mbqc_hdh, em_mbqc, plan.partition.n_qpus))
assert q_cz == em_mbqc.cross_qpu_cz_edges == alloc.remaining_cat_ebits

# em_mbqc.commands is the full pattern, with angles and corrections; simulate() runs it
final_state = em_mbqc.simulate(seed=0)
assert verify_emitted_mbqc_trotter_step(plan, level=2)["state_l2_error"] < 1e-12

# C. Certified Pi_k^meas Adaptive RUS vs. Fixed-Cat scaling & noisy-link hardware crossover
rus_sweep = evaluate_plan_rus_vs_cat_vs_hybrid(plan, levels=(0, 2, 4, 6, 8), max_gamma_sq=100.0)
noisy_cross = evaluate_noisy_rus_crossover(plan, fidelities=(0.99, 0.995, 0.999), levels=(0, 2, 4, 6, 8))
```

The compiler normalizes the Hamiltonian (canceling opposite cross-cut terms), partitions qubits under hard QPU capacities, compresses cross-cut blocks (KAK Bell bonds, $\mathbb{F}_2$ symplectic commuting cliques, and $k$-local Cat-bursts), optimizes the block order, and selects the multi-rate local sub-stepping depth $\Delta^*$.

### Benchmarks Against State-of-the-Art Baselines

All benchmarks below were evaluated on ab-initio STO-3G molecules (audited to $<3.5\times 10^{-7}\text{ Ha}$ against `PySCF 2.15.0`), external `PySCF 2.15.0` beyond-STO-3G 16q–20q active spaces, and 16q–64q lattice models. Every compiled plan passes Theorem 32 certification and matches live `hdh.passes.cut.cost` and emitted Qiskit / MBQC circuit counts to the exact Bell pair or `CZ` edge.

#### 1. Beating `Paulihedral+AutoComm` on Total Bell Pairs to Physical Accuracy $E_{\mathrm{tot}}(\varepsilon)$

Optimizing raw ebits per step hides Trotter accuracy losses (naive localized `PH+AC` degrades 1st-order error by $1.6\text{–}1.9\times$). Measured by **total verified Bell pairs $E_{\mathrm{tot}} = E_{\mathrm{prep}} + E_{\mathrm{Trotter}}$ to hit fixed exact `expm` accuracy $\varepsilon$**, `HDH` beats median and best-of-10 `PH+AC` decisively even with **zero cutting**, and achieves up to **$9.8\times$ fewer Bell pairs** with hybrid allocation:

| Benchmark | Auto ($\Delta^*_{O1},\Delta^*_{O2}$) | O1 Gain vs. PH+AC (med / best) | O2 Gain vs. PH+AC (med / best) | $E_{\mathrm{tot}}$ ($\varepsilon \le 0.01$, O2) |
|---|---|---|---|---|
| $\mathrm{H}_4$ 8q Löwdin ($t=1/4$, exact `expm`) | (1, 1) | **2.65× / 2.06×** | **4.62× / 4.05×** | **136** vs. 264 (0 cut) |
| $\mathrm{H}_4$ 8q CutOpt ($t=1/4$, exact `expm`) | (1, 2) | **2.49× / 2.15×** | **3.91× / 3.40×** | **100** (0 cut) / **36** (Hybrid, **9.8× vs. Can**) |
| $\mathrm{H}_4$ 8q Canonical (`bch_order=2`, $\Delta^*=0$) | (0, 0) | — | **1.89× / 1.60×** | Same ebits (`0.0257 → 0.0110`) |
| $\mathrm{H}_6$ 12q Löwdin (3 QPU, exact statevector) | (1, 1) | **2.98× / 2.78×** | **5.11× / 4.71×** | 0 extra ebits |
| $\mathrm{LiH}$ 12q CutOpt (exact statevector) | (4, 3) | **5.60× / 4.33×** | **10.64× / 10.03×** | 0 extra ebits |
| $\mathrm{BeH}_2$ 14q Löwdin (exact statevector) | (3, 2) | **3.52× / 3.18×** | **8.91× / 7.69×** | 0 extra ebits |
| $\mathrm{H}_2\mathrm{O}$ 14q Löwdin (exact statevector) | (4, 3) | **5.20× / 4.67×** | **10.72× / 9.87×** | 0 extra ebits |

![Exact Trotter error vs total verified Bell pairs on H4](img/hamilton/fig7_ebits_to_accuracy.svg)

#### 2. Beating Both Pure Entanglement and Official `qiskit-addon-cutting` on Noisy Links

On ab-initio 8q $\mathrm{H}_4$ (Löwdin, $t=1/4$, exact $256\times 256$ density-matrix simulation at $N=10^5$ shots):

- **Pure entanglement ($e=32$/step):** Collapses to state fidelity **`0.2178`** at $F=0.99, m=2$ (128 noisy Bell pairs).
- **Pure circuit cutting (official `qiskit-addon-cutting 0.10.1`):** Cutting all 232 cross-QPU `CX` gates/step incurs $\Gamma^2 = 10^{221.4}$ at $m=0$ and **$10^{885.5}$** at $m=2$ (even optimal Hamiltonian cutting requires $\Gamma^2 \approx 2.9\times 10^9$).
- **`HDH` Exact Knapsack Hybrid:** Holds $\Gamma^2 \le 100$ uniformly for all $m \ge 0$ (`32 → 12` ebits/step at $t=1/4$) and at the noisy-optimal point ($e=8$) lifts 8q $\mathrm{H}_4$ state fidelity by **`+40.2 to +44.8` percentage points** (`0.2178 → 0.6659`, **`2.21×` lower fidelity RMSE**, **`1.45×` lower energy RMSE**).

![Hybrid Knapsack ablation and 8q exact noisy validation](img/hamilton/fig5_localized_hybrid_pareto.svg)

#### 3. Beating 2-Local `QBX`, Circuit-Level `HDH`, and External `PySCF 2.15.0` 16q–20q Workloads

Because `89–94%` of cross-cut molecular Pauli terms exceed 2-local, 2-local `QBX` falls back to CNOT ladders, whereas `HamiltonModel` shrinks live `HDH` hypergraphs by **`23–125×`** and lowers cut cost by **`66–94%`** relative to circuit-level `hdh.Circuit`:

| Workload ($K \times C$) | Basis / Source | Can `QBX` (2-local) | Can `HDH` (Pure) | `CutOpt` Hybrid ($\Gamma^2 \le 100$) | Reduction vs. `QBX` | $E_{\mathrm{prep}}$ |
|---|---|---|---|---|---|---|
| $\mathrm{H}_4$ (8q, $2\times 4$) | STO-3G | 284 | 44 | **11** | **−96.1%** | 8 |
| $\mathrm{H}_6$ (12q, $3\times 4$) | STO-3G | 2436 | 1012 | **31** | **−98.7%** | 20 |
| $\mathrm{LiH}$ (12q, $2\times 6$) | STO-3G | 718 | 34 | **16** | **−97.8%** | 8 |
| $\mathrm{H}_2\mathrm{O}$ (14q, $2\times 7$) | STO-3G | 1527 | 73 | **42** | **−97.2%** | 14 |
| $\mathrm{H}_4$ (16q, $2\times 8$) | **`PySCF` 6-31G** | 2776 | 128 | **24** | **−99.1%** | 8 |
| $\mathrm{H}_8$ (16q, $4\times 4$) | `PySCF` STO-3G | 8272 | 3796 | **73** | **−99.1%** | 40 |
| $\mathrm{LiH}$ AS (16q, $2\times 8$) | **`PySCF` 6-31G** | 456 | 44 | **24** | **−94.7%** | 4 |
| $\mathrm{N}_2$ (20q, $2\times 10$) | `PySCF` STO-3G | 1850 | 124 | **36** | **−98.1%** | 20 |

![Comparison vs QBX and circuit-level HDH](img/hamilton/fig2_ebits_and_hdh_comparison.svg)

#### 4. Deep-$m$ Adaptive RUS & Noisy Photonic Link Crossover

At deep halving depth $m=8$ ($256$ steps), certified $\Pi_k^{\mathrm{meas}}$ Adaptive RUS reduces ideal expected ebits by **`28.7–108.2×`** vs. Fixed-Cat (`13,824 → 127.8` on 12q $\mathrm{H}_6$). Under noisy photonic links, **native weak-entanglement links** (error $\propto H_2(\sin^2\alpha)$) overtake Hybrid-Cat at $m^* = 2\text{–}3$ (retaining **`11.9×` higher survival** on 12q $\mathrm{H}_6$ at $m=6, F=0.999$: `0.845 vs 0.071`), whereas naively consuming full noisy Bell pairs per RUS attempt (**Bell-converted RUS**) performs strictly worse than Hybrid-Cat at every $m$:

![PySCF 16q-20q validation and noisy RUS hardware crossover](img/hamilton/fig9_reviewer_hardening.svg)

#### 5. Joint LOCC, Dynamic `TeleData`, 32q–100q Double Factorization, Photonic Latency, & 40q Block-MPS

`hdh.hamilton` also provides modular passes for large active spaces, dynamic qubit migration, photonic link wall-clock latency, beyond-statevector verification, and parametric variational ansätze:

- **Joint Multi-Gate LOCC Cutting:** Pass `cutting_mode="joint_locc_global"` to `compute_exact_hybrid_pareto` to halve the asymptotic log-overhead exponent from $16\pi\|H_b\|_1$ to $8\pi\|H_b\|_1$ inside the same exact $O(R \cdot E_{\mathrm{tot}})$ Knapsack DP.
- **Dynamic `TeleData` + `TeleGate` Migration:** `optimize_dynamic_teledata_telegate` + `build_dynamic_hamilton_hdh` jointly optimize per-layer `EdgeRole.TELEGATE` costs against inter-layer `EdgeRole.TELEDATA` qubit migrations (`-66.7%` ping-pong Bell pairs on 16q–64q 2D Heisenberg grids, exact live `hdh.passes.cut.cost` match).
- **QPU-Aligned Block-BK & 32q–100q Double Factorization:** `mo_integrals_to_mapped_hamilton_proc(..., mapping="block_bk")` eliminates global Bravyi–Kitaev's `+176%` cross-QPU leakage penalty (`-69.3%` vs. global BK, `-15.3%` vs. JW on 16q 4-QPU $\mathrm{H}_8$), while `compile_distributed_double_factorization` cuts Bell pairs by **`9.1–20.1×`** across real 32q–100q `PySCF` molecules (`H16` 32q through `H50` 100q in `0.16–3.40 s`).
- **Photonic Link-Layer & Distillation Latency:** `benchmark_plan_photonic_wallclock` simulates stochastic optical heralding (`200 Hz–20 kHz`), finite communication buffers $B$, memory $T_2$, and BBPSSW distillation (`3.2–160×` wall-clock speedups).
- **QPU-Aligned Block-MPS Verification (`BlockMPS`):** Coarse-grained QPU-site tensor-network verifier with zero intra-QPU SVDs (`372×` more accurate and `1.9×` faster than C++ 1D MPS on 16q 6-31G $\mathrm{H}_4$, plus exact inter-QPU von Neumann and Rényi-$1/2$ seam entropy $S_{1/2}$).

![32q-100q Double Factorization and photonic link wall-clock latency](img/hamilton/fig11_phase2_100q_and_photonic.svg)

![QPU-Aligned Block-MPS and 16q-40q accuracy verification](img/hamilton/fig10_mps_block_mps_40q.svg)

#### 6. Parametric Distributed Ansätze (`QAOA`, `UCCSD`, & Cut-Aware `ADAPT-VQE`)

Every QAOA cost layer, UCCSD excitation, and ADAPT-VQE pool operator can be compiled **once** into a reusable `HDH` partition and Cat-burst skeleton (`ParametricDistributedAnsatz`), with microsecond angle-aware Joint-LOCC re-allocation at live optimizer parameters $\vec{\theta}$:

```python
from hdh.hamilton import (
    Partition,
    build_qaoa_parametric_ansatz,
    build_uccsd_fermionic_pool,
    run_distributed_adapt_vqe,
)
from hdh.passes.cut import cost as hdh_cut_cost

# Compile-once 16-qubit (4x4 QPU) weighted MaxCut QAOA skeleton
edges = [(i, i + 1, 0.9) for i in range(15)] + [(0, 4, 0.55), (1, 5, 0.05), (2, 6, 0.06)]
part = Partition(tuple(q // 4 for q in range(16)))
qaoa = build_qaoa_parametric_ansatz(16, edges, p_layers=2, capacities=(4, 4, 4, 4), partition=part)

# Re-solve exact Joint-LOCC Knapsack at live angles theta (microseconds!)
snap = qaoa.reallocate_for_parameters([0.22, 0.40, 0.22, 0.40], max_gamma_sq=100.0, cutting_mode="joint_locc_global")
g, psets = qaoa.to_hdh_graph(snap)
q_ebits, n_cut = hdh_cut_cost(g, psets)
assert int(round(q_ebits)) == snap.remaining_cat_ebits
```

On localized 8q $\mathrm{H}_4$ (`2×4` QPUs, 14 iterations), `run_distributed_adapt_vqe(..., comm_penalty=3.0)` beats standard ADAPT-VQE in **both** energy accuracy (`1.34 mHa` chemical accuracy vs. `17.47 mHa`) and communication (`22 → 8` pure Cat-ebits, dropping to **`0` Bell pairs** at $\Gamma^2 = 10.0$ under Joint-LOCC). For QAOA, `build_qaoa_parametric_ansatz` combines exact **König Bipartite Minimum Vertex Cover** Cat-burst anchors (up to `−19.4%` extra pure Bell-pair savings on scale-free hub graphs vs. 1-sided anchors), **complement-aware partitioning**, and **Pairwise / Binary-Tree / Star Hamming-Weight Cat Compression** (`H_G = (w/4) Z_tot^2 - H_{G_bar}`, slashing complete-graph $K_{100}$ `10×10` layers from `9,000` naive CNOTs / `450` König MVC down to **`36` Bell pairs** with zero cutting overhead), plus angle-aware Joint-LOCC cutting (`−90.3%` to `−100%` on weighted clustered MaxCut).

### Scope and Honest Limitations

- **Compact canonical 2nd-order scheduling:** Pass `bch_order=2` to `compile_hamilton_dqc` when targeting 2nd-order symmetric Strang on compact canonical Hamiltonians where $\Delta^*_{O2} = 0$.
- **Hybrid + RUS vs. Pure RUS:** On `CutOpt` inputs, Hybrid Knapsack adds a modest `0.5–3.9%` further saving below Pure Adaptive RUS (compared to `20–52%` on Fixed-Cat hardware) because Adaptive RUS already scales linearly with small weak-block $\ell_1$ norms.
- **Photonic link requirement for RUS:** Adaptive RUS requires native weak-entanglement (or Procrustean) link generation; on fixed-fidelity Bell-pair links without weak-state support, use Hybrid-Cat (`emit_distributed_trotter_step` / `emit_mbqc_trotter_step`).
