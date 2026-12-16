# Distributed Hamiltonian Compilation

`hdh.hamilton` helps you simulate a physical system, such as a molecule or a magnet, on several small quantum processors (QPUs) instead of one large one. It chooses which qubits go on which QPU, and keeps communication between the QPUs low, because that is the slow and noisy part.

This page explains the idea and walks through an example. It assumes you know what a qubit and a gate are, but not any quantum chemistry. If splitting a computation across QPUs is new to you, start with the [introduction to DQC](intro.md). For the methods and benchmark results, see [technical details and benchmarks](hamilton_details.md).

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

> **Cut links are left out of the circuit.** You can pass your choice from step 3 as `emit_distributed_trotter_step(plan, level=4, allocation=choice)`. The circuit then uses fewer Bell pairs, but the cut links are missing from it. HDH tells you how many extra runs cutting would take, but does not generate the extra circuits that make up for the missing links. On its own, the circuit simulates a slightly different system.
>
> For a circuit that is complete by itself, leave `allocation` out. To estimate what a run with cut links would give, use `simulate_noisy_hybrid_schedule`.

### 5. Use it with the rest of HDH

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

print(qaoa.total_pure_cat_ebits)  # 12: Bell pairs without cutting

for angles in ([0.5, 0.4, 0.5, 0.4], [0.1, 0.4, 0.1, 0.4]):
    result = qaoa.reallocate_for_parameters(angles, max_gamma_sq=100)
    print(result.remaining_cat_ebits)  # 4, then 0
```

The circuit has two angles per layer, and the first of each pair controls the interactions. With the larger value, 4 of the 12 Bell pairs are still needed. With the smaller one, every link is weak enough to cut.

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

Most are described in the [API reference](api.md), and their results in [technical details and benchmarks](hamilton_details.md).

---

## Limits to know about

- **Cut links are not turned into circuits.** See the note in step 4.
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
