# Computational models

Quantum computation can be performed with various computational models that have different instruction sets, such as quantum circuits (which perform computation through gates) or measurement based patterns (which perform computation through corrections).
The diversity between these models can be attributed to hardware constraints as well as to the age of the field.
Although they are all equivalent and computations can theoretically be translated accross them, this process is inneficient and hard to due to a lack of clear set of cross-model translators.  

HDHs were designed to abstract all the models into a unified framework.
As such, they are model agnostic and can be constructed from any set of instructions.
Specific model classes can be found under the ```hdh/models``` folder.
To facilitate the usage of HDHs, the library has a set of embedded model mappings which translate instruction sets from popular quantum computational models into reusable HDH motifs.
You can find details and examples of how to use these model classes and SDK converters bellow.

### Circuits
The circuit model is among the most widely adopted paradigms of quantum computation, particularly in implementations on industrial quantum hardware (with the notable exception of photonic qubits).
Quantum circuits are a universal model of computation.

They form the foundation of many leading quantum software packages, including 
[Qiskit](https://www.ibm.com/quantum/qiskit), 
[OpenQASM](https://openqasm.com), 
[Cirq](https://quantumai.google/cirq), 
[Amazon Braket SDK](https://docs.aws.amazon.com/braket/), 
and [PennyLane](https://pennylane.ai);
which you can directly map to the librarys' ```Circuit``` class and then to HDHs (see examples of how to use these converters bellow).

A quantum circuit is composed of a sequence of quantum gates applied to a set of qubits (commonly represented as horizontal wires). Gates, visualized as boxes placed on these wires, may act on one or multiple qubits.
Single-qubit gates correspond to rotations of the qubit’s state vector on the Bloch sphere.
For example, a Z-rotation by angle 
π rotates the state vector by 
π radians about the z-axis.

Multi-qubit gates, such as controlled-X (CX), act conditionally on one qubit’s state and thereby create dependencies among qubits. For instance, a CX gate applies an X gate to the target qubit only if the control qubit is in the 
∣1⟩ state.
Such gates generate entanglement, as discussed in the [introduction to DQC](intro.md).

Beyond static gates, circuits also support classically conditioned operations.
For example, an IfElse construct applies one subcircuit if a specified classical register holds a given value and another subcircuit otherwise. This enables hybrid quantum–classical flow control within circuits.

Finally, measurement operations project qubits into classical bits, irreversibly collapsing their quantum state.

The goal of HDHs is to make explicit the transformations induced by all gates and measurements, enabling large circuits to be partitioned into smaller, distributable subcircuits.
Mapping a quantum circuit into an HDH involves applying the correspondences summarized in the table below:

![Circuitmappings](img/circuitmappings.png){ width=300 }

Bellow is an example of how to build a circuit using the library’s ```Circuit``` class and map it to an HDH:
```python
import hdh
from hdh.models.circuit import Circuit
from hdh.visualize import plot_hdh

circuit = Circuit()

# Set of instructions
circuit.add_instruction("ccx", [0, 1, 2])
circuit.add_instruction("h", [3])
circuit.add_instruction("h", [5])
circuit.add_instruction("cx", [3, 4])
circuit.add_instruction("cx", [2, 1])
circuit.add_instruction("measure", [5])

circuit.add_conditional_gate(5, 4, "x") 

circuit.add_instruction("cx", [0, 3])
circuit.add_instruction("measure", [2])
circuit.add_instruction("measure", [4])

hdh = circuit.build_hdh() # Generate HDH
fig = plot_hdh(hdh) # Visualize HDH
```

This code is equivalent to the following circuit:
![Circuit](img/circex.svg){ width=300 }

Which is mapped to HDH:
![CircuitHDH](img/circexend.svg){ width=500 }

The HDH is composed of the motifs shown in the mapping table, appearing in the temporal order of computation and indexed by the qubits they abstract.
Note that a qubit is not initialized until the timestep immediately preceding its first operation.

### MBQC patterns

Measurement based quantum computing is one of the alternative universal models to quantum circuits [[3](https://arxiv.org/abs/quant-ph/0108118)].
It can be implemented on photonic quantum computers, as is often paired alongside fusion gates [[4](https://arxiv.org/abs/2101.09310)].
MBQC patterns consist of 4 types of operations [[5](https://arxiv.org/abs/0704.1263)]:

* N: Auxiliary state preparations 

* E: Entaglement operations

* M: Measurements

* C: Corrections

You can write, optimise and simulate these patterns with [Graphix](https://graphix.readthedocs.io), and map them directly to HDHs ([see how below](#graphix-patterns)).

Intuitively, MBQC patterns can be thought of as large cluster states built from entangled nodes.
The computation proceeds by measuring these nodes in sequence, where later measurement bases are adapted according to the outcomes of earlier ones.
Measurement based patterns may look like this (taken from [6](https://arxiv.org/pdf/0807.4154)):
![MBQC](img/mbqc_pattern.png){ width=300 }. Here the N operations form the nodes, and E operations make the Edges. 
Time flows from left to right; and the angles (0, π/8) correspond to correction angles.
Equivalences between circuit gates and MBQC patterns can be drawn (in this case squares = output qubits) [[6](https://arxiv.org/pdf/0807.4154)]:

![MBQC](img/equivmbqc.png){ width=600 }

But they are not necessarily the most efficient use of the model.
Many MBQC native algorithms have been proposed [[7](https://arxiv.org/abs/2310.13524),[8](https://arxiv.org/abs/2305.10742)], and the model is very compatible with various error correction techniques.
If you'd like a more in depth tutorial on the model we recommend this [pennylane tutorial on MBQC](https://pennylane.ai/qml/demos/tutorial_mbqc). 

Distribution of MBQC patterns can be confused with the partitioning of the substrate cluster state over which they are computed (the network you see).
This is a valid method for partitioning the computation, but it is not the one that HDHs offer.
As in the circuit model, HDHs abstract the operations performed during the computation (atop the cluster or during cluster generation) in a way that reflects not only their entanglement dependencies but also their temporal dependencies (aka the order in which they are performed).
Mapping MBQC patterns to HDHs is relatively simple:

```python
import hdh
from hdh.models.mbqc import MBQC
from hdh.visualize import plot_hdh

mbqc = MBQC()

# Set of instructions
mbqc.add_operation("N", [], "q0")
mbqc.add_operation("N", [], "q1")
mbqc.add_operation("E", ["q0", "q1"], "q1")
mbqc.add_operation("M", ["q0"], "c0")
mbqc.add_operation("C", ["c0"], "q2")

hdh = mbqc.build_hdh() # Generate HDH
fig = plot_hdh(hdh) # Visualize HDH

```

This code generates HDH:
![mbqc](img/mbqccode.svg){ width=600 }

Unlike in the circuit model, MBQC pattern operations are not "automatically" assigned to the ```q_``` and ```c_``` naming conventions.
This is because a node in an MBQC pattern doesn't necessarily directly correspond to a qubit. 
For simplicity we have made it so in the example above, but feel free to name them something else.
Note that if you do the visualize function may play some tricks on you depending on the version of the library you are working with.

The angle of a measurement often depends on earlier outcomes. List those outcomes after the measured qubit, and the HDH will show that they have to be sent there:

```python
mbqc.add_operation("M", ["q1", "c0"], "c1")  # measure q1, at an angle that depends on c0
```

This is the corresponding motif to operation mapping table for the MBQC model:
![mbqc](img/mbqtable.png){ width=300 }

#### Graphix patterns

``from_graphix`` turns a [Graphix](https://graphix.readthedocs.io) pattern into an HDH, and ``to_graphix`` turns it back.
The examples below were run with Graphix 0.4.1, which needs Python 3.11 or later. To use the same version:

```bash
pip install 'hdh[graphix]' 'graphix==0.4.1'
```

Here is a small pattern, a rotation of one qubit, drawn first by Graphix and then as an HDH:

```python
from graphix import Circuit
from graphix.pattern import DrawPatternAnnotations
from hdh.converters import from_graphix
from hdh.visualize import plot_hdh

circuit = Circuit(1)
circuit.rx(0, 0.25)  # Graphix angles are in units of π
pattern = circuit.transpile().pattern

pattern.draw(annotations=DrawPatternAnnotations.XZCorrections, filename="graphix_pattern.svg")

hdh = from_graphix(pattern) # Generate HDH
plot_hdh(hdh, save_path="graphix_hdh.svg") # Visualize HDH
```

| Drawn by Graphix | The same pattern as an HDH |
|:---:|:---:|
| [![The pattern drawn by Graphix](img/graphix_pattern.svg){ width=270 }](img/graphix_pattern.svg) | [![The same pattern as an HDH](img/graphix_hdh.svg){ width=430 }](img/graphix_hdh.svg) |

Time runs from left to right in both (click a figure to see it at full size). Each part of the Graphix drawing has a counterpart in the HDH:

| In the Graphix drawing | In the HDH |
|---|---|
| Nodes 0, 1 and 2 | Qubits ``q0``, ``q1`` and ``q2``, in black on rows 0, 1 and 2 |
| Dashed lines (entanglement) | Black lines between two rows |
| Measurements of nodes 0 and 1 | Outcomes ``c0`` and ``c1``, in orange |
| Red arrow from 0 to 1 | ``c0`` to ``c1``: the second measurement depends on the first |
| Red arrow from 1 to 2 | ``c1`` to ``x2``: an X correction on node 2 |
| Green arrow from 0 to 2 | ``c0`` to ``z2``: a Z correction on node 2 |

Once a pattern is an HDH, you can partition it across devices like any other:

```python
from graphix import Circuit
from hdh.converters import from_graphix, to_graphix
from hdh.passes.cut import compute_cut, cost

circuit = Circuit(3)
circuit.h(0)
circuit.cnot(0, 1)
circuit.cnot(1, 2)
pattern = circuit.transpile().pattern

hdh = from_graphix(pattern)
partitions, _ = compute_cut(hdh, k=2, cap=6)
cz_gates, outcomes = cost(hdh, partitions)
print("CZ gates between devices:", cz_gates) # 2.0
print("Steps that need an outcome from another device:", outcomes) # 1.0

same_pattern = to_graphix(hdh) # Back to Graphix
```

``to_distributed_graphix`` then turns the partitioned HDH into one Graphix pattern that runs across those devices. Here it is on the small pattern from before, with nodes 0 and 1 on device A and node 2 on device B:

```python
from graphix import Circuit
from hdh.converters import from_graphix, to_distributed_graphix

circuit = Circuit(1)
circuit.rx(0, 0.25)
pattern = circuit.transpile().pattern

hdh = from_graphix(pattern)
partitions = [{"q0", "q1"}, {"q2"}] # or the ones from compute_cut
distributed = to_distributed_graphix(hdh, partitions)

print("Entangled pairs shared between devices:", distributed.ebits) # 1
print("Measurement outcomes sent between devices:", distributed.classical_bits) # 4
state = distributed.pattern.simulate() # Same result as the original pattern

# Draw both, with the device next to each node's number
labels = {node: f"{node}{'AB'[device]}" for node, device in distributed.device_of.items()}
before = {node: labels[node] for node in (0, 1, 2)}
pattern.draw(
    annotations=None, node_labels=before, filename="graphix_before.svg"
)
distributed.pattern.draw(
    annotations=None, node_labels=labels, filename="graphix_distributed.svg"
)
```

| The original pattern | Split across devices A and B |
|:---:|:---:|
| [![The original pattern, with nodes 0 and 1 on device A and node 2 on device B](img/graphix_before.svg){ width=300 }](img/graphix_before.svg) | [![The distributed pattern, with nodes 3 and 4 between nodes 1 and 2](img/graphix_distributed.svg){ width=400 }](img/graphix_distributed.svg) |

Nodes 1 and 2 are on different devices, so they can't be entangled directly. Nodes 3 and 4, in blue, do it for them: they are an entangled pair shared by the two devices, and the only link between A and B. Measuring them leaves nodes 1 and 2 entangled, once each device has told the other its outcome. Those are 2 of the 4 outcomes sent. The other 2 are the outcomes of nodes 0 and 1, which the corrections on node 2 need.

If the partition moves a qubit from one device to another, it is teleported there, which also takes one shared pair and two outcomes. ``distributed.communications`` lists every transfer.

If you use Graphix's ``remove_pauli_measurements`` to shrink a pattern, do it before ``from_graphix``. On the distributed pattern it would remove the shared pairs, and entangle qubits on different devices directly.

``to_graphix`` also accepts the patterns HDH makes for [Hamiltonians](hamilton.md), so you can simulate or optimise them with Graphix:

```python
from graphix.states import BasicStates
from hdh.converters import to_graphix
from hdh.hamilton import HamiltonProc, compile_hamilton_dqc, emit_mbqc_trotter_step

proc = HamiltonProc.from_pauli_list([("XX", 0.1), ("YY", 0.1), ("ZI", 0.2)])
plan = compile_hamilton_dqc(proc, capacities=(1, 1))

pattern = to_graphix(emit_mbqc_trotter_step(plan))
state = pattern.simulate(input_state=BasicStates.ZERO)  # Graphix starts in |+> otherwise
```

An HDH you build by hand with the ``MBQC`` class can't be converted to Graphix, because it doesn't record measurement angles.


### Quantum walks 
Quantum walks are another universal model of quantum computation [[9](https://arxiv.org/abs/0806.1972)].
Like quantum circuits, quantum walks can be expressed using different sets of unitary operations and are universal for quantum computation. 
However, unlike circuits, quantum walks are not inherently defined in terms of gate sequences, they are abstract evolution models that can be implemented via gates or analog dynamics depending on the platform.

They come in various forms, typically categorized as discrete-time or continuous-time variants [[10](https://arxiv.org/abs/2404.04178)].
In discrete-time walks (DTQW), evolution proceeds in steps using a coin operator and a shift operator; while continuous-time walks (CTQW) evolve directly under a Hamiltonian.

In both cases, the key idea is that the walker’s amplitude spreads across positions in superposition, creating interference patterns that can be harnessed for computation.
This interference, guided by the chosen coin or Hamiltonian, allows quantum walks to implement algorithms and decision processes that outperform their classical counterparts.
Unlike classical random walks, where probabilities govern independent step outcomes, quantum walks evolve coherently under unitary dynamics, so amplitudes rather than probabilities interfere.
Perhaps a useful visualisation of this is to view quantum walks as waves spreading across all paths simultaneously, 
as per the image bellow (taken from [[11](https://arxiv.org/abs/0811.1795)]), 
where the two peaks of the amplitude distribution at the final row can be seen at the edges, in contrast to the central Gaussian-like spread (red) of the classical walk:

![qw](img/qw.png){ width=300 }

The reason why the distributions are different is that in a classical walk, each step is an independent random choice. Adding them up gives a binomial distribution, which converges to a Gaussian around the center.
In a quantum walk, the walker is in a superposition of paths. At each step, amplitudes for moving left or right interfere.
Constructive interference pushes weight toward the outer edges, while destructive interference cancels amplitudes near the center.
As a result, the probability distribution spreads ballistically (linearly with the number of steps) rather than diffusively (square root of steps), and peaks form at the farthest positions the walker can reach.

You can map QW to HDHs as per: 

```python
import hdh
from hdh.models.qw import QW
from hdh.visualize import plot_hdh

qw = QW()

# Set of instructions
q0 = "q0"  
q1 = qw.add_coin(q0)         
q2 = qw.add_shift(q1)        
qw.add_measurement(q2, "c0")

hdh = qw.build_hdh() # Generate HDH
fig = plot_hdh(hdh) # Visualize HDH
```
This code generates HDH:
![qwhdh](img/qwhd.svg){ width=600 }

This is the corresponding motif to operation mapping table for the QW model:
![qw](img/qwtable.png){ width=500 }

Bellow you can find a short explanation explaining the differences between DTQW and CTQW implementations.
If you're interested in QW, we recommend [this book](http://ndl.ethernet.edu.et/bitstream/123456789/73178/1/277.pdf).

#### Discrete Time Quantum Walks

A DTQW is made up of a set of timed operations imposed by its coin and walker.
If we where to equate this to the NEMC format for MBQC, DTQW operations would be of two types:

* Coin: local unitaries acting on internal degrees of freedom at each position, e.g., internal "spin" or coin states,
* Shift: conditional displacements of walker states in position space based on the coin state.


The outputs of each coin toss serve as inputs to the subsequent shift.
A DTQW is "valid" if all operations can be sequentially ordered.

Their mapping to HDHs is straightforward:
inputs and outputs align naturally with state nodes, while coin and shift operations correspond to channel hyperedges.
In practice, each coin operation introduces a local unitary hyperedge attached to the state node representing the walker’s internal degree of freedom at a given time.
Each shift operation then acts as a conditional hyperedge spanning the relevant position nodes, effectively redirecting walker states according to the coin outcome.
Because HDHs are time-respecting, the sequential interplay of coin and shift steps is preserved explicitly, making the walk’s evolution appear as an alternating pattern of local and conditional hyperedges across timesteps.

#### Continuous Time Quantum Walks

In contrast, CTQWs describe physical evolution over time under a Hamiltonian and do not, by themselves, constitute a universal computational model.
They lack a well-defined, manipulable set of time-indexed operations.
Nonetheless, CTQWs can still be mapped to HDH constructions by interpreting their continuous evolution as a resource-driven process.
HDHs, as an abstraction, can accommodate this by using dedicated predictive constructs to represent these operations.
Nonetheless the library expect discrete time walks.
In other words ir is possible to discretize the CTQW, and map it using the DTQW mapping, whilst setting each operation to the predicted type. But this library does not do this for now.
This logic can be extended to other prominent quantum frameworks, such as adiabatic quantum computing, which likewise lack native representations of sequential logical operations but can still be encoded into HDHs by discretizing their dynamics and treating them as structured evolution patterns.

### Quantum cellular automata

Finally, the last model currently compatible with the HDH library is QCA (Quantum cellular automaton).
QCAs originally arose as an
alternative paradigm for quantum computation, though more recently they have found
application in understanding topological phases of matter and have been proposed as
models of periodically driven (Floquet) quantum systems [[12](https://quantum-journal.org/papers/q-2020-11-30-368/pdf/)].
A QCA consists of a lattice of cells, each holding a finite-dimensional quantum state, whose evolution is defined by repeated application of local, translation-invariant rules.
They are basically the equivalent of Cellular Automatons, which are beautifully described in [Wolfram MathWorld](https://mathworld.wolfram.com/CellularAutomaton.html) as:
a collection of "colored" cells on a grid of specified shape that evolves through a number of discrete time steps according to a set of rules based on the states of neighboring cells.
In QCAs evolution ensure that information propagates only within a bounded neighborhood per time step, enforcing causality and making QCAs suitable for modeling distributed quantum dynamics.
Similarly to quantum walks, their dynamics can be reduced to two core operations:

* Unitary updates: local reversible transformations that map a neighborhood $A$ to output cells $B$, preserving causality and unitarity,
* Swap or shift layers: structural steps to rearrange or relabel cell contents for staggered updates.

You can think of QCA operation evolution as a slow conquer of a substrate lattice:![qca](img/qcasqaureswithtime.png){ width=300 }

They can be mapped to HDHs through: 
```python
import hdh
from hdh.models.qca import QCA
from hdh.visualize import plot_hdh

# Topology of lattice over which QCA will evolve
topology = {
    "q0": ["q1", "q2"],
    "q1": ["q0"],
    "q2": ["q0"]
}

measurements = {"q1", "q2"}

qca = QCA(topology=topology, measurements=measurements, steps=3)
hdh = qca.build_hdh() # Generate HDH
fig = plot_hdh(hdh) # Visualize HDH
```
This code generates HDH:
![qca](img/qca.svg){ width=600 }

This is the corresponding motif to operation mapping table for the QCA model:
![qca](img/qcatable.png){ width=450 }

# Built in Converters
The library currently has converters from 

* [Qiskit](https://www.ibm.com/quantum/qiskit), 
* [OpenQASM](https://openqasm.com), 
* [Cirq](https://quantumai.google/cirq), 
* [Amazon Braket SDK](https://docs.aws.amazon.com/braket/), 
* [PennyLane](https://pennylane.ai),
* and [Graphix](https://graphix.readthedocs.io), for MBQC patterns ([see the examples above](#graphix-patterns)).

These converters take in computations written in these languages/SDKs and transform them into relevant HDHs.
They can be used as follows:

```python 
import hdh
import qiskit
from qiskit import QuantumCircuit
from hdh.converters import from_qiskit
from hdh.visualize import plot_hdh
from hdh.passes.cut import compute_cut, cost, partition_size, compute_parallelism_by_time

# Qiskit circuit
qc = QuantumCircuit(3)
qc.h(0)
qc.cx(0, 1)
qc.ccx(1, 2, 0)
qc.measure_all()

hdh_graph = from_qiskit(qc) # Generate HDH
fig = plot_hdh(hdh_graph) # Visualize HDH
```

### Turning a partitioned HDH into a distributed circuit

``to_distributed_qiskit`` builds one runnable Qiskit circuit from an HDH and a partition. It computes the same thing as the original circuit, but only Bell pairs and classical bits cross between QPUs:

```python
from qiskit import QuantumCircuit
from hdh.converters import from_qiskit, to_distributed_qiskit
from hdh.passes.cut import compute_cut

qc = QuantumCircuit(4, 4)
qc.h(0)
qc.cx(0, 1)
qc.cx(1, 2)
qc.cx(2, 3)
qc.measure(range(4), range(4))

hdh = from_qiskit(qc)
partitions, cut_cost = compute_cut(hdh, k=2, cap=3)

distributed = to_distributed_qiskit(hdh, partitions)
print(distributed.circuit.draw())
print(f"{distributed.ebits} Bell pairs, {distributed.classical_bits} classical bits")
for transfer in distributed.communications:
    print(transfer)
```

Each cut is replaced by a communication primitive, teledata or telegate. Both use one Bell pair (the gate labelled "bell", the only one acting across QPUs) and two classical bits.

**Teledata** moves a qubit to another QPU, when the partition assigns it to different QPUs over time. After the two corrections, ``bell_b`` holds the state that ``state`` had:

![Teledata circuit](img/teledata.svg){ width=700 }

**Telegate** runs a gate across two QPUs while its control stays where it is. The first measurement and correction make ``bell_b`` a copy of the control, which then controls the gate locally on QPU B; the second ones undo the copy. Here the gate is a CNOT, but gates without a control, such as ``rxx``, ``ryy`` and ``ecr``, can use it too:

![Telegate circuit](img/telegate.svg){ width=700 }

To get these circuits in Qiskit:

```python
from qiskit.circuit.library import ZGate
from hdh.passes.primitives import teledata, telegate

print(teledata().draw())
print(telegate().draw())         # remote CNOT
print(telegate(ZGate()).draw())  # remote CZ
```

By default the option needing fewest Bell pairs is chosen for each gate; pass ``primitives=["teledata"]`` or ``primitives=["telegate"]`` to allow only one. Telegate alone can't move a qubit, so it needs a partition that keeps every qubit on one QPU, such as the bins from ``metis_telegate``, and gates that can use it (a ``swap`` can't).

In the circuit, QPU ``i`` owns the registers ``qpu<i>`` (its qubits) and ``qpu<i>_comm`` (its Bell pair halves, which come on top of the capacity given to the partitioner). ``distributed.to_hdh()`` returns the distributed circuit as an HDH, along with the nodes of each QPU.

### Sharing Bell pairs between gates

By default, every cut gate gets its own Bell pair. But if a qubit controls several gates on the same other QPU, one pair can serve all of them. Turn this on with ``share_pairs=True``:

```python
from qiskit import QuantumCircuit
from hdh.converters import from_qiskit, to_distributed_qiskit

qc = QuantumCircuit(3)
qc.cx(0, 1)
qc.cx(0, 2)

hdh = from_qiskit(qc)
partitions = [{"q0"}, {"q1", "q2"}]  # qubit 0 on one QPU, qubits 1 and 2 on the other

separate = to_distributed_qiskit(hdh, partitions)
shared = to_distributed_qiskit(hdh, partitions, share_pairs=True)
print(separate.ebits, shared.ebits)  # 2 1
print(shared.circuit.draw())
```

It works like telegate above, except that ``bell_b``, the copy of the control, is used for both CNOTs before it is undone:

![One Bell pair for two CNOTs](img/shared_pair.svg){ width=700 }

A copy works until its qubit changes: when the qubit is measured, moves to another QPU, or takes part in a gate as more than a control. After that, the next gate needs a new pair.

How much this saves depends on the circuit. It is a lot for the quantum Fourier transform (QFT), where every qubit controls many gates. With half of the qubits on each QPU:

| Circuit | Bell pairs | With ``share_pairs=True`` |
|---|---|---|
| 8-qubit QFT | 16 | 4 |
| 16-qubit QFT | 64 | 8 |

Sharing never uses more Bell pairs, but there are two things to know:

* **It needs more communication qubits.** A copy takes up a qubit in ``qpu<i>_comm`` until its last gate. For the 16-qubit QFT, one QPU needs 8 of these qubits instead of 1. Copies also wait longer, and real qubits lose coherence while they wait.
* **``cost`` doesn't know about it.** ``cost`` counts every cut link, and cutters such as ``compute_cut`` minimise that count. To see which of two partitions needs fewer Bell pairs with sharing, build both circuits and compare their ``ebits``.

### Simulating noisy links

Links between QPUs are usually much noisier than the gates inside them. ``distributed.noise_model`` sets both levels separately, for simulation with [Qiskit Aer](https://qiskit.github.io/qiskit-aer/) (``pip install 'hdh[aer]'``). Continuing the example above:

```python
from qiskit import transpile
from qiskit.result import marginal_counts
from qiskit_aer import AerSimulator

for fidelity in (1.0, 0.95, 0.8):
    noise = distributed.noise_model(bell_fidelity=fidelity, gate_error=0.001, readout_error=0.001)
    simulator = AerSimulator(noise_model=noise)
    result = simulator.run(transpile(distributed.circuit, simulator), shots=10_000).result()

    # Keep the 4 bits of the original circuit, which come before the corrections.
    counts = marginal_counts(result, range(4)).get_counts()
    good = counts.get("0000", 0) + counts.get("1111", 0)
    print(f"Bell pair fidelity {fidelity}: {good / 10_000:.1%} of shots are valid GHZ outcomes")
```

* ``bell_fidelity`` is the fidelity of the Bell pairs shared between QPUs, from 1 (perfect) to 0.25 (pure noise). Give one value for every link, or one per link: ``{(0, 1): 0.95, (1, 2): 0.9}``.
* ``gate_error`` is the average error rate of two-qubit gates inside a QPU.
* ``readout_error`` is the probability that a measurement gives the wrong bit. It also affects the measurements made by teledata and telegate.

Gate and link errors are modelled as depolarizing noise. Single-qubit gates are ideal, and qubits don't lose coherence while they wait for a link. The result is an ordinary Aer ``NoiseModel``, so you can add other errors to it. Always transpile the circuit for the simulator, as above, and build a new noise model for each distributed circuit, because it depends on which QPU each qubit is on.

### Getting only the local part of each partition

``partitions_to_qiskit`` returns one Qiskit ``QuantumCircuit`` per QPU with only the gates whose qubits are entirely local to that partition. Cross-partition gates are left out, so together these circuits don't compute what the original did.

```python
from qiskit import QuantumCircuit
from hdh.converters import from_qiskit, partitions_to_qiskit
from hdh.passes.cut import compute_cut

# 1. Build and convert a Qiskit circuit
qc = QuantumCircuit(4)
qc.h(0)
qc.cx(0, 1)
qc.cx(1, 2)
qc.cx(2, 3)

hdh = from_qiskit(qc)

# 2. Partition into k=2 QPUs with a capacity of 3 qubits each
# (cap must leave the greedy heuristic some slack above n_qubits/k to find a
# feasible assignment; compute_cut raises RuntimeError if it can't)
partitions, cut_cost = compute_cut(hdh, k=2, cap=3)
print(f"Cut cost: {cut_cost} cross-partition edges")

# 3. Recover one Qiskit sub-circuit per partition
sub_circuits = partitions_to_qiskit(hdh, partitions)

for i, sub_qc in enumerate(sub_circuits):
    print(f"\n--- Partition {i} ---")
    print(f"  Qubits (circuit size): {sub_qc.num_qubits}")
    print(f"  Gates: {len(sub_qc.data)}")
    print(sub_qc.draw())
```

### Turning an HDH back into a circuit or pattern

If you don't need to partition, you can convert an HDH straight back. Which converter to use depends on what the HDH was made from:

| Your HDH came from | Convert it back with |
|---|---|
| A circuit | ``to_qiskit`` or ``to_pennylane`` |
| A Graphix pattern | ``to_graphix`` ([see the examples](#graphix-patterns)) |
| A Hamiltonian | The functions in the [Hamiltonian guide](hamilton.md) |
| The ``MBQC``, ``QW`` or ``QCA`` classes | Not possible yet |

HDHs from the ``MBQC``, ``QW`` and ``QCA`` classes can't be converted because they don't record the angles or gates.

Here is an example with Qiskit:

```python
from qiskit import QuantumCircuit
from hdh.converters import from_qiskit, to_qiskit

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

hdh = from_qiskit(qc)
qc_reconstructed = to_qiskit(hdh)
print(qc_reconstructed.draw())
```

**Which gates come back?** All of Qiskit's standard gates, with their angles. Every angle needs a value, so a circuit with a Qiskit ``Parameter`` gives an error until you set it with ``assign_parameters``.

Gates that you define yourself, or from a matrix, give an error, because an HDH only stores the name, angles and qubits of each gate. Break them into standard gates first:

```python
from qiskit import QuantumCircuit
from hdh.converters import from_qiskit, to_qiskit

qc = QuantumCircuit(2)
qc.unitary([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], [0, 1])

hdh = from_qiskit(qc.decompose()) # without decompose(), to_qiskit gives an error
print(to_qiskit(hdh).draw())
```

**Can I change SDK on the way?** Yes. You can import a circuit from Qiskit, OpenQASM, PennyLane, Cirq or Amazon Braket, and convert it to Qiskit or PennyLane. For example, from Cirq to Qiskit:

```python
import cirq
from hdh.converters import from_cirq, to_qiskit

a, b = cirq.LineQubit.range(2)
circuit = cirq.Circuit(cirq.H(a), cirq.Z(b)**0.25, cirq.CNOT(a, b), cirq.rx(0.3)(b))

print(to_qiskit(from_cirq(circuit)).draw())
```

The new circuit does the same as the original, but some gates have another name. Here, ``cirq.Z(b)**0.25`` becomes a ``t`` gate. A one-qubit gate that has no name in Qiskit becomes a ``u`` gate, which can be any one-qubit gate.

If the SDK you convert to doesn't have one of the gates, such as ``cirq.SWAP**0.5`` in Qiskit, you get an error.

**Can a gate depend on a measurement?** Yes, if it runs when one measurement gives 1. Write it like this:

| SDK | Run X on qubit 1 if the measurement gives 1 |
|---|---|
| Qiskit | ``with qc.if_test((qc.clbits[0], 1)): qc.x(1)`` |
| PennyLane | ``qml.cond(m, qml.PauliX)(1)`` |
| Cirq | ``cirq.X(b).with_classical_controls("m")`` |

The condition doesn't make a gate cheaper to distribute. A CNOT between two devices needs the same quantum link whether or not it depends on a measurement.

An HDH can't store other conditions, so importing them gives an error. Examples are "if the result is 0", if/else, and conditions on several measurements. The same goes for loops and ``switch`` in Qiskit, and for measurements that change or select their result, such as ``invert_mask`` in Cirq or ``postselect`` in PennyLane.

If you use a circuit converter on an HDH that isn't of a circuit, you get an error that names the first step it can't convert.

### Hamiltonians (`HamiltonModel` & `hdh.hamilton`)

Continuous-time Hamiltonian simulation $U(t) = e^{-2\pi i H t}$ can be represented directly at the symbolic Pauli-Hamiltonian level using `HamiltonModel` (`hdh.models.hamilton`) and the certified distributed compiler in `hdh.hamilton`. Rather than lowering to CNOT ladders before partitioning, each $k$-local Pauli term or compressed cross-cut block becomes a compact hyperedge carrying exact TeleGate Bell-pair weights (`EdgeRole.TELEGATE`) or quasiprobabilistically cut local-operation correlations (`Realisation.PREDICTED`):

```python
from hdh.hamilton import (
    Dyadic,
    HamiltonProc,
    compile_hamilton_dqc,
    compute_exact_hybrid_pareto,
    emit_distributed_trotter_step,
    emit_mbqc_trotter_step,
)
from hdh.models.hamilton import HamiltonModel, partition_to_hdh_sets
from hdh.passes.cut import cost

proc = HamiltonProc.from_pauli_list([("XXII", 0.25), ("IIZZ", 0.125), ("IXXI", 0.25), ("ZIIZ", 0.01)])
plan = compile_hamilton_dqc(proc, capacities=(2, 2))
alloc = compute_exact_hybrid_pareto(plan).best_for_budget(max_gamma_sq=100.0)

graph = HamiltonModel.from_hybrid_plan(plan, alloc).build_hdh()
q_ebits, n_cut_blocks = cost(graph, partition_to_hdh_sets(graph, plan.partition))

qiskit_out = emit_distributed_trotter_step(plan, level=2, allocation=alloc)
mbqc_out = emit_mbqc_trotter_step(plan, level=2, allocation=alloc)
```

For a plain-language guide with a worked example, see [Distributed Hamiltonian Compilation](hamilton.md). For the architecture diagram and benchmarks against `Paulihedral+AutoComm`, `QBX`, `qiskit-addon-cutting`, and circuit-level `HDH`, see [technical details and benchmarks](hamilton.md#technical-details-and-benchmarks).

---

# Make your own instruction set

Beyond the given models and converters, you can also make your own model class by defining the desired HDH motif construction.
A good rule of thumb is to consider inputs and outputs of operations as nodes and the operations themselves as hyperedges.

A model is any class with a ``build_hdh()`` method that returns an ``HDH``; it then satisfies the ``hdh.models.Model`` protocol without inheriting from anything.
Create each node with ``hdh.add_node(wire, time, node_type)`` and connect them with ``hdh.add_hyperedge(nodes, edge_type, name=...)``:

```python
from hdh import HDH

class Bell:
    """Prepare a Bell pair and measure one half."""

    def build_hdh(self) -> HDH:
        hdh = HDH()
        a0, b0 = hdh.add_node("a", 0), hdh.add_node("b", 0)
        a1, b1 = hdh.add_node("a", 1), hdh.add_node("b", 1)
        hdh.add_hyperedge({a0, b0, a1, b1}, "q", name="entangle")
        m = hdh.add_node("m", 2, "c")
        hdh.add_hyperedge({a1, m}, "c", name="measure")
        return hdh
```

The existing models are good references, starting with
[``hdh/models/circuit.py``](https://github.com/grageragarces/HDH/blob/main/hdh/models/circuit.py).
To check a new model against the same invariants as the built-in ones, add it to the registry in ``tests/test_model_protocol.py``; see [CONTRIBUTING.md](https://github.com/grageragarces/HDH/blob/main/CONTRIBUTING.md#adding-a-computational-model).
