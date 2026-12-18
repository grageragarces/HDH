
![HDH Logo](https://raw.githubusercontent.com/grageragarces/hdh/main/miscellaneous/img/logo.png)

# Hybrid Dependency Hypergraphs for Quantum Computation

<p style="text-align:center">
  <a href="https://pypi.org/project/hdh/">
    <img src="https://badge.fury.io/py/hdh.svg" alt="PyPI version">
  </a>
  · 
  <a href="https://grageragarces.github.io/HDH/">
    <img src="https://img.shields.io/badge/docs-online-blue" alt="Docs">
  </a>
  · 
  <a href="https://unitary.foundation">
    <img src="https://img.shields.io/badge/Supported%20By-UNITARY%20FOUNDATION-brightgreen.svg?style=for-the-badge" alt="Unitary Foundation">
  </a>
  · 
  <a href="https://doi.org/10.5281/zenodo.24083992"><img src="https://zenodo.org/badge/989576103.svg" alt="DOI"></a>
  · MIT Licensed
  <br><br>
</p>

<!-- Documentation can be found at: https://grageragarces.github.io/HDH/ -->

---

## What is a HDH?

**HDH (Hybrid Dependency Hypergraph)** is an intermediate directed hypergraph-based representation designed to encode the dependencies arising in any quantum workload.
It provides a unified structure that makes it easier to:

- Translate quantum programs (e.g., a circuit or a mbqc pattern) into a unified hypergraph format
- Analyze and visualize the logical and temporal dependencies within a computation
- Partition workloads across devices, taking into account hardware and network constraints

---

## Current Capabilities

- Qiskit, Braket, Cirq and Pennylane circuit mappings to HDHs
- Graphix measurement pattern (MBQC) mappings to and from HDHs
- OpenQASM 2.0 file parsing  
- Model-specific abstractions for:
  - Quantum Circuits
  - Measurement-Based Quantum Computing (MBQC)
  - Quantum Walks
  - Quantum Cellular Automata (QCA)
  - Symbolic Hamiltonians (`HamiltonModel` & `hdh.hamilton` — certified hybrid distributed compilation, Qiskit/OpenQASM 3 + native MBQC lowering, circuits for cut links, and Adaptive RUS)
- Partitioning of HDHs across devices of equal or different sizes, including phase-gadget fusion, commuting-block hypergraph partitioning with exact König pair sharing (`hdh_commhg_kahypar`, `hdh_compute_cut_koenig`), hybrid Bell-pair + circuit cutting (`hdh.passes.hybrid_cut`), and unified SOTA cutter benchmarking (`hdh.passes.external`)
- Conversion of partitioned circuits into runnable distributed Qiskit circuits (with optional Bell-pair sharing, hybrid circuit cutting, and noisy simulation of inter-QPU links)
- Conversion of partitioned Graphix patterns into runnable distributed ones (including hybrid cutting)

---

## Installation

```bash
pip install hdh
```

Qiskit conversion and Hamiltonian compilation (`hdh.hamilton`) work out of the
box. Cirq, PennyLane, Amazon Braket, Graphix, and the KaHyPar/METIS partitioners are
optional and installed via extras:

```bash
pip install 'hdh[cirq]'        # Cirq conversion (needs Python >=3.11)
pip install 'hdh[pennylane]'   # PennyLane conversion (needs Python >=3.11)
pip install 'hdh[braket]'      # Amazon Braket conversion (needs Python >=3.11)
pip install 'hdh[graphix]'     # Graphix conversion (needs Python >=3.11)
pip install 'hdh[kahypar]'     # KaHyPar-based partitioning
pip install 'hdh[metis]'       # METIS-based partitioning (metis_telegate)
pip install 'hdh[aer]'            # Noisy simulation of distributed circuits
pip install 'hdh[external-tier1]' # Optional SOTA hypergraph/DQC/cutting comparison extras
pip install 'hdh[all]'            # Core framework + partitioner + Aer extras (needs Python >=3.11)
```

Tested against Cirq 1.7, PennyLane 0.45, amazon-braket-sdk 1.125, and Graphix 0.4.1 —
all four now require Python >=3.11 upstream, so those extras aren't installable
on Python 3.10.
`hdh[metis]` installs the Python binding only — it talks to a
system-installed METIS C library via ctypes, so METIS itself must already be
available on your machine (e.g. via your OS package manager or built from
source). Without it, `metis_telegate` automatically falls back to a
Kernighan-Lin partition and reports which method it used.

Upgrading from 0.4? `HDH.add_node` changed signature in 0.5 — see
[CHANGELOG.md](CHANGELOG.md).

---
## Quickstart

### From Qiskit

```python
from qiskit import QuantumCircuit
from hdh.converters import from_qiskit
from hdh.visualize import plot_hdh

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

hdh = from_qiskit(qc)

plot_hdh(hdh)
```

### From OpenQASM 2.0

```python
from hdh.converters import from_qasm
from hdh.visualize import plot_hdh

qasm = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q -> c;
"""

hdh = from_qasm('string', qasm)
# or, from a file: hdh = from_qasm('file', 'path/to/circuit.qasm')

plot_hdh(hdh)
```

### From Symbolic Hamiltonians (`HamiltonModel` & `hdh.hamilton`)

```python
from hdh.hamilton import HamiltonProc, compile_hamilton_dqc, compute_exact_hybrid_pareto
from hdh.models.hamilton import HamiltonModel, partition_to_hdh_sets
from hdh.passes.cut import cost

proc = HamiltonProc.from_pauli_list([("XXII", 0.25), ("IIZZ", 0.125), ("IXXI", 0.25), ("ZIIZ", 0.01)])
plan = compile_hamilton_dqc(proc, capacities=(2, 2))
alloc = compute_exact_hybrid_pareto(plan).best_for_budget(max_gamma_sq=100.0)

graph = HamiltonModel.from_hybrid_plan(plan, alloc).build_hdh()
q_ebits, n_cut_blocks = cost(graph, partition_to_hdh_sets(graph, plan.partition))
```

See [docs/hamilton.md](docs/hamilton.md) for a plain-language guide with a worked example, followed by the methods, the MBQC and RUS backends, and benchmarks against `Paulihedral+AutoComm`, `QBX`, `qiskit-addon-cutting`, and circuit-level `HDH`.

---

## Tests and Demos

All tests are under `tests/` and can be run with:

```bash
pytest
```

---

## Contributing

Pull requests welcome. Please open an issue or get in touch if you're interested in:

- SDK compatibility  
- Frontend tools (visualization, benchmarking) 

or if you've found a bug! 

---

## Citation

```
@article{garces2026hdh,
  title={HDH: A Python Library for Hypergraph-Based Distributed Quantum Computing Partitioning},
  author={Garces, Maria Gragera},
  journal={Journal of Open Source Software},
  volume={11},
  number={127},
  pages={10912},
  year={2026}
}
```
