# Changelog

## Unreleased

### Added

- `hdh.converters.to_distributed_qiskit` turns a partitioned circuit HDH into one
  runnable Qiskit circuit, replacing every cut with teledata or telegate (#2).
- `DistributedCircuit.noise_model` builds a Qiskit Aer noise model with separate
  noise levels for the links between devices and for the devices themselves
  (#43). It needs the new `aer` extra: `pip install 'hdh[aer]'`.
- `compute_cut` and `kahypar_cutter` accept one capacity per device, for devices
  of different sizes. `compute_cut` also takes a matrix of network distances
  (`dist`) and then avoids cuts between distant devices.

### Fixed

- `teledata()` teleports its input: the X correction was applied backwards.
- `telegate()` applies a controlled gate. It applied the gate whatever the
  control's value, and used no Bell pair. It now has four qubits: control,
  target and the two Bell pair halves.
- `to_qiskit` keeps operations in an order that gives the original circuit. A
  measurement followed by a gate on the same qubit could come back swapped, and
  a conditional multi-qubit gate could run before gates it depends on.
- `to_qiskit` restores the angles of `u1` and `u2` gates, and keeps `reset`
  instead of skipping it.

## 1.1.0

Adds Hamiltonian compilation and communication scheduling. Existing APIs are
unchanged.

### Added

- `hdh.models.hamilton.HamiltonModel`, a `Model` that represents a symbolic
  Pauli Hamiltonian, or a compiled plan for one, as an HDH (#84).
- `hdh.hamilton`, a subpackage that compiles Hamiltonian simulation for
  distributed devices before Trotterization (#84):
  - `HamiltonProc` builds Hamiltonians from Pauli lists or a Qiskit
    `SparsePauliOp`.
  - `compile_hamilton_dqc` partitions under strict QPU capacities and checks
    symbolically that the result is equivalent to the input.
  - `compute_exact_hybrid_pareto` trades Bell pairs against circuit-cutting
    sampling overhead.
  - `emit_distributed_trotter_step` and `emit_mbqc_trotter_step` lower a plan to
    Qiskit/OpenQASM 3 circuits and to native `MBQC` patterns.
  - Also included: adaptive repeat-until-success costing, statevector and
    block-MPS verification, dynamic teledata/telegate migration, fermion-to-qubit
    mappings, double factorization and photonic-link simulation.
- `hdh.passes.comm_schedule`, re-exported from `hdh.passes`, describes when
  partitions communicate, not only how often: `communication_layers`,
  `pack_matching_rounds` and `communication_metrics` (#82).

### Documentation

- New "Distributed Hamiltonian Compilation" page (`docs/hamilton.md`), and a
  communication-schedule section in `docs/passes.md`.
- The README cites the JOSS article and links the Zenodo archive.

## 1.0.0

First stable release, the version archived for the JOSS paper. It contains the
fixes below on top of 0.5.0; no 0.5.1 was published.

### Fixed

- `from_qiskit` (and so `from_qasm`) measures into the classical bit Qiskit
  names instead of the qubit's own index. Circuits whose qubit-to-clbit mapping
  is not the identity, such as a teleportation pattern with `measure(2, 0)`
  followed by a condition on clbit 0, were silently converted wrongly.
- `from_qiskit` raises `NotImplementedError` for `IfElseOp` constructs an HDH
  cannot represent (an else branch with gates, a measurement inside the body,
  nested control flow) instead of crashing or converting them incorrectly. An
  empty or barrier-only else branch is still accepted.

### Documentation

- The README QASM quickstart runs as written; `docs/passes.md` names the
  current cost functions and fixes several typos.
- The JOSS paper figures are regenerated at print resolution
  (`miscellaneous/table_figures.py`).

### Added

- `CITATION.cff` and `.zenodo.json` for archiving releases on Zenodo.

## 0.5.0

### Breaking

- `HDH.add_node` now takes the wire and time and builds the node ID itself,
  instead of taking an ID plus the type and time it already encoded:

  ```python
  # before
  hdh.add_node("q0_t1", "q", 1)
  # now
  hdh.add_node("q0", 1, "q")        # returns "q0_t1"; "q" is the default
  ```

  The wire is stored in the new `HDH.wire_of` map. Calls using the old
  signature raise a `TypeError` that shows the new form.
- `partition_logical_qubit_size(partitions)` is now
  `partition_logical_qubit_size(hdh, partitions)`, matching `cost`.

### Fixed

- Partitioners (`compute_cut`, `kahypar_cutter`, `metis_telegate`) decide what
  counts toward qubit capacity from `sigma` and `wire_of` instead of matching
  `q<int>_t<int>` node IDs. MBQC and QCA HDHs with other labels previously
  bypassed capacity entirely (#70).
- `QCA` accepts non-integer cell names (#71).
- `plot_hdh` reads wires and timesteps from the HDH, so non-circuit models
  render instead of being skipped (#5).

### Documentation

- Shorter API docstrings, each with an example that runs as a doctest in
  the test suite, covering every converter in both directions (#78, #61).
- CI installs the Cirq, PennyLane and Braket extras on Python 3.11 and 3.12,
  so their converter tests and examples run there instead of skipping.

### Added

- `NodeType`, `Realisation` and `EdgeRole` enums; `add_node` and
  `add_hyperedge` reject invalid values (#76).
- `HDH.node_id(wire, time)` returns the ID `add_node` would build.
- Readable names for the core attributes: `nodes`, `hyperedges`, `timesteps`,
  `node_types`, `hyperedge_types`, `node_realisation` and
  `hyperedge_realisation` alias `S`, `C`, `T`, `sigma`, `tau`, `upsilon` and
  `phi`, which remain as the paper's notation (#79).
- `hdh.models.Model` Protocol for computational models, with conformance
  tests every registered model must pass; see CONTRIBUTING.md (#80).
