# Changelog

## 1.5.0

HDH 1.5.0 adds distributed Graphix lowering, Bell-pair sharing, hybrid
entanglement + circuit cutting, HDH-native phase-gadget fusion and commuting-block
König MVC partitioning, a 34-cutter external SOTA benchmarking framework, and
broad cross-framework converter fixes.

### Added

- `hdh.converters.to_distributed_graphix` turns a partitioned HDH of a Graphix pattern
  into one runnable Graphix pattern (#94). Links between devices go through shared
  entangled pairs, and qubits that change device are teleported. The result says which
  device runs each step, how many pairs it uses and which outcomes are sent.
- `hdh.passes.hybrid_cut` (`hybrid_knapsack_cutter`, `apply_hybrid_cut`,
  `is_hybrid_cut_compatible`) and `hybrid_cut=True` on all four cutters (`compute_cut`,
  `kahypar_cutter`, `kahypar_cutter_nodebalanced`, `metis_telegate`) mix Bell pairs with
  circuit cutting within a sampling budget (`max_gamma_sq`), after checking whether the
  HDH model supports it (#96, #97), accompanied by a reproducible noisy-link benchmark
  across `Circuit`, `MBQC`, and `HamiltonModel` (#121).
- `hdh.converters.to_hybrid_distributed_qiskit` and
  `hdh.converters.to_hybrid_distributed_graphix` turn hybrid-cut circuit and Graphix
  MBQC HDHs into runnable distributed circuits and measurement patterns (#112). Kept
  links use shared Bell pairs while cut links use zero Bell pairs via exact local
  quasiprobability decompositions (18 two-qubit gates, 2-/3-QPU `ccz`/`ccx`/`cswap`,
  and LO/LOCC wire cuts in Qiskit; local `CZ` and LOCC wire cuts in Graphix), with
  automatic joint multi-gate LOCC batching (`joint_cutting=True`), F2-rank seam
  compression, `O(r)` analytic Monte Carlo sampling, exact enumeration, and
  `expectation_value` estimators (#117).
- `to_distributed_qiskit(..., share_pairs=True)` lets gates share entangled pairs (#99, #122). If
  a qubit controls several gates on the same other device, one pair is enough for all of
  them, until the qubit changes. A 16-qubit QFT over two devices takes 8 pairs instead of
  64, but needs more communication qubits. It is off by default.
- `hdh.passes.external` provides a unified comparison harness (34 internal, HDH-native
  hypergraph/DAG/ILP, external DQC compiler, and classical circuit-cutting backends, plus
  Tier 1 optional extras `hdh[external-tier1]` and isolated Tier 2 benchmark scripts under
  `benchmarks/external/`), along with an 8-circuit MQT Bench suite, a scaled
  `n = 20–100` & 5-capacity-regime benchmark suite, and an end-to-end benchmarking &
  noisy-interconnect tutorial in `docs/external_cutters.md` (#116, #125, #129).
- Model-agnostic communication compression passes in `hdh.passes.comm_schedule`:
  `aggregate_comm_bursts` (bounded `+2c` Cat-comm / TP-comm bursts),
  `extract_fused_hdh_ops` (`CX — Z_1Q+ — CX` phase-gadget fusion),
  `extract_commuting_hypergraph` (multi-pin commuting-block hypergraph), and
  `aggregate_koenig_pairs` (exact König bipartite MVC pair sharing), exposed as
  `hdh_commhg_kahypar` and `hdh_compute_cut_koenig` (#116, #128).
- Automated documentation example testing (`tests/test_docs_examples.py`) runs the
  Python code blocks in `README.md` and `docs/*.md` in CI (#127).
- `from_cirq` supports gates that depend on a measurement, such as
  `cirq.X(q).with_classical_controls("m")` (#110).
- `to_pennylane` converts all of Qiskit's standard gates (#111), and `to_qiskit` converts
  PennyLane's `Rot` and gates made with `qml.ctrl`, `qml.adjoint` and `qml.pow`, if they
  are equal to a standard gate.

### Fixed

- `to_distributed_qiskit` gives an error if a qubit is in more than one partition. It
  used to pick the last one without saying so.
- `to_qiskit`, `partitions_to_qiskit` and `to_pennylane` give an error for HDHs that
  aren't of a circuit (#104). They used to return a circuit that was empty, or had only
  the measurements.
- `to_qiskit` and `partitions_to_qiskit` convert all of Qiskit's standard gates (#106).
  They used to leave out 21 of them, including `rzz`, `crx` and `ecr`, and gates
  triggered by a control being 0. `to_distributed_qiskit` accepts these gates too.
- Circuits can go from PennyLane to Qiskit and back. `to_qiskit` used to leave out
  PennyLane's `Hadamard` and Pauli gates, and `to_pennylane` replaced most gates with
  an identity.
- `partitions_to_qiskit` leaves out a gate that depends on a bit measured in another
  partition. It used to apply the gate every time.
- `from_pennylane` keeps the reset of a measurement with `reset=True`.
- `to_pennylane` gives an error for a gate that depends on a bit that isn't measured
  before it. It used to apply the gate every time, with a warning.
- `from_cirq` and `from_braket` keep the angles of gates (#108), so these circuits can
  be converted to Qiskit and PennyLane. `from_cirq` used to turn a power of a gate into
  the gate itself, such as `T` into `Z`.
- `from_braket` keeps the `control` and `power` options of a gate. It used to drop the
  control qubits, so partitioning gave too low a cost for these circuits.
- `from_cirq` expands sub-circuits, recognises resets, and gives each measurement of a
  qubit its own bit. The second result used to replace the first.
- `from_cirq` gives an error for `invert_mask` and `confusion_map`, which it used to
  ignore.
- `to_pennylane` keeps measurements in order (#114). It could swap a measurement with the
  next gate on the same qubit, depending on chance, and it dropped the second of two
  measurements in a row.
- `from_pennylane` gives an error for conditions other than "this measurement gives 1",
  such as `m == 0`, `m1 & m2` and if/else, and for `postselect` (#114). It used to treat
  them all as "gives 1", so gates ran when they shouldn't.
- `from_pennylane` accepts `QubitUnitary`, which crashed, and `Barrier` and `Identity` no
  longer count as a link between qubits (#114).
- `from_qiskit` keeps conditions written with Qiskit 1's `c_if`, or with `if` in OpenQASM,
  and uses the right qubits for an `if_test` with a ready-made block (#114).
- A gate on several qubits that depends on a measurement now links its qubits (#115).
  Cutting one used to cost no quantum communication, so partitioners could split these
  gates for free.

- `to_distributed_qiskit` uses one entangled pair for an `rxx`, `ryy` or `ecr` gate between
  two devices (#123). It used to teleport a qubit there and back, which takes two.

### Changed

- Circuits with a conditional gate on several qubits get a different HDH, with the same
  three stages as any other gate on several qubits (#115). Their partitions and costs can
  change. Other circuits aren't affected.
- `to_qiskit`, `partitions_to_qiskit` and `to_pennylane` give an error for a gate they
  can't rebuild, such as one defined by a matrix. They used to leave it out, or replace
  it, with a warning. Decompose these gates before building the HDH.
- They also give an error for a gate whose angles are missing, such as a Qiskit
  `Parameter` without a value. The angles used to be set to 0, with a warning.
- `from_qiskit` gives an error for loops, `switch`, `box` and `store` (#114). A loop used to
  count as one gate, however many gates it had.
- `from_cirq` uses the name of the gate that is applied, such as `t` or `rx`, where it
  used to say `z` or `x`.

## 1.4.0

HDH can now convert measurement patterns to and from
[Graphix](https://graphix.readthedocs.io). Nothing changes for existing code.

### Added

- `hdh.converters.from_graphix` turns a Graphix measurement pattern (MBQC) into an
  HDH, and `to_graphix` turns it back (#45). `to_graphix` also accepts the patterns
  from `hdh.hamilton.emit_mbqc_trotter_step`. They need the new `graphix` extra:
  `pip install 'hdh[graphix]'`, on Python 3.11 or later.
- `MBQC` measurements can depend on earlier outcomes: list them after the measured
  qubit, as in `add_operation("M", ["q1", "c0"], "c1")`.

### Fixed

- The docs showed the MBQC and quantum cellular automata mapping tables the wrong
  way round.

## 1.3.0

`hdh.hamilton` now generates the circuits for cut links, needs fewer Bell pairs
for QAOA, and no longer produces wrong circuits or incomplete MBQC patterns.

**Upgrading:** two fixes below affect results from 1.1.0 and 1.2.0. If you ran
circuits from `emit_distributed_trotter_step` on three or more QPUs, or used
patterns from `emit_mbqc_trotter_step`, generate them again. Partitions and QAOA
Bell-pair counts can also differ from 1.2.0.

### Added

- `hdh.hamilton.emit_cut_circuits` generates the circuits that replace cut links
  between QPUs, and combines their results into expectation values. Until now
  HDH only estimated what cutting would cost, and
  `emit_distributed_trotter_step(allocation=...)` leaves the cut links out.
- `EmittedMBQCPattern.simulate` runs a measurement pattern, and
  `verify_emitted_mbqc_trotter_step` compares it with the exact result.
- `build_qaoa_parametric_ansatz` has two new options: `anchor_strategy`, for how
  interactions share Bell pairs, and `dense_compression`, for graphs where most
  nodes are connected (#91).
- `hdh.hamilton.koenig_bipartite_mvc` finds the smallest set of qubits that covers
  all interactions between two QPUs, and `optimize_dense_qaoa_partition` places a
  QAOA graph on QPUs (#91).

### Changed

- `build_qaoa_parametric_ansatz` uses fewer Bell pairs by default (#91). On 160
  random graphs the total fell by 15% for a given partition, and by 20% when HDH
  chose the partition. A single graph can need slightly more, when HDH chooses the
  partition or when links are cut. With your own partition,
  `anchor_strategy="one_side", dense_compression="none"` gives the counts of 1.2.0.

### Fixed

- `hdh.hamilton.emit_distributed_trotter_step` produced wrong circuits for some
  Hamiltonians spread over three or more QPUs. When commuting terms were run as
  one block and shared a qubit but reached different QPUs, part of the rotation
  was left out. Plans, their Bell-pair counts and circuits for two QPUs were
  correct. If you generated circuits for three or more QPUs with 1.1.0 or 1.2.0,
  generate them again.
- `hdh.hamilton.emit_mbqc_trotter_step` now gives a complete pattern, in `commands`
  on the result. Before, it had the right number of links between QPUs but could not
  be run: measurement angles were missing, `level` was ignored, X and Y were treated
  as Z, and blocks were in reverse order. Patterns now use more qubits and
  measurements within each QPU.
- The partitioners (`compute_cut`, `kahypar_cutter`, `kahypar_cutter_nodebalanced`
  and `metis_telegate`) give the same partition every time for the same input.
  Ties used to depend on Python's hash seed, so a result could change between
  runs. Cut costs are the same on average, but a single circuit's can differ
  from 1.2.0.

### Documentation

- `docs/hamilton.md` now starts with a plain-language guide and a worked example,
  followed by the methods and benchmarks.

## 1.2.0

Partitioned circuits can now be turned into runnable distributed circuits and
simulated with noisy links, the partitioners support devices of different sizes,
and `hdh.hamilton` compiles variational circuits such as QAOA and ADAPT-VQE.

**Upgrading:** `telegate()` now takes four qubits instead of three, see below.
Other existing calls work as before.

### Added

- `hdh.converters.to_distributed_qiskit` turns a partitioned circuit HDH into one
  runnable Qiskit circuit, replacing every cut with teledata or telegate (#2).
- `DistributedCircuit.noise_model` builds a Qiskit Aer noise model with separate
  noise levels for the links between devices and for the devices themselves
  (#43). It needs the new `aer` extra: `pip install 'hdh[aer]'`.
- `compute_cut` and `kahypar_cutter` accept one capacity per device, for devices
  of different sizes. `compute_cut` also takes a matrix of network distances
  (`dist`) and then favours cuts between nearby devices.
- `hdh.hamilton.ParametricDistributedAnsatz` compiles a parametric circuit once,
  then works out the Bell pairs and cuts again for each new set of angles without
  repartitioning (#85). Build one with `build_qaoa_parametric_ansatz`, or use
  `build_uccsd_fermionic_pool` and `run_distributed_adapt_vqe`, a version of
  ADAPT-VQE that also weighs the communication each operator costs.
- `block_mps_canonicalize_and_entropies` also returns the Rényi-1/2 entropy
  between devices (#85).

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

### Documentation

- `docs/models.md` explains distributed circuits and noisy links, with circuit
  diagrams of teledata and telegate. `docs/passes.md` covers device sizes and
  network distances, and `docs/hamilton.md` covers parametric circuits.
- Formulas are rendered on the docs site, and the JOSS paper is listed under
  related publications.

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
