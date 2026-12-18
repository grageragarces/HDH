# API Reference

Auto-generated from the library's docstrings.

## Core

::: hdh.hdh.HDH

::: hdh.hdh.NodeType

::: hdh.hdh.Realisation

::: hdh.hdh.EdgeRole

## Models

::: hdh.models.base.Model

::: hdh.models.circuit.Circuit

::: hdh.models.mbqc.MBQC

::: hdh.models.qca.QCA

::: hdh.models.qw.QW

::: hdh.models.hamilton.HamiltonModel

## Hamiltonian Compilation

::: hdh.hamilton.pauli.HamiltonProc

::: hdh.hamilton.compiler.compile_hamilton_dqc

::: hdh.hamilton.hybrid.compute_exact_hybrid_pareto

::: hdh.hamilton.emitter.emit_distributed_trotter_step

::: hdh.hamilton.cut_circuits.emit_cut_circuits

::: hdh.hamilton.cut_circuits.CutCircuits

::: hdh.hamilton.mbqc_emitter.emit_mbqc_trotter_step

::: hdh.hamilton.mbqc_emitter.EmittedMBQCPattern

::: hdh.hamilton.mbqc_emitter.MBQCCommand

::: hdh.hamilton.mbqc_emitter.verify_emitted_mbqc_trotter_step

::: hdh.hamilton.rus.evaluate_plan_rus_vs_cat_vs_hybrid

::: hdh.hamilton.dynamic_migration.optimize_dynamic_teledata_telegate

::: hdh.hamilton.fermion_mappings.mo_integrals_to_mapped_hamilton_proc

::: hdh.hamilton.double_factorization.compile_distributed_double_factorization

::: hdh.hamilton.photonic_link_sim.benchmark_plan_photonic_wallclock

::: hdh.hamilton.block_mps.BlockMPS

::: hdh.hamilton.parametric_ansatz.ParametricDistributedAnsatz

::: hdh.hamilton.parametric_ansatz.koenig_bipartite_mvc

::: hdh.hamilton.parametric_ansatz.optimize_dense_qaoa_partition

::: hdh.hamilton.parametric_ansatz.build_qaoa_parametric_ansatz

::: hdh.hamilton.parametric_ansatz.run_distributed_adapt_vqe

## Visualization

::: hdh.visualize.plot_hdh

## Converters

::: hdh.converters.qiskit_converter.from_qiskit

::: hdh.converters.qiskit_converter.to_qiskit

::: hdh.converters.qiskit_converter.partitions_to_qiskit

::: hdh.converters.distributed_converter.to_distributed_qiskit

::: hdh.converters.distributed_converter.DistributedCircuit

::: hdh.converters.distributed_converter.Communication

::: hdh.converters.hybrid_cut_circuits.to_hybrid_distributed_qiskit

::: hdh.converters.hybrid_cut_circuits.HybridDistributedCircuits

::: hdh.converters.hybrid_cut_circuits.to_hybrid_distributed_graphix

::: hdh.converters.hybrid_cut_circuits.HybridDistributedPatterns

::: hdh.converters.qasm_converter.from_qasm

::: hdh.converters.cirq_converter.from_cirq

::: hdh.converters.pennylane_converter.from_pennylane

::: hdh.converters.pennylane_converter.to_pennylane

::: hdh.converters.braket_converter.from_braket

::: hdh.converters.graphix_converter.from_graphix

::: hdh.converters.graphix_converter.to_graphix

::: hdh.converters.graphix_converter.to_distributed_graphix

::: hdh.converters.graphix_converter.DistributedPattern

## Partitioning

::: hdh.passes.cut.compute_cut

::: hdh.passes.cut.kahypar_cutter

::: hdh.passes.cut.kahypar_cutter_nodebalanced

::: hdh.passes.cut.metis_telegate

::: hdh.passes.hybrid_cut.is_hybrid_cut_compatible

::: hdh.passes.hybrid_cut.apply_hybrid_cut

::: hdh.passes.hybrid_cut.hybrid_knapsack_cutter

::: hdh.passes.hybrid_cut.HybridCutResult

::: hdh.passes.cut.cost

## Communication Primitives

::: hdh.passes.primitives.teledata

::: hdh.passes.primitives.telegate

## Communication Scheduling & Compression

::: hdh.passes.comm_schedule.communication_layers

::: hdh.passes.comm_schedule.pack_matching_rounds

::: hdh.passes.comm_schedule.communication_metrics

::: hdh.passes.comm_schedule.aggregate_comm_bursts

::: hdh.passes.comm_schedule.extract_fused_hdh_ops

::: hdh.passes.comm_schedule.extract_commuting_hypergraph

::: hdh.passes.comm_schedule.aggregate_koenig_pairs

## External Cutters & Benchmarking Harness

::: hdh.passes.external.HardwareSpec

::: hdh.passes.external.ComparisonResult

::: hdh.passes.external.CutterSpec

::: hdh.passes.external.register_cutter

::: hdh.passes.external.list_cutters

::: hdh.passes.external.cutter_status

::: hdh.passes.external.run_cutter

::: hdh.passes.external.score_hdh_partitions

::: hdh.passes.external.audit_partition_capacity
