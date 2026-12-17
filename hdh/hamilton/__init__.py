"""Certified hybrid compilation for distributed Hamiltonian simulation in HDH.

This package brings symbolic Hamilton-calculus rewriting, strict-capacity
k-local hypergraph partitioning, exact KAK and F_2 symplectic block compression,
matrix-free Coherent X-Mask Frechet BCH scheduling, automatic multi-rate halving,
exact O(R * E_tot) 0-1 Knapsack hybrid TeleGate + LO Pauli cutting allocation,
and multi-backend lowering (Qiskit / OpenQASM 3, native ``hdh.models.mbqc.MBQC``,
and certified Pi_k^meas Adaptive RUS) directly inside HDH.

Named after Hamilton, from J. Carette, C. Heunen, R. Kaarsgaard, N. J. Ross and A. Sabry,
"A Complete Calculus for Hamiltonian Quantum Programming", arXiv:2611.08675 (2026). Theorem 32
and Proposition 33, cited throughout this package, are from that paper. The other papers it
builds on are listed in docs/hamilton.md.

Examples:
    >>> from hdh.hamilton import Dyadic, HamiltonProc, compile_hamilton_dqc
    >>> proc = HamiltonProc(4, [(Dyadic(1, 2), "XXII"), (Dyadic(1, 3), "IIZZ"), (Dyadic(1, 4), "IXXI")])
    >>> plan = compile_hamilton_dqc(proc, capacities=(2, 2))
    >>> plan.certified_equiv
    True
"""

from .dyadic import Dyadic
from .pauli import PauliString, CliffordGate, HamiltonProc, frobenius_distance_up_to_phase
from .distributed import (
    Partition,
    DistributedCost,
    classify_terms,
    ebit_cost_schedule,
    simultaneous_diag_xx_yy_zz_cost,
    optimize_clifford_frame,
    simulate_noisy_schedule,
    pauli_rotation_cut_gamma,
    cnot_cut_gamma,
)
from .bch import (
    symbolic_bch_first_order_error_op,
    symbolic_bch_trotter_error,
    symbolic_bch_trotter_error_unnormalized,
    frechet_bch_trotter_error,
    frechet_bch_trotter_error_unnormalized,
    coherent_frechet_bch_error,
    coherent_frechet_bch_error_unnormalized,
    symbolic_bch_second_order_error_op,
    symbolic_bch_o2_trotter_error,
    coherent_frechet_bch_o2_error,
    select_multirate_delta,
)
from .hypergraph import Hyperedge, HamiltonHDH, partition_hamilton_hdh
from .symplectic import (
    DiagonalizedClique,
    gf2_rank,
    pauli_to_symplectic,
    symplectic_cut_rank,
    synthesize_diagonalizing_clifford,
    find_beneficial_commuting_cliques,
)
from .compiler import (
    CompiledBlock,
    CompiledPlan,
    compile_hamilton_dqc,
    exact_multirate_unitary,
)
from .hybrid import (
    HybridBlockProfile,
    HybridAllocation,
    HybridParetoFrontier,
    q_party_pauli_cut_gamma,
    q_party_log_gamma_sq,
    joint_locc_log_schmidt_sq,
    joint_locc_gamma_from_alpha,
    verify_joint_locc_qpd_exact,
    profile_crosscut_blocks,
    compute_exact_hybrid_pareto,
    select_noisy_optimal_allocation,
    simulate_noisy_hybrid_schedule,
    classify_dqc_primitive,
    compute_dqc_phase_diagram,
)
from .emitter import (
    EmittedDistributedCircuit,
    emit_distributed_trotter_step,
    verify_emitted_trotter_step_unitary,
)
from .cut_circuits import CutCircuits, emit_cut_circuits
from .mbqc_emitter import (
    EmittedMBQCPattern,
    MBQCCommand,
    emit_mbqc_trotter_step,
    mbqc_wire_partitions_for_hdh,
    verify_emitted_mbqc_trotter_step,
    verify_mbqc_cat_burst_statevector,
)
from .rus import (
    binary_entropy,
    rus_expected_ebits_single_rotation,
    simulate_rus_pi_meas_exact,
    evaluate_plan_rus_vs_cat_vs_hybrid,
    simulate_noisy_rus_single_rotation,
    evaluate_noisy_rus_crossover,
)
from .statevector import (
    exact_statevector_evolution,
    trotter_o1_statevector,
    trotter_o2_statevector,
    multirate_o1_statevector,
    multirate_o2_statevector,
    statevector_error_up_to_phase,
)
from .block_mps import (
    BlockMPS,
    block_mps_inner_product,
    block_mps_l2_error_up_to_phase,
    block_mps_canonicalize_and_entropies,
    evolve_trotter_block_mps,
    evolve_multirate_block_mps,
)
from .dynamic_migration import (
    DynamicLayerDecision,
    DynamicMigrationPlan,
    partition_hamming_distance,
    build_2d_grid_partitions,
    optimize_dynamic_teledata_telegate,
    build_dynamic_hamilton_hdh,
)
from .fermion_mappings import (
    build_jw_matrix,
    build_bk_matrix,
    build_block_bk_matrix,
    build_majoranas_from_binary_matrix,
    mo_integrals_to_mapped_hamilton_proc,
)
from .double_factorization import (
    DoubleFactorLayer,
    DoubleFactorizationModel,
    double_factorize_integrals,
    double_factorize_from_cholesky,
    cs_decomposition_cross_qpu_angles,
    compile_distributed_double_factorization,
)
from .photonic_link_sim import (
    PhotonicHardwareProfile,
    bbpssw_round,
    distillation_plan,
    simulate_photonic_schedule_mc,
    benchmark_plan_photonic_wallclock,
)
from .parametric_ansatz import (
    ParametricOperator,
    CompiledParametricBlock,
    ParametricAllocationSnapshot,
    ParametricDistributedAnsatz,
    koenig_bipartite_mvc,
    optimize_dense_qaoa_partition,
    build_qaoa_parametric_ansatz,
    build_uccsd_fermionic_pool,
    run_distributed_adapt_vqe,
)

__all__ = [
    "Dyadic",
    "PauliString",
    "CliffordGate",
    "HamiltonProc",
    "frobenius_distance_up_to_phase",
    "Partition",
    "DistributedCost",
    "classify_terms",
    "ebit_cost_schedule",
    "simultaneous_diag_xx_yy_zz_cost",
    "optimize_clifford_frame",
    "simulate_noisy_schedule",
    "pauli_rotation_cut_gamma",
    "cnot_cut_gamma",
    "symbolic_bch_first_order_error_op",
    "symbolic_bch_trotter_error",
    "symbolic_bch_trotter_error_unnormalized",
    "frechet_bch_trotter_error",
    "frechet_bch_trotter_error_unnormalized",
    "coherent_frechet_bch_error",
    "coherent_frechet_bch_error_unnormalized",
    "symbolic_bch_second_order_error_op",
    "symbolic_bch_o2_trotter_error",
    "coherent_frechet_bch_o2_error",
    "select_multirate_delta",
    "Hyperedge",
    "HamiltonHDH",
    "partition_hamilton_hdh",
    "DiagonalizedClique",
    "gf2_rank",
    "pauli_to_symplectic",
    "symplectic_cut_rank",
    "synthesize_diagonalizing_clifford",
    "find_beneficial_commuting_cliques",
    "CompiledBlock",
    "CompiledPlan",
    "compile_hamilton_dqc",
    "exact_multirate_unitary",
    "HybridBlockProfile",
    "HybridAllocation",
    "HybridParetoFrontier",
    "q_party_pauli_cut_gamma",
    "q_party_log_gamma_sq",
    "joint_locc_log_schmidt_sq",
    "joint_locc_gamma_from_alpha",
    "verify_joint_locc_qpd_exact",
    "profile_crosscut_blocks",
    "compute_exact_hybrid_pareto",
    "select_noisy_optimal_allocation",
    "simulate_noisy_hybrid_schedule",
    "classify_dqc_primitive",
    "compute_dqc_phase_diagram",
    "EmittedDistributedCircuit",
    "emit_distributed_trotter_step",
    "CutCircuits",
    "emit_cut_circuits",
    "verify_emitted_trotter_step_unitary",
    "EmittedMBQCPattern",
    "MBQCCommand",
    "emit_mbqc_trotter_step",
    "mbqc_wire_partitions_for_hdh",
    "verify_emitted_mbqc_trotter_step",
    "verify_mbqc_cat_burst_statevector",
    "binary_entropy",
    "rus_expected_ebits_single_rotation",
    "simulate_rus_pi_meas_exact",
    "evaluate_plan_rus_vs_cat_vs_hybrid",
    "simulate_noisy_rus_single_rotation",
    "evaluate_noisy_rus_crossover",
    "exact_statevector_evolution",
    "trotter_o1_statevector",
    "trotter_o2_statevector",
    "multirate_o1_statevector",
    "multirate_o2_statevector",
    "statevector_error_up_to_phase",
    "BlockMPS",
    "block_mps_inner_product",
    "block_mps_l2_error_up_to_phase",
    "block_mps_canonicalize_and_entropies",
    "evolve_trotter_block_mps",
    "evolve_multirate_block_mps",
    "DynamicLayerDecision",
    "DynamicMigrationPlan",
    "partition_hamming_distance",
    "build_2d_grid_partitions",
    "optimize_dynamic_teledata_telegate",
    "build_dynamic_hamilton_hdh",
    "build_jw_matrix",
    "build_bk_matrix",
    "build_block_bk_matrix",
    "build_majoranas_from_binary_matrix",
    "mo_integrals_to_mapped_hamilton_proc",
    "DoubleFactorLayer",
    "DoubleFactorizationModel",
    "double_factorize_integrals",
    "double_factorize_from_cholesky",
    "cs_decomposition_cross_qpu_angles",
    "compile_distributed_double_factorization",
    "PhotonicHardwareProfile",
    "bbpssw_round",
    "distillation_plan",
    "simulate_photonic_schedule_mc",
    "benchmark_plan_photonic_wallclock",
    "ParametricOperator",
    "CompiledParametricBlock",
    "ParametricAllocationSnapshot",
    "ParametricDistributedAnsatz",
    "koenig_bipartite_mvc",
    "optimize_dense_qaoa_partition",
    "build_qaoa_parametric_ansatz",
    "build_uccsd_fermionic_pool",
    "run_distributed_adapt_vqe",
]
