"""Discrete-Event Photonic Link-Layer & Finite-Buffer Entanglement-Distillation Simulator.

Quantifies end-to-end wall-clock execution latency T_wall on modular quantum hardware
(trapped-ion / neutral-atom / photonic QPUs connected by heralded optical links), comparing:
  1. Pure Entanglement (no distillation),
  2. Pure Entanglement + BBPSSW/DEJMPS Finite-Buffer Distillation,
  3. HDH Hybrid (Joint-LOCC Knapsack, Gamma^2 <= budget) with & without distillation,
  4. HDH Hybrid + Native Weak-State Pi_k^meas Adaptive RUS at deep halving depth m.

Physical hardware model:
  - Raw heralded Bell-pair generation rate R_raw (e.g., 200 Hz Oxford trapped-ion,
    2 kHz cavity-enhanced, 20 kHz multiplexed) with raw Werner fidelity F_raw.
  - Finite communication buffer B in {1, 2, 4, 8} qubits per QPU with background
    pre-generation during local gate windows and memory decoherence T_2:
        F(t) = 0.25 + (F_0 - 0.25) * exp(-t / T_2).
  - BBPSSW/DEJMPS 2-to-1 entanglement distillation (requiring B >= r_dist + 1 buffer qubits):
        p_succ(F) = F^2 + (2/3) F (1 - F) + (5/9) (1 - F)^2,
        F'(F)     = (F^2 + (1/9) (1 - F)^2) / p_succ(F).
  - Exact effective wall-clock time to target observable precision eps_est:
        N_shots = ceil(Gamma^2 / (alpha_surv^2 * eps_est^2)),
        T_wall  = N_shots * E[T_shot],
    accounting simultaneously for photonic heralding stalls, distillation retries, memory
    decoherence during stalls, mid-circuit classical feedforward latency tau_cc, signal
    attenuation alpha_surv, and QPD shot overhead Gamma^2!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from .compiler import CompiledPlan
from .hybrid import HybridAllocation, compute_exact_hybrid_pareto
from .rus import binary_entropy, rus_expected_ebits_single_rotation


@dataclass
class PhotonicHardwareProfile:
    """Physical parameters of a modular photonic QPU interconnect."""

    name: str
    raw_bell_rate_hz: float = 2000.0  # mean heralded raw Bell pairs/sec per link
    raw_bell_fidelity: float = 0.96  # raw Werner fidelity before distillation
    buffer_qubits: int = 4  # finite communication buffer capacity B per QPU
    memory_t2_s: float = 1.0  # communication qubit coherence time T_2 (seconds)
    local_block_time_s: float = 50e-6  # duration of local intra-QPU block (50 us)
    classical_rtt_s: float = 10e-6  # classical feedforward round-trip time (10 us)
    distill_gate_time_s: float = 100e-6  # local CNOT + meas time per distillation round


def bbpssw_round(fidelity: float) -> Tuple[float, float]:
    """Exact 2-to-1 BBPSSW/DEJMPS Werner-state distillation step.

    Returns `(f_out, p_success)`. Only purifies for F > 0.5.
    """
    f = float(fidelity)
    if f <= 0.5:
        return f, 0.5
    p_succ = f * f + (2.0 / 3.0) * f * (1.0 - f) + (5.0 / 9.0) * (1.0 - f) ** 2
    f_out = (f * f + (1.0 / 9.0) * (1.0 - f) ** 2) / p_succ
    return f_out, p_succ


def distillation_plan(
    raw_fidelity: float, rounds: int, buffer_qubits: int
) -> Dict[str, float]:
    """Compute exact purified fidelity, expected raw pairs per purified pair, and feasibility
    under finite communication buffer `buffer_qubits` (requires B >= rounds + 1 for pipelined
    nested distillation)."""
    if rounds <= 0:
        return {
            "feasible": 1.0,
            "rounds": 0.0,
            "out_fidelity": raw_fidelity,
            "expected_raw_pairs_per_ebit": 1.0,
        }
    if buffer_qubits < rounds + 1:
        return {
            "feasible": 0.0,
            "rounds": float(rounds),
            "out_fidelity": raw_fidelity,
            "expected_raw_pairs_per_ebit": float("inf"),
        }
    f_cur = raw_fidelity
    raw_mult = 1.0
    for _ in range(rounds):
        f_next, p_s = bbpssw_round(f_cur)
        raw_mult *= 2.0 / p_s
        f_cur = f_next
    return {
        "feasible": 1.0,
        "rounds": float(rounds),
        "out_fidelity": f_cur,
        "expected_raw_pairs_per_ebit": raw_mult,
    }


def simulate_photonic_schedule_mc(
    ebits_per_step: int,
    n_local_blocks_per_step: int,
    n_steps: int,
    gamma_sq: float,
    hw: PhotonicHardwareProfile,
    distill_rounds: int = 0,
    eps_est: float = 0.02,
    n_mc_shots: int = 200,
    seed: int = 42,
    rus_effective_ebits_per_step: Optional[float] = None,
    rus_expected_rounds_per_step: Optional[float] = None,
    rus_noise_scale: float = 1.0,
) -> Dict[str, float]:
    """Discrete-event Monte Carlo simulation of `n_mc_shots` end-to-end distributed circuit shots
    on a photonic link with finite buffer `B`, stochastic heralding arrivals, optional BBPSSW
    distillation, and memory T_2 decoherence.

    If `rus_effective_ebits_per_step` is provided, simulates Native Weak-State Adaptive RUS
    where each cross-cut step consumes `rus_expected_rounds_per_step` weak-entanglement attempts
    with entropy-proportional error scaling `rus_noise_scale`.
    """
    dp = distillation_plan(hw.raw_bell_fidelity, distill_rounds, hw.buffer_qubits)
    if dp["feasible"] < 0.5:
        return {
            "feasible": 0.0,
            "distill_rounds": float(distill_rounds),
            "mean_shot_time_s": float("inf"),
            "mean_survival": 0.0,
            "shots_needed": float("inf"),
            "wall_clock_time_s": float("inf"),
            "ebit_stall_fraction": 1.0,
        }

    f_purified = dp["out_fidelity"]
    raw_mult = dp["expected_raw_pairs_per_ebit"]
    # Effective rate of purified pairs arriving on the link:
    eff_pair_rate_hz = hw.raw_bell_rate_hz / raw_mult
    dist_overhead_s = distill_rounds * hw.distill_gate_time_s
    # Available buffer slots for storing ready purified pairs (reserving `distill_rounds` ancillas)
    usable_buf = max(1, hw.buffer_qubits - distill_rounds)

    rng = np.random.default_rng(seed)
    shot_times = np.zeros(n_mc_shots, dtype=float)
    shot_survivals = np.zeros(n_mc_shots, dtype=float)
    stall_fracs = np.zeros(n_mc_shots, dtype=float)

    use_rus = rus_effective_ebits_per_step is not None
    step_local_t = max(1, n_local_blocks_per_step) * hw.local_block_time_s

    for s_idx in range(n_mc_shots):
        t_cur = 0.0
        t_stall_tot = 0.0
        log_surv = 0.0
        # Buffer holds creation timestamps of ready purified pairs
        buf_timestamps: List[float] = []
        # Next link pair arrival time
        next_arrival = float(rng.exponential(1.0 / eff_pair_rate_hz)) + dist_overhead_s if eff_pair_rate_hz > 0 else float("inf")

        for _step in range(n_steps):
            # 1. Execute local intra-QPU blocks; background link fills buffer up to `usable_buf`
            t_cur += step_local_t
            while len(buf_timestamps) < usable_buf and next_arrival <= t_cur:
                buf_timestamps.append(next_arrival)
                next_arrival += float(rng.exponential(1.0 / eff_pair_rate_hz)) + dist_overhead_s

            # 2. Consume required cross-QPU pairs for this step
            if use_rus:
                # Poisson/rounded number of weak-state RUS attempts for this step
                req_attempts = int(rng.poisson(max(0.0, float(rus_expected_rounds_per_step or 0.0))))
                # Weak-state heralding runs at higher effective rate when entangling angle is small
                # (conservative: same raw link rate, lower depolarizing error per attempt via rus_noise_scale!)
                n_need = req_attempts
            else:
                n_need = ebits_per_step

            for _ in range(n_need):
                if buf_timestamps:
                    t_born = buf_timestamps.pop(0)
                    wait_age = max(0.0, t_cur - t_born)
                else:
                    # Stall waiting for link!
                    if next_arrival > t_cur:
                        stall = next_arrival - t_cur
                        t_stall_tot += stall
                        t_cur = next_arrival
                    wait_age = 0.0
                    next_arrival = t_cur + float(rng.exponential(1.0 / eff_pair_rate_hz)) + dist_overhead_s

                # Memory T_2 decoherence during buffer wait + classical feedforward RTT
                f_eff = 0.25 + (f_purified - 0.25) * math.exp(-(wait_age + hw.classical_rtt_s) / hw.memory_t2_s)
                p_depol = min(0.999999, (4.0 / 3.0) * (1.0 - f_eff) * (rus_noise_scale if use_rus else 1.0))
                log_surv += math.log(max(1e-12, 1.0 - p_depol))
                t_cur += hw.classical_rtt_s
                # Background generation continues during feedforward
                while len(buf_timestamps) < usable_buf and next_arrival <= t_cur:
                    buf_timestamps.append(next_arrival)
                    next_arrival += float(rng.exponential(1.0 / eff_pair_rate_hz)) + dist_overhead_s

        shot_times[s_idx] = t_cur
        shot_survivals[s_idx] = math.exp(max(log_surv, -700.0))
        stall_fracs[s_idx] = t_stall_tot / max(t_cur, 1e-15)

    mean_t = float(np.mean(shot_times))
    mean_surv = float(np.mean(shot_survivals))
    if mean_surv < 1e-12 or gamma_sq > 1e15:
        shots_needed = float("inf")
        wall_s = float("inf")
    else:
        shots_needed = float(math.ceil(gamma_sq / ((mean_surv ** 2) * (eps_est ** 2))))
        wall_s = shots_needed * mean_t

    return {
        "feasible": 1.0,
        "distill_rounds": float(distill_rounds),
        "purified_fidelity": f_purified,
        "expected_raw_pairs_per_ebit": raw_mult,
        "mean_shot_time_s": mean_t,
        "mean_survival": mean_surv,
        "shots_needed": shots_needed,
        "wall_clock_time_s": wall_s,
        "ebit_stall_fraction": float(np.mean(stall_fracs)),
    }


def benchmark_plan_photonic_wallclock(
    plan: CompiledPlan,
    level_m: int,
    hw: PhotonicHardwareProfile,
    eps_est: float = 0.02,
    max_gamma_sq: float = 100.0,
    n_mc_shots: int = 120,
    seed: int = 42,
) -> Dict[str, object]:
    """Compare end-to-end wall-clock execution latency on physical photonic hardware across:
      - Pure Entanglement (best over distill_rounds in {0, 1, 2}),
      - HDH Hybrid Joint-LOCC (best over Pareto points with Gamma^2 <= max_gamma_sq & distill_rounds),
      - HDH Hybrid + Native Weak-State Adaptive RUS (at deep m).
    """
    n_steps = 1 << level_m
    n_loc_blocks = sum(1 for b in plan.blocks if b.cat_ebits == 0)

    # 1. Pure Entanglement across distillation rounds 0..2
    pure_by_dist = {}
    for d_r in (0, 1, 2):
        pure_by_dist[d_r] = simulate_photonic_schedule_mc(
            ebits_per_step=plan.cat_ebits_per_step,
            n_local_blocks_per_step=n_loc_blocks,
            n_steps=n_steps,
            gamma_sq=1.0,
            hw=hw,
            distill_rounds=d_r,
            eps_est=eps_est,
            n_mc_shots=n_mc_shots,
            seed=seed + d_r,
        )
    best_pure_r = min(pure_by_dist, key=lambda r: pure_by_dist[r]["wall_clock_time_s"])
    best_pure = pure_by_dist[best_pure_r]

    # 2. HDH Hybrid Joint-LOCC Pareto frontier (sweep feasible allocations & distillation rounds)
    frontier = compute_exact_hybrid_pareto(plan, level=level_m, cutting_mode="joint_locc_global")
    # Also evaluate strict LO frontier for comparison
    frontier_lo = compute_exact_hybrid_pareto(plan, level=level_m, cutting_mode="lo")
    cand_allocs = [pt for pt in frontier.points if pt.gamma_sq <= max_gamma_sq + 1e-9]
    if not cand_allocs:
        cand_allocs = [frontier.points[0]]

    best_hyb = None
    best_hyb_alloc = None
    for idx_a, alloc in enumerate(cand_allocs):
        for d_r in (0, 1, 2):
            sim = simulate_photonic_schedule_mc(
                ebits_per_step=alloc.remaining_cat_ebits,
                n_local_blocks_per_step=n_loc_blocks,
                n_steps=n_steps,
                gamma_sq=alloc.gamma_sq,
                hw=hw,
                distill_rounds=d_r,
                eps_est=eps_est,
                n_mc_shots=n_mc_shots,
                seed=seed + 100 + 3 * idx_a + d_r,
            )
            if best_hyb is None or sim["wall_clock_time_s"] < best_hyb["wall_clock_time_s"]:
                best_hyb = sim
                best_hyb_alloc = alloc

    # 3. HDH Hybrid + Native Weak-State Adaptive RUS: sweep feasible Pareto points for minimum wall-clock!
    alloc_rus = frontier.best_for_budget(max_gamma_sq)
    best_rus_sim = None
    best_rus_alloc = alloc_rus
    for idx_r, a_r in enumerate(cand_allocs):
        ent_set = set(a_r.entangled_block_indices)
        rus_eb_step = 0.0
        rus_rounds_step = 0.0
        for b_idx in ent_set:
            blk = plan.blocks[b_idx]
            for c, p in blk.terms:
                if len(plan.partition.spanned_qpus(p)) >= 2:
                    th = 2.0 * math.pi * abs(c.to_float()) / float(n_steps)
                    info = rus_expected_ebits_single_rotation(th)
                    rus_eb_step += info["expected_ebits_entropy"]
                    rus_rounds_step += info["expected_attempts"]
        rus_noise_scale = (rus_eb_step / max(rus_rounds_step, 1e-12)) if rus_rounds_step > 0 else 0.0
        cur_rus = simulate_photonic_schedule_mc(
            ebits_per_step=a_r.remaining_cat_ebits,
            n_local_blocks_per_step=n_loc_blocks,
            n_steps=n_steps,
            gamma_sq=a_r.gamma_sq,
            hw=hw,
            distill_rounds=0,
            eps_est=eps_est,
            n_mc_shots=n_mc_shots,
            seed=seed + 900 + idx_r,
            rus_effective_ebits_per_step=rus_eb_step,
            rus_expected_rounds_per_step=rus_rounds_step,
            rus_noise_scale=rus_noise_scale,
        )
        if best_rus_sim is None or cur_rus["wall_clock_time_s"] < best_rus_sim["wall_clock_time_s"]:
            best_rus_sim = cur_rus
            best_rus_alloc = a_r
    rus_sim = best_rus_sim

    speedup_hyb = best_pure["wall_clock_time_s"] / max(best_hyb["wall_clock_time_s"], 1e-15)
    speedup_rus = best_pure["wall_clock_time_s"] / max(rus_sim["wall_clock_time_s"], 1e-15)
    return {
        "hardware": hw.name,
        "level_m": level_m,
        "n_steps": n_steps,
        "pure_cat_ebits_per_step": plan.cat_ebits_per_step,
        "best_pure_distill_rounds": best_pure_r,
        "best_pure": best_pure,
        "pure_no_distill": pure_by_dist[0],
        "best_hybrid_ebits_per_step": best_hyb_alloc.remaining_cat_ebits,
        "best_hybrid_gamma_sq": best_hyb_alloc.gamma_sq,
        "best_hybrid_distill_rounds": int(best_hyb["distill_rounds"]),
        "best_hybrid": best_hyb,
        "hybrid_rus_native": rus_sim,
        "lo_best_ebits_at_budget": frontier_lo.best_for_budget(max_gamma_sq).remaining_cat_ebits,
        "joint_locc_best_ebits_at_budget": alloc_rus.remaining_cat_ebits,
        "wallclock_speedup_hybrid_vs_pure": speedup_hyb,
        "wallclock_speedup_rus_vs_pure": speedup_rus,
    }
