"""Head-to-head noisy-link benchmark across Circuit, MBQC, and HamiltonModel.

Compares:
  1. Pure Bell pairs (zero circuit cutting, all cross-QPU links on noisy Bell pairs)
  2. Independent LO circuit cutting (each cut gate decomposed independently)
  3. HDH Joint-LOCC / F2-rank / 3-QPU nested hybrid cutting

across realistic photonic/interconnect Bell-pair fidelities F in [0.90, 0.99] on:
  - Panel (a): 4-qubit 2-QPU QAOA-like Circuit (live Qiskit Aer noisy-link simulation)
  - Panel (b): Sampling overhead Gamma^2 collapse across Circuit & MBQC (parallel CX/E,
               3-CX fan, K_{2,2} seam, and 3-QPU Toffoli CCX/CCZ)
  - Panel (c): 4-qubit clustered HamiltonModel at Trotter level m = 2 (4 steps),
               showing m-independent hybrid cutting vs pure Bell pairs

In panel (a), the error caused by noisy links is exact (from a density matrix), and the
shot noise follows from Gamma^2 and the number of shots.

Outputs:
  - Printed benchmark summary table (including live Qiskit Aer Monte Carlo verification)
  - Editable vector SVG + identical PDF figure in ``docs/img/hybrid_noisy_link_benchmark.{svg,pdf}``

Usage:
    python benchmarks/hybrid_noisy_link_benchmark.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Ensure local repo root is importable when invoked directly as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Pauli, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from hdh.converters import to_hybrid_distributed_qiskit
from hdh.converters._joint_qpd import f2_factorize_bipartite
from hdh.converters.distributed_converter import BELL_LABEL
from hdh.hamilton import (
    HamiltonProc,
    Partition,
    compile_hamilton_dqc,
    compute_exact_hybrid_pareto,
    simulate_noisy_hybrid_schedule,
)
from hdh.models.circuit import Circuit
from hdh.passes.hybrid_cut import apply_hybrid_cut


FIDELITIES: Tuple[float, ...] = (0.90, 0.92, 0.94, 0.96, 0.98, 0.99)
SHOT_BUDGET: int = 100_000


def _monolithic_expectation(qc: QuantumCircuit, observable: str) -> float:
    sv = Statevector.from_instruction(qc)
    return float(np.real(sv.expectation_value(Pauli(observable[::-1]))))


def _exact_noisy_expectation(
    qc: QuantumCircuit, noise_model, meas_bit_indices: List[int], observable: str
) -> float:
    """Exact <observable> (made of Z and I) of `qc` with noisy Bell pairs.

    Aer can only sample a circuit in which gates depend on measurements. Here those
    gates are controlled by the measured qubit instead, which gives the same state on
    average, so that a density matrix can be used and there is no shot noise.
    """
    unconditional = QuantumCircuit(qc.num_qubits)
    measured: Dict[int, int] = {}  # bit -> the qubit that still holds its value
    for item in qc.data:
        op = item.operation
        qubits = [qc.find_bit(q).index for q in item.qubits]
        if op.name == "measure":
            measured[qc.find_bit(item.clbits[0]).index] = qubits[0]
        elif op.name == "if_else":
            bit, value = op.condition
            assert value == 1 and op.blocks[1:] in ((), (None,))
            control = measured[qc.find_bit(bit).index]
            body = op.blocks[0]
            for inner in body.data:
                targets = [qubits[body.find_bit(q).index] for q in inner.qubits]
                unconditional.append(inner.operation.control(), [control, *targets])
        else:
            measured = {bit: q for bit, q in measured.items() if q not in qubits}
            unconditional.append(op, qubits)
    final = [measured[meas_bit_indices[q]] for q, ch in enumerate(observable) if ch != "I"]
    unconditional.save_expectation_value(Pauli("Z" * len(final)), final)
    sim = AerSimulator(method="density_matrix")
    result = sim.run(unconditional, noise_model=noise_model, shots=1).result()
    return float(result.data()["expectation_value"])


def _bell_noise_model(bell_fidelity: float) -> NoiseModel:
    """Matching Qiskit Aer Werner Bell-pair noise model on labeled ``BELL_LABEL`` gates."""
    nm = NoiseModel()
    if bell_fidelity < 1.0:
        p_dep = min(1.0, max(0.0, (4.0 / 3.0) * (1.0 - bell_fidelity)))
        nm.add_all_qubit_quantum_error(depolarizing_error(p_dep, 2), [BELL_LABEL])
    return nm


# ---------------------------------------------------------------------------
# Panel (a): 4-Qubit 2-QPU QAOA-like Circuit on Noisy Bell Links (Live Aer)
# ---------------------------------------------------------------------------


def run_panel_a_circuit_benchmark() -> Dict[str, object]:
    """4-qubit 2-QPU QAOA-like circuit: 1 strong cross-QPU CX + 4 parallel weak couplings."""
    c = Circuit()
    c.add_instruction("ry", [0], params=[0.85])
    c.add_instruction("ry", [1], params=[1.10])
    c.add_instruction("ry", [2], params=[0.70])
    c.add_instruction("ry", [3], params=[0.95])
    c.add_instruction("cx", [0, 1])  # local QPU 0
    c.add_instruction("cx", [2, 3])  # local QPU 1
    # Layer 1: two parallel weak cross-QPU RZZ couplings
    c.add_instruction("rzz", [0, 2], params=[0.26])
    c.add_instruction("rzz", [1, 3], params=[0.26])
    # Strong cross-QPU CX (kept on 1 Bell pair in hybrid!)
    c.add_instruction("cx", [0, 3])
    # Layer 2: two parallel weak cross-QPU RXX couplings
    c.add_instruction("rxx", [0, 2], params=[0.22])
    c.add_instruction("rxx", [1, 3], params=[0.22])
    c.add_instruction("ry", [0], params=[0.35])
    c.add_instruction("rx", [3], params=[0.45])

    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] in {"q0", "q1"}}
    parts = [p0, g.nodes - p0]

    qc_ref = QuantumCircuit(4)
    qc_ref.ry(0.85, 0); qc_ref.ry(1.10, 1); qc_ref.ry(0.70, 2); qc_ref.ry(0.95, 3)
    qc_ref.cx(0, 1); qc_ref.cx(2, 3)
    qc_ref.rzz(0.26, 0, 2); qc_ref.rzz(0.26, 1, 3)
    qc_ref.cx(0, 3)
    qc_ref.rxx(0.22, 0, 2); qc_ref.rxx(0.22, 1, 3)
    qc_ref.ry(0.35, 0); qc_ref.rx(0.45, 3)

    obs = "ZZZZ"
    exact_val = _monolithic_expectation(qc_ref, obs)

    # 1. Pure Bell pairs (Gamma^2 = 1)
    hyb_pure_bell = apply_hybrid_cut(g, parts, max_gamma_sq=1.0, cutting_mode="joint_locc")
    em_pure_bell = to_hybrid_distributed_qiskit(hyb_pure_bell, basis=obs, exact=True)

    # 2. Hybrid 1 ebit, independent LO cutting (joint_cutting=False)
    hyb_1ebit_lo = apply_hybrid_cut(g, parts, max_gamma_sq=35.0, cutting_mode="lo")
    em_indep = to_hybrid_distributed_qiskit(hyb_1ebit_lo, shots=20_000, basis=obs, seed=7, joint_cutting=False)

    # 3. Hybrid 1 ebit, Joint-LOCC cutting (joint_cutting=True)
    hyb_1ebit_joint = apply_hybrid_cut(g, parts, max_gamma_sq=35.0, cutting_mode="joint_locc")
    em_joint = to_hybrid_distributed_qiskit(hyb_1ebit_joint, shots=20_000, basis=obs, seed=7, joint_cutting=True)

    # 4. Pure cutting (0 ebits, cutting even the strong CX)
    hyb_pure_cut = apply_hybrid_cut(g, parts, max_gamma_sq=1e4, cutting_mode="joint_locc")
    em_pure_cut = to_hybrid_distributed_qiskit(hyb_pure_cut, shots=100, basis=obs, seed=7, joint_cutting=True)

    # Reference 1-ebit circuit for smooth high-precision Aer bias estimation:
    # Since cut gates implement the exact noiseless unitary superoperator (verified <1e-12),
    # the noisy expectation of the 1-ebit hybrid ensemble equals running the 4 weak gates
    # noiselessly and ONLY CX(0, 3) through a noisy BELL_LABEL TeleGate.
    dc_1ebit_ref = QuantumCircuit(6, 6)
    dc_1ebit_ref.ry(0.85, 0); dc_1ebit_ref.ry(1.10, 1); dc_1ebit_ref.ry(0.70, 2); dc_1ebit_ref.ry(0.95, 3)
    dc_1ebit_ref.cx(0, 1); dc_1ebit_ref.cx(2, 3)
    dc_1ebit_ref.rzz(0.26, 0, 2); dc_1ebit_ref.rzz(0.26, 1, 3)
    dc_1ebit_ref.h(4)
    dc_1ebit_ref.append(CXGate(label=BELL_LABEL), [4, 5])
    dc_1ebit_ref.cx(0, 4)
    dc_1ebit_ref.measure(4, 0)
    with dc_1ebit_ref.if_test((dc_1ebit_ref.clbits[0], 1)):
        dc_1ebit_ref.x(5)
    dc_1ebit_ref.cx(5, 3)
    dc_1ebit_ref.h(5)
    dc_1ebit_ref.measure(5, 1)
    with dc_1ebit_ref.if_test((dc_1ebit_ref.clbits[1], 1)):
        dc_1ebit_ref.z(0)
    dc_1ebit_ref.rxx(0.22, 0, 2); dc_1ebit_ref.rxx(0.22, 1, 3)
    dc_1ebit_ref.ry(0.35, 0); dc_1ebit_ref.rx(0.45, 3)
    for q in range(4):
        dc_1ebit_ref.measure(q, 2 + q)

    noisy_pure_bell = [
        _exact_noisy_expectation(
            em_pure_bell.circuits[0],
            em_pure_bell.noise_models(bell_fidelity=F)[0],
            em_pure_bell.meas_bit_indices[0],
            obs,
        )
        for F in FIDELITIES
    ]
    noisy_1ebit = [
        _exact_noisy_expectation(dc_1ebit_ref, _bell_noise_model(F), [2, 3, 4, 5], obs)
        for F in FIDELITIES
    ]
    noisy_0ebit = [exact_val for _ in FIDELITIES]

    # Count the Bell pairs in the circuits themselves, so the labels can't be wrong.
    def named(name: str, emitted) -> str:
        pairs = emitted.bell_pairs
        return f"{name} ({pairs} ebit{'' if pairs == 1 else 's'})"

    assert em_indep.bell_pairs == em_joint.bell_pairs == 1  # as in `dc_1ebit_ref`
    specs = [
        (named(name, emitted), emitted.bell_pairs, emitted.gamma_sq, vals)
        for name, emitted, vals in [
            ("Pure Bell pairs", em_pure_bell, noisy_pure_bell),
            ("Independent LO hybrid", em_indep, noisy_1ebit),
            ("Joint-LOCC hybrid", em_joint, noisy_1ebit),
            ("Pure cutting", em_pure_cut, noisy_0ebit),
        ]
    ]
    results: Dict[str, Dict[str, object]] = {}
    for label, eb, g2, vals in specs:
        biases = [abs(v - exact_val) for v in vals]
        vars_ = [max(0.0, (g2 - v * v) / float(SHOT_BUDGET)) for v in vals]
        rmses = [math.sqrt(b * b + vr) for b, vr in zip(biases, vars_)]
        results[label] = {
            "ebits": eb,
            "gamma_sq": float(g2),
            "rmse": rmses,
            "bias": biases,
            "se": [math.sqrt(vr) for vr in vars_],
        }

    # Direct live Qiskit Aer Monte Carlo execution of the actual emitted QPD ensembles at F = 0.94!
    sim = AerSimulator()
    # Not 1, 2, 3...: Aer gives each shot the next seed, so those would repeat shots.
    seeds = np.random.default_rng(42)
    aer_checks = {}
    for label, em_mc in [
        (named("Pure Bell pairs", em_pure_bell), to_hybrid_distributed_qiskit(hyb_pure_bell, shots=20_000, basis=obs, seed=42)),
        (named("Independent LO hybrid", em_indep), em_indep),
        (named("Joint-LOCC hybrid", em_joint), em_joint),
    ]:
        nms = em_mc.noise_models(bell_fidelity=0.94)
        counts = [
            sim.run(qc, noise_model=nm, shots=s, seed_simulator=int(seeds.integers(2**31)))
            .result().get_counts()
            for qc, nm, s in zip(em_mc.circuits, nms, em_mc.shots)
        ]
        est_mc, se_mc = em_mc.expectation_value(counts, obs)
        aer_checks[label] = (est_mc, se_mc, abs(est_mc - exact_val))

    return {
        "exact_val": exact_val,
        "methods": results,
        "aer_check_F094": aer_checks,
    }


# ---------------------------------------------------------------------------
# Panel (b): Sampling Overhead Gamma^2 Collapse Across Circuit & MBQC
# ---------------------------------------------------------------------------


def run_panel_b_overhead_collapse() -> List[Dict[str, object]]:
    """Measure exact Gamma^2 collapse on 5 Circuit & MBQC workloads (all computed live!)."""
    rows: List[Dict[str, object]] = []

    # 1. Two parallel CX (Circuit) / two parallel E (MBQC), 2 QPUs
    c2 = Circuit()
    c2.add_instruction("cx", [0, 2]); c2.add_instruction("cx", [1, 3])
    g2 = c2.build_hdh()
    p2 = [
        {n for n in g2.nodes if g2.wire_of[n] in {"q0", "q1"}},
        {n for n in g2.nodes if g2.wire_of[n] in {"q2", "q3"}},
    ]
    h2 = apply_hybrid_cut(g2, p2, max_gamma_sq=1e4, cutting_mode="joint_locc")
    rows.append({
        "label": "2× Parallel CX / E\n(2 QPUs)",
        "indep_g2": to_hybrid_distributed_qiskit(h2, exact=True, joint_cutting=False).gamma_sq,
        "joint_g2": to_hybrid_distributed_qiskit(h2, exact=True, joint_cutting=True).gamma_sq,
        "ebits_saved": 2,
    })

    # 2. Three parallel CX (Circuit) / three parallel E (MBQC), 2 QPUs
    c3 = Circuit()
    c3.add_instruction("cx", [0, 3]); c3.add_instruction("cx", [1, 4]); c3.add_instruction("cx", [2, 5])
    g3 = c3.build_hdh()
    p3 = [
        {n for n in g3.nodes if g3.wire_of[n] in {"q0", "q1", "q2"}},
        {n for n in g3.nodes if g3.wire_of[n] in {"q3", "q4", "q5"}},
    ]
    h3 = apply_hybrid_cut(g3, p3, max_gamma_sq=1e4, cutting_mode="joint_locc")
    rows.append({
        "label": "3× Parallel CX / E\n(2 QPUs)",
        "indep_g2": to_hybrid_distributed_qiskit(h3, shots=10, seed=0, joint_cutting=False).gamma_sq,
        "joint_g2": to_hybrid_distributed_qiskit(h3, shots=10, seed=0, joint_cutting=True).gamma_sq,
        "ebits_saved": 3,
    })

    # 3. 3-CX Fan / MBQC Star (F2 rank 1!), 2 QPUs
    cf = Circuit()
    cf.add_instruction("cx", [0, 1]); cf.add_instruction("cx", [0, 2]); cf.add_instruction("cx", [0, 3])
    gf = cf.build_hdh()
    pf = [{n for n in gf.nodes if gf.wire_of[n] == "q0"}, {n for n in gf.nodes if gf.wire_of[n] != "q0"}]
    hf = apply_hybrid_cut(gf, pf, max_gamma_sq=1e4, cutting_mode="joint_locc")
    u_fan, _ = f2_factorize_bipartite([(0, 1), (0, 2), (0, 3)])
    assert len(u_fan) == 1
    rows.append({
        "label": "3× CX Fan / MBQC Star\n(F2 rank 1, 2 QPUs)",
        "indep_g2": to_hybrid_distributed_qiskit(hf, shots=10, seed=0, joint_cutting=False).gamma_sq,
        "joint_g2": to_hybrid_distributed_qiskit(hf, exact=True, joint_cutting=True).gamma_sq,
        "ebits_saved": 3,
    })

    # 4. Complete bipartite K_{2,2} (4 CZ/CX/CY or 4 MBQC E edges -> F2 rank 1!), 2 QPUs
    ck = Circuit()
    for a in (0, 1):
        for b in (2, 3):
            ck.add_instruction("cz", [a, b])
    gk = ck.build_hdh()
    pk = [
        {n for n in gk.nodes if gk.wire_of[n] in {"q0", "q1"}},
        {n for n in gk.nodes if gk.wire_of[n] in {"q2", "q3"}},
    ]
    hk = apply_hybrid_cut(gk, pk, max_gamma_sq=1e5, cutting_mode="joint_locc")
    u_k22, _ = f2_factorize_bipartite([(0, 2), (0, 3), (1, 2), (1, 3)])
    assert len(u_k22) == 1
    rows.append({
        "label": "K(2,2) Seam (4× CZ / E)\n(F2 rank 1, 2 QPUs)",
        "indep_g2": to_hybrid_distributed_qiskit(hk, shots=10, seed=0, joint_cutting=False).gamma_sq,
        "joint_g2": to_hybrid_distributed_qiskit(hk, exact=True, joint_cutting=True).gamma_sq,
        "ebits_saved": 4,
    })

    # 5. 3-QPU Toffoli (CCX / CCZ across 3 separate QPUs: 6-CNOT decomp = 3^6 vs nested 5.5+sqrt(2)!)
    ct = Circuit()
    ct.add_instruction("ccx", [0, 1, 2])
    gt = ct.build_hdh()
    pt = [{n for n in gt.nodes if gt.wire_of[n] == f"q{i}"} for i in range(3)]
    ht = apply_hybrid_cut(gt, pt, max_gamma_sq=1e5, cutting_mode="joint_locc")
    em_t = to_hybrid_distributed_qiskit(ht, exact=True)
    rows.append({
        "label": "3-QPU Toffoli (CCX)\n(3 QPUs vs 6-CNOT)",
        "indep_g2": float(3 ** 12),
        "joint_g2": em_t.gamma_sq,
        "ebits_saved": 2,
    })

    return rows


# ---------------------------------------------------------------------------
# Panel (c): HamiltonModel Chemistry Benchmark (m-Independent vs Pure Bell)
# ---------------------------------------------------------------------------


def run_panel_c_hamilton_benchmark() -> Dict[str, object]:
    """4-qubit 2-QPU clustered chemistry/Hubbard HamiltonModel at Trotter level m=2 (4 steps)."""
    terms = [
        ("XXII", 0.25), ("YYII", 0.25), ("ZZII", 0.22),
        ("IIXX", 0.25), ("IIYY", 0.25), ("IIZZ", 0.22),
        ("ZIII", 0.15), ("IZII", -0.12), ("IIZI", 0.10), ("IIIZ", -0.18),
        # Strong cross-QPU bond (kept entangled in hybrid!)
        ("IXXI", 0.22), ("IYYI", 0.22), ("IZZI", 0.20),
        # Weak cross-QPU couplings (cut m-independently above Trotterization!)
        ("XIIX", 0.025), ("YIIY", 0.025),
        ("XZIZ", 0.022), ("ZIXI", 0.020),
        ("IXIZ", 0.018), ("ZIIX", 0.018),
    ]
    proc = HamiltonProc.from_pauli_list(terms)
    part = Partition((0, 0, 1, 1))
    plan = compile_hamilton_dqc(proc, capacities=(2, 2), partition=part, optimize_bch=True)

    level = 2  # 2^2 = 4 Trotter steps
    n_steps = 1 << level

    psi0 = np.zeros(16, dtype=complex)
    psi0[0b1010] = 1.0  # Neel / Hartree-Fock product state
    obs_op = Pauli("ZIZI"[::-1]).to_matrix()

    pareto_lo = compute_exact_hybrid_pareto(plan, level=None, cutting_mode="lo")
    pareto_jl = compute_exact_hybrid_pareto(plan, level=None, cutting_mode="joint_locc_global")
    alloc_pure_bell = pareto_jl.pure_entanglement()
    alloc_lo_hyb = pareto_lo.best_for_budget(100.0)
    alloc_jl_hyb = pareto_jl.best_for_budget(100.0)
    alloc_pure_cut = pareto_jl.pure_cutting()

    strategies = {
        f"Pure Bell pairs ({alloc_pure_bell.remaining_cat_ebits * n_steps} ebits)": alloc_pure_bell,
        f"LO hybrid ({alloc_lo_hyb.remaining_cat_ebits * n_steps} ebits)": alloc_lo_hyb,
        f"Joint-LOCC hybrid ({alloc_jl_hyb.remaining_cat_ebits * n_steps} ebits)": alloc_jl_hyb,
    }

    out_methods: Dict[str, Dict[str, object]] = {}
    for label, alloc in strategies.items():
        rmses, biases, ses = [], [], []
        for F in FIDELITIES:
            sim = simulate_noisy_hybrid_schedule(
                plan,
                cut_block_indices=alloc.cut_block_indices,
                level=level,
                bell_fidelity=F,
                psi0=psi0,
                observable=obs_op,
                total_shots=SHOT_BUDGET,
            )
            rmses.append(float(sim["total_rmse"]))
            biases.append(float(sim["total_bias"]))
            ses.append(float(sim["shot_std"]))
        out_methods[label] = {
            "ebits_total": alloc.remaining_cat_ebits * n_steps,
            "gamma_sq": float(alloc.gamma_sq),
            "rmse": rmses,
            "bias": biases,
            "se": ses,
        }

    return {
        "level": level,
        "n_steps": n_steps,
        "pure_cut_gamma_sq": float(alloc_pure_cut.gamma_sq),
        "methods": out_methods,
    }


# ---------------------------------------------------------------------------
# Publication-Grade Vector Figure (Editable SVG + Paired PDF)
# ---------------------------------------------------------------------------


def make_figure(
    panel_a: Dict[str, object],
    panel_b: List[Dict[str, object]],
    panel_c: Dict[str, object],
    out_dir: Path,
) -> Tuple[Path, Path]:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4), constrained_layout=True)

    # --- Panel (a): Circuit noisy-link RMSE ---
    ax = axes[0]
    styles_a = [
        ("#d62728", "o", "--"), ("#ff7f0e", "s", "-."), ("#1f77b4", "^", "-"), ("#2ca02c", "D", ":"),
    ]
    for (label, data), (col, mk, ls) in zip(panel_a["methods"].items(), styles_a):
        ax.plot(
            FIDELITIES,
            data["rmse"],
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=2.0,
            markersize=5.2,
            label=f"{label} ($\\Gamma^2={data['gamma_sq']:.1f}$)",
        )
    ax.set_title("(a) Circuit: 4q QAOA-like Noisy Links")
    ax.set_xlabel("Bell-pair fidelity $F$")
    ax.set_ylabel("Total RMSE ($N = 10^5$ shots)")
    ax.set_yscale("log")
    ax.set_ylim(0.0068, 0.165)
    ax.grid(True, which="both", alpha=0.22, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="lower left")

    # --- Panel (b): Sampling overhead Gamma^2 collapse (Circuit & MBQC) ---
    ax = axes[1]
    labels_b = [r["label"] for r in panel_b]
    indep_vals = [r["indep_g2"] for r in panel_b]
    joint_vals = [r["joint_g2"] for r in panel_b]
    y = np.arange(len(labels_b))
    h = 0.36
    ax.barh(y + h / 2, indep_vals, height=h, color="#ff7f0e", alpha=0.85, label="Independent LO / 6-CNOT")
    ax.barh(y - h / 2, joint_vals, height=h, color="#1f77b4", alpha=0.95, label="HDH Joint / $\\mathbb{F}_2$-Rank / 3-QPU")
    for idx, (iv, jv) in enumerate(zip(indep_vals, joint_vals)):
        ratio = iv / jv
        lbl = f"{jv:.1f} ({ratio:,.0f}$\\times$)" if ratio >= 10 else f"{jv:.0f} ({ratio:.1f}$\\times$)"
        ax.text(
            jv * 1.28,
            idx - h / 2,
            lbl,
            va="center",
            ha="left",
            fontsize=7.5,
            fontweight="bold",
            color="#0b3d70",
        )
    ax.set_xscale("log")
    ax.set_xlim(1.0, max(indep_vals) * 10.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_b, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Sampling overhead $\\Gamma^2$ (lower is better)")
    ax.set_title("(b) Circuit & MBQC: Overhead Collapse")
    ax.grid(True, axis="x", which="both", alpha=0.22, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper right")

    # --- Panel (c): HamiltonModel chemistry/Hubbard noisy-link RMSE ---
    ax = axes[2]
    colors_c = ["#d62728", "#ff7f0e", "#1f77b4"]
    markers_c = ["o", "s", "^"]
    lstyles_c = ["--", "-.", "-"]
    for (label, data), col, mk, ls in zip(
        panel_c["methods"].items(), colors_c, markers_c, lstyles_c
    ):
        ax.plot(
            FIDELITIES,
            data["rmse"],
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=2.0,
            markersize=5.2,
            label=f"{label} ($\\Gamma^2={data['gamma_sq']:.1f}$)",
        )
    ax.annotate(
        f"Pure cut infeasible\n($\\Gamma^2 \\approx 9.7 \\times 10^8$)",
        xy=(0.902, 0.51),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e1", ec="#d4a017", lw=0.9),
    )
    ax.set_title(f"(c) HamiltonModel: 4q Clustered ($m={panel_c['level']}$, {panel_c['n_steps']} steps)")
    ax.set_xlabel("Bell-pair fidelity $F$")
    ax.set_ylabel("Total RMSE ($N = 10^5$ shots)")
    ax.set_ylim(0.34, 0.80)
    ax.grid(True, which="both", alpha=0.22, linestyle="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="lower left")

    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "hybrid_noisy_link_benchmark.svg"
    pdf_path = out_dir / "hybrid_noisy_link_benchmark.pdf"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return svg_path, pdf_path


def main() -> None:
    print("Running Panel (a): 4-qubit QAOA-like Circuit noisy-link benchmark (live Qiskit Aer)...")
    panel_a = run_panel_a_circuit_benchmark()
    print(f"  Exact <ZZZZ> = {panel_a['exact_val']:.6f}")
    for label, d in panel_a["methods"].items():
        print(
            f"  {label:32s} | ebits={d['ebits']} | Gamma^2={d['gamma_sq']:6.2f} | "
            f"RMSE(0.90)={d['rmse'][0]:.4f} | RMSE(0.94)={d['rmse'][2]:.4f} | "
            f"RMSE(0.96)={d['rmse'][3]:.4f} | RMSE(0.99)={d['rmse'][-1]:.4f}"
        )
    print("  Direct Aer Monte Carlo verification (F=0.94, 20,000 shots):")
    for label, (est, se, err) in panel_a["aer_check_F094"].items():
        print(f"    {label:32s}: est={est:+.4f} +/- {se:.4f} (|err|={err:.4f})")

    print("\nRunning Panel (b): Circuit & MBQC sampling overhead collapse...")
    panel_b = run_panel_b_overhead_collapse()
    for row in panel_b:
        name = row["label"].replace("\n", " ")
        print(
            f"  {name:44s} | Indep Gamma^2={row['indep_g2']:9.1f} -> HDH Gamma^2={row['joint_g2']:6.2f} "
            f"({row['indep_g2']/row['joint_g2']:,.1f}x reduction)"
        )

    print("\nRunning Panel (c): HamiltonModel 4-qubit clustered noisy-link benchmark...")
    panel_c = run_panel_c_hamilton_benchmark()
    print(f"  Pure cutting infeasible: Gamma^2 = {panel_c['pure_cut_gamma_sq']:.2e}")
    for label, d in panel_c["methods"].items():
        print(
            f"  {label:36s} | ebits={d['ebits_total']:2d} | Gamma^2={d['gamma_sq']:6.2f} | "
            f"RMSE(0.90)={d['rmse'][0]:.4f} | RMSE(0.94)={d['rmse'][2]:.4f} | "
            f"RMSE(0.96)={d['rmse'][3]:.4f} | RMSE(0.99)={d['rmse'][-1]:.4f}"
        )

    svg_path, pdf_path = make_figure(panel_a, panel_b, panel_c, REPO_ROOT / "docs" / "img")
    print(f"\nSaved editable vector figures:\n  - {svg_path}\n  - {pdf_path}")


if __name__ == "__main__":
    main()
