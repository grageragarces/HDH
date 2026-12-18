"""Scaled MQT Bench Comparison Suite (n = 20..100 qubits & 5 capacity regimes).

Evaluates HDH's internal cutters (with and without HDH-native Cat/TP-comm burst
aggregation), HDH-native external partitioners, and external DQC compilers across:

1. **Qubit-count scaling (n ≈ 20, 30, 40, 50, 75, 100):** 6 diverse MQT Bench
   workloads (``cdkm_ripple_carry_adder``, ``vbe_ripple_carry_adder``, ``wstate``,
   ``vqe_real_amp``, ``qaoa``, ``qft``) under tight heterogeneous 4-QPU caps.
2. **Capacity-regime sweep (n ≈ 40):** 5 hardware regimes across the same 6
   circuits — tight homogeneous (k=4), tight heterogeneous (k=4), loose
   heterogeneous (+25% slack, k=4), tight heterogeneous (k=6), and tight
   heterogeneous (k=8).

Designed for low, bounded memory usage (sequential execution with explicit
``gc.collect()`` and RSS logging after every workload, plus incremental JSON
checkpointing).

Usage:
    python -m benchmarks.mqtbench_scaling_suite
    python -m benchmarks.mqtbench_scaling_suite --sizes 20,30,40,50,75,100 --timeout 45
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import resource
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from hdh.converters import from_qiskit
from hdh.passes.external import HardwareSpec, cutter_status, run_cutter
from benchmarks.external_vs_internal_comparison import OUT_DIR, load_mqtbench_circuit


SCALING_BACKENDS: List[str] = [
    "hdh_kahypar_agg",
    "hdh_compute_cut_agg",
    "hdh_kahypar",
    "hdh_compute_cut",
    "mtkahypar",
    "kaminpar",
    "scotch_gmap",
    "exact_ilp",
    "autocomm_pymetis",
    "autocomm_sequential",
    "disqco_mlfm",
    "disqco_fgp_roee",
    "pytket_dqc_annealing",
]

SCALING_FAMILIES: List[str] = [
    "cdkm_ripple_carry_adder",
    "vbe_ripple_carry_adder",
    "wstate",
    "vqe_real_amp",
    "qaoa",
    "qft",
]

NOMINAL_SIZES: List[int] = [20, 30, 40, 50, 75, 100]

DEFAULT_REGIMES: Tuple[str, ...] = (
    "tight_homog_k4",
    "tight_hetero_k4",
    "loose_hetero_k4",
    "tight_hetero_k6",
    "tight_hetero_k8",
)


def _max_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    return (raw / (1024.0 * 1024.0)) if sys.platform == "darwin" else (raw / 1024.0)


def valid_qubit_count(family: str, nominal_n: int) -> int:
    """Return the nearest valid qubit count for ``family``."""
    if family == "vbe_ripple_carry_adder":
        # Requires (n - 1) % 3 == 0, n >= 4 -> 19, 31, 40, 49, 76, 100
        rem = (nominal_n - 1) % 3
        if rem == 0:
            return nominal_n
        return nominal_n + 1 if rem == 2 else max(4, nominal_n - 1)
    if family == "cdkm_ripple_carry_adder":
        return nominal_n if nominal_n % 2 == 0 else nominal_n + 1
    return nominal_n


def _ratio_caps(n: int, ratios: Sequence[float]) -> List[int]:
    k = len(ratios)
    caps = [max(2, int(round(n * r))) for r in ratios]
    diff = n - sum(caps)
    idx = 0
    while diff != 0:
        step = 1 if diff > 0 else -1
        if caps[idx % k] + step >= 2:
            caps[idx % k] += step
            diff -= step
        idx += 1
    return sorted(caps, reverse=True)


def make_caps(n: int, regime: str) -> List[int]:
    """Construct deterministic per-QPU capacity vectors for a hardware regime."""
    if regime == "tight_homog_k4":
        base, rem = divmod(n, 4)
        return [base + (1 if i < rem else 0) for i in range(4)]

    if regime == "tight_hetero_k4":
        return _ratio_caps(n, [0.32, 0.26, 0.24, 0.18])

    if regime == "loose_hetero_k4":
        tight = make_caps(n, "tight_hetero_k4")
        return [c + max(1, int(round(c * 0.25))) for c in tight]

    if regime == "tight_hetero_k6":
        return _ratio_caps(n, [0.24, 0.20, 0.17, 0.16, 0.13, 0.10])

    if regime == "tight_hetero_k8":
        return _ratio_caps(n, [0.19, 0.16, 0.14, 0.13, 0.12, 0.10, 0.09, 0.07])

    raise ValueError(f"Unknown capacity regime: {regime}")


def _run_one_workload(
    family: str,
    n: int,
    caps: List[int],
    backends: Sequence[str],
    *,
    seed: int = 0,
    timeout_s: float = 45.0,
) -> Dict:
    qc = load_mqtbench_circuit(family, n)
    hdh = from_qiskit(qc)
    n_2q = sum(1 for inst in qc.data if inst.operation.num_qubits >= 2)
    n_gates = int(len(qc.data))
    depth = int(qc.depth())
    n_qubits = int(qc.num_qubits)
    results: Dict[str, Dict] = {}

    for b in backends:
        b_timeout = min(timeout_s, 15.0) if b == "exact_ilp" else timeout_s
        spec = HardwareSpec(k=len(caps), cap=caps, seed=seed, timeout_s=b_timeout)
        try:
            res = run_cutter(b, hdh, spec)
            results[b] = {
                "status": "ok",
                "display_name": res.display_name,
                "ran_on_hdh": bool(res.ran_on_hdh),
                "isolated_env": bool(res.isolated_env),
                "aux_comm": int((res.metadata or {}).get("aux_comm_qubits_per_qpu", 0)),
                "feasible": bool(res.feasible),
                "ebits": float(res.ebits) if res.ebits is not None else None,
                "overflow": int(res.capacity_overflow),
                "runtime_ms": float(res.runtime_s) * 1000.0,
            }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            is_timeout = "Timeout" in err_msg or "timed out" in err_msg.lower()
            results[b] = {
                "status": "timeout" if is_timeout else "error",
                "feasible": False,
                "ebits": None,
                "overflow": 0,
                "runtime_ms": b_timeout * 1000.0 if is_timeout else None,
                "error": err_msg[:200],
            }

    del qc, hdh
    gc.collect()

    return {
        "family": family,
        "n_qubits": n_qubits,
        "depth": depth,
        "n_gates": n_gates,
        "n_2q_gates": int(n_2q),
        "caps": caps,
        "max_rss_mb": round(_max_rss_mb(), 1),
        "results": results,
    }


def run_scaling_suite(
    *,
    sizes: Sequence[int] = NOMINAL_SIZES,
    families: Sequence[str] = SCALING_FAMILIES,
    regimes: Sequence[str] = DEFAULT_REGIMES,
    regime_nominal_n: int = 40,
    seed: int = 0,
    timeout_s: float = 45.0,
    checkpoint_path: Optional[Path] = None,
) -> Dict:
    status = cutter_status()
    active = [b for b in SCALING_BACKENDS if b in status and status[b]["available"]]

    size_runs: Dict[str, List[Dict]] = {}
    regime_runs: Dict[str, List[Dict]] = {}

    def _build_report() -> Dict:
        return {
            "backends": active,
            "families": list(families),
            "sizes": [int(s) for s in sizes],
            "regimes": list(regimes),
            "regime_nominal_n": int(regime_nominal_n),
            "timeout_s": float(timeout_s),
            "peak_rss_mb": round(_max_rss_mb(), 1),
            "size_runs": size_runs,
            "regime_runs": regime_runs,
        }

    def _checkpoint() -> None:
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(json.dumps(_build_report(), indent=2), encoding="utf-8")

    # 1. Qubit-count scaling (tight_hetero_k4 across nominal sizes)
    for nom_n in sizes:
        bucket: List[Dict] = []
        for fam in families:
            n = valid_qubit_count(fam, nom_n)
            caps = make_caps(n, "tight_hetero_k4")
            print(
                f"[scaling n~{nom_n:3d}] {fam:24s} (n={n:3d}, caps={caps}, rss={_max_rss_mb():.0f}MB)...",
                flush=True,
            )
            rec = _run_one_workload(fam, n, caps, active, seed=seed, timeout_s=timeout_s)
            bucket.append(rec)
        size_runs[str(nom_n)] = bucket
        _checkpoint()

    # 2. Capacity-regime sweep at regime_nominal_n (reusing tight_hetero_k4 if present)
    for reg in regimes:
        if reg == "tight_hetero_k4" and str(regime_nominal_n) in size_runs:
            regime_runs[reg] = size_runs[str(regime_nominal_n)]
            _checkpoint()
            continue
        bucket = []
        for fam in families:
            n = valid_qubit_count(fam, regime_nominal_n)
            caps = make_caps(n, reg)
            print(
                f"[regime {reg:15s}] {fam:24s} (n={n:3d}, caps={caps}, rss={_max_rss_mb():.0f}MB)...",
                flush=True,
            )
            rec = _run_one_workload(fam, n, caps, active, seed=seed, timeout_s=timeout_s)
            bucket.append(rec)
        regime_runs[reg] = bucket
        _checkpoint()

    return _build_report()


def save_scaling_outputs(report: Dict, out_dir: Path = OUT_DIR) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "external_vs_internal_mqtbench_scaling"
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fieldnames = [
        "experiment",
        "group",
        "family",
        "n_qubits",
        "depth",
        "n_2q_gates",
        "caps",
        "backend",
        "status",
        "feasible",
        "ebits",
        "overflow",
        "runtime_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for nom_n, runs in report["size_runs"].items():
            for run in runs:
                for b, r in run["results"].items():
                    w.writerow(
                        {
                            "experiment": "size_scaling",
                            "group": f"n={nom_n}",
                            "family": run["family"],
                            "n_qubits": run["n_qubits"],
                            "depth": run["depth"],
                            "n_2q_gates": run["n_2q_gates"],
                            "caps": json.dumps(run["caps"]),
                            "backend": b,
                            "status": r["status"],
                            "feasible": r["feasible"],
                            "ebits": r.get("ebits"),
                            "overflow": r.get("overflow"),
                            "runtime_ms": r.get("runtime_ms"),
                        }
                    )
        for reg, runs in report["regime_runs"].items():
            for run in runs:
                for b, r in run["results"].items():
                    w.writerow(
                        {
                            "experiment": "capacity_regime",
                            "group": reg,
                            "family": run["family"],
                            "n_qubits": run["n_qubits"],
                            "depth": run["depth"],
                            "n_2q_gates": run["n_2q_gates"],
                            "caps": json.dumps(run["caps"]),
                            "backend": b,
                            "status": r["status"],
                            "feasible": r["feasible"],
                            "ebits": r.get("ebits"),
                            "overflow": r.get("overflow"),
                            "runtime_ms": r.get("runtime_ms"),
                        }
                    )
    return {"json": json_path, "csv": csv_path}


_CURVE_SPECS = [
    ("hdh_kahypar_agg", "HDH KaHyPar + agg (+2c)", "#0072B2", "D", "-", 2.2),
    ("hdh_compute_cut_agg", "HDH compute_cut + agg (+2c)", "#56B4E9", "o", "-", 2.0),
    ("hdh_kahypar", "HDH KaHyPar (0c)", "#009E73", "s", "--", 1.7),
    ("scotch_gmap", "SCOTCH gmap (0c)", "#2B8CBE", "^", ":", 1.5),
    ("autocomm_sequential", "AutoComm (seq, +2c)", "#E69F00", "v", "-", 1.8),
    ("disqco_mlfm", "DISQCO MLFM", "#D55E00", "P", "-", 1.9),
    ("pytket_dqc_annealing", "pytket-dqc (Annealing)", "#CC79A7", "X", "-", 1.9),
    ("exact_ilp", "Exact ILP (HiGHS, 0c)", "#444444", "*", ":", 1.6),
]


def plot_scaling_suite(report: Dict, out_dir: Path = OUT_DIR) -> Dict[str, Path]:
    """Generate editable vector (.svg + .pdf) scaling summary and per-family figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    sizes = report["sizes"]
    n_fam = len(report["families"])
    regimes = report["regimes"]
    to_s = float(report["timeout_s"])

    # ---- Figure 1: 3-Panel Summary (Scaling E-bits, Scaling Runtime, Capacity Regimes) ----
    fig = plt.figure(figsize=(15.8, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.05], width_ratios=[1.0, 1.0], hspace=0.40, wspace=0.25)
    ax_eb = fig.add_subplot(gs[0, 0])
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_reg = fig.add_subplot(gs[1, :])

    for b, lbl, col, mk, ls, lw in _CURVE_SPECS:
        if b not in report["backends"]:
            continue
        xs_eb, ys_eb = [], []
        xs_rt, ys_rt = [], []
        for s in sizes:
            runs = report["size_runs"][str(s)]
            feas_eb = [
                r["results"][b]["ebits"]
                for r in runs
                if r["results"][b]["feasible"] and r["results"][b]["ebits"] is not None
            ]
            ok_rt = [r["results"][b]["runtime_ms"] for r in runs if r["results"][b]["runtime_ms"] is not None]
            # Only plot true 6/6 feasible averages so partial-timeout means never look artificially low.
            if len(feas_eb) == n_fam:
                xs_eb.append(s)
                ys_eb.append(sum(feas_eb) / len(feas_eb))
            if ok_rt:
                xs_rt.append(s)
                ys_rt.append(sum(ok_rt) / len(ok_rt))

        if xs_eb:
            ax_eb.plot(xs_eb, ys_eb, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0)
        if xs_rt:
            ax_rt.plot(xs_rt, ys_rt, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0)

    ax_eb.set_xticks(sizes)
    ax_eb.set_xticklabels([f"n≈{s}" for s in sizes])
    ax_eb.set_xlabel(f"Circuit Size (Nominal Qubits, {n_fam} MQT Bench Families, Tight Heterogeneous k=4)")
    ax_eb.set_ylabel("Mean Entanglement Cost (e-bits)")
    ax_eb.set_title(f"A. Entanglement Scaling Across n = {sizes[0]}–{sizes[-1]} ({n_fam}/{n_fam} Feasible Only; Lines Stop on Timeout)")
    ax_eb.grid(True, linestyle="--", alpha=0.35)
    ax_eb.spines["top"].set_visible(False)
    ax_eb.spines["right"].set_visible(False)
    ax_eb.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=1)

    ax_rt.set_yscale("log")
    ax_rt.set_xticks(sizes)
    ax_rt.set_xticklabels([f"n≈{s}" for s in sizes])
    ax_rt.set_xlabel(f"Circuit Size (Nominal Qubits, {n_fam} MQT Bench Families)")
    ax_rt.set_ylabel("Mean Runtime per Circuit (ms, log scale)")
    ax_rt.set_title(f"B. Runtime Scaling Across n = {sizes[0]}–{sizes[-1]} (Timeout Cap = {to_s:.0f} s)")
    ax_rt.axhline(to_s * 1000.0, color="#999999", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_rt.text(sizes[0] + 1, to_s * 1000.0 * 1.15, f"{to_s:.0f} s timeout cap", fontsize=7.5, color="#666666")
    ax_rt.grid(True, which="both", linestyle="--", alpha=0.3)
    ax_rt.spines["top"].set_visible(False)
    ax_rt.spines["right"].set_visible(False)

    # --- Panel C: Capacity-Regime Comparison ---
    regime_labels = {
        "tight_homog_k4": "Tight Homog.\n(k=4, 0% slack)",
        "tight_hetero_k4": "Tight Hetero.\n(k=4, 0% slack)",
        "loose_hetero_k4": "Loose Hetero.\n(k=4, +25% slack)",
        "tight_hetero_k6": "Tight Hetero.\n(k=6, 0% slack)",
        "tight_hetero_k8": "Tight Hetero.\n(k=8, 0% slack)",
    }
    bar_backends = [
        ("hdh_kahypar_agg", "HDH KaHyPar + agg (+2c)", "#0072B2"),
        ("hdh_compute_cut_agg", "HDH compute_cut + agg (+2c)", "#56B4E9"),
        ("autocomm_pymetis", "AutoComm (PyMetis, +2c)", "#F0E442"),
        ("autocomm_sequential", "AutoComm (seq, +2c)", "#E69F00"),
        ("disqco_mlfm", "DISQCO MLFM", "#D55E00"),
        ("pytket_dqc_annealing", "pytket-dqc", "#CC79A7"),
        ("hdh_kahypar", "HDH KaHyPar (0c)", "#009E73"),
    ]
    present_bars = [(b, lbl, col) for b, lbl, col in bar_backends if b in report["backends"]]
    n_b = len(present_bars)
    width = 0.82 / max(1, n_b)
    x_reg = list(range(len(regimes)))

    max_y = 1.0
    for b_idx, (b, lbl, col) in enumerate(present_bars):
        xs = [x + (b_idx - (n_b - 1) / 2.0) * width for x in x_reg]
        ys = []
        feas_counts = []
        to_counts = []
        for reg in regimes:
            runs = report["regime_runs"][reg]
            eb_feas = [
                r["results"][b]["ebits"]
                for r in runs
                if r["results"][b]["feasible"] and r["results"][b]["ebits"] is not None
            ]
            n_f = len(eb_feas)
            n_to = sum(1 for r in runs if r["results"][b]["status"] == "timeout")
            # Only draw a bar for true 6/6 feasible results; never draw misleading partial bars.
            val = (sum(eb_feas) / n_f) if n_f == n_fam else 0.0
            ys.append(val)
            feas_counts.append(n_f)
            to_counts.append(n_to)
            max_y = max(max_y, val)

        bars = ax_reg.bar(xs, ys, width=width * 0.92, label=lbl, color=col, edgecolor="#222222", linewidth=0.55)
        for bar, val, nf, nto in zip(bars, ys, feas_counts, to_counts):
            if nf == n_fam:
                ax_reg.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + max_y * 0.015,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#111111",
                    fontweight="bold" if b.startswith("hdh_") else "normal",
                )
            else:
                reason = f"timeout ({nf}/{n_fam})" if nto > 0 else f"infeas ({nf}/{n_fam})"
                ax_reg.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max_y * 0.025,
                    reason,
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=6.8,
                    color="#666666",
                )

    ax_reg.set_xticks(x_reg)
    ax_reg.set_xticklabels([regime_labels.get(r, r) for r in regimes])
    ax_reg.set_ylabel(f"Mean Entanglement Cost Across {n_fam} Circuits (e-bits)")
    ax_reg.set_title(
        f"C. Capacity-Regime Comparison at n ≈ {report['regime_nominal_n']} "
        f"(Only {n_fam}/{n_fam} Feasible Compilers Shown as Bars)"
    )
    ax_reg.set_ylim(0, max_y * 1.26)
    ax_reg.grid(axis="y", linestyle="--", alpha=0.35)
    ax_reg.spines["top"].set_visible(False)
    ax_reg.spines["right"].set_visible(False)
    ax_reg.legend(frameon=False, fontsize=7.8, ncol=4, loc="upper left")

    fig.suptitle(
        f"Scaled MQT Bench Comparison: Qubit Scaling (n = {sizes[0]}–{sizes[-1]}) & Hardware Capacity Regimes (k = 4, 6, 8 QPUs)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(bottom=0.09, top=0.90, left=0.07, right=0.97)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "external_vs_internal_mqtbench_scaling"
    svg_path = out_dir / f"{stem}.svg"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(svg_path)
    fig.savefig(pdf_path)
    plt.close(fig)

    # ---- Figure 2: 2x3 Per-Family E-bit Scaling Breakdown (n = 20..100) ----
    fam_titles = {
        "cdkm_ripple_carry_adder": "CDKM Ripple-Carry Adder",
        "vbe_ripple_carry_adder": "VBE Ripple-Carry Adder",
        "wstate": "W-State",
        "vqe_real_amp": "VQE RealAmplitudes",
        "qaoa": "QAOA (dense 2Q)",
        "qft": "QFT (all-to-all CP)",
    }
    fig2, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), sharex=True)
    axes_flat = list(axes.flat)
    fam_curves = [c for c in _CURVE_SPECS if c[0] in {"hdh_kahypar_agg", "hdh_compute_cut_agg", "hdh_kahypar", "autocomm_sequential", "disqco_mlfm", "pytket_dqc_annealing"}]

    for f_idx, fam in enumerate(report["families"]):
        ax = axes_flat[f_idx]
        for b, lbl, col, mk, ls, lw in fam_curves:
            if b not in report["backends"]:
                continue
            xs, ys = [], []
            for s in sizes:
                runs = report["size_runs"][str(s)]
                match = next((r for r in runs if r["family"] == fam), None)
                if match is None:
                    continue
                res_b = match["results"].get(b, {})
                if res_b.get("feasible") and res_b.get("ebits") is not None:
                    xs.append(match["n_qubits"])
                    ys.append(float(res_b["ebits"]))
            if xs:
                ax.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.5)
        ax.set_title(fam_titles.get(fam, fam), fontsize=10.2, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if f_idx % 3 == 0:
            ax.set_ylabel("Entanglement Cost (e-bits)")
        if f_idx >= 3:
            ax.set_xlabel("Qubits (n)")
        ax.set_xticks(sizes)

    handles, leg_labels = axes_flat[0].get_legend_handles_labels()
    fig2.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.01))
    fig2.suptitle(
        f"Per-Circuit-Family Entanglement Scaling (n = {sizes[0]}–{sizes[-1]}, Tight Heterogeneous k=4; Missing Points = Timeout/Infeasible)",
        fontsize=11.6,
        fontweight="bold",
        y=0.97,
    )
    fig2.subplots_adjust(bottom=0.14, top=0.89, left=0.06, right=0.98, hspace=0.28, wspace=0.22)

    fam_svg = out_dir / f"{stem}_per_family.svg"
    fam_pdf = out_dir / f"{stem}_per_family.pdf"
    fig2.savefig(fam_svg)
    fig2.savefig(fam_pdf)
    plt.close(fig2)

    return {"svg": svg_path, "pdf": pdf_path, "per_family_svg": fam_svg, "per_family_pdf": fam_pdf}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scaled MQT Bench comparison (n=20..100 & capacity regimes).")
    parser.add_argument(
        "--sizes",
        default=",".join(str(s) for s in NOMINAL_SIZES),
        help="Comma-separated nominal qubit counts, e.g. '20,30,40,50,75,100'.",
    )
    parser.add_argument("--regime-n", type=int, default=40, help="Nominal qubit count for capacity-regime sweep.")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    ckpt = args.out_dir / "external_vs_internal_mqtbench_scaling.json"
    report = run_scaling_suite(
        sizes=sizes,
        regime_nominal_n=args.regime_n,
        seed=args.seed,
        timeout_s=args.timeout,
        checkpoint_path=ckpt,
    )
    data_paths = save_scaling_outputs(report, out_dir=args.out_dir)
    fig_paths = plot_scaling_suite(report, out_dir=args.out_dir)

    print(f"\n=== Qubit Scaling Summary (Tight Heterogeneous k=4, peak RSS={report['peak_rss_mb']:.0f}MB) ===")
    for s in report["sizes"]:
        runs = report["size_runs"][str(s)]
        print(f"\n--- Nominal n={s} ---")
        for b in report["backends"]:
            ebs = [r["results"][b]["ebits"] for r in runs if r["results"][b]["ebits"] is not None]
            feas = sum(1 for r in runs if r["results"][b]["feasible"])
            tos = sum(1 for r in runs if r["results"][b]["status"] == "timeout")
            errs = sum(1 for r in runs if r["results"][b]["status"] == "error")
            rts = [r["results"][b]["runtime_ms"] for r in runs if r["results"][b]["runtime_ms"] is not None]
            eb_str = f"{sum(ebs)/len(ebs):7.1f}" if ebs else "    N/A"
            rt_str = f"{sum(rts)/len(rts):8.1f}ms" if rts else "      N/A"
            print(f"  {b:24s} | mean_eb={eb_str} | feas={feas}/{len(runs)} | to={tos} err={errs} | {rt_str}")

    print(f"\n=== Capacity Regime Summary (n~{report['regime_nominal_n']}, 6 circuits) ===")
    for reg in report["regimes"]:
        runs = report["regime_runs"][reg]
        print(f"\n--- Regime: {reg} ---")
        for b in report["backends"]:
            ebs = [r["results"][b]["ebits"] for r in runs if r["results"][b]["ebits"] is not None]
            feas = sum(1 for r in runs if r["results"][b]["feasible"])
            tos = sum(1 for r in runs if r["results"][b]["status"] == "timeout")
            rts = [r["results"][b]["runtime_ms"] for r in runs if r["results"][b]["runtime_ms"] is not None]
            eb_str = f"{sum(ebs)/len(ebs):7.1f}" if ebs else "    N/A"
            rt_str = f"{sum(rts)/len(rts):8.1f}ms" if rts else "      N/A"
            print(f"  {b:24s} | mean_eb={eb_str} | feas={feas}/{len(runs)} | to={tos} | {rt_str}")

    print("\nSaved outputs:")
    for k, p in {**data_paths, **fig_paths}.items():
        print(f"  {k}: {p}")


if __name__ == "__main__":
    main()
