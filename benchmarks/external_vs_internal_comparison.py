"""End-to-end Comparison Stage: Internal HDH Cutters vs. External Library Cutters.

Loads a long, structured circuit from MQT Bench (default: ``cdkm_ripple_carry_adder``
at ``n=16`` qubits, depth 170, 239 elementary gates, under heterogeneous QPU
capacities ``[5, 4, 4, 3]``), runs every available internal HDH cutter, native
hypergraph/graph/ILP backend, external DQC compiler, and external classical
circuit-cutting library, audits hard capacity compliance, writes machine-readable
CSV/JSON summaries, and generates a multi-panel vector figure (``.svg`` + ``.pdf``).

Usage:
    python -m benchmarks.external_vs_internal_comparison
    python -m benchmarks.external_vs_internal_comparison --circuit vqe_su2 --n-qubits 16 --caps 5,4,4,3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from qiskit import transpile

from hdh.converters import from_qiskit
from hdh.passes.external import (
    ComparisonResult,
    CutterCategory,
    HardwareSpec,
    cutter_status,
    list_cutters,
    run_cutter,
)

DEFAULT_CIRCUIT = "cdkm_ripple_carry_adder"
DEFAULT_N_QUBITS = 16
DEFAULT_CAPS = [5, 4, 4, 3]
DEFAULT_BASIS = ["rx", "ry", "rz", "h", "x", "z", "cx"]
OUT_DIR = Path(__file__).parent / "results"


def load_mqtbench_circuit(name: str, n_qubits: int):
    """Load an MQT Bench circuit and normalize it to elementary gates once so
    HDH and all external cutters see the exact same circuit."""
    from mqt.bench import BenchmarkLevel, get_benchmark

    qc = get_benchmark(name, BenchmarkLevel.INDEP, circuit_size=n_qubits)
    qc = qc.remove_final_measurements(inplace=False)
    qc = transpile(qc, basis_gates=DEFAULT_BASIS, optimization_level=0)
    return qc


def run_comparison_stage(
    *,
    circuit_name: str = DEFAULT_CIRCUIT,
    n_qubits: int = DEFAULT_N_QUBITS,
    caps: Sequence[int] = DEFAULT_CAPS,
    seed: int = 0,
    timeout_s: float = 45.0,
    cutters: Optional[Sequence[str]] = None,
) -> Dict:
    """Execute all available cutters on the shared MQT Bench workload."""
    qc = load_mqtbench_circuit(circuit_name, n_qubits)
    hdh = from_qiskit(qc)
    spec = HardwareSpec(k=len(caps), cap=list(caps), seed=seed, timeout_s=timeout_s)

    n_2q = sum(1 for inst in qc.data if inst.operation.num_qubits >= 2)
    workload_meta = {
        "circuit": circuit_name,
        "n_qubits": int(qc.num_qubits),
        "depth": int(qc.depth()),
        "n_gates": int(len(qc.data)),
        "n_2q_gates": int(n_2q),
        "basis_gates": list(DEFAULT_BASIS),
        "k": int(spec.k),
        "cap": spec.normalised_caps(),
        "seed": int(seed),
    }

    target_specs = (
        [c for c in list_cutters() if c.name in set(cutters)]
        if cutters is not None
        else list_cutters()
    )
    status_map = cutter_status()

    results: List[ComparisonResult] = []
    skipped: List[Dict[str, str]] = []
    errors: List[Dict[str, str]] = []

    for cspec in target_specs:
        st = status_map[cspec.name]
        if not st["available"]:
            skipped.append({"backend": cspec.name, "reason": st["reason"]})
            continue
        try:
            res = run_cutter(cspec.name, hdh, spec)
            results.append(res)
        except Exception as exc:
            errors.append({"backend": cspec.name, "error": f"{type(exc).__name__}: {exc}"})

    return {
        "workload": workload_meta,
        "results": [r.to_dict() for r in results],
        "skipped": skipped,
        "errors": errors,
    }


def save_outputs(report: Dict, out_dir: Path = OUT_DIR) -> Dict[str, Path]:
    """Write CSV and JSON comparison reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w = report["workload"]
    stem = f"external_vs_internal_{w['circuit']}_n{w['n_qubits']}"

    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = out_dir / f"{stem}.csv"
    fieldnames = [
        "backend",
        "display_name",
        "version",
        "category",
        "ran_on_hdh",
        "isolated_env",
        "feasible",
        "ebits",
        "gamma_sq",
        "n_wire_cuts",
        "n_gate_cuts",
        "capacity_overflow",
        "heterogeneous_caps_supported",
        "runtime_s",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["results"]:
            writer.writerow({k: row.get(k) for k in fieldnames})

    return {"json": json_path, "csv": csv_path}


def _group_color(row: Dict) -> str:
    """Consistent colorblind-safe Okabe-Ito palette distinguishing internal HDH,
    native hypergraph/ILP, external DQC, and classical circuit cutters."""
    if not row["feasible"]:
        return "#999999"  # gray for capacity-infeasible runs
    if row["backend"].startswith("hdh_"):
        return "#0072B2"  # strong blue: HDH internal built-in
    if row["ran_on_hdh"]:
        return "#009E73"  # teal/green: HDH-native external hypergraph/graph/ILP
    if row["category"] == CutterCategory.CIRCUIT_CUTTING.value:
        return "#CC79A7"  # magenta/purple: classical circuit cutting
    return "#E69F00"  # orange: external circuit-only DQC compiler


def plot_comparison(report: Dict, out_dir: Path = OUT_DIR) -> Dict[str, Path]:
    """Generate an editable vector versus figure (.svg + .pdf) comparing
    internal HDH cutters against external DQC and circuit-cutting libraries."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    w = report["workload"]
    rows = report["results"]
    ent_rows = [r for r in rows if r["ebits"] is not None]
    cut_rows = [r for r in rows if r["category"] == CutterCategory.CIRCUIT_CUTTING.value and r["gamma_sq"] is not None]

    # Order Panel A: feasible first sorted by ebits ascending, then infeasible sorted by ebits.
    ent_rows.sort(key=lambda r: (0 if r["feasible"] else 1, float(r["ebits"]), float(r["runtime_s"])))

    has_cutting = len(cut_rows) > 0
    if has_cutting:
        fig = plt.figure(figsize=(14.8, 9.0))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.38, 1.0], width_ratios=[1.35, 1.0], hspace=0.42, wspace=0.28)
        ax_ebit = fig.add_subplot(gs[:, 0])
        ax_pareto = fig.add_subplot(gs[0, 1])
        ax_cut = fig.add_subplot(gs[1, 1])
    else:
        fig, (ax_ebit, ax_pareto) = plt.subplots(1, 2, figsize=(13.5, 6.5))
        ax_cut = None

    # --- Panel A: E-bits comparison (Internal HDH vs External DQC / Hypergraph) ---
    y_pos = list(range(len(ent_rows)))
    labels = []
    for r in ent_rows:
        tag = "[HDH]" if r["ran_on_hdh"] else ("[Ext-Iso]" if r["isolated_env"] else "[Ext]")
        labels.append(f"{r['display_name']}  {tag}")

    ebits_vals = [float(r["ebits"]) for r in ent_rows]
    colors = [_group_color(r) for r in ent_rows]
    bars = ax_ebit.barh(y_pos, ebits_vals, color=colors, edgecolor="#222222", linewidth=0.7, height=0.68)

    for bar, r in zip(bars, ent_rows):
        if not r["feasible"]:
            bar.set_hatch("///")
            ovf = r["capacity_overflow"]
            suffix = f" (infeasible: ovf={ovf})" if ovf > 0 else " (uniform cap only)"
        else:
            suffix = ""
        ax_ebit.text(
            bar.get_width() + max(ebits_vals) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(round(r['ebits']))}{suffix}",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#444444" if not r["feasible"] else "#111111",
            fontweight="bold" if r["backend"].startswith("hdh_") and r["feasible"] else "normal",
        )

    ax_ebit.set_yticks(y_pos)
    ax_ebit.set_yticklabels(labels)
    ax_ebit.invert_yaxis()
    ax_ebit.set_xlabel("Communication Cost (e-bits / cut quantum hyperedges)")
    ax_ebit.set_title("A. Entanglement-Based Cutters: Internal HDH vs. External")
    ax_ebit.set_xlim(0, max(ebits_vals) * 1.42)
    ax_ebit.grid(axis="x", linestyle="--", alpha=0.35)
    ax_ebit.spines["top"].set_visible(False)
    ax_ebit.spines["right"].set_visible(False)

    # Highlight HDH optimal static reference line
    hdh_feasible = [float(r["ebits"]) for r in ent_rows if r["backend"] == "hdh_compute_cut" and r["feasible"]]
    if hdh_feasible:
        ax_ebit.axvline(hdh_feasible[0], color="#0072B2", linestyle=":", linewidth=1.2, alpha=0.8)

    # --- Panel B: Runtime vs E-bits Pareto (Feasible Cutters Only) ---
    feas_ent = [r for r in ent_rows if r["feasible"]]
    rt_all = [max(float(r["runtime_s"]) * 1000.0, 0.05) for r in feas_ent]
    eb_all = [float(r["ebits"]) for r in feas_ent]
    for r, rt_ms, eb in zip(feas_ent, rt_all, eb_all):
        marker = "D" if r["backend"].startswith("hdh_") else ("s" if r["ran_on_hdh"] else "o")
        size = 82 if r["backend"].startswith("hdh_") else 58
        ax_pareto.scatter(
            rt_ms,
            eb,
            color=_group_color(r),
            marker=marker,
            s=size,
            edgecolors="#222222",
            linewidths=0.7,
            zorder=4,
        )

    ax_pareto.set_xscale("log")
    if rt_all and eb_all:
        ax_pareto.set_xlim(min(rt_all) * 0.45, max(rt_all) * 4.5)
        eb_span = max(max(eb_all) - min(eb_all), 10.0)
        ax_pareto.set_ylim(min(eb_all) - eb_span * 0.22, max(eb_all) + eb_span * 0.16)

    # Clean, non-overlapping callouts with leader lines for dense clusters
    short_names = {
        "hdh_compute_cut": "HDH compute_cut",
        "hdh_kahypar": "HDH KaHyPar",
        "mtkahypar": "Mt-KaHyPar",
        "pymetis": "PyMetis",
        "kaminpar": "KaMinPar",
        "exact_ilp": "Exact ILP",
        "disqco_mlfm": "DISQCO MLFM",
        "disqco_fgp_roee": "DISQCO FGP-rOEE",
        "autocomm_pymetis": "AutoComm (PyMetis)",
        "autocomm_sequential": "AutoComm (seq)",
        "pytket_dqc_annealing": "pytket-dqc",
        "dagp_acyclic": "dagP (acyclic)",
        "mldhgp_acyclic": "mlDHGP (directed)",
        "qdice_pymetis": "Q-DICE (routing)",
        "scotch_gmap": "SCOTCH gmap",
        "freight_streaming": "FREIGHT",
        "kahip_kaffpa": "KaHIP KaFFPa",
    }
    # Deterministic per-backend label offsets (dx, dy, ha) to prevent collisions
    custom_offsets = {
        "pymetis": (0, 12, "center"),
        "kaminpar": (-8, 16, "right"),
        "mtkahypar": (-14, -18, "right"),
        "hdh_kahypar": (10, 34, "left"),
        "hdh_compute_cut": (14, 18, "left"),
        "disqco_fgp_roee": (12, -20, "left"),
        "autocomm_pymetis": (10, -10, "left"),
        "autocomm_sequential": (8, -4, "left"),
        "pytket_dqc_annealing": (-8, -18, "right"),
        "exact_ilp": (-10, 14, "right"),
        "disqco_mlfm": (-8, 12, "right"),
        "qdice_pymetis": (-10, 10, "right"),
        "mldhgp_acyclic": (10, 12, "left"),
        "scotch_gmap": (16, 4, "left"),
        "freight_streaming": (-8, -18, "right"),
        "kahip_kaffpa": (10, 14, "left"),
    }
    for r, rt_ms, eb in zip(feas_ent, rt_all, eb_all):
        short = short_names.get(r["backend"], r["display_name"])
        dx, dy, ha = custom_offsets.get(r["backend"], (6, 6, "left"))
        is_hdh_core = r["backend"].startswith("hdh_")
        ax_pareto.annotate(
            short,
            (rt_ms, eb),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.6,
            fontweight="bold" if is_hdh_core else "normal",
            color="#005080" if is_hdh_core else "#111111",
            arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.6, "shrinkA": 0, "shrinkB": 3},
        )

    ax_pareto.set_xlabel("Runtime (ms, log scale)")
    ax_pareto.set_ylabel("E-bits (feasible only)")
    ax_pareto.set_title("B. E-bits vs. Runtime (Feasible Cutters)")
    ax_pareto.grid(True, which="both", linestyle="--", alpha=0.3)
    ax_pareto.spines["top"].set_visible(False)
    ax_pareto.spines["right"].set_visible(False)

    # --- Panel C: Classical Circuit-Cutting Overhead (strictly separate axis) ---
    if ax_cut is not None:
        cut_rows.sort(key=lambda r: float(r["gamma_sq"]))
        cx = list(range(len(cut_rows)))
        gvals = [max(float(r["gamma_sq"]), 1.0) for r in cut_rows]
        cbars = ax_cut.barh(cx, gvals, color="#CC79A7", edgecolor="#222222", linewidth=0.7, height=0.58)
        for bar, r in zip(cbars, cut_rows):
            wc = r["n_wire_cuts"] or 0
            gc = r["n_gate_cuts"] or 0
            ax_cut.text(
                bar.get_width() * 1.45,
                bar.get_y() + bar.get_height() / 2.0,
                f"{r['gamma_sq']:.1e} ({wc}w, {gc}g)",
                va="center",
                ha="left",
                fontsize=7.8,
            )
        ax_cut.set_xscale("log")
        ax_cut.set_yticks(cx)
        ax_cut.set_yticklabels([f"{r['display_name']}  [Ext]" for r in cut_rows])
        ax_cut.invert_yaxis()
        ax_cut.set_xlabel("Quasiprobability Sampling Overhead $\\Gamma^2$ (log scale)")
        ax_cut.set_title("C. Classical Circuit Cutting (Separate Metric: $\\Gamma^2$)")
        ax_cut.set_xlim(1.0, max(gvals) * 1e11)
        ax_cut.grid(axis="x", linestyle="--", alpha=0.35)
        ax_cut.spines["top"].set_visible(False)
        ax_cut.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor="#0072B2", edgecolor="#222222", label="Internal HDH cutter (runs on HDH)"),
        Patch(facecolor="#009E73", edgecolor="#222222", label="HDH-native external hypergraph/ILP (runs on HDH)"),
        Patch(facecolor="#E69F00", edgecolor="#222222", label="External DQC compiler (translated circuit)"),
        Patch(facecolor="#CC79A7", edgecolor="#222222", label="External circuit cutter (translated circuit, $\\Gamma^2$)"),
        Patch(facecolor="#999999", edgecolor="#222222", hatch="///", label="Infeasible under heterogeneous QPU caps"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        f"MQT Bench Comparison Stage: {w['circuit']} "
        f"(n={w['n_qubits']} qubits, depth={w['depth']}, {w['n_gates']} gates, {w['n_2q_gates']} CX, caps={w['cap']})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(bottom=0.13, top=0.90, left=0.22, right=0.97)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"external_vs_internal_{w['circuit']}_n{w['n_qubits']}"
    svg_path = out_dir / f"{stem}.svg"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(svg_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {"svg": svg_path, "pdf": pdf_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HDH vs External Cutters MQT Bench comparison stage.")
    parser.add_argument("--circuit", default=DEFAULT_CIRCUIT, help="MQT Bench circuit name.")
    parser.add_argument("--n-qubits", type=int, default=DEFAULT_N_QUBITS, help="Number of qubits.")
    parser.add_argument(
        "--caps",
        default=",".join(str(c) for c in DEFAULT_CAPS),
        help="Comma-separated per-QPU capacities, e.g. '5,4,4,3'.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    caps = [int(x.strip()) for x in args.caps.split(",") if x.strip()]
    report = run_comparison_stage(
        circuit_name=args.circuit,
        n_qubits=args.n_qubits,
        caps=caps,
        seed=args.seed,
        timeout_s=args.timeout,
    )
    data_paths = save_outputs(report, out_dir=args.out_dir)
    fig_paths = plot_comparison(report, out_dir=args.out_dir)

    w = report["workload"]
    print(f"\n=== Comparison Stage Complete: {w['circuit']} (n={w['n_qubits']}, depth={w['depth']}, caps={w['cap']}) ===")
    print(f"Ran: {len(report['results'])} | Skipped: {len(report['skipped'])} | Errors: {len(report['errors'])}")
    for r in sorted(report["results"], key=lambda x: (x["category"], x["ebits"] if x["ebits"] is not None else 1e9)):
        metric = (
            f"ebits={r['ebits']:.0f}"
            if r["ebits"] is not None
            else f"gamma^2={r['gamma_sq']:.2e}" if r["gamma_sq"] is not None else "infeasible"
        )
        print(
            f"  {r['backend']:28s} | hdh={str(r['ran_on_hdh']):5s} | iso={str(r['isolated_env']):5s} "
            f"| {metric:16s} | feas={str(r['feasible']):5s} | ovf={r['capacity_overflow']:2d} | {r['runtime_s']*1000:7.2f}ms"
        )
    if report["errors"]:
        print("\nErrors:")
        for e in report["errors"]:
            print(" ", e)
    print("\nSaved outputs:")
    for k, p in {**data_paths, **fig_paths}.items():
        print(f"  {k}: {p}")


if __name__ == "__main__":
    main()
