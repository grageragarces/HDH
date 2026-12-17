"""
Regenerates the communication primitive circuits shown in docs/models.md:

    docs/img/teledata.svg    hdh.passes.primitives.teledata()
    docs/img/telegate.svg    hdh.passes.primitives.telegate()
    docs/img/shared_pair.svg to_distributed_qiskit(..., share_pairs=True), for two CNOTs

The circuits are drawn from the library's own functions, so rerun this after
changing them. Needs Qiskit's drawer:  pip install pylatexenc
Run from the repository root:  python miscellaneous/primitive_figures.py
"""

import os

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from hdh.converters import from_qiskit, to_distributed_qiskit
from hdh.passes.primitives import teledata, telegate

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "img")
QPU_COLOURS = ("#e8f1fb", "#fdf0e1")

matplotlib.use("Agg")  # other backends size the figure slightly differently
plt.rcParams["svg.fonttype"] = "path"  # text becomes outlines, so SVGs render without the font
plt.rcParams["svg.hashsalt"] = "hdh"   # same input, same file


def draw(primitive, qpus, filename):
    """Draw `primitive` with its wires grouped by QPU.

    `qpus` lists, per QPU, its wires top to bottom as (primitive qubit, name).
    """
    wires = [wire for qpu in qpus for wire in qpu]
    registers = {qubit: QuantumRegister(1, name) for qubit, name in wires}
    bits = ClassicalRegister(2, "c")
    qc = QuantumCircuit(*registers.values(), bits)
    qc.compose(primitive, [registers[i][0] for i in range(primitive.num_qubits)], bits, inplace=True)

    fig = qc.draw("mpl", style="bw", cregbundle=False, fold=-1)
    ax = fig.axes[0]

    # The boxes around conditional gates are white in this style.
    for patch in ax.patches:
        if isinstance(patch, FancyBboxPatch):
            patch.set_edgecolor("#778899")

    # The drawer puts wire i at y = -i; shade the wires of each QPU, leaving room
    # for its name after the last gate.
    left, right = ax.get_xlim()
    right += 1.3
    ax.set_xlim(left, right)
    top = 0
    for name, colour, qpu in zip("AB", QPU_COLOURS, qpus):
        ax.add_patch(Rectangle((left, -(top + len(qpu)) + 0.5), right - left, len(qpu),
                               color=colour, zorder=-10, linewidth=0))
        ax.text(right - 0.12, -(top + (len(qpu) - 1) / 2), f"QPU {name}", ha="right",
                va="center", fontsize=13, fontweight="bold", color="#555555")
        top += len(qpu)

    fig.savefig(os.path.join(OUT, filename), bbox_inches="tight", facecolor="white",
                metadata={"Date": None})
    plt.close(fig)


def two_gates_one_pair():
    """Two CNOTs with the same control, whose targets are on the other QPU."""
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(0, 2)
    return to_distributed_qiskit(
        from_qiskit(qc), [{"q0"}, {"q1", "q2"}], share_pairs=True).circuit


if __name__ == "__main__":
    draw(teledata(), [[(0, "state"), (1, "bell_a")], [(2, "bell_b")]], "teledata.svg")
    draw(telegate(), [[(0, "control"), (2, "bell_a")], [(3, "bell_b"), (1, "target")]], "telegate.svg")
    draw(two_gates_one_pair(),
         [[(0, "control"), (3, "bell_a")], [(4, "bell_b"), (1, "target_1"), (2, "target_2")]],
         "shared_pair.svg")
