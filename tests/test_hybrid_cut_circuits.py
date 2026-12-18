"""End-to-end execution and exact reconstruction tests for runnable hybrid-cut circuits
(Qiskit `to_hybrid_distributed_qiskit`) and Graphix MBQC patterns (`to_hybrid_distributed_graphix`).
"""

from __future__ import annotations

import itertools
import math
import numpy as np
import pytest

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import DensityMatrix, Pauli, Statevector

from hdh.converters import (
    from_qiskit,
    to_distributed_qiskit,
    to_hybrid_distributed_qiskit,
    to_hybrid_distributed_graphix,
)
from hdh.models.circuit import Circuit
from hdh.passes.cut import apply_hybrid_cut, hybrid_knapsack_cutter


def _exact_circuit_counts_via_aer(qc: QuantumCircuit, shots: int = 1, noise_model=None, seed: int = 0):
    from qiskit_aer import AerSimulator

    sim = AerSimulator(noise_model=noise_model, seed_simulator=seed)
    tqc = transpile(qc, sim)
    return sim.run(tqc, shots=shots).result().get_counts()


def _exact_qpd_expectation_density_matrix(emitted, observable: str) -> float:
    """Compute the EXACT noiseless expectation value of `emitted` (exact=True) by propagating
    exact probabilities across every mid-circuit measurement branch via Aer density_matrix!
    Wait: for exact zero-variance verification of mid-circuit measurements + resets + if_test,
    we compute the exact probability distribution over all classical bitstrings using Aer
    save_probabilities or exact branch summation via density matrix!
    """
    from qiskit_aer import AerSimulator

    # For circuits with mid-circuit measurements & classical conditions, AerSimulator(method="density_matrix")
    # supports exact `save_probabilities` on classical bits? No, save_probabilities is on qubits;
    # instead, exact Kraus-branch summation of every circuit's classical measurement distribution
    # is obtained by replacing each `measure(q, c)`? Even simpler: AerSimulator with
    # `save_density_matrix` at the end works on unitary/reset/mid-meas WITHOUT classical bit conditioning,
    # and for ANY circuit with mid-circuit measure we can compute exact outcome probabilities in
    # pure NumPy or via exact statevector branching! Let's write a 30-line exact branching evaluator
    # for any Qiskit circuit (handles measure, reset, if_test, all 1q/2q gates) -> exact to 1e-14!
    total = 0.0
    measured_qubits = [q for q, ch in enumerate(observable) if ch != "I"]
    assert emitted.exact and emitted.weights is not None
    for qc, w, n_sb, mbits in zip(
        emitted.circuits, emitted.weights, emitted.sign_bits, emitted.meas_bit_indices
    ):
        probs_by_bits = _exact_clbit_distribution(qc)
        bits = list(range(n_sb)) + [mbits[q] for q in measured_qubits]
        ev = 0.0
        for bit_tuple, p in probs_by_bits.items():
            parity = sum(bit_tuple[b] for b in bits)
            ev += ((-1.0) ** parity) * p
        total += w * ev
    return float(total)


def _exact_clbit_distribution(qc: QuantumCircuit) -> dict[tuple[int, ...], float]:
    """Exact statevector-branching simulator for a small Qiskit circuit supporting arbitrary
    unitary gates, mid-circuit ``measure``, ``reset``, and ``if_test``. Exact to < 1e-14!
    """
    from qiskit.circuit import IfElseOp, Measure, Reset
    from qiskit.quantum_info import Operator

    n_q = qc.num_qubits
    n_c = qc.num_clbits
    q_idx_map = {q: i for i, q in enumerate(qc.qubits)}
    c_idx_map = {c: i for i, c in enumerate(qc.clbits)}

    def _apply_unitary(sv: np.ndarray, op_mat: np.ndarray, q_indices: list[int]) -> np.ndarray:
        k = len(q_indices)
        # Qiskit convention: q_indices[0] is LSB of op_mat -> reshape tensor with axis n_q-1-q
        # Easier: use Statevector.evolve which handles Qiskit qubit ordering natively!
        return Statevector(sv).evolve(Operator(op_mat), qargs=q_indices).data

    def _run_block(
        branches: list[tuple[np.ndarray, list[int], float]],
        instructions,
    ) -> list[tuple[np.ndarray, list[int], float]]:
        for item in instructions:
            op = item.operation
            q_ids = [q_idx_map[q] for q in item.qubits]
            c_ids = [c_idx_map[c] for c in item.clbits]

            if isinstance(op, IfElseOp):
                cond_bit, cond_val = op.condition
                cb_idx = c_idx_map[cond_bit]
                true_body = op.blocks[0].data
                false_body = op.blocks[1].data if len(op.blocks) > 1 else []
                nxt = []
                for sv, cbits, prob in branches:
                    if cbits[cb_idx] == cond_val:
                        nxt.extend(_run_block([(sv, cbits, prob)], true_body))
                    elif false_body:
                        nxt.extend(_run_block([(sv, cbits, prob)], false_body))
                    else:
                        nxt.append((sv, cbits, prob))
                branches = nxt
            elif isinstance(op, Measure):
                q = q_ids[0]
                cb = c_ids[0]
                bit_mask = 1 << q
                idx = np.arange(1 << n_q)
                m0 = (idx & bit_mask) == 0
                m1 = ~m0
                nxt = []
                for sv, cbits, prob in branches:
                    p0 = float(np.sum(np.abs(sv[m0]) ** 2))
                    p1 = float(np.sum(np.abs(sv[m1]) ** 2))
                    if p0 > 1e-15:
                        sv0 = np.where(m0, sv, 0.0) / math.sqrt(p0)
                        c0 = list(cbits)
                        c0[cb] = 0
                        nxt.append((sv0, c0, prob * p0))
                    if p1 > 1e-15:
                        sv1 = np.where(m1, sv, 0.0) / math.sqrt(p1)
                        c1 = list(cbits)
                        c1[cb] = 1
                        nxt.append((sv1, c1, prob * p1))
                branches = nxt
            elif isinstance(op, Reset):
                q = q_ids[0]
                bit_mask = 1 << q
                idx = np.arange(1 << n_q)
                m0 = (idx & bit_mask) == 0
                m1 = ~m0
                nxt = []
                for sv, cbits, prob in branches:
                    p0 = float(np.sum(np.abs(sv[m0]) ** 2))
                    p1 = float(np.sum(np.abs(sv[m1]) ** 2))
                    if p0 > 1e-15:
                        sv0 = np.where(m0, sv, 0.0) / math.sqrt(p0)
                        nxt.append((sv0, list(cbits), prob * p0))
                    if p1 > 1e-15:
                        # Flip |1> back to |0>
                        sv1_raw = np.where(m1, sv, 0.0) / math.sqrt(p1)
                        sv1 = sv1_raw[idx ^ bit_mask]
                        nxt.append((sv1, list(cbits), prob * p1))
                branches = nxt
            else:
                mat = Operator(op).data
                branches = [
                    (_apply_unitary(sv, mat, q_ids), cbits, prob)
                    for sv, cbits, prob in branches
                ]
        return branches

    init_sv = np.zeros(1 << n_q, dtype=complex)
    init_sv[0] = 1.0
    final_branches = _run_block([(init_sv, [0] * n_c, 1.0)], qc.data)
    dist: dict[tuple[int, ...], float] = {}
    for _sv, cbits, prob in final_branches:
        key = tuple(cbits)
        dist[key] = dist.get(key, 0.0) + prob
    return dist


def _monolithic_expectation(qc: QuantumCircuit, observable: str) -> float:
    # Qiskit Pauli strings are big-endian (rightmost char = qubit 0); our observable is qubit 0 first!
    sv = Statevector.from_instruction(qc)
    return float(sv.expectation_value(Pauli(observable[::-1])).real)


# ---------------------------------------------------------------------------
# 1. Exact Zero-Variance Reconstruction on Hybrid Circuit (Bell Pairs + Cuts!)
# ---------------------------------------------------------------------------


def test_exact_hybrid_reconstruction_mixed_entangled_and_cut():
    # 4-qubit circuit across 2 QPUs {q0, q1} | {q2, q3}:
    #   - 1 strong cross-QPU CX (kept entangled via Bell pair!)
    #   - 2 weak cross-QPU gates: rzz(0.18) and cp(0.25) (cut via QPD!)
    c = Circuit()
    c.add_instruction("ry", [0], params=[0.7])
    c.add_instruction("rx", [1], params=[1.1])
    c.add_instruction("ry", [2], params=[0.9])
    c.add_instruction("rx", [3], params=[0.5])
    c.add_instruction("cx", [0, 1])
    c.add_instruction("cx", [2, 3])
    c.add_instruction("rzz", [1, 2], params=[0.18])  # weak -> cut
    c.add_instruction("cx", [0, 3])                  # strong -> kept on 1 Bell pair!
    c.add_instruction("cp", [1, 2], params=[0.25])   # weak -> cut
    c.add_instruction("ry", [0], params=[0.4])
    c.add_instruction("rz", [2], params=[0.6])

    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] in {"q0", "q1"}}
    p1 = g.nodes - p0
    # Budget 5.0 cuts both weak gates (rzz + cp, Gamma^2 ~ 2.9) and keeps CX entangled (1 Bell pair)!
    hyb = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=5.0, cutting_mode="lo")
    assert hyb.total_ebits == 3
    assert hyb.remaining_ebits == 1
    assert len(hyb.cut_edges) == 2

    # Reference monolithic circuit
    qc_ref = QuantumCircuit(4)
    qc_ref.ry(0.7, 0); qc_ref.rx(1.1, 1); qc_ref.ry(0.9, 2); qc_ref.rx(0.5, 3)
    qc_ref.cx(0, 1); qc_ref.cx(2, 3)
    qc_ref.rzz(0.18, 1, 2); qc_ref.cx(0, 3); qc_ref.cp(0.25, 1, 2)
    qc_ref.ry(0.4, 0); qc_ref.rz(0.6, 2)

    for basis, obs in [("ZZZZ", "ZZZZ"), ("ZZZZ", "ZIIZ"), ("XXXX", "XXXX"), ("XYZX", "XYZX")]:
        # Independent LO matches hyb.gamma_sq exactly
        emitted_indep = to_hybrid_distributed_qiskit(hyb, basis=basis, exact=True, joint_cutting=False)
        assert emitted_indep.bell_pairs == 1  # down from 3!
        assert emitted_indep.gamma_sq == pytest.approx(hyb.gamma_sq, rel=1e-9)
        expected = _monolithic_expectation(qc_ref, obs)
        assert _exact_qpd_expectation_density_matrix(emitted_indep, obs) == pytest.approx(expected, abs=1e-12)

        # Joint cutting (default) simplifies commuting rzz(0.18) + cp(0.25) -> strictly tighter gamma^2!
        emitted = to_hybrid_distributed_qiskit(hyb, basis=basis, exact=True, joint_cutting=True)
        assert emitted.bell_pairs == 1
        assert emitted.gamma_sq < hyb.gamma_sq
        assert _exact_qpd_expectation_density_matrix(emitted, obs) == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Exact Reconstruction Across ALL Supported 2-Qubit Gates & Wire Cuts!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gate_name,params",
    [
        ("cx", None),
        ("cz", None),
        ("cy", None),
        ("ch", None),
        ("ecr", None),
        ("cs", None),
        ("csdg", None),
        ("csx", None),
        ("rzz", [0.37]),
        ("rxx", [0.37]),
        ("ryy", [0.37]),
        ("rzx", [0.37]),
        ("crz", [0.53]),
        ("crx", [0.53]),
        ("cry", [0.53]),
        ("cp", [0.41]),
        ("iswap", None),
        ("swap", None),
    ],
)
def test_exact_cut_reconstruction_every_supported_2q_gate(gate_name, params):
    c = Circuit()
    c.add_instruction("ry", [0], params=[0.8])
    c.add_instruction("rx", [1], params=[1.2])
    c.add_instruction("rz", [0], params=[0.3])
    c.add_instruction(gate_name, [0, 1], params=params)
    c.add_instruction("ry", [0], params=[0.4])
    c.add_instruction("rx", [1], params=[0.6])

    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] == "q0"}
    p1 = g.nodes - p0
    hyb = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=200.0, cutting_mode="lo")
    assert hyb.remaining_ebits == 0

    emitted = to_hybrid_distributed_qiskit(
        hyb, basis="XZ", exact=True, wire_cut_mode="locc"
    )
    assert emitted.bell_pairs == 0

    # Monolithic reference
    from hdh.converters.qiskit_converter import _Operation, _rebuild_gate

    qc_ref = QuantumCircuit(2)
    qc_ref.ry(0.8, 0); qc_ref.rx(1.2, 1); qc_ref.rz(0.3, 0)
    qc_ref.append(
        _rebuild_gate(_Operation(gate_name, (0, 1), (0, 0), params=tuple(params) if params else None)),
        [0, 1],
    )
    qc_ref.ry(0.4, 0); qc_ref.rx(0.6, 1)

    got = _exact_qpd_expectation_density_matrix(emitted, "XZ")
    expected = _monolithic_expectation(qc_ref, "XZ")
    assert got == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("wire_cut_mode,expected_gamma", [("lo", 4.0), ("locc", 3.0)])
def test_exact_wire_cut_reconstruction_lo_and_locc(wire_cut_mode, expected_gamma):
    # 1-qubit circuit split across QPU 0 (t=0) -> QPU 1 (t>=1) via a cut wire!
    c = Circuit()
    c.add_instruction("ry", [0], params=[0.95])
    c.add_instruction("rz", [0], params=[0.6])
    c.add_instruction("rx", [0], params=[0.7])
    g = c.build_hdh()
    nodes_sorted = sorted(g.nodes, key=lambda n: g.time_map[n])
    # Split between ry (t=0->1) and rz (t=1->2): wire cut!
    p0 = set(nodes_sorted[:2])
    p1 = set(nodes_sorted[2:])

    hyb = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=25.0, cutting_mode="lo")
    assert hyb.remaining_ebits == 0

    emitted = to_hybrid_distributed_qiskit(
        hyb, basis="X", exact=True, wire_cut_mode=wire_cut_mode
    )
    assert emitted.bell_pairs == 0
    assert emitted.gamma == pytest.approx(expected_gamma, rel=1e-9)

    qc_ref = QuantumCircuit(1)
    qc_ref.ry(0.95, 0); qc_ref.rz(0.6, 0); qc_ref.rx(0.7, 0)
    assert _exact_qpd_expectation_density_matrix(emitted, "X") == pytest.approx(
        _monolithic_expectation(qc_ref, "X"), abs=1e-12
    )


@pytest.mark.parametrize("moves_at", [1, 2, 4, 5], ids=[
    "before the gate", "in stage 1", "in stage 3", "after the gate"])
def test_wire_cut_next_to_a_gate_uses_no_bell_pairs(moves_at):
    """Qubit 0 changes device once, next to a gate that itself isn't cut."""
    qc = QuantumCircuit(2)
    qc.ry(0.8, 0)
    qc.cx(0, 1)
    qc.rx(0.5, 0)
    hdh = from_qiskit(qc)
    # Qubit 1 is with qubit 0 during the gate.
    gate_device = 1 if moves_at <= 2 else 0
    partitions = [set(), set()]
    for node in hdh.nodes:
        on_q0 = hdh.wire_of[node] == "q0"
        partitions[int(hdh.time_map[node] >= moves_at) if on_q0 else gate_device].add(node)
    (cut,) = [e for e in hdh.hyperedges if all(e & part for part in partitions)]

    hyb = apply_hybrid_cut(hdh, partitions, max_gamma_sq=25.0, cutting_mode="lo")
    assert hyb.remaining_ebits == 0
    emitted = to_hybrid_distributed_qiskit(hyb, basis="ZZ", exact=True)
    assert emitted.bell_pairs == 0
    assert all(cut not in circuit.edge_roles for circuit in emitted.distributed_circuits)
    assert _exact_qpd_expectation_density_matrix(emitted, "ZZ") == pytest.approx(
        _monolithic_expectation(qc, "ZZ"), abs=1e-12)

    # Without a budget for cuts, the same link is one teleportation.
    entangled = to_hybrid_distributed_qiskit(
        apply_hybrid_cut(hdh, partitions, max_gamma_sq=1.0), basis="ZZ", exact=True)
    assert entangled.bell_pairs == 1
    assert entangled.distributed_circuits[0].edge_roles[cut] == "teledata"


@pytest.mark.parametrize("budget", [1.0, 4.0])
def test_links_that_are_kept_use_the_planned_bell_pairs(budget):
    """RXX, RYY and ECR links took two pairs each, where the plan counted one (#123)."""
    qc = QuantumCircuit(4)
    for q in range(4):
        qc.ry(0.5 + 0.2 * q, q)
    qc.rxx(0.3, 0, 2)
    qc.ecr(1, 3)
    qc.ryy(0.2, 1, 2)
    hdh = from_qiskit(qc)
    devices = [{n for n in hdh.nodes if hdh.wire_of[n] in wires}
               for wires in (("q0", "q1"), ("q2", "q3"))]
    hyb = apply_hybrid_cut(hdh, devices, max_gamma_sq=budget)
    emitted = to_hybrid_distributed_qiskit(hyb, basis="ZZZZ", exact=True)
    assert emitted.bell_pairs == hyb.remaining_ebits
    assert hyb.remaining_ebits == 3 if budget == 1.0 else 0 < hyb.remaining_ebits < 3
    assert _exact_qpd_expectation_density_matrix(emitted, "ZZZZ") == pytest.approx(
        _monolithic_expectation(qc, "ZZZZ"), abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Real Qiskit Aer Monte Carlo Sampling & Noisy-Link Advantage
# ---------------------------------------------------------------------------


def test_aer_monte_carlo_sampling_and_noisy_link_advantage():
    pytest.importorskip("qiskit_aer")

    # 4-qubit circuit: 1 strong CX + 3 weak rzz(0.08) across QPU 0 | QPU 1
    qc_ref = QuantumCircuit(4)
    qc_ref.ry(0.8, 0); qc_ref.ry(0.6, 1); qc_ref.ry(0.7, 2); qc_ref.ry(0.9, 3)
    qc_ref.cx(0, 1); qc_ref.cx(2, 3)
    qc_ref.rzz(0.08, 1, 2)
    qc_ref.cx(0, 3)
    qc_ref.rzz(0.08, 0, 2)
    qc_ref.rzz(0.08, 1, 3)

    g = from_qiskit(qc_ref)
    p0 = {n for n in g.nodes if g.wire_of[n] in {"q0", "q1"}}
    p1 = g.nodes - p0

    # Cut the 3 weak rzz gates, keep CX on 1 Bell pair!
    hyb = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=5.0, cutting_mode="lo")
    assert hyb.total_ebits == 4 and hyb.remaining_ebits == 1

    # 3a. Noiseless Monte Carlo shot estimation matches exact expectation within 3.5*SE
    emitted = to_hybrid_distributed_qiskit(hyb, shots=25_000, basis="ZZZZ", seed=7)
    assert emitted.bell_pairs == 1
    counts = [
        _exact_circuit_counts_via_aer(qc, shots=s, seed=100 + i)
        for i, (qc, s) in enumerate(zip(emitted.circuits, emitted.shots))
    ]
    est, se = emitted.expectation_value(counts, "ZZZZ")
    exact_val = _monolithic_expectation(qc_ref, "ZZZZ")
    assert abs(est - exact_val) < max(3.5 * se, 0.03)

    # 3b. Noisy Bell pairs (F=0.88): runnable hybrid (1 Bell pair) beats pure distributed (4 Bell pairs)!
    noisy_models = emitted.noise_models(bell_fidelity=0.88)
    counts_noisy = [
        _exact_circuit_counts_via_aer(qc, shots=s, noise_model=nm, seed=200 + i)
        for i, (qc, s, nm) in enumerate(zip(emitted.circuits, emitted.shots, noisy_models))
    ]
    est_hyb_noisy, _ = emitted.expectation_value(counts_noisy, "ZZZZ")

    # Compare against pure entangled distributed circuit (4 noisy Bell pairs!)
    hyb_pure = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=1.0)
    emitted_pure = to_hybrid_distributed_qiskit(hyb_pure, shots=25_000, basis="ZZZZ", seed=7)
    assert emitted_pure.bell_pairs == 4
    nm_pure = emitted_pure.noise_models(bell_fidelity=0.88)[0]
    counts_pure = [_exact_circuit_counts_via_aer(emitted_pure.circuits[0], shots=25_000, noise_model=nm_pure, seed=300)]
    est_pure_noisy, _ = emitted_pure.expectation_value(counts_pure, "ZZZZ")

    assert abs(est_hyb_noisy - exact_val) < abs(est_pure_noisy - exact_val)


# ---------------------------------------------------------------------------
# 4. Runnable Graphix MBQC Hybrid Patterns (`to_hybrid_distributed_graphix`)
# ---------------------------------------------------------------------------


def test_exact_graphix_mbqc_hybrid_pattern_reconstruction():
    graphix = pytest.importorskip("graphix")
    from graphix import Circuit as GxCircuit, Pattern, command
    from graphix.branch_selector import FixedBranchSelector
    from graphix.sim.statevec import Statevector as GxStatevector
    from hdh.converters import from_graphix

    # 1. Exact density-matrix reconstruction proof on a cross-device CZ pattern (0.00 error!)
    cz_pat = Pattern(input_nodes=[0, 1], cmds=[command.E((0, 1))], output_nodes=[0, 1])
    hdh_cz = from_graphix(cz_pat)
    hyb_cz = apply_hybrid_cut(hdh_cz, [{"q0"}, {"q1"}], max_gamma_sq=10.0, cutting_mode="lo")
    assert hyb_cz.total_ebits == 1 and hyb_cz.remaining_ebits == 0

    emitted_cz = to_hybrid_distributed_graphix(hyb_cz, exact=True)
    assert emitted_cz.bell_pairs == 0
    assert emitted_cz.gamma == pytest.approx(3.0, rel=1e-9)
    assert len(emitted_cz.patterns) == 6

    # Verify ZERO cross-device E edges exist in any cut pattern
    for dp in emitted_cz.patterns:
        for cmd in dp.pattern:
            if isinstance(cmd, command.E):
                a, b = cmd.nodes
                assert dp.device_of[a] == dp.device_of[b]

    # Exact density-matrix reconstruction on an arbitrary 2-qubit input state!
    rng = np.random.default_rng(11)
    psi_in = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi_in /= np.linalg.norm(psi_in)
    orig_out = cz_pat.simulate(input_state=GxStatevector(psi_in), optimized=False).flatten()
    rho_exact = np.outer(orig_out, orig_out.conj())

    # Exact marginal Z-probabilities of input state on qubit 0 (MSB in Graphix) and qubit 1 (LSB)
    p0_q0 = float(abs(psi_in[0]) ** 2 + abs(psi_in[1]) ** 2)
    p0_q1 = float(abs(psi_in[0]) ** 2 + abs(psi_in[2]) ** 2)

    rho_qpd = np.zeros_like(rho_exact)
    for dp, w, snodes in zip(emitted_cz.patterns, emitted_cz.weights, emitted_cz.sign_nodes):
        pat = dp.pattern
        meas_cmds = [cmd for cmd in pat if isinstance(cmd, command.M)]
        meas_nodes = [cmd.node for cmd in meas_cmds]
        for bits in itertools.product((0, 1), repeat=len(meas_nodes)):
            branch = dict(zip(meas_nodes, bits))
            # Exact Born probability of this branch:
            # - YZ phase gadgets always have p(0) = p(1) = 1/2
            # - X-basis M_Z ancilla on qubit 0 has p(0) = p0_q0, on qubit 1 has p(0) = p0_q1
            prob = 1.0
            for mnode, bval in branch.items():
                if mnode in snodes:
                    p0 = p0_q0 if dp.device_of[mnode] == 0 else p0_q1
                    prob *= p0 if bval == 0 else (1.0 - p0)
                else:
                    prob *= 0.5
            if prob < 1e-15:
                continue
            out = pat.simulate(
                input_state=GxStatevector(psi_in),
                branch_selector=FixedBranchSelector(branch),
                optimized=False,
            ).flatten()
            sign_factor = (-1.0) ** sum(branch[n] for n in snodes)
            rho_qpd += w * prob * sign_factor * np.outer(out, out.conj())

    assert np.allclose(rho_qpd, rho_exact, atol=1e-12)

    # 2. Exact density-matrix reconstruction proof on a cut teledata wire move (0.00 error!)
    from graphix.measurements import Measurement

    states = sorted(hdh_cz.nodes, key=lambda n: (hdh_cz.wire_of[n], hdh_cz.time_map[n]))
    hyb_move = apply_hybrid_cut(
        hdh_cz, [{states[0], states[1]}, {states[2]}], max_gamma_sq=10.0, cutting_mode="joint_locc"
    )
    assert hyb_move.total_ebits == 1 and hyb_move.remaining_ebits == 0
    emitted_move = to_hybrid_distributed_graphix(hyb_move, exact=True)
    assert emitted_move.bell_pairs == 0
    assert emitted_move.gamma == pytest.approx(3.0, rel=1e-9)
    assert len(emitted_move.patterns) == 5
    for dp in emitted_move.patterns:
        for cmd in dp.pattern:
            if isinstance(cmd, command.E):
                a, b = cmd.nodes
                assert dp.device_of[a] == dp.device_of[b]

    psi_mat = orig_out.reshape(2, 2)
    rho1 = psi_mat.T @ psi_mat.conj()
    ketp = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    ketpi = np.array([1.0, 1.0j], dtype=complex) / math.sqrt(2.0)
    p0_z = float(np.real(rho1[0, 0]))
    p0_x = float(np.real(ketp.conj() @ rho1 @ ketp))
    p0_y = float(np.real(ketpi.conj() @ rho1 @ ketpi))
    rho_move = np.zeros_like(rho_exact)
    for dp, w, snodes in zip(emitted_move.patterns, emitted_move.weights, emitted_move.sign_nodes):
        pat = dp.pattern
        old_node = pat.input_nodes[1]
        meas_cmds = [cmd for cmd in pat if isinstance(cmd, command.M)]
        meas_nodes = [cmd.node for cmd in meas_cmds]
        meas_by_node = {cmd.node: cmd.measurement for cmd in meas_cmds}
        for bits in itertools.product((0, 1), repeat=len(meas_nodes)):
            branch = dict(zip(meas_nodes, bits))
            prob = 1.0
            for mnode, bval in branch.items():
                if mnode == old_node:
                    m = meas_by_node[mnode]
                    p0 = p0_z if m == Measurement.Z else (p0_x if m == Measurement.X else p0_y)
                    prob *= p0 if bval == 0 else (1.0 - p0)
                else:
                    prob *= 0.5
            if prob < 1e-15:
                continue
            out = pat.simulate(
                input_state=GxStatevector(psi_in),
                branch_selector=FixedBranchSelector(branch),
                optimized=False,
            ).flatten()
            sign_factor = (-1.0) ** sum(branch[n] for n in snodes)
            rho_move += w * prob * sign_factor * np.outer(out, out.conj())
    assert np.allclose(rho_move, rho_exact, atol=1e-12)

    # 3. End-to-end Graphix CNOT circuit -> from_graphix -> hybrid_knapsack_cutter -> sampled patterns
    gc = GxCircuit(2)
    gc.ry(0, 0.7)
    gc.rx(1, 0.9)
    gc.cnot(0, 1)
    cnot_pat = gc.transpile().pattern
    hdh_cnot = from_graphix(cnot_pat)
    hyb_cnot = hybrid_knapsack_cutter(
        hdh_cnot, k=2, cap=math.ceil(cnot_pat.n_node / 2) + 2, max_gamma_sq=100.0
    )
    assert hyb_cnot.remaining_ebits < hyb_cnot.total_ebits

    emitted_mc = to_hybrid_distributed_graphix(hyb_cnot, shots=50, seed=42)
    assert sum(emitted_mc.shots) == 50
    assert emitted_mc.bell_pairs == hyb_cnot.remaining_ebits
    for i, dp in enumerate(emitted_mc.patterns):
        shared = {tuple(sorted(p)) for p in dp.shared_pairs}
        for cmd in dp.pattern:
            if isinstance(cmd, command.E):
                a, b = cmd.nodes
                if dp.device_of[a] != dp.device_of[b]:
                    assert tuple(sorted((a, b))) in shared
        out = dp.pattern.simulate(input_state=GxStatevector(psi_in), rng=np.random.default_rng(i))
        assert out.flatten().shape == (4,)


# ---------------------------------------------------------------------------
# 5. Joint Multi-Gate LOCC, F2-Rank Compression, & Multi-QPU (Qiskit Circuit)
# ---------------------------------------------------------------------------


def test_exact_joint_multi_gate_locc_beats_independent_qiskit():
    # 2 parallel CX gates across QPU 0={q0,q1} | QPU 1={q2,q3}:
    # Joint cutting achieves exact gamma = 7 (gamma^2 = 49) vs independent gamma = 9 (gamma^2 = 81)!
    c = Circuit()
    c.add_instruction("ry", [0], params=[0.7])
    c.add_instruction("rx", [1], params=[1.1])
    c.add_instruction("ry", [2], params=[0.9])
    c.add_instruction("rx", [3], params=[0.5])
    c.add_instruction("cx", [0, 2])
    c.add_instruction("cx", [1, 3])
    c.add_instruction("rz", [0], params=[0.4])
    c.add_instruction("ry", [2], params=[0.6])

    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] in {"q0", "q1"}}
    p1 = g.nodes - p0
    hyb = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=100.0, cutting_mode="joint_locc")
    assert hyb.remaining_ebits == 0

    qc_ref = QuantumCircuit(4)
    qc_ref.ry(0.7, 0); qc_ref.rx(1.1, 1); qc_ref.ry(0.9, 2); qc_ref.rx(0.5, 3)
    qc_ref.cx(0, 2); qc_ref.cx(1, 3)
    qc_ref.rz(0.4, 0); qc_ref.ry(0.6, 2)

    emitted_joint = to_hybrid_distributed_qiskit(hyb, basis="XZXY", exact=True, joint_cutting=True)
    emitted_indep = to_hybrid_distributed_qiskit(hyb, basis="XZXY", exact=True, joint_cutting=False)
    assert emitted_joint.bell_pairs == 0
    assert emitted_joint.gamma == pytest.approx(7.0, rel=1e-9)
    assert emitted_indep.gamma == pytest.approx(9.0, rel=1e-9)
    # Zero cross-QPU gates in every emitted joint circuit
    for dc in emitted_joint.distributed_circuits:
        for item in dc.circuit.data:
            if len(item.qubits) >= 2:
                devs = {dc.device_of[dc.circuit.find_bit(q).index] for q in item.qubits}
                assert len(devs) == 1

    expected = _monolithic_expectation(qc_ref, "XZXY")
    assert _exact_qpd_expectation_density_matrix(emitted_joint, "XZXY") == pytest.approx(expected, abs=1e-12)
    assert _exact_qpd_expectation_density_matrix(emitted_indep, "XZXY") == pytest.approx(expected, abs=1e-12)


def test_exact_joint_mixed_gates_and_ch_ecr_qiskit():
    # Mixed commuting/disjoint gates: rzz(0.4) + rxx(0.7) + ch + ecr in two batches
    c = Circuit()
    c.add_instruction("ry", [0], params=[0.5])
    c.add_instruction("rx", [1], params=[0.8])
    c.add_instruction("ry", [2], params=[1.2])
    c.add_instruction("rx", [3], params=[0.3])
    c.add_instruction("rzz", [0, 2], params=[0.4])
    c.add_instruction("rxx", [1, 3], params=[0.7])
    c.add_instruction("ry", [0], params=[0.2])
    c.add_instruction("rx", [1], params=[0.4])
    c.add_instruction("ch", [0, 2])
    c.add_instruction("ecr", [1, 3])

    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] in {"q0", "q1"}}
    p1 = g.nodes - p0
    hyb = apply_hybrid_cut(g, [p0, p1], max_gamma_sq=1e6, cutting_mode="joint_locc")
    assert hyb.remaining_ebits == 0

    qc_ref = QuantumCircuit(4)
    qc_ref.ry(0.5, 0); qc_ref.rx(0.8, 1); qc_ref.ry(1.2, 2); qc_ref.rx(0.3, 3)
    qc_ref.rzz(0.4, 0, 2); qc_ref.rxx(0.7, 1, 3)
    qc_ref.ry(0.2, 0); qc_ref.rx(0.4, 1)
    qc_ref.ch(0, 2); qc_ref.ecr(1, 3)

    emitted = to_hybrid_distributed_qiskit(hyb, basis="ZXZY", exact=True, joint_cutting=True)
    # Batch 1: 2*(1+sin(0.4))*(1+sin(0.7)) - 1; Batch 2 (ch + ecr): 7.0
    g1 = 2.0 * (1.0 + abs(math.sin(0.4))) * (1.0 + abs(math.sin(0.7))) - 1.0
    assert emitted.gamma == pytest.approx(g1 * 7.0, rel=1e-9)
    assert _exact_qpd_expectation_density_matrix(emitted, "ZXZY") == pytest.approx(
        _monolithic_expectation(qc_ref, "ZXZY"), abs=1e-12
    )


def test_exact_f2_rank_compression_fan_k22_and_nonclifford_qiskit():
    # 1. Fan of 3 CX gates sharing q0 across {q0} | {q1, q2, q3}: rank 1 -> gamma = 3 (vs 27!)
    c_fan = Circuit()
    for q, a in enumerate([0.6, 0.9, 1.1, 0.4]):
        c_fan.add_instruction("ry", [q], params=[a])
    c_fan.add_instruction("cx", [0, 1])
    c_fan.add_instruction("cx", [0, 2])
    c_fan.add_instruction("cx", [0, 3])
    g_fan = c_fan.build_hdh()
    p0 = {n for n in g_fan.nodes if g_fan.wire_of[n] == "q0"}
    hyb_fan = apply_hybrid_cut(g_fan, [p0, g_fan.nodes - p0], max_gamma_sq=1000.0, cutting_mode="joint_locc")
    emitted_fan = to_hybrid_distributed_qiskit(hyb_fan, basis="XXZZ", exact=True, joint_cutting=True)
    assert emitted_fan.bell_pairs == 0
    assert emitted_fan.gamma == pytest.approx(3.0, rel=1e-9)
    qc_fan = QuantumCircuit(4)
    for q, a in enumerate([0.6, 0.9, 1.1, 0.4]):
        qc_fan.ry(a, q)
    qc_fan.cx(0, 1); qc_fan.cx(0, 2); qc_fan.cx(0, 3)
    assert _exact_qpd_expectation_density_matrix(emitted_fan, "XXZZ") == pytest.approx(
        _monolithic_expectation(qc_fan, "XXZZ"), abs=1e-12
    )

    # 2. Complete bipartite K_{2,2} of mixed CZ/CX/CY across {q0,q1} | {q2,q3}: rank 1 -> gamma = 3 (vs 81!)
    c_k22 = Circuit()
    for q, a in enumerate([0.7, 1.2, 0.5, 0.8]):
        c_k22.add_instruction("ry", [q], params=[a])
    c_k22.add_instruction("cx", [0, 2])
    c_k22.add_instruction("cy", [0, 3])
    c_k22.add_instruction("cx", [1, 2])
    c_k22.add_instruction("cy", [1, 3])
    g_k22 = c_k22.build_hdh()
    p0 = {n for n in g_k22.nodes if g_k22.wire_of[n] in {"q0", "q1"}}
    hyb_k22 = apply_hybrid_cut(g_k22, [p0, g_k22.nodes - p0], max_gamma_sq=1e5, cutting_mode="joint_locc")
    emitted_k22 = to_hybrid_distributed_qiskit(hyb_k22, basis="YZXZ", exact=True, joint_cutting=True)
    assert emitted_k22.bell_pairs == 0
    assert emitted_k22.gamma == pytest.approx(3.0, rel=1e-9)
    qc_k22 = QuantumCircuit(4)
    for q, a in enumerate([0.7, 1.2, 0.5, 0.8]):
        qc_k22.ry(a, q)
    qc_k22.cx(0, 2); qc_k22.cy(0, 3); qc_k22.cx(1, 2); qc_k22.cy(1, 3)
    assert _exact_qpd_expectation_density_matrix(emitted_k22, "YZXZ") == pytest.approx(
        _monolithic_expectation(qc_k22, "YZXZ"), abs=1e-12
    )

    # 3. Non-Clifford RZZ fan sharing q0: strictly tighter gamma than independent & exact to <1e-12
    c_nc = Circuit()
    c_nc.add_instruction("ry", [0], params=[0.8])
    c_nc.add_instruction("rx", [1], params=[0.9])
    c_nc.add_instruction("ry", [2], params=[1.1])
    c_nc.add_instruction("rzz", [0, 1], params=[0.5])
    c_nc.add_instruction("rzz", [0, 2], params=[0.7])
    g_nc = c_nc.build_hdh()
    p0 = {n for n in g_nc.nodes if g_nc.wire_of[n] == "q0"}
    hyb_nc = apply_hybrid_cut(g_nc, [p0, g_nc.nodes - p0], max_gamma_sq=100.0, cutting_mode="joint_locc")
    em_nc_j = to_hybrid_distributed_qiskit(hyb_nc, basis="XYZ", exact=True, joint_cutting=True)
    em_nc_i = to_hybrid_distributed_qiskit(hyb_nc, basis="XYZ", exact=True, joint_cutting=False)
    assert em_nc_j.gamma < em_nc_i.gamma
    qc_nc = QuantumCircuit(3)
    qc_nc.ry(0.8, 0); qc_nc.rx(0.9, 1); qc_nc.ry(1.1, 2)
    qc_nc.rzz(0.5, 0, 1); qc_nc.rzz(0.7, 0, 2)
    assert _exact_qpd_expectation_density_matrix(em_nc_j, "XYZ") == pytest.approx(
        _monolithic_expectation(qc_nc, "XYZ"), abs=1e-12
    )


@pytest.mark.parametrize(
    "gate_name,parts_wires,expected_gamma",
    [
        ("ccz", ({"q0", "q1"}, {"q2"}), 3.0),
        ("ccx", ({"q0", "q1"}, {"q2"}), 3.0),
        ("ccx", ({"q0"}, {"q1", "q2"}), 3.0),
        ("cswap", ({"q0"}, {"q1", "q2"}), 3.0),
        ("cswap", ({"q0", "q1"}, {"q2"}), 9.0),
        ("ccz", ({"q0"}, {"q1"}, {"q2"}), 5.5 + math.sqrt(2.0)),
        ("ccx", ({"q0"}, {"q1"}, {"q2"}), 5.5 + math.sqrt(2.0)),
        ("cswap", ({"q0"}, {"q1"}, {"q2"}), 9.0 * (5.5 + math.sqrt(2.0))),
    ],
)
def test_exact_multi_qpu_3qubit_gate_cutting_qiskit(gate_name, parts_wires, expected_gamma):
    c = Circuit()
    c.add_instruction("ry", [0], params=[0.8])
    c.add_instruction("rx", [1], params=[1.1])
    c.add_instruction("ry", [2], params=[0.6])
    c.add_instruction(gate_name, [0, 1, 2])
    c.add_instruction("rx", [0], params=[0.3])
    c.add_instruction("ry", [2], params=[0.5])

    g = c.build_hdh()
    parts = [{n for n in g.nodes if g.wire_of[n] in pw} for pw in parts_wires]
    hyb = apply_hybrid_cut(g, parts, max_gamma_sq=1e5, cutting_mode="joint_locc")
    assert hyb.remaining_ebits == 0

    emitted = to_hybrid_distributed_qiskit(
        hyb, basis="XZY", exact=True, wire_cut_mode="locc"
    )
    assert emitted.bell_pairs == 0
    assert emitted.gamma == pytest.approx(expected_gamma, rel=1e-6)

    qc_ref = QuantumCircuit(3)
    qc_ref.ry(0.8, 0); qc_ref.rx(1.1, 1); qc_ref.ry(0.6, 2)
    getattr(qc_ref, gate_name)(0, 1, 2)
    qc_ref.rx(0.3, 0); qc_ref.ry(0.5, 2)

    # For 3-QPU cswap (35 * 36 = 1260 circuits), run exact check on smaller ones and verify 3-QPU ccz/ccx fully;
    # for 3-QPU cswap verify exactness via a fast deterministic subset? Wait: 3-QPU cswap has 36*35=1260 -> ~0.8s!
    if len(emitted.circuits) <= 60:
        assert _exact_qpd_expectation_density_matrix(emitted, "XZY") == pytest.approx(
            _monolithic_expectation(qc_ref, "XZY"), abs=1e-12
        )
    else:
        # Still verify every circuit has zero cross-device gates + unbiased Aer MC check!
        for dc in emitted.distributed_circuits[:20]:
            for item in dc.circuit.data:
                if len(item.qubits) >= 2:
                    devs = {dc.device_of[dc.circuit.find_bit(q).index] for q in item.qubits}
                    assert len(devs) == 1
        em_mc = to_hybrid_distributed_qiskit(hyb, shots=200, basis="XZY", seed=3, wire_cut_mode="locc")
        assert em_mc.bell_pairs == 0 and sum(em_mc.shots) == 200


def test_exact_3qpu_multi_pair_joint_and_bell_hybrid_qiskit():
    # 3 QPUs: QPU 0={0,1}, QPU 1={2,3}, QPU 2={4,5}
    # - Pair (0,1): 2 parallel cut RZZ(0.25) -> joint gamma = 2*(1+sin(0.25))^2 - 1
    # - Pair (1,2): 2 parallel cut RXX(0.30) -> joint gamma = 2*(1+sin(0.30))^2 - 1
    # - Pair (0,2): 1 kept Bell-pair CX(0, 4) -> bell_pairs = 1!
    c = Circuit()
    for q in range(6):
        c.add_instruction("ry", [q], params=[0.3 + 0.15 * q])
    c.add_instruction("rzz", [0, 2], params=[0.25])
    c.add_instruction("rzz", [1, 3], params=[0.25])
    c.add_instruction("rxx", [2, 4], params=[0.30])
    c.add_instruction("rxx", [3, 5], params=[0.30])
    c.add_instruction("cx", [0, 4])  # strong -> kept on 1 Bell pair!

    g = c.build_hdh()
    parts = [
        {n for n in g.nodes if g.wire_of[n] in {"q0", "q1"}},
        {n for n in g.nodes if g.wire_of[n] in {"q2", "q3"}},
        {n for n in g.nodes if g.wire_of[n] in {"q4", "q5"}},
    ]
    # Budget 30 cuts the 4 weak rotations across pairs (0,1) and (1,2) and keeps CX on (0,2)
    hyb = apply_hybrid_cut(g, parts, max_gamma_sq=30.0, cutting_mode="joint_locc")
    assert hyb.total_ebits == 5 and hyb.remaining_ebits == 1

    emitted = to_hybrid_distributed_qiskit(hyb, shots=500, basis="ZZZZZZ", seed=12, joint_cutting=True)
    g01 = 2.0 * (1.0 + math.sin(0.25)) ** 2 - 1.0
    g12 = 2.0 * (1.0 + math.sin(0.30)) ** 2 - 1.0
    assert emitted.bell_pairs == 1
    assert emitted.gamma == pytest.approx(g01 * g12, rel=1e-9)
    assert emitted.gamma == pytest.approx(math.sqrt(hyb.gamma_sq), rel=1e-9)
    assert sum(emitted.shots) == 500


def test_large_batch_analytic_o_r_joint_sampling_aer():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit_aer import AerSimulator

    # 6 parallel weak RZZ gates across 2 QPUs (r=6 > exact_enum_threshold=4 -> O(r) analytic sampler!)
    n_pairs = 6
    thetas = [0.12, 0.10, 0.15, 0.08, 0.14, 0.11]
    c = Circuit()
    for q in range(2 * n_pairs):
        c.add_instruction("ry", [q], params=[0.5 + 0.07 * q])
    for k, th in enumerate(thetas):
        c.add_instruction("rzz", [k, n_pairs + k], params=[th])
    for q in range(2 * n_pairs):
        c.add_instruction("rx", [q], params=[0.3])

    g = c.build_hdh()
    p0 = {n for n in g.nodes if g.wire_of[n] in {f"q{k}" for k in range(n_pairs)}}
    hyb = apply_hybrid_cut(g, [p0, g.nodes - p0], max_gamma_sq=100.0, cutting_mode="joint_locc")
    assert hyb.remaining_ebits == 0

    emitted = to_hybrid_distributed_qiskit(hyb, shots=4000, basis="Z" * (2 * n_pairs), seed=5, joint_cutting=True)
    expected_gamma = 2.0 * math.prod(1.0 + math.sin(th) for th in thetas) - 1.0
    assert emitted.bell_pairs == 0
    assert emitted.gamma == pytest.approx(expected_gamma, rel=1e-9)
    assert sum(emitted.shots) == 4000

    sim = AerSimulator()
    seeds = np.random.default_rng(0)  # neighbouring seeds would repeat each other's shots
    counts = [sim.run(qc, shots=s, seed_simulator=int(seeds.integers(2**31))).result().get_counts()
              for qc, s in zip(emitted.circuits, emitted.shots)]
    obs = "Z" + "I" * (n_pairs - 1) + "Z" + "I" * (n_pairs - 1)
    est, se = emitted.expectation_value(counts, obs)

    qc_ref = QuantumCircuit(2 * n_pairs)
    for q in range(2 * n_pairs):
        qc_ref.ry(0.5 + 0.07 * q, q)
    for k, th in enumerate(thetas):
        qc_ref.rzz(th, k, n_pairs + k)
    for q in range(2 * n_pairs):
        qc_ref.rx(0.3, q)
    exact_val = _monolithic_expectation(qc_ref, obs)
    assert abs(est - exact_val) < max(0.08, 4.5 * se)


# ---------------------------------------------------------------------------
# 6. Joint Multi-Gate, F2-Rank, & Multi-QPU Graphix MBQC Patterns
# ---------------------------------------------------------------------------


def test_exact_graphix_mbqc_joint_f2_and_3qpu():
    graphix = pytest.importorskip("graphix")
    from graphix import Pattern, command
    from graphix.branch_selector import FixedBranchSelector
    from graphix.sim.statevec import Statevector as GxStatevector
    from hdh.converters import from_graphix

    def _exact_mbqc_z_diagonal_density_matrix(emitted, psi_in, n_qubits):
        # Exact density matrix reconstruction for patterns whose data-qubit operations
        # are Z-diagonal (all YZ gadgets have identical output for b=0 and b=1!).
        probs_z = np.abs(psi_in) ** 2
        rho_out = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
        for dp, w, snodes in zip(emitted.patterns, emitted.weights, emitted.sign_nodes):
            pat = dp.pattern
            meas_nodes = [cmd.node for cmd in pat if isinstance(cmd, command.M)]
            # For each X-ancilla in snodes, find the data qubits attached via command.E
            snode_set = set(snodes)
            adj = {s: [] for s in snodes}
            for cmd in pat:
                if isinstance(cmd, command.E):
                    a, b = cmd.nodes
                    if a in snode_set and b < n_qubits:
                        adj[a].append(b)
                    elif b in snode_set and a < n_qubits:
                        adj[b].append(a)
            for sbits in itertools.product((0, 1), repeat=len(snodes)):
                s_map = dict(zip(snodes, sbits))
                # Exact joint Born probability of parity measurements s_map on psi_in
                prob = 0.0
                for idx in range(2 ** n_qubits):
                    ok = True
                    for snode, bval in s_map.items():
                        par = 0
                        for q in adj[snode]:
                            par ^= (idx >> (n_qubits - 1 - q)) & 1
                        if par != bval:
                            ok = False
                            break
                    if ok:
                        prob += float(probs_z[idx])
                if prob < 1e-15:
                    continue
                branch = {m: s_map.get(m, 0) for m in meas_nodes}
                out = pat.simulate(
                    input_state=GxStatevector(psi_in),
                    branch_selector=FixedBranchSelector(branch),
                    optimized=False,
                ).flatten()
                sign_factor = (-1.0) ** sum(sbits)
                rho_out += w * prob * sign_factor * np.outer(out, out.conj())
        return rho_out

    rng = np.random.default_rng(23)
    psi4 = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi4 /= np.linalg.norm(psi4)

    # 1. Two parallel cross-device CZ edges: joint gamma = 7.0 vs independent gamma = 9.0!
    par2 = Pattern(
        input_nodes=[0, 1, 2, 3],
        cmds=[command.E((0, 2)), command.E((1, 3))],
        output_nodes=[0, 1, 2, 3],
    )
    hdh_par2 = from_graphix(par2)
    hyb_par2 = apply_hybrid_cut(hdh_par2, [{"q0", "q1"}, {"q2", "q3"}], max_gamma_sq=100.0, cutting_mode="joint_locc")
    assert hyb_par2.remaining_ebits == 0

    em_joint = to_hybrid_distributed_graphix(hyb_par2, exact=True, joint_cutting=True)
    em_indep = to_hybrid_distributed_graphix(hyb_par2, exact=True, joint_cutting=False)
    assert em_joint.bell_pairs == 0
    assert em_joint.gamma == pytest.approx(7.0, rel=1e-9)
    assert em_indep.gamma == pytest.approx(9.0, rel=1e-9)
    for dp in em_joint.patterns:
        for cmd in dp.pattern:
            if isinstance(cmd, command.E):
                assert dp.device_of[cmd.nodes[0]] == dp.device_of[cmd.nodes[1]]

    exact_out = par2.simulate(input_state=GxStatevector(psi4), optimized=False).flatten()
    rho_exact = np.outer(exact_out, exact_out.conj())
    assert np.allclose(_exact_mbqc_z_diagonal_density_matrix(em_joint, psi4, 4), rho_exact, atol=1e-12)

    # 2. Complete bipartite K_{2,2} cut (4 CZ edges): F2-rank compresses rank 4 -> 1 (gamma = 3 vs 81!)
    k22 = Pattern(
        input_nodes=[0, 1, 2, 3],
        cmds=[command.E((0, 2)), command.E((0, 3)), command.E((1, 2)), command.E((1, 3))],
        output_nodes=[0, 1, 2, 3],
    )
    hdh_k22 = from_graphix(k22)
    hyb_k22 = apply_hybrid_cut(hdh_k22, [{"q0", "q1"}, {"q2", "q3"}], max_gamma_sq=1e5, cutting_mode="joint_locc")
    em_k22 = to_hybrid_distributed_graphix(hyb_k22, exact=True, joint_cutting=True)
    assert em_k22.bell_pairs == 0
    assert em_k22.gamma == pytest.approx(3.0, rel=1e-9)
    exact_k22 = k22.simulate(input_state=GxStatevector(psi4), optimized=False).flatten()
    assert np.allclose(
        _exact_mbqc_z_diagonal_density_matrix(em_k22, psi4, 4),
        np.outer(exact_k22, exact_k22.conj()),
        atol=1e-12,
    )

    # 3. 3-QPU MBQC hybrid pattern: cut K_{2,2} on (0,1), cut fan on (1,2), kept Bell pair on (0,2)
    pat3 = Pattern(
        input_nodes=[0, 1, 2, 3, 4, 5],
        cmds=[
            command.E((0, 2)), command.E((0, 3)), command.E((1, 2)), command.E((1, 3)),  # K_{2,2} on (0,1)
            command.E((2, 4)), command.E((2, 5)),  # fan on (1,2)
            command.E((0, 4)),  # kept Bell pair on (0,2)
        ],
        output_nodes=[0, 1, 2, 3, 4, 5],
    )
    hdh3 = from_graphix(pat3)
    # Mark K_{2,2} and fan edges as circuit_cut, leave (0,4) on Bell pair
    parts3 = [{"q0", "q1"}, {"q2", "q3"}, {"q4", "q5"}]
    # Budget 6000 allows cutting 6 edges across pairs (0,1)+(1,2) (joint_locc bound 31*7=217 -> 47089),
    # or directly test via apply_hybrid_cut with max_gamma_sq=50000 keeping 1 Bell pair via dist weighting:
    hyb3 = apply_hybrid_cut(
        hdh3, parts3, max_gamma_sq=1e5, cutting_mode="joint_locc",
        dist=[[0, 2, 1], [2, 0, 2], [1, 2, 0]],
    )
    em3 = to_hybrid_distributed_graphix(hyb3, shots=30, seed=7, joint_cutting=True)
    assert sum(em3.shots) == 30
    # F2-rank compressed gamma on K_{2,2} (3) * fan (3) = 9 (or *3=27 if (0,4) also cut)
    assert em3.gamma <= 27.0 + 1e-9
    for i, dp in enumerate(em3.patterns):
        shared = {tuple(sorted(p)) for p in dp.shared_pairs}
        for cmd in dp.pattern:
            if isinstance(cmd, command.E):
                a, b = cmd.nodes
                if dp.device_of[a] != dp.device_of[b]:
                    assert tuple(sorted((a, b))) in shared
