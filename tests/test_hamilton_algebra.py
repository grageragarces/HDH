"""Unit tests for symbolic Hamilton algebra, BCH surrogates, and F_2 symplectic passes."""

from __future__ import annotations

from fractions import Fraction
import math
import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from hdh.hamilton import (
    CliffordGate,
    Dyadic,
    HamiltonProc,
    PauliString,
    coherent_frechet_bch_error,
    coherent_frechet_bch_o2_error,
    find_beneficial_commuting_cliques,
    frechet_bch_trotter_error,
    frobenius_distance_up_to_phase,
    gf2_rank,
    pauli_to_symplectic,
    symbolic_bch_first_order_error_op,
    symbolic_bch_o2_trotter_error,
    symbolic_bch_second_order_error_op,
    symbolic_bch_trotter_error,
    symplectic_cut_rank,
    synthesize_diagonalizing_clifford,
)
from hdh.hamilton.distributed import Partition


class TestDyadicArithmetic:
    def test_canonical_reduction_and_zero(self):
        assert Dyadic(0, 5) == Dyadic(0, 0)
        assert Dyadic(0, 5).is_zero()
        assert Dyadic(4, 3) == Dyadic(1, 1)
        assert Dyadic(-6, 3) == Dyadic(-3, 2)
        assert Dyadic(3, -2) == Dyadic(12, 0)

    def test_ring_operations_and_halving(self):
        a = Dyadic(3, 2)  # 3/4
        b = Dyadic(5, 3)  # 5/8
        assert a + b == Dyadic(11, 3)
        assert a - b == Dyadic(1, 3)
        assert a * b == Dyadic(15, 5)
        assert 2 * a == Dyadic(3, 1)
        assert (-a).to_fraction() == Fraction(-3, 4)
        assert abs(-a) == a
        assert a.halve(2) == Dyadic(3, 4)
        assert Dyadic(0).halve(3).is_zero()
        assert Dyadic.delta(4) == Dyadic(1, 4)

    def test_from_float_and_repr(self):
        d = Dyadic.from_float(0.375, k=10)
        assert d == Dyadic(3, 3)
        assert repr(d) == "3/2^3"
        assert repr(Dyadic(5, 0)) == "5"
        assert repr(Dyadic(0)) == "0"


class TestPauliAndCliffordAlgebra:
    def test_pauli_validation_and_properties(self):
        p = PauliString("XIZY")
        assert p.n_qubits == 4
        assert p.support() == (0, 2, 3)
        assert p.weight() == 3
        assert PauliString("III").weight() == 0
        with pytest.raises(ValueError):
            PauliString("XAQ")

    def test_pauli_multiplication_and_commutation_match_matrices(self):
        pairs = [("XI", "ZI"), ("XY", "YX"), ("XYZ", "ZXY"), ("XX", "YY")]
        for s1, s2 in pairs:
            p1, p2 = PauliString(s1), PauliString(s2)
            m1, m2 = p1.to_matrix(), p2.to_matrix()
            pow_i, prod = p1.multiply(p2)
            assert np.allclose((1j**pow_i) * prod.to_matrix(), m1 @ m2)
            commutes_mat = np.allclose(m1 @ m2, m2 @ m1)
            assert p1.commutes_with(p2) == commutes_mat

    def test_clifford_conjugation_matches_exact_matrices(self):
        circuit = [
            CliffordGate("H", (0,)),
            CliffordGate("S", (1,)),
            CliffordGate("CX", (0, 1)),
            CliffordGate("CX", (1, 2)),
            CliffordGate("SWAP", (0, 2)),
            CliffordGate("SDG", (2,)),
        ]
        # Build 3-qubit dense unitary for the circuit
        I2 = np.eye(2, dtype=complex)
        H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
        S = np.diag([1, 1j])
        Sdg = np.diag([1, -1j])

        def kron3(a, b, c):
            return np.kron(np.kron(a, b), c)

        def cx_mat(c, t):
            u = np.zeros((8, 8), dtype=complex)
            for idx in range(8):
                bits = [(idx >> (2 - q)) & 1 for q in range(3)]
                if bits[c]:
                    bits[t] ^= 1
                out = (bits[0] << 2) | (bits[1] << 1) | bits[2]
                u[out, idx] = 1.0
            return u

        def cz_mat(a, b):
            u = np.eye(8, dtype=complex)
            for idx in range(8):
                bits = [(idx >> (2 - q)) & 1 for q in range(3)]
                if bits[a] and bits[b]:
                    u[idx, idx] = -1.0
            return u

        def swap_mat(a, b):
            u = np.zeros((8, 8), dtype=complex)
            for idx in range(8):
                bits = [(idx >> (2 - q)) & 1 for q in range(3)]
                bits[a], bits[b] = bits[b], bits[a]
                out = (bits[0] << 2) | (bits[1] << 1) | bits[2]
                u[out, idx] = 1.0
            return u

        U = (
            kron3(I2, I2, Sdg)
            @ swap_mat(0, 2)
            @ cx_mat(1, 2)
            @ cx_mat(0, 1)
            @ kron3(I2, S, I2)
            @ kron3(H, I2, I2)
        )
        for label in ("XII", "IYI", "IIZ", "XYZ", "ZZX", "YXY"):
            p = PauliString(label)
            sign, q = p.conjugate_by_circuit(circuit)
            expected = U @ p.to_matrix() @ U.conj().T
            assert np.allclose(sign * q.to_matrix(), expected)


class TestHamiltonProcAndConversions:
    def test_normal_form_cancellation_and_lie_bracket(self):
        p1 = HamiltonProc(
            3,
            [
                (Dyadic(1, 2), "XXI"),
                (Dyadic(1, 3), "IZZ"),
                (Dyadic(-1, 2), "XXI"),
                (Dyadic(1, 4), "IYY"),
            ],
        )
        p2 = HamiltonProc(3, [(Dyadic(1, 4), "IYY"), (Dyadic(1, 3), "IZZ")])
        assert p1.equiv(p2)
        assert len(p1.normalize().terms) == 2

        a = HamiltonProc(3, [(Dyadic(1, 2), "XXI"), (Dyadic(1, 3), "IYY")])
        b = HamiltonProc(3, [(Dyadic(1, 4), "ZIZ"), (Dyadic(-1, 3), "IXZ")])
        br = a.bracket(b)
        ha, hb = a.hamiltonian_matrix(), b.hamiltonian_matrix()
        expected = -1j * (ha @ hb - hb @ ha)
        assert np.allclose(br.hamiltonian_matrix(), expected)

    def test_large_register_symbolic_equivalence_256q(self):
        n = 256
        t1 = [(Dyadic(1, 3), "I" * i + "XX" + "I" * (n - i - 2)) for i in range(0, 60, 2)]
        t2 = list(reversed(t1)) + [
            (Dyadic(1, 4), "Z" + "I" * (n - 2) + "Z"),
            (Dyadic(-1, 4), "Z" + "I" * (n - 2) + "Z"),
        ]
        assert HamiltonProc(n, t1).equiv(HamiltonProc(n, t2))

    def test_from_pauli_list_and_qiskit_sparse_pauli_op(self):
        proc = HamiltonProc.from_pauli_list([("XX", 0.25), ("ZZ", -0.5)])
        assert proc.equiv(HamiltonProc(2, [(Dyadic(1, 2), "XX"), (Dyadic(-1, 1), "ZZ")]))

        # Verify Qiskit SparsePauliOp little-endian -> HDH q0..q{n-1} mapping
        op = SparsePauliOp.from_list([("IZ", 0.25), ("XI", -0.5), ("YY", 0.125)])
        # In Qiskit: "IZ" acts with Z on q0 and I on q1 -> "ZI" in HamiltonProc
        # "XI" acts with I on q0 and X on q1 -> "IX" in HamiltonProc
        p_rev = HamiltonProc.from_qiskit_sparse_pauli_op(op, reverse_endian=True)
        expected = HamiltonProc(
            2,
            [(Dyadic(1, 2), "ZI"), (Dyadic(-1, 1), "IX"), (Dyadic(1, 3), "YY")],
        )
        assert p_rev.equiv(expected)

        # Without endian reversal, matrix equals SparsePauliOp.to_matrix() directly
        p_raw = HamiltonProc.from_qiskit_sparse_pauli_op(op, reverse_endian=False)
        assert np.allclose(p_raw.hamiltonian_matrix(), op.to_matrix())

        # Non-Hermitian complex coefficients must raise ValueError
        bad_op = SparsePauliOp.from_list([("XX", 0.5j)])
        with pytest.raises(ValueError, match="Hermitian"):
            HamiltonProc.from_qiskit_sparse_pauli_op(bad_op)

        with pytest.raises(ValueError):
            HamiltonProc.from_pauli_list([])


class TestBCHAndSymplectic:
    def test_bch_surrogates_match_small_step_exact_trotter(self):
        proc = HamiltonProc(
            3,
            [
                (Dyadic(1, 3), "ZZI"),
                (Dyadic(1, 3), "IZZ"),
                (Dyadic(1, 4), "XXI"),
                (Dyadic(1, 4), "IXX"),
                (Dyadic(1, 5), "ZIZ"),
            ],
        )
        b1 = symbolic_bch_first_order_error_op(proc)
        assert len(b1) > 0
        # At small total time (t=1/16), raw BCH matches exact Trotter error to < 1%
        small = proc.halve(4)
        exact_small = (
            frobenius_distance_up_to_phase(small.trotter_unitary(6), small.exact_unitary())
            / math.sqrt(8.0)
        )
        sym_small = symbolic_bch_trotter_error(small, level=6)
        assert abs(sym_small - exact_small) / exact_small < 0.01

        # At t=1, Coherent X-Mask Frechet BCH captures Duhamel damping better than raw BCH
        exact_norm = (
            frobenius_distance_up_to_phase(proc.trotter_unitary(7), proc.exact_unitary())
            / math.sqrt(8.0)
        )
        sym_est = symbolic_bch_trotter_error(proc, level=7)
        fr_est = frechet_bch_trotter_error(proc, level=7)
        coh_est = coherent_frechet_bch_error(proc, level=7)
        assert abs(coh_est - exact_norm) < abs(sym_est - exact_norm)
        assert fr_est > 0 and coh_est > 0

        # 2nd-order nested-commutator Strang BCH matches exact small-t O2 error to < 5%
        e2_op = symbolic_bch_second_order_error_op(small)
        assert len(e2_op) > 0
        exact_o2_small = (
            frobenius_distance_up_to_phase(small.trotter_unitary(4, order=2), small.exact_unitary())
            / math.sqrt(8.0)
        )
        sym_o2_small = symbolic_bch_o2_trotter_error(small, level=4)
        assert abs(sym_o2_small - exact_o2_small) / exact_o2_small < 0.05
        assert coherent_frechet_bch_o2_error(proc, level=4) > 0

    def test_symplectic_diagonalization_exact_and_cut_rank(self):
        clique = [
            (Dyadic(1, 3), PauliString("XXII")),
            (Dyadic(1, 4), PauliString("YYII")),
            (Dyadic(1, 4), PauliString("ZZXX")),
            (Dyadic(1, 5), PauliString("ZZYY")),
        ]
        paulis = [p for _, p in clique]
        rows = [np.concatenate(pauli_to_symplectic(p)) for p in paulis]
        assert gf2_rank(np.vstack(rows)) <= len(paulis)

        part = Partition((0, 0, 1, 1))
        rank = symplectic_cut_rank(paulis, part)
        assert rank >= 0

        diag = synthesize_diagonalizing_clifford(clique, part)
        assert diag.verified_equiv is True
        # Every output Pauli must be purely diagonal (I / Z)
        for _, p in diag.diag_terms:
            assert set(p.paulis) <= {"I", "Z"}
        # Conjugating back U d U^\dagger must equal the original clique symbolically
        reconstructed = HamiltonProc(4, diag.diag_terms).conjugate_by_clifford(diag.u_circuit)
        assert reconstructed.equiv(HamiltonProc(4, clique))

        # Smoke test clique finder on commuting cross-cut set
        cliques, leftover = find_beneficial_commuting_cliques(clique, part)
        assert isinstance(cliques, list) and isinstance(leftover, list)
