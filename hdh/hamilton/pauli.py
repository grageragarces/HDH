"""Symbolic Pauli strings, Clifford conjugation (Aaronson-Gottesman), and Hamilton processes.

Implements the exact Pauli-representation normal form, symbolic Lie bracket (Proposition 33),
equivalence decision (Section 6), exact unitary semantics exp(-2*pi*i*H), and finite-level
Trotter schedule semantics [[p]]_{S_m} of arXiv:2611.08675.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np
from scipy.linalg import expm

from .dyadic import Dyadic

# Single-qubit Pauli matrices
_I2 = np.array([[1, 0], [0, 1]], dtype=np.complex128)
_X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_PAULI_MATS = {"I": _I2, "X": _X2, "Y": _Y2, "Z": _Z2}

# Single-qubit Pauli multiplication table: (p1, p2) -> (phase_power_of_i, p_out)
# phase = i ** phase_power_of_i  (mod 4)
_PAULI_MUL: Dict[Tuple[str, str], Tuple[int, str]] = {
    ("I", "I"): (0, "I"),
    ("I", "X"): (0, "X"),
    ("I", "Y"): (0, "Y"),
    ("I", "Z"): (0, "Z"),
    ("X", "I"): (0, "X"),
    ("Y", "I"): (0, "Y"),
    ("Z", "I"): (0, "Z"),
    ("X", "X"): (0, "I"),
    ("Y", "Y"): (0, "I"),
    ("Z", "Z"): (0, "I"),
    ("X", "Y"): (1, "Z"),
    ("Y", "X"): (3, "Z"),
    ("Y", "Z"): (1, "X"),
    ("Z", "Y"): (3, "X"),
    ("Z", "X"): (1, "Y"),
    ("X", "Z"): (3, "Y"),
}

# Clifford conjugation rules U P U^\dagger for H, S, CX, SWAP (Aaronson & Gottesman 2004)
# Note: in Hamilton (Fig. 5), [[u a u^\dagger]]_H = [[u]]_U [[a]]_H [[u]]_U^\dagger.
_H_CONJ: Dict[str, Tuple[int, str]] = {
    "I": (1, "I"),
    "X": (1, "Z"),
    "Y": (-1, "Y"),
    "Z": (1, "X"),
}

_S_CONJ: Dict[str, Tuple[int, str]] = {
    "I": (1, "I"),
    "X": (1, "Y"),
    "Y": (-1, "X"),
    "Z": (1, "Z"),
}

# CX(ctrl, targ) P CX(ctrl, targ)^\dagger
_CX_CONJ: Dict[Tuple[str, str], Tuple[int, str, str]] = {
    ("I", "I"): (1, "I", "I"),
    ("I", "X"): (1, "I", "X"),
    ("I", "Y"): (1, "Z", "Y"),
    ("I", "Z"): (1, "Z", "Z"),
    ("X", "I"): (1, "X", "X"),
    ("X", "X"): (1, "X", "I"),
    ("X", "Y"): (1, "Y", "Z"),
    ("X", "Z"): (-1, "Y", "Y"),
    ("Y", "I"): (1, "Y", "X"),
    ("Y", "X"): (1, "Y", "I"),
    ("Y", "Y"): (-1, "X", "Z"),
    ("Y", "Z"): (1, "X", "Y"),
    ("Z", "I"): (1, "Z", "I"),
    ("Z", "X"): (1, "Z", "X"),
    ("Z", "Y"): (1, "I", "Y"),
    ("Z", "Z"): (1, "I", "Z"),
}


@dataclass(frozen=True)
class CliffordGate:
    """Elementary Clifford gate in Hamilton's transformation grammar (Fig. 3)."""

    kind: str  # "H", "S", "SDG", "CX", "SWAP"
    qubits: Tuple[int, ...]

    def dagger(self) -> "CliffordGate":
        if self.kind == "S":
            return CliffordGate("SDG", self.qubits)
        if self.kind == "SDG":
            return CliffordGate("S", self.qubits)
        return self  # H, CX, SWAP are self-adjoint


@dataclass(frozen=True)
class PauliString:
    """Unsigned n-qubit Pauli string over {I, X, Y, Z} with O(1) bitmask commutation."""

    paulis: str
    _xmask: int = field(init=False, repr=False, compare=False)
    _zmask: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        xm = 0
        zm = 0
        for i, c in enumerate(self.paulis):
            if c == "I":
                continue
            elif c == "X":
                xm |= 1 << i
            elif c == "Z":
                zm |= 1 << i
            elif c == "Y":
                xm |= 1 << i
                zm |= 1 << i
            else:
                raise ValueError(f"Invalid Pauli string: {self.paulis!r}")
        object.__setattr__(self, "_xmask", xm)
        object.__setattr__(self, "_zmask", zm)

    @property
    def n_qubits(self) -> int:
        return len(self.paulis)

    def support(self) -> Tuple[int, ...]:
        return tuple(i for i, c in enumerate(self.paulis) if c != "I")

    def weight(self) -> int:
        return (self._xmask | self._zmask).bit_count()

    def commutes_with(self, other: "PauliString") -> bool:
        return (((self._xmask & other._zmask) ^ (self._zmask & other._xmask)).bit_count() & 1) == 0

    def multiply(self, other: "PauliString") -> Tuple[int, "PauliString"]:
        """Return (phase_pow_i, P_out) such that self * other = (i^phase_pow_i) * P_out."""
        assert self.n_qubits == other.n_qubits
        pow_i = 0
        out = []
        for a, b in zip(self.paulis, other.paulis):
            dp, c = _PAULI_MUL[(a, b)]
            pow_i = (pow_i + dp) % 4
            out.append(c)
        return pow_i, PauliString("".join(out))

    def conjugate_by_gate(self, gate: CliffordGate) -> Tuple[int, "PauliString"]:
        """Return (sign in {+1, -1}, Q) such that U P U^dagger = sign * Q."""
        chars = list(self.paulis)
        if gate.kind == "H":
            q = gate.qubits[0]
            sign, chars[q] = _H_CONJ[chars[q]]
            return sign, PauliString("".join(chars))
        if gate.kind == "S":
            q = gate.qubits[0]
            sign, chars[q] = _S_CONJ[chars[q]]
            return sign, PauliString("".join(chars))
        if gate.kind == "SDG":
            # S^\dagger P S: X -> -Y, Y -> X, Z -> Z
            q = gate.qubits[0]
            p = chars[q]
            if p == "X":
                chars[q] = "Y"
                return -1, PauliString("".join(chars))
            if p == "Y":
                chars[q] = "X"
                return 1, PauliString("".join(chars))
            return 1, self
        if gate.kind == "CX":
            c, t = gate.qubits
            sign, chars[c], chars[t] = _CX_CONJ[(chars[c], chars[t])]
            return sign, PauliString("".join(chars))
        if gate.kind == "SWAP":
            a, b = gate.qubits
            chars[a], chars[b] = chars[b], chars[a]
            return 1, PauliString("".join(chars))
        raise ValueError(f"Unknown Clifford gate: {gate}")

    def conjugate_by_circuit(
        self, circuit: Sequence[CliffordGate]
    ) -> Tuple[int, "PauliString"]:
        """Apply U = g_{k-1} ... g_1 g_0 so U P U^dagger conjugates by g_0 first, then g_1, ..."""
        sign = 1
        cur = self
        for g in circuit:
            s, cur = cur.conjugate_by_gate(g)
            sign *= s
        return sign, cur

    def to_matrix(self) -> np.ndarray:
        mat = np.array([[1.0 + 0.0j]])
        for c in self.paulis:
            mat = np.kron(mat, _PAULI_MATS[c])
        return mat

    def exp_unitary(self, coeff: float) -> np.ndarray:
        """Exact unitary exp(-2*pi*i * coeff * P) = cos(2*pi*c) I - i sin(2*pi*c) P."""
        theta = 2.0 * np.pi * coeff
        dim = 1 << self.n_qubits
        return np.cos(theta) * np.eye(dim, dtype=np.complex128) - 1j * np.sin(
            theta
        ) * self.to_matrix()

    def __str__(self) -> str:
        return self.paulis


def frobenius_distance_up_to_phase(u: np.ndarray, v: np.ndarray) -> float:
    """Phase-aligned Frobenius distance min_phi ||u - e^{i phi} v||_F (Section 6)."""
    overlap = np.trace(u.conj().T @ v)
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(u - v, "fro"))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(u - phase.conj() * v, "fro"))


class HamiltonProc:
    """A Hamilton process represented as an ordered schedule of (Dyadic, PauliString) actions.

    - Preserves the exact schedule order for finite-level Trotter evaluation [[p]]_{S_m}.
    - Computes the canonical Pauli normal form (Theorems 15-16, 30, 32) symbolically in O(|terms|).
    """

    def __init__(
        self, n_qubits: int, terms: Sequence[Tuple[Dyadic, PauliString | str]]
    ) -> None:
        self.n_qubits = n_qubits
        self.terms: List[Tuple[Dyadic, PauliString]] = []
        for coeff, p in terms:
            ps = p if isinstance(p, PauliString) else PauliString(p)
            if ps.n_qubits != n_qubits:
                raise ValueError(f"Expected {n_qubits} qubits, got {ps.n_qubits}")
            self.terms.append((coeff, ps))

    @classmethod
    def from_pauli_dict(
        cls, n_qubits: int, mapping: Dict[str, Dyadic]
    ) -> "HamiltonProc":
        return cls(
            n_qubits,
            [(c, PauliString(p)) for p, c in mapping.items() if not c.is_zero()],
        )

    @classmethod
    def from_pauli_list(
        cls,
        terms: Sequence[Tuple[str, float]],
        dyadic_bits: int = 16,
    ) -> "HamiltonProc":
        """Build a `HamiltonProc` from ``(pauli_string, float_coeff)`` pairs,
        quantizing real coefficients to exact ``Z[1/2]`` dyadics at precision
        ``2^{-dyadic_bits}``.

        Examples:
            >>> proc = HamiltonProc.from_pauli_list([("XX", 0.25), ("ZZ", -0.5)])
            >>> proc.n_qubits, len(proc.terms)
            (2, 2)
        """
        if not terms:
            raise ValueError("terms must be non-empty")
        n_qubits = len(terms[0][0])
        out: List[Tuple[Dyadic, PauliString]] = []
        for label, coeff in terms:
            if len(label) != n_qubits:
                raise ValueError(f"Expected {n_qubits}-qubit Pauli, got {label!r}")
            d = Dyadic.from_float(float(coeff), k=dyadic_bits)
            if not d.is_zero():
                out.append((d, PauliString(label)))
        return cls(n_qubits, out)

    @classmethod
    def from_qiskit_sparse_pauli_op(
        cls,
        op,
        *,
        dyadic_bits: int = 16,
        reverse_endian: bool = True,
        atol: float = 1e-12,
    ) -> "HamiltonProc":
        """Convert a Qiskit ``SparsePauliOp`` with real coefficients into a
        symbolic `HamiltonProc`.

        By default ``reverse_endian=True`` reverses Qiskit's little-endian Pauli
        labels so that index ``i`` in `HamiltonProc` corresponds to Qiskit qubit
        ``q_i`` (matching ``HDH`` wire ``q{i}``).

        Examples:
            >>> from qiskit.quantum_info import SparsePauliOp
            >>> op = SparsePauliOp.from_list([("IX", 0.25), ("ZZ", -0.5)])
            >>> proc = HamiltonProc.from_qiskit_sparse_pauli_op(op)
            >>> sorted(str(p) for _, p in proc.terms)
            ['XI', 'ZZ']
        """
        n_qubits = int(op.num_qubits)
        out: List[Tuple[Dyadic, PauliString]] = []
        for label, coeff in zip(op.paulis.to_labels(), op.coeffs):
            if abs(complex(coeff).imag) > atol:
                raise ValueError(
                    f"HamiltonProc requires Hermitian (real) coefficients; got {coeff!r}"
                )
            re = float(complex(coeff).real)
            if abs(re) <= atol:
                continue
            d = Dyadic.from_float(re, k=dyadic_bits)
            if not d.is_zero():
                lbl = label[::-1] if reverse_endian else label
                out.append((d, PauliString(lbl)))
        return cls(n_qubits, out)

    def parallel(self, other: "HamiltonProc") -> "HamiltonProc":
        assert self.n_qubits == other.n_qubits
        return HamiltonProc(self.n_qubits, self.terms + other.terms)

    def __or__(self, other: "HamiltonProc") -> "HamiltonProc":
        return self.parallel(other)

    def scale(self, factor: Dyadic) -> "HamiltonProc":
        return HamiltonProc(self.n_qubits, [(c * factor, p) for c, p in self.terms])

    def halve(self, n: int = 1) -> "HamiltonProc":
        return HamiltonProc(self.n_qubits, [(c.halve(n), p) for c, p in self.terms])

    def neg(self) -> "HamiltonProc":
        return HamiltonProc(self.n_qubits, [(-c, p) for c, p in self.terms])

    def normal_form_dict(self) -> Dict[PauliString, Dyadic]:
        """Exact symbolic Pauli normal form (Section 5 & Section 6)."""
        acc: Dict[PauliString, Dyadic] = {}
        for c, p in self.terms:
            if c.is_zero():
                continue
            acc[p] = acc.get(p, Dyadic(0)) + c
        return {p: c for p, c in acc.items() if not c.is_zero()}

    def normalize(self) -> "HamiltonProc":
        nf = self.normal_form_dict()
        ordered = sorted(nf.items(), key=lambda kv: kv[0].paulis)
        return HamiltonProc(self.n_qubits, [(c, p) for p, c in ordered])

    def equiv(self, other: "HamiltonProc") -> bool:
        """Decide process equivalence p ≈ q symbolically (Theorem 32 & Section 6)."""
        if self.n_qubits != other.n_qubits:
            return False
        return self.normal_form_dict() == other.normal_form_dict()

    def conjugate_by_clifford(
        self, circuit: Sequence[CliffordGate]
    ) -> "HamiltonProc":
        """Compute U p U^dagger symbolically via Aaronson-Gottesman rules."""
        new_terms: List[Tuple[Dyadic, PauliString]] = []
        for c, p in self.terms:
            sign, q = p.conjugate_by_circuit(circuit)
            new_terms.append((c * sign, q))
        return HamiltonProc(self.n_qubits, new_terms)

    def bracket(self, other: "HamiltonProc") -> "HamiltonProc":
        """Symbolic Lie bracket [p, q] with [[ [p,q] ]]_H = -i [ [[p]]_H, [[q]]_H ] (Prop. 33)."""
        assert self.n_qubits == other.n_qubits
        acc: Dict[PauliString, Dyadic] = {}
        nf1 = self.normal_form_dict()
        nf2 = other.normal_form_dict()
        for p1, c1 in nf1.items():
            for p2, c2 in nf2.items():
                if p1.commutes_with(p2):
                    continue
                # Anticommuting: [P1, P2] = 2 P1 P2 = 2 * (i^pow_i) R, pow_i in {1, 3}
                # So -i [P1, P2] = -i * 2 * (i^pow_i) R = 2 * (i^(pow_i + 3)) R = ±2 R
                pow_i, r = p1.multiply(p2)
                assert pow_i in (1, 3)
                sign = 1 if pow_i == 1 else -1
                coeff = (c1 * c2) * (2 * sign)
                acc[r] = acc.get(r, Dyadic(0)) + coeff
        return HamiltonProc(
            self.n_qubits,
            [(c, p) for p, c in sorted(acc.items(), key=lambda kv: kv[0].paulis) if not c.is_zero()],
        )

    def l1_norm(self) -> float:
        """Sum of |c_j| in normal form (controls qDRIFT and cutting overhead)."""
        return sum(abs(c.to_float()) for c in self.normal_form_dict().values())

    def hamiltonian_matrix(self) -> np.ndarray:
        dim = 1 << self.n_qubits
        h = np.zeros((dim, dim), dtype=np.complex128)
        for p, c in self.normal_form_dict().items():
            h += c.to_float() * p.to_matrix()
        return h

    def exact_unitary(self) -> np.ndarray:
        """Ideal unitary semantics [[p]]_U = exp(-2*pi*i * [[p]]_H)."""
        return expm(-2.0j * np.pi * self.hamiltonian_matrix())

    def trotter_step_unitary(self, level: int, order: int = 1) -> np.ndarray:
        """One Trotter step of the schedule at halving level m."""
        dim = 1 << self.n_qubits
        scale = 1.0 / float(1 << level)
        if order == 1:
            u = np.eye(dim, dtype=np.complex128)
            for c, p in self.terms:
                if not c.is_zero():
                    # Note: schedule [a_1, ..., a_k] acts as prod_j [[a_j]]_U (Fig. 5)
                    u = u @ p.exp_unitary(c.to_float() * scale)
            return u
        if order == 2:
            # Second-order symmetric Suzuki-Trotter: S2(dt) = (prod_{j=1}^L e^{H_j dt/2})(prod_{j=L}^1 e^{H_j dt/2})
            u = np.eye(dim, dtype=np.complex128)
            for c, p in self.terms:
                if not c.is_zero():
                    u = u @ p.exp_unitary(c.to_float() * scale * 0.5)
            for c, p in reversed(self.terms):
                if not c.is_zero():
                    u = u @ p.exp_unitary(c.to_float() * scale * 0.5)
            return u
        raise ValueError(f"Unsupported Trotter order: {order}")

    def trotter_unitary(self, level: int, order: int = 1) -> np.ndarray:
        """Finite-level schedule semantics [[p]]_{S_m} = [[sch(p)/2^m]]_U^{2^m}."""
        step = self.trotter_step_unitary(level, order=order)
        return np.linalg.matrix_power(step, 1 << level)

    def trotter_error(self, level: int, order: int = 1) -> float:
        """Phase-aligned Frobenius distance between [[p]]_{S_m} and [[p]]_U."""
        return frobenius_distance_up_to_phase(
            self.trotter_unitary(level, order=order), self.exact_unitary()
        )
