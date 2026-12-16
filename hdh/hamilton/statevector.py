"""Extension 1: Fast Bitwise Matrix-Free Statevector & Sparse Exact Propagator (up to 16+ qubits).

Enables exact continuous-time reference evolution (`scipy.sparse.linalg.expm_multiply`) and
exact 1st-order / 2nd-order / multi-rate Trotter statevector evaluation on 12q-14q ab-initio
molecules (H6 12q, LiH 12q, BeH2 14q, H2O 14q) without ever constructing 2^n x 2^n dense matrices.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from .pauli import HamiltonProc, PauliString

# Cached big-endian index arrays and byte popcount lookup table for O(2^n) vectorized ops
_POPCOUNT_BYTE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_IDX_CACHE: Dict[int, np.ndarray] = {}


def _get_indices(n_qubits: int) -> np.ndarray:
    if n_qubits not in _IDX_CACHE:
        _IDX_CACHE[n_qubits] = np.arange(1 << n_qubits, dtype=np.int32)
    return _IDX_CACHE[n_qubits]


def _popcount_parity(arr: np.ndarray) -> np.ndarray:
    """Return (-1)^popcount(arr) as float64 array of +1.0 / -1.0 (exact up to 24 qubits)."""
    b0 = _POPCOUNT_BYTE[arr & 0xFF]
    b1 = _POPCOUNT_BYTE[(arr >> 8) & 0xFF]
    b2 = _POPCOUNT_BYTE[(arr >> 16) & 0xFF]
    odd = (b0 + b1 + b2) & 1
    return np.where(odd == 0, 1.0, -1.0)


def pauli_big_endian_masks(p: PauliString) -> Tuple[int, int, complex]:
    """Return (xmask, zmask, i^n_y) in big-endian bit order (qubit 0 = MSB),
    matching `PauliString.to_matrix()`.
    """
    n = p.n_qubits
    xm = 0
    zm = 0
    ny = 0
    for q, ch in enumerate(p.paulis):
        bit = 1 << (n - 1 - q)
        if ch == "X":
            xm |= bit
        elif ch == "Z":
            zm |= bit
        elif ch == "Y":
            xm |= bit
            zm |= bit
            ny += 1
    phase = (1j) ** (ny % 4)
    return xm, zm, phase


def apply_pauli_statevector(
    psi: np.ndarray, xm: int, zm: int, phase: complex, idx: np.ndarray
) -> np.ndarray:
    """Compute P |psi> in O(2^n) vectorized NumPy ops with zero dense matrices.

    Identity: P |x> = i^{n_y} (-1)^{popcount(x & zm)} |x ^ xm>,
    so (P psi)[y] = i^{n_y} (-1)^{popcount((y ^ xm) & zm)} psi[y ^ xm].
    """
    if xm == 0:
        if zm == 0:
            return psi.copy()
        signs = _popcount_parity(idx & zm)
        return (phase * signs) * psi
    src = idx ^ xm
    if zm == 0:
        return phase * psi[src]
    signs = _popcount_parity(src & zm)
    return (phase * signs) * psi[src]


def apply_pauli_exp_statevector(
    psi: np.ndarray, xm: int, zm: int, phase: complex, coeff: float, idx: np.ndarray
) -> np.ndarray:
    """Compute exp(-2*pi*i * coeff * P) |psi> = cos(theta)|psi> - i*sin(theta) P|psi>."""
    theta = 2.0 * math.pi * coeff
    c = math.cos(theta)
    s = math.sin(theta)
    if xm == 0 and zm == 0:
        return (c - 1j * s) * psi
    p_psi = apply_pauli_statevector(psi, xm, zm, phase, idx)
    return c * psi - (1j * s) * p_psi


def precompile_pauli_terms(
    proc: HamiltonProc,
) -> List[Tuple[int, int, complex, float]]:
    """Precompute (xmask, zmask, phase, coeff_float) list for fast repeated statevector stepping."""
    out: List[Tuple[int, int, complex, float]] = []
    for c, p in proc.terms:
        if c.is_zero():
            continue
        xm, zm, ph = pauli_big_endian_masks(p)
        out.append((xm, zm, ph, c.to_float()))
    return out


def proc_to_sparse_csr(proc: HamiltonProc) -> sparse.csr_matrix:
    """Assemble exact 2^n x 2^n Hamiltonian as a sparse CSR matrix in O(L * 2^n)."""
    n = proc.n_qubits
    dim = 1 << n
    idx = _get_indices(n)
    compiled = precompile_pauli_terms(proc)

    # Group terms by identical xmask so duplicate matrix entries collapse before CSR build!
    by_xm: Dict[int, np.ndarray] = {}
    for xm, zm, ph, cf in compiled:
        if zm == 0:
            vals = np.full(dim, cf * ph, dtype=np.complex128)
        else:
            src = idx if xm == 0 else (idx ^ xm)
            vals = (cf * ph) * _popcount_parity(src & zm)
        if xm in by_xm:
            by_xm[xm] += vals
        else:
            by_xm[xm] = vals

    rows_list = []
    cols_list = []
    data_list = []
    for xm, vals in by_xm.items():
        nz = np.abs(vals) > 1e-15
        if not np.any(nz):
            continue
        r_idx = idx[nz]
        c_idx = r_idx if xm == 0 else (r_idx ^ xm)
        rows_list.append(r_idx)
        cols_list.append(c_idx)
        data_list.append(vals[nz])

    if not rows_list:
        return sparse.csr_matrix((dim, dim), dtype=np.complex128)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    data = np.concatenate(data_list)
    return sparse.csr_matrix((data, (rows, cols)), shape=(dim, dim))


def exact_statevector_evolution(proc: HamiltonProc, psi0: np.ndarray) -> np.ndarray:
    """Compute exact exp(-2*pi*i * H) |psi0> using Krylov sparse `expm_multiply`."""
    H_csr = proc_to_sparse_csr(proc)
    return np.asarray(expm_multiply((-2.0j * math.pi) * H_csr, psi0), dtype=np.complex128)


def trotter_o1_statevector(
    proc: HamiltonProc, psi0: np.ndarray, r: int
) -> np.ndarray:
    """Apply r steps of 1st-order Lie-Trotter matching `HamiltonProc.trotter_unitary`."""
    idx = _get_indices(proc.n_qubits)
    compiled = precompile_pauli_terms(proc)
    inv_r = 1.0 / float(r)
    psi = psi0.astype(np.complex128, copy=True)
    # HamiltonProc multiplies u = u @ u_j left-to-right, so rightmost term acts FIRST on |psi>!
    rev = list(reversed(compiled))
    for _ in range(r):
        for xm, zm, ph, cf in rev:
            psi = apply_pauli_exp_statevector(psi, xm, zm, ph, cf * inv_r, idx)
    return psi


def _apply_s2_step_sv(
    psi: np.ndarray,
    compiled: Sequence[Tuple[int, int, complex, float]],
    scale: float,
    idx: np.ndarray,
) -> np.ndarray:
    """Apply symmetric 2nd-order Strang step S2(scale) on statevector |psi>.

    Matches `_s2_one(proc, scale)` where forward half multiplies left-to-right and reverse
    half multiplies right-to-left: so on |psi>, reverse half acts first (forward order of terms),
    then forward half acts second (reversed order of terms).
    """
    half = 0.5 * scale
    for xm, zm, ph, cf in compiled:
        psi = apply_pauli_exp_statevector(psi, xm, zm, ph, cf * half, idx)
    for xm, zm, ph, cf in reversed(compiled):
        psi = apply_pauli_exp_statevector(psi, xm, zm, ph, cf * half, idx)
    return psi


def trotter_o2_statevector(
    proc: HamiltonProc, psi0: np.ndarray, r: int
) -> np.ndarray:
    """Apply r steps of 2nd-order symmetric Strang S2(1/r)^r to |psi0>."""
    idx = _get_indices(proc.n_qubits)
    compiled = precompile_pauli_terms(proc)
    inv_r = 1.0 / float(r)
    psi = psi0.astype(np.complex128, copy=True)
    for _ in range(r):
        psi = _apply_s2_step_sv(psi, compiled, inv_r, idx)
    return psi


def multirate_o1_statevector(
    h_loc: HamiltonProc,
    h_cut: HamiltonProc,
    psi0: np.ndarray,
    r_cut: int,
    delta: int,
) -> np.ndarray:
    """Apply r_cut steps of 1st-order multi-rate splitting (2^delta local sub-steps per cut step)."""
    idx = _get_indices(h_loc.n_qubits)
    c_loc = list(reversed(precompile_pauli_terms(h_loc)))
    c_cut = list(reversed(precompile_pauli_terms(h_cut)))
    n_sub = 1 << delta
    loc_scale = 1.0 / float(r_cut * n_sub)
    cut_scale = 1.0 / float(r_cut)
    psi = psi0.astype(np.complex128, copy=True)
    # Matching exact_multirate_unitary: step = U_loc^{2^delta} @ U_cut -> U_cut acts first on |psi>
    for _ in range(r_cut):
        for xm, zm, ph, cf in c_cut:
            psi = apply_pauli_exp_statevector(psi, xm, zm, ph, cf * cut_scale, idx)
        for _s in range(n_sub):
            for xm, zm, ph, cf in c_loc:
                psi = apply_pauli_exp_statevector(psi, xm, zm, ph, cf * loc_scale, idx)
    return psi


def multirate_o2_statevector(
    h_loc: HamiltonProc,
    h_cut: HamiltonProc,
    psi0: np.ndarray,
    r_cut: int,
    delta: int,
) -> np.ndarray:
    """Apply r_cut steps of 2nd-order symmetric multi-rate Strang:
    [ S2(h_loc, 1/(2*r_cut*2^delta))^{2^delta} * S2(h_cut, 1/r_cut) * S2(h_loc, ...)^{2^delta} ]^{r_cut}.
    """
    idx = _get_indices(h_loc.n_qubits)
    c_loc = precompile_pauli_terms(h_loc)
    c_cut = precompile_pauli_terms(h_cut)
    n_sub = 1 << delta
    loc_scale = 1.0 / float(2 * r_cut * n_sub)
    cut_scale = 1.0 / float(r_cut)
    psi = psi0.astype(np.complex128, copy=True)
    for _ in range(r_cut):
        for _s in range(n_sub):
            psi = _apply_s2_step_sv(psi, c_loc, loc_scale, idx)
        psi = _apply_s2_step_sv(psi, c_cut, cut_scale, idx)
        for _s in range(n_sub):
            psi = _apply_s2_step_sv(psi, c_loc, loc_scale, idx)
    return psi


def statevector_error_up_to_phase(psi_sim: np.ndarray, psi_ref: np.ndarray) -> float:
    """Phase-aligned statevector L2 error min_phi ||psi_sim - e^{i phi} psi_ref||_2."""
    ov = np.vdot(psi_ref, psi_sim)
    phase = ov / max(abs(ov), 1e-15)
    return float(np.linalg.norm(psi_sim - phase * psi_ref))
