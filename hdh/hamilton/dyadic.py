"""Exact dyadic rational arithmetic Z[1/2] for the Hamilton calculus."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Dyadic:
    """Exact dyadic rational m / 2^k in canonical reduced form (odd m, or m=0, k=0).

    Matches Theorems 15-16 and Lemma 22 of arXiv:2611.08675.
    """

    m: int
    k: int = 0

    def __post_init__(self) -> None:
        m, k = self.m, self.k
        if m == 0:
            object.__setattr__(self, "m", 0)
            object.__setattr__(self, "k", 0)
            return
        if k < 0:
            m *= 1 << (-k)
            k = 0
        while k > 0 and (m & 1) == 0:
            m >>= 1
            k -= 1
        object.__setattr__(self, "m", m)
        object.__setattr__(self, "k", k)

    @classmethod
    def from_float(cls, x: float, k: int = 12) -> "Dyadic":
        """Round real number x to k fractional bits: round(x * 2^k) / 2^k."""
        return cls(round(x * (1 << k)), k)

    @classmethod
    def delta(cls, k: int) -> "Dyadic":
        """Generator delta_k = 1 / 2^k."""
        return cls(1, k)

    def halve(self, n: int = 1) -> "Dyadic":
        """Halving operator p / 2^n (Definition 1)."""
        if self.m == 0:
            return self
        return Dyadic(self.m, self.k + n)

    def to_float(self) -> float:
        return self.m / float(1 << self.k)

    def to_fraction(self) -> Fraction:
        return Fraction(self.m, 1 << self.k)

    def is_zero(self) -> bool:
        return self.m == 0

    def __neg__(self) -> "Dyadic":
        return Dyadic(-self.m, self.k)

    def __abs__(self) -> "Dyadic":
        return Dyadic(abs(self.m), self.k)

    def __add__(self, other: "Dyadic") -> "Dyadic":
        if self.k >= other.k:
            return Dyadic(self.m + (other.m << (self.k - other.k)), self.k)
        return Dyadic((self.m << (other.k - self.k)) + other.m, other.k)

    def __sub__(self, other: "Dyadic") -> "Dyadic":
        return self + (-other)

    def __mul__(self, other: "Dyadic | int") -> "Dyadic":
        if isinstance(other, int):
            return Dyadic(self.m * other, self.k)
        return Dyadic(self.m * other.m, self.k + other.k)

    def __rmul__(self, other: int) -> "Dyadic":
        return self * other

    def __repr__(self) -> str:
        if self.m == 0:
            return "0"
        if self.k == 0:
            return str(self.m)
        return f"{self.m}/2^{self.k}"
