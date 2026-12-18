"""Choose where gates run so that they share as few Bell pairs as possible.

A copy of a qubit on another device, made with one Bell pair, can control any
number of gates there, until the qubit itself changes. Which qubits to copy is
a choice: a CZ between two devices can use a copy of either of its qubits.
"""

from __future__ import annotations

from typing import FrozenSet, List, NamedTuple, Optional, Sequence, Set, Tuple

from hdh.hamilton.parametric_ansatz import koenig_bipartite_mvc


class Copy(NamedTuple):
    """A copy of a qubit on another device."""
    qubit: int
    basis: str    # in which gates must be diagonal to use the copy, "Z" for a control
    version: int  # goes up when the qubit changes or moves, which ends its copies
    home: int     # device of the qubit itself
    device: int   # device of the copy


class Option(NamedTuple):
    """A device that could run a gate, and what it takes."""
    device: int
    moves: int  # teleportations
    copies: FrozenSet[Copy]

    def pairs(self, available: Set[Copy] = frozenset()) -> int:
        """Bell pairs needed if the `available` copies come for free."""
        return self.moves + len(self.copies - available)


def choose_options(gates: Sequence[Sequence[Option]]) -> List[Option]:
    """Pick one option per gate, so that the gates need few Bell pairs in total.

    The total is never more than if each gate took its cheapest option alone.
    If the gates have at most two qubits, which stay on their devices while the
    gate runs, no other choice of options is better.
    """
    copies: Set[Copy] = set()
    undecided = []
    for options in gates:
        best = _always_best(options)
        if best is None:
            undecided.append(options)
        else:
            copies |= best.copies

    copies |= _smallest_cover([
        tuple(copy for option in options for copy in option.copies)
        for options in undecided if _is_either_or(options) and not _is_free(options, copies)
    ])

    for options in undecided:
        copies |= _cheapest(options, copies).copies
    return [_cheapest(options, copies) for options in gates]


def _cheapest(options: Sequence[Option], copies: Set[Copy]) -> Option:
    return min(options, key=lambda option: (option.pairs(copies), option.moves, option.device))


def _is_free(options: Sequence[Option], copies: Set[Copy]) -> bool:
    return any(option.pairs(copies) == 0 for option in options)


def _always_best(options: Sequence[Option]) -> Optional[Option]:
    """The option to take whatever the other gates do, if there is one."""
    best = _cheapest(options, set())
    others = [option.moves for option in options if option is not best]
    return best if best.pairs() <= min(others, default=best.pairs()) else None


def _is_either_or(options: Sequence[Option]) -> bool:
    """Whether the gate just needs one of two copies, like a CZ between two devices."""
    return len(options) == 2 and all(o.moves == 0 and len(o.copies) == 1 for o in options)


def _smallest_cover(either_or: Sequence[Tuple[Copy, Copy]]) -> Set[Copy]:
    """The fewest copies that include at least one of each pair (a minimum vertex cover).

    Between two devices, each pair has one copy in each direction. The graph is
    bipartite, so this can be solved exactly (König's theorem).
    """
    if not either_or:
        return set()
    links = [(a, b) if a.home < b.home else (b, a) for a, b in either_or]
    one_way, other_way = (list(dict.fromkeys(side)) for side in zip(*links))
    return set(koenig_bipartite_mvc(one_way, other_way, links))
