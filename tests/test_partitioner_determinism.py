"""
Each partitioner must give the same result in every Python process. Sets of
strings iterate in an order that depends on PYTHONHASHSEED, so each check runs
in fresh interpreters with different hash seeds.
"""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hdh.passes.cut import _distance_weighted_cost

SEEDS = ("0", "1", "2")

SCRIPT = """
import json
import random
from hdh.models.circuit import Circuit
from hdh.passes import cut

# Not whole numbers: adding these up in another order changes the last digits.
DIST = [[0, 0.1, 0.7], [0.1, 0, 0.3], [0.7, 0.3, 0]]

PARTITIONERS = {
    "compute_cut": lambda h: cut.compute_cut(h, 3, 4),
    "compute_cut_dist": lambda h: cut.compute_cut(h, 3, [5, 4, 3], dist=DIST),
    "metis_telegate": lambda h: cut.metis_telegate(h, 3, 4),
}
try:
    import kahypar
    PARTITIONERS["kahypar_cutter"] = lambda h: cut.kahypar_cutter(h, 3, 4)
    PARTITIONERS["kahypar_cutter_nodebalanced"] = lambda h: cut.kahypar_cutter_nodebalanced(h, 3)
except ImportError:
    pass

results = {name: [] for name in PARTITIONERS}
for seed in range(25):
    rng = random.Random(seed)
    circuit = Circuit()
    for _ in range(40):
        circuit.add_instruction("cx", rng.sample(range(10), 2))
        if rng.random() < 0.3:
            circuit.add_instruction("ccx", rng.sample(range(10), 3))
    circuit.add_instruction("measure", list(range(10)))
    hdh = circuit.build_hdh()
    for name, partitioner in PARTITIONERS.items():
        partitions, *rest = partitioner(hdh)
        results[name].append([[sorted(p) for p in partitions], rest])
print(json.dumps(results))
"""


@pytest.fixture(scope="module")
def results():
    """The partitions found by a fresh interpreter for each hash seed."""
    found = []
    for seed in SEEDS:
        process = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", SCRIPT],
            env={**os.environ, "PYTHONHASHSEED": seed,
                 "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
            capture_output=True, text=True)
        assert process.returncode == 0, process.stderr
        found.append(json.loads(process.stdout.splitlines()[-1]))
    return found


@pytest.mark.parametrize("name", ["compute_cut", "compute_cut_dist", "kahypar_cutter",
                                  "kahypar_cutter_nodebalanced", "metis_telegate"])
def test_same_partition_in_every_process(results, name):
    if name not in results[0]:
        pytest.skip("kahypar is not installed")
    assert len(results[0][name]) == 25
    assert all(r[name] == results[0][name] for r in results[1:])


def test_distance_weighted_cost_ignores_edge_order():
    """The score that picks between device orders is summed over a set."""
    dist = [[0, 0.1, 0.2], [0.1, 0, 0.3], [0.2, 0.3, 0]]
    partitions = [{"a"}, {"b"}, {"c"}]
    edges = [frozenset("ab"), frozenset("ac"), frozenset("bc")]
    classical = dict.fromkeys(edges, "c")
    forwards, backwards = (
        _distance_weighted_cost(SimpleNamespace(C=order, tau=classical), partitions, dist)
        for order in (edges, edges[::-1]))
    assert forwards == backwards
