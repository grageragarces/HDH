"""
Tests for compute_cut with heterogeneous device capacities and an optional
network distance matrix (topology-aware placement).
"""

import random

import numpy as np
import pytest
from hdh.models.circuit import Circuit
from hdh.passes.cut import compute_cut, partition_logical_qubit_size, _device_order


def random_circuit(n, gates, seed):
    random.seed(seed)
    c = Circuit()
    for _ in range(gates):
        a, b = random.sample(range(n), 2)
        c.add_instruction("cx", [a, b])
    return c.build_hdh()


def line(k):
    return [[abs(a - b) for b in range(k)] for a in range(k)]


class TestHeterogeneousCapacities:

    @pytest.mark.parametrize("caps", [[4, 2, 2], [1, 3, 4], [5, 1, 1, 1]])
    def test_capacities_respected(self, caps):
        """Every device stays within its own capacity."""
        for seed in range(5):
            hdh = random_circuit(sum(caps), 4 * sum(caps), seed)
            partitions, _ = compute_cut(hdh, len(caps), caps)
            assert all(u <= c for u, c in zip(partition_logical_qubit_size(hdh, partitions), caps))
            assert set().union(*partitions) == set(hdh.S)

    def test_int_cap_equals_uniform_list(self):
        """An int cap and the same value as a list give the same partition."""
        hdh = random_circuit(9, 30, seed=1)
        assert compute_cut(hdh, 3, 3) == compute_cut(hdh, 3, [3, 3, 3])

    @pytest.mark.parametrize("cap", [np.int64(3), 3.0, np.ceil(2.5), np.array(3)])
    def test_single_capacity_of_any_number_type(self, cap):
        """A shared capacity is often computed, so it need not be an int."""
        hdh = random_circuit(9, 30, seed=1)
        assert compute_cut(hdh, 3, cap) == compute_cut(hdh, 3, 3)

    def test_wrong_length_rejected(self):
        hdh = random_circuit(4, 6, seed=0)
        with pytest.raises(ValueError):
            compute_cut(hdh, 3, [2, 2])

    def test_infeasible_raises(self):
        """Total capacity below the number of qubits cannot be satisfied."""
        hdh = random_circuit(6, 10, seed=0)
        with pytest.raises(RuntimeError):
            compute_cut(hdh, 3, [2, 2, 1])


class TestTopology:

    def test_default_order_unchanged(self):
        assert _device_order([3, 3, 3]) == [0, 1, 2]

    def test_largest_device_first(self):
        assert _device_order([2, 5, 3])[0] == 1

    def test_line_order_follows_network(self):
        """On a line, bins are opened from one end along the line."""
        assert _device_order([3, 3, 3, 3], line(4)) == [0, 1, 2, 3]

    def test_relabelled_line_is_walked_in_order(self):
        """With arbitrary device labels the order still walks the line."""
        perm = [2, 0, 3, 1]  # device perm[i] sits at position i on the line
        d = [[abs(perm.index(a) - perm.index(b)) for b in range(4)] for a in range(4)]
        assert _device_order([3] * 4, d) in ([2, 0, 3, 1], [1, 3, 0, 2])

    def test_consecutive_bins_are_adjacent(self):
        """Each newly opened device is adjacent to one already in use."""
        d = line(5)
        order = _device_order([2] * 5, d)
        for i in range(1, len(order)):
            assert min(d[a][order[i]] for a in order[:i]) == 1

    def test_dist_respects_capacity(self):
        hdh = random_circuit(8, 30, seed=3)
        partitions, _ = compute_cut(hdh, 4, [2, 2, 2, 2], dist=line(4))
        assert all(u <= 2 for u in partition_logical_qubit_size(hdh, partitions))
        assert set().union(*partitions) == set(hdh.S)


class TestKaHyParHeterogeneous:

    @pytest.mark.parametrize("caps", [[5, 3, 2], [2, 3, 5]])
    def test_kahypar_respects_unequal_capacities(self, caps):
        kahypar = pytest.importorskip("kahypar")
        from hdh.passes.cut import kahypar_cutter
        hdh = random_circuit(sum(caps), 6 * sum(caps), seed=0)
        partitions, _ = kahypar_cutter(hdh, len(caps), caps)
        assert all(u <= c for u, c in zip(partition_logical_qubit_size(hdh, partitions), caps))

    @pytest.mark.parametrize("caps", [[4, 1, 1], [1, 1, 4], 2])
    def test_kahypar_respects_capacities_without_multi_qubit_gates(self, caps):
        pytest.importorskip("kahypar")
        from hdh.passes.cut import kahypar_cutter
        c = Circuit()
        for q in range(6):
            c.add_instruction("h", [q])
        hdh = c.build_hdh()
        partitions, cut = kahypar_cutter(hdh, 3, caps)
        expected = [caps] * 3 if isinstance(caps, int) else caps
        assert partition_logical_qubit_size(hdh, partitions) == expected
        assert cut == 0

    def test_kahypar_accepts_numpy_capacity(self):
        pytest.importorskip("kahypar")
        from hdh.passes.cut import kahypar_cutter
        hdh = random_circuit(6, 20, seed=0)
        partitions, _ = kahypar_cutter(hdh, 2, np.int64(3))
        assert partition_logical_qubit_size(hdh, partitions) == [3, 3]
