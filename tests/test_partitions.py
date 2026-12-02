"""Tests of the 10 variable partitions and of the cohesion score (src/multiview_har/partitions.py)."""

import numpy as np
import pytest

from multiview_har.partitions import (
    ACC,
    ALIGNED_AXES_PARTITIONS,
    GYRO,
    PARTITIONS,
    all_balanced_partitions,
    between_view_score,
    cohesion_score,
    cohesion_table,
    partition_names,
)


def test_the_10_partitions_are_all_the_balanced_splits_of_6_variables():
    assert len(PARTITIONS) == 10
    as_sets = {frozenset([frozenset(v1), frozenset(v2)]) for v1, v2 in PARTITIONS.values()}
    assert as_sets == all_balanced_partitions(6)
    for view_1, view_2 in PARTITIONS.values():
        assert len(view_1) == len(view_2) == 3
        assert sorted(view_1 + view_2) == list(range(6))
        assert len(set(view_1) & set(ACC)) >= 2  # convention: view 1 holds at least two accelerometer axes


def test_partitions_match_the_protocol_table():
    assert PARTITIONS["P01"] == (ACC, GYRO)
    assert partition_names("P02") == (("a_y", "a_z", "g_x"), ("a_x", "g_y", "g_z"))
    assert partition_names("P07") == (("a_x", "a_z", "g_z"), ("a_y", "g_x", "g_y"))
    assert partition_names("P10") == (("a_x", "a_y", "g_z"), ("a_z", "g_x", "g_y"))


def test_aligned_axes_partitions_swap_axes_of_the_same_index():
    for pid in ALIGNED_AXES_PARTITIONS:
        view_1, view_2 = partition_names(pid)
        swapped_acc = [v for v in view_2 if v.startswith("a_")]
        swapped_gyro = [v for v in view_1 if v.startswith("g_")]
        assert swapped_acc[0][-1] == swapped_gyro[0][-1]


def test_protocol_example_with_fictitious_values():
    # Protocol, section 5.3: |rho| = 0.5 inside a sensor, 0.1 between sensors.
    dependence = np.full((6, 6), 0.1)
    dependence[np.ix_(ACC, ACC)] = 0.5
    dependence[np.ix_(GYRO, GYRO)] = 0.5
    assert cohesion_score(dependence, "P01") == pytest.approx(3.0)
    assert cohesion_score(dependence, "P02") == pytest.approx(1.4)


def test_cohesion_plus_between_view_dependence_is_constant():
    rng = np.random.default_rng(0)
    a = rng.uniform(size=(6, 6))
    dependence = (a + a.T) / 2
    total = dependence[np.triu_indices(6, k=1)].sum()  # the 15 pairs
    for pid, score in cohesion_table(dependence).items():
        assert score + between_view_score(dependence, pid) == pytest.approx(total)
