"""The 10 partitions of the six inertial variables into two views of three (Variable Grouping Study).

Variables, in the channel order of np.concatenate([acc, gyro], axis=-1):
    0: a_x, 1: a_y, 2: a_z (total_acc) ; 3: g_x, 4: g_y, 5: g_z (body_gyro).

P01 is the natural grouping by sensor. Each mixed partition swaps one accelerometer axis i with one
gyroscope axis j (3 x 3 = 9 swaps), numbered P{2 + 3 i + j} as in docs/protocol.md, section 5.1.
View 1 is the view with at least two accelerometer axes.
"""

from itertools import combinations

import numpy as np

VARIABLES = ("a_x", "a_y", "a_z", "g_x", "g_y", "g_z")
ACC = (0, 1, 2)
GYRO = (3, 4, 5)


def _build_partitions() -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    partitions = {"P01": (ACC, GYRO)}
    for i in range(3):
        for j in range(3):
            view_1 = tuple(sorted([a for a in ACC if a != ACC[i]] + [GYRO[j]]))
            view_2 = tuple(sorted([ACC[i]] + [g for g in GYRO if g != GYRO[j]]))
            partitions[f"P{2 + 3 * i + j:02d}"] = (view_1, view_2)
    return partitions


PARTITIONS = _build_partitions()
# Swaps of axes with the same index (a_x <-> g_x, a_y <-> g_y, a_z <-> g_z).
ALIGNED_AXES_PARTITIONS = ("P02", "P06", "P10")


def partition_names(partition_id: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Variable names of the two views, e.g. P02 -> (('a_y', 'a_z', 'g_x'), ('a_x', 'g_y', 'g_z'))."""
    view_1, view_2 = PARTITIONS[partition_id]
    return tuple(VARIABLES[k] for k in view_1), tuple(VARIABLES[k] for k in view_2)


def all_balanced_partitions(n_variables: int = 6) -> set[frozenset[frozenset[int]]]:
    """Every unordered split of range(n_variables) into two groups of equal size (for verification)."""
    variables = range(n_variables)
    return {frozenset([frozenset(group), frozenset(set(variables) - set(group))])
            for group in combinations(variables, n_variables // 2)}


def within_pairs(partition_id: str) -> list[tuple[int, int]]:
    """The 6 pairs of variables that belong to the same view (3 per view)."""
    return [pair for view in PARTITIONS[partition_id] for pair in combinations(view, 2)]


def cohesion_score(dependence: np.ndarray, partition_id: str) -> float:
    """S(P): sum of the dependence values of the pairs inside each view (protocol, section 5.3)."""
    return float(sum(dependence[i, j] for i, j in within_pairs(partition_id)))


def between_view_score(dependence: np.ndarray, partition_id: str) -> float:
    """B(P): sum of the dependence values of the 9 pairs split between the two views."""
    view_1, view_2 = PARTITIONS[partition_id]
    return float(sum(dependence[i, j] for i in view_1 for j in view_2))


def cohesion_table(dependence: np.ndarray) -> dict[str, float]:
    """S(P) for the 10 partitions."""
    return {pid: cohesion_score(dependence, pid) for pid in PARTITIONS}


def partition_views(windows: np.ndarray, partition_id: str) -> tuple[np.ndarray, np.ndarray]:
    """The two input views of a partition, from windows of the six variables (n_windows, n_timesteps, 6).

    Output: two arrays of shape (n_windows, n_timesteps, 3), channels in increasing variable order.
    """
    view_1, view_2 = PARTITIONS[partition_id]
    return windows[..., list(view_1)], windows[..., list(view_2)]
