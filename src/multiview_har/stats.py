"""Small statistical tools used in the exploratory analysis."""

from math import comb

import numpy as np
import pandas as pd


def nested_variance_decomposition(values: np.ndarray, levels: list[np.ndarray]) -> dict[str, float]:
    """Decompose the (population) variance of `values` along nested grouping levels.

    levels = [L1, L2, ..., Lk], from the coarsest to the finest; level j is made nested in level j - 1 by
    grouping on (L1, ..., Lj). Law of total variance applied recursively:
        Var(X) = Var(E[X|L1]) + E[Var(E[X|L1,L2] | L1)] + ... + E[Var(X | L1..Lk)]
    Returns the share of each component ("level_1", ..., "level_k", "residual"); the shares sum to 1.
    """
    values = np.asarray(values, dtype=np.float64)
    frame = pd.DataFrame({f"l{j}": np.asarray(level) for j, level in enumerate(levels)})
    frame["x"] = values
    total = values.var()
    previous = np.full(len(values), values.mean())
    shares = {}
    for j in range(len(levels)):
        current = frame.groupby([f"l{i}" for i in range(j + 1)])["x"].transform("mean").to_numpy()
        shares[f"level_{j + 1}"] = float(np.mean((current - previous) ** 2) / total)
        previous = current
    shares["residual"] = float(np.mean((values - previous) ** 2) / total)
    return shares


def sign_test_p_value(n_positive: int, n: int) -> float:
    """Exact two-sided sign test: P(at least as extreme as n_positive successes out of n | p = 0.5)."""
    k = max(n_positive, n - n_positive)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n)
