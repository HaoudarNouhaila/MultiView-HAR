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


# --- Tests of the final analysis (protocol, section 9.1) ----------------------------------------------------


def _average_ranks(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Ranks starting at 1 along `axis`, ties receiving the mean of their ranks."""
    values = np.moveaxis(np.asarray(values, dtype=float), axis, -1)
    order = values.argsort(axis=-1, kind="stable")
    ranks = np.empty_like(values)
    np.put_along_axis(ranks, order, np.arange(1, values.shape[-1] + 1, dtype=float) * np.ones_like(values), axis=-1)
    flat_values, flat_ranks = values.reshape(-1, values.shape[-1]), ranks.reshape(-1, values.shape[-1])
    for row, rank_row in zip(flat_values, flat_ranks):
        unique, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
        if (counts > 1).any():
            sums = np.zeros(len(unique))
            np.add.at(sums, inverse, rank_row)
            rank_row[:] = (sums / counts)[inverse]
    return np.moveaxis(flat_ranks.reshape(values.shape), -1, axis)


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error rate), in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def wilcoxon_signed_rank_exact(differences) -> dict:
    """Two-sided exact Wilcoxon signed-rank test of paired differences (zero differences discarded).

    The null distribution of W+ (sum of the ranks of the positive differences) is enumerated over the 2^n sign
    patterns, with average ranks for tied absolute differences. With n = 9 participants, the smallest two-sided
    p-value is 2 / 512 = 0.0039.
    """
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "p_value": 1.0}
    if n > 20:
        raise ValueError("exact enumeration is limited to 20 non-zero differences")
    ranks = _average_ranks(np.abs(d))
    w_plus = float(ranks[d > 0].sum())
    signs = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    null = signs @ ranks
    center = ranks.sum() / 2
    p_value = float(np.mean(np.abs(null - center) >= abs(w_plus - center) - 1e-9))
    return {"n": n, "w_plus": w_plus, "p_value": min(p_value, 1.0)}


def friedman_test(scores, n_permutations: int = 100_000, seed: int = 0) -> dict:
    """Friedman test of k treatments (columns) measured in n blocks (rows), e.g. partitions x seeds.

    Statistic with the usual correction for ties; p-value from the chi-square approximation (k - 1 degrees of
    freedom) and from a Monte-Carlo permutation test (ranks permuted independently within each block), the latter
    being preferred for few blocks. Effect size: Kendall's W = Q / (n (k - 1)).
    """
    from scipy.stats import chi2

    ranks = _average_ranks(np.asarray(scores, dtype=float), axis=1)
    n, k = ranks.shape
    tie_term = sum(float((c ** 3 - c).sum()) for c in (np.unique(row, return_counts=True)[1] for row in ranks))
    correction = 1.0 - tie_term / (n * k * (k ** 2 - 1))  # within-block ties are kept by the permutations

    def statistic(rank_sums):
        return (12.0 / (n * k * (k + 1)) * (rank_sums ** 2).sum(axis=-1) - 3.0 * n * (k + 1)) / correction

    q = float(statistic(ranks.sum(axis=0)))
    rng = np.random.default_rng(seed)
    exceed, done = 0, 0
    while done < n_permutations:
        size = min(10_000, n_permutations - done)
        permuted = rng.permuted(np.broadcast_to(ranks, (size, n, k)).copy(), axis=2)
        exceed += int((statistic(permuted.sum(axis=1)) >= q - 1e-9).sum())
        done += size
    return {"blocks": n, "treatments": k, "statistic": float(q), "p_chi2": float(chi2.sf(q, k - 1)),
            "p_permutation": (exceed + 1) / (n_permutations + 1), "kendall_w": float(q / (n * (k - 1)))}


def spearman_exact(x, y) -> dict:
    """Spearman rank correlation with a two-sided exact permutation p-value (all n! pairings, n <= 10)."""
    import itertools

    rx, ry = _average_ranks(x), _average_ranks(y)
    n = len(rx)
    if n > 10:
        raise ValueError("exact enumeration is limited to n <= 10")

    def correlation(a, b):
        a = a - a.mean(axis=-1, keepdims=True)
        b = b - b.mean(axis=-1, keepdims=True)
        return (a * b).sum(axis=-1) / np.sqrt((a ** 2).sum(axis=-1) * (b ** 2).sum(axis=-1))

    rho = float(correlation(rx, ry))
    permutations = itertools.permutations(range(n))
    exceed, total = 0, 0
    while True:
        chunk = np.array(list(itertools.islice(permutations, 200_000)), dtype=np.int64)
        if not len(chunk):
            break
        null = correlation(rx[None, :], ry[chunk])
        exceed += int((np.abs(null) >= abs(rho) - 1e-12).sum())
        total += len(chunk)
    return {"n": n, "rho": rho, "p_value": exceed / total}


def bootstrap_mean_ci(values, n_resamples: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of a mean (resampling units, e.g. test participants, with replacement)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_resamples, len(values)))].mean(axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def permutation_mean_difference(group_a, group_b) -> dict:
    """Difference of means between two small groups with an exact two-sided permutation p-value (all splits)."""
    import itertools

    a, b = np.asarray(group_a, dtype=float), np.asarray(group_b, dtype=float)
    pooled = np.concatenate([a, b])
    observed = a.mean() - b.mean()
    splits = [np.array(c) for c in itertools.combinations(range(len(pooled)), len(a))]
    null = np.array([pooled[c].mean() - np.delete(pooled, c).mean() for c in splits])
    return {"difference": float(observed), "p_value": float(np.mean(np.abs(null) >= abs(observed) - 1e-12)),
            "splits": len(splits)}
