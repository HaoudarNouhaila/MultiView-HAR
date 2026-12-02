"""Measures of statistical dependence between variables (Phase 2.4, protocol section 5.3).

Inputs are time samples of shape (n_samples, n_variables) or windows of shape (n_windows, n_timesteps,
n_variables). Statistics used for a modelling decision are computed on training participants only.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression


def correlation_from_covariance(covariance: np.ndarray) -> np.ndarray:
    """Normalise a covariance matrix into a correlation matrix."""
    scale = np.sqrt(np.diag(covariance))
    return covariance / np.outer(scale, scale)


def pearson_matrix(samples: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix between the columns of samples (n_samples, n_variables)."""
    return np.corrcoef(samples, rowvar=False)


def spearman_matrix(samples: np.ndarray) -> np.ndarray:
    """Spearman correlation matrix: Pearson correlation of the ranks (average ranks for ties)."""
    ranks = pd.DataFrame(samples).rank(method="average").to_numpy()
    return np.corrcoef(ranks, rowvar=False)


def window_covariance_decomposition(windows: np.ndarray) -> dict[str, np.ndarray]:
    """Law of total covariance with the window W as conditioning variable.

    Cov(X) = E[Cov(X | W)] + Cov(E[X | W])   (population covariances, all windows have the same length)
             "within"        "between"
    - within : covariance of the samples after removing the mean of their window (dynamics inside windows);
    - between: covariance of the window means (orientation / level differences between windows).
    """
    n_variables = windows.shape[-1]
    means = windows.mean(axis=1)
    return {
        "total": np.cov(windows.reshape(-1, n_variables), rowvar=False, bias=True),
        "within": np.cov((windows - means[:, None, :]).reshape(-1, n_variables), rowvar=False, bias=True),
        "between": np.cov(means, rowvar=False, bias=True),
    }


def mutual_information_matrix(samples: np.ndarray, n_neighbors: int = 3, seed: int = 0) -> np.ndarray:
    """Pairwise mutual information (nats), k-nearest-neighbour estimator of scikit-learn.

    The estimator is applied once per pair (i < j) and the matrix is filled symmetrically; the diagonal is NaN.
    """
    n_variables = samples.shape[1]
    mi = np.full((n_variables, n_variables), np.nan)
    for i in range(n_variables):
        for j in range(i + 1, n_variables):
            value = mutual_info_regression(samples[:, [i]], samples[:, j], n_neighbors=n_neighbors, random_state=seed)[0]
            mi[i, j] = mi[j, i] = value
    return mi


def gaussian_mutual_information(rho: np.ndarray) -> np.ndarray:
    """Mutual information (nats) of a bivariate Gaussian with correlation rho: -0.5 ln(1 - rho^2)."""
    return -0.5 * np.log(1 - np.asarray(rho) ** 2)


def canonical_correlations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Canonical correlations between two groups of variables, in decreasing order.

    They are the singular values of Cxx^(-1/2) Cxy Cyy^(-1/2): the k-th one is the largest correlation
    between a linear combination of x and a linear combination of y, uncorrelated with the previous ones.
    """
    def inverse_sqrt(c):
        values, vectors = np.linalg.eigh(c)
        return vectors @ np.diag(values ** -0.5) @ vectors.T

    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    n = len(x)
    cxx, cyy, cxy = x.T @ x / n, y.T @ y / n, x.T @ y / n
    return np.linalg.svd(inverse_sqrt(cxx) @ cxy @ inverse_sqrt(cyy), compute_uv=False)


def subject_moments(samples: np.ndarray, sample_subjects: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sufficient statistics of each participant: ids, counts n_s, sums sum_s x, cross-products sum_s x x^T."""
    ids = np.unique(sample_subjects)
    counts = np.array([np.sum(sample_subjects == s) for s in ids], dtype=np.float64)
    sums = np.stack([samples[sample_subjects == s].sum(axis=0) for s in ids])
    cross = np.stack([samples[sample_subjects == s].T @ samples[sample_subjects == s] for s in ids])
    return ids, counts, sums, cross


def pearson_from_moments(counts: np.ndarray, sums: np.ndarray, cross: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pooled Pearson correlation of participants taken `weights` times (bootstrap multiplicities)."""
    n = weights @ counts
    mean = (weights @ sums) / n
    covariance = np.tensordot(weights, cross, axes=1) / n - np.outer(mean, mean)
    return correlation_from_covariance(covariance)


def subject_bootstrap_pearson(samples: np.ndarray, sample_subjects: np.ndarray, n_boot: int = 2000,
                              seed: int = 0) -> np.ndarray:
    """Cluster bootstrap of the pooled Pearson matrix: participants are resampled with replacement.

    The participant is the resampling unit because samples (and windows) of one participant are not
    independent. Output: array of shape (n_boot, n_variables, n_variables).
    """
    ids, counts, sums, cross = subject_moments(samples, sample_subjects)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(ids), size=(n_boot, len(ids)))
    return np.stack([pearson_from_moments(counts, sums, cross, np.bincount(d, minlength=len(ids)).astype(float))
                     for d in draws])
