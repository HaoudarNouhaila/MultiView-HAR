"""Tests of the dependence measures (src/multiview_har/dependence.py)."""

import numpy as np
import pytest

from multiview_har.dependence import (
    canonical_correlations,
    gaussian_mutual_information,
    mutual_information_matrix,
    pearson_from_moments,
    pearson_matrix,
    spearman_matrix,
    subject_bootstrap_pearson,
    subject_moments,
    window_covariance_decomposition,
)


def test_pearson_and_spearman_on_linear_and_monotone_relations():
    x = np.linspace(0, 5, 200)
    samples = np.column_stack([x, -2 * x + 1, np.exp(x)])
    pearson, spearman = pearson_matrix(samples), spearman_matrix(samples)
    assert pearson[0, 1] == pytest.approx(-1.0)
    assert spearman[0, 2] == pytest.approx(1.0)  # monotone: perfect rank correlation
    assert pearson[0, 2] < 0.9                   # but not linear


def test_total_covariance_is_within_plus_between():
    windows = np.random.default_rng(0).normal(size=(30, 16, 3)) + np.random.default_rng(1).normal(size=(30, 1, 3))
    parts = window_covariance_decomposition(windows)
    assert np.allclose(parts["total"], parts["within"] + parts["between"])


def test_mutual_information_of_independent_and_gaussian_variables():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 2))
    correlated = np.column_stack([z[:, 0], 0.8 * z[:, 0] + 0.6 * z[:, 1]])  # rho = 0.8
    samples = np.column_stack([correlated, rng.normal(size=4000)])
    mi = mutual_information_matrix(samples, seed=0)
    assert mi[0, 1] == pytest.approx(gaussian_mutual_information(0.8), abs=0.05)  # 0.511 nats
    assert mi[0, 2] < 0.05
    assert np.isnan(mi[0, 0])


def test_canonical_correlations():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 3))
    y = x @ rng.normal(size=(3, 3))  # invertible linear transform of x
    assert np.allclose(canonical_correlations(x, y), 1.0)
    assert canonical_correlations(x, rng.normal(size=(1000, 3)))[0] < 0.15


def test_bootstrap_moments_reproduce_the_pooled_pearson_matrix():
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(600, 3))
    samples[:, 1] += samples[:, 0]
    subjects = np.repeat(np.arange(6), 100)
    _, counts, sums, cross = subject_moments(samples, subjects)
    assert np.allclose(pearson_from_moments(counts, sums, cross, np.ones(6)), pearson_matrix(samples))
    boot = subject_bootstrap_pearson(samples, subjects, n_boot=50, seed=0)
    assert boot.shape == (50, 3, 3)
    assert np.allclose(boot[:, np.arange(3), np.arange(3)], 1.0)
