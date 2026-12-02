"""Tests of the B01 features (src/multiview_har/features.py) and baselines (src/multiview_har/baselines.py)."""

import numpy as np
import pandas as pd
import pytest

from multiview_har.baselines import (FitResult, fit_and_evaluate, grouped_permutation_importance, make_model,
                                     model_size, select)
from multiview_har.data import DEFAULT_DATASET_ROOT, load_split
from multiview_har.features import feature_groups, physical_windows, window_features
from multiview_har.preprocessing import PROCESSED_PATH, load_processed

T = 128
t = np.arange(T) / 50.0


def windows_from(channels):
    return np.stack([np.column_stack(channels)])


def test_82_named_features_split_into_two_sensor_groups():
    features = window_features(np.random.default_rng(0).normal(size=(4, T, 6)))
    assert features.shape == (4, 82) and features.columns.is_unique
    groups = feature_groups(features.columns)
    assert len(groups["acc"]) == len(groups["gyro"]) == 41
    assert set(groups["acc"]) | set(groups["gyro"]) == set(features.columns)


def test_features_of_known_signals():
    sine = 2.0 * np.sin(2 * np.pi * 50 / 128 * 5 * t)  # 1.953 Hz, exactly on a frequency bin
    flat = np.full(T, 0.5)
    windows = windows_from([sine, -sine, flat, sine, sine, flat])
    f = window_features(windows).iloc[0]
    assert f["a_x_mean"] == pytest.approx(0, abs=1e-12) and f["a_x_std"] == pytest.approx(2 / np.sqrt(2))
    assert f["a_x_dominant_frequency"] == pytest.approx(50 / 128 * 5)
    assert f["a_corr_xy"] == pytest.approx(-1.0) and f["g_corr_xy"] == pytest.approx(1.0)
    assert f["a_z_std"] == 0 and f["a_z_skewness"] == 0 and f["a_corr_xz"] == 0  # flat signal handled
    assert f["a_x_mean_abs_diff"] == pytest.approx(np.abs(np.diff(sine)).mean())
    assert f["a_norm_mean"] == pytest.approx(np.sqrt(2 * sine ** 2 + 0.25).mean())


def test_features_of_a_window_do_not_depend_on_other_windows():
    windows = np.random.default_rng(1).normal(size=(10, T, 6))
    assert window_features(windows).iloc[3:5].reset_index(drop=True).equals(window_features(windows[3:5]))


@pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="processed data not generated")
def test_physical_windows_recover_the_raw_signals():
    arrays = load_processed()
    raw = load_split(DEFAULT_DATASET_ROOT, "train")
    rows = np.flatnonzero(~np.isin(raw["subjects"], np.unique(arrays["validation_subjects"])))[:50]
    physical = physical_windows(arrays, "train")[:50]
    assert np.allclose(physical[:, :, :3], raw["acc"][rows], atol=1e-6)
    assert np.allclose(physical[:, :, 3:], raw["gyro"][rows], atol=1e-6)


def synthetic_features(n=300, seed=0):
    """Two groups of features: 'a_*' informative about the label, 'g_*' pure noise."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 6
    informative = rng.normal(size=(n, 3)) + y[:, None]
    noise = rng.normal(size=(n, 3))
    X = pd.DataFrame(np.column_stack([informative, noise]), columns=["a_1", "a_2", "a_3", "g_1", "g_2", "g_3"])
    return X, y, np.repeat(np.arange(n // 30), 30)


def test_both_families_fit_and_report_metrics_and_sizes():
    X, y, subjects = synthetic_features()
    for family, params, seed in [("logistic_regression", {"C": 1.0}, None),
                                 ("random_forest", {"max_features": "sqrt", "min_samples_leaf": 5}, 0)]:
        result = fit_and_evaluate(family, params, seed, X[:200], y[:200], X[200:], y[200:], subjects[200:])
        assert result.metrics["macro_f1"] > 0.5 and result.probabilities.shape == (100, 6)
        assert result.fit_seconds > 0 and result.predict_seconds_per_window > 0
    assert model_size(make_model("logistic_regression", {"C": 1.0}).fit(X, y)) == 6 * 6 + 6
    with pytest.raises(ValueError):
        make_model("svm", {})


def test_selection_uses_the_mean_over_seeds_and_the_first_configuration_on_ties():
    def result(family, params, seed, f1):
        return FitResult(family, params, seed, {"macro_f1": f1, "accuracy": f1}, {}, np.zeros((1, 6)), 1.0, 1e-6, 1, None)
    results = [result("logistic_regression", {"C": 0.1}, None, 0.80), result("logistic_regression", {"C": 1.0}, None, 0.80),
               result("random_forest", {"leaf": 1}, 0, 0.90), result("random_forest", {"leaf": 1}, 1, 0.70),
               result("random_forest", {"leaf": 5}, 0, 0.82), result("random_forest", {"leaf": 5}, 1, 0.84)]
    selection = select(results)
    assert selection["best_per_family"]["logistic_regression"]["configuration"] == str({"C": 0.1})
    assert selection["best_per_family"]["random_forest"]["configuration"] == str({"leaf": 5})  # mean 0.83 > 0.80
    assert selection["b01_family"] == "random_forest"


def test_grouped_permutation_importance_identifies_the_informative_group():
    X, y, _ = synthetic_features()
    model = make_model("logistic_regression", {"C": 1.0}).fit(X[:200], y[:200])
    importance = grouped_permutation_importance(model, X[200:].reset_index(drop=True), y[200:],
                                                {"acc": ["a_1", "a_2", "a_3"], "gyro": ["g_1", "g_2", "g_3"]}, repeats=5)
    drops = importance.set_index("group")["macro_f1_drop_mean"]
    assert drops["acc"] > 0.2 and abs(drops["gyro"]) < 0.1
