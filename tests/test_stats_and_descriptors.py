"""Tests of the variance decomposition, the sign test and the window descriptors."""

import numpy as np
import pytest

from multiview_har.descriptors import window_descriptors
from multiview_har.stats import nested_variance_decomposition, sign_test_p_value


def test_nested_variance_decomposition_on_a_known_example():
    # Two groups (means -1 and +1), two subgroups per group (offsets -0.5 / +0.5), residual +-0.1.
    group = np.repeat([0, 1], 4)
    subgroup = np.tile(np.repeat([0, 1], 2), 2)
    values = np.where(group == 0, -1.0, 1.0) + np.where(subgroup == 0, -0.5, 0.5) + np.tile([-0.1, 0.1], 4)
    shares = nested_variance_decomposition(values, [group, subgroup])
    total = 1.0 + 0.25 + 0.01
    assert shares["level_1"] == pytest.approx(1.0 / total)
    assert shares["level_2"] == pytest.approx(0.25 / total)
    assert shares["residual"] == pytest.approx(0.01 / total)
    assert sum(shares.values()) == pytest.approx(1.0)


def test_sign_test_known_values():
    assert sign_test_p_value(21, 21) == pytest.approx(2 / 2 ** 21)
    assert sign_test_p_value(0, 21) == pytest.approx(2 / 2 ** 21)
    assert sign_test_p_value(12, 21) == pytest.approx(0.6636, abs=1e-4)
    assert sign_test_p_value(10, 20) == 1.0


def test_window_descriptors_names_shape_and_band_order():
    t = np.arange(128) / 50
    windows = np.stack([
        np.column_stack([np.full(128, 1.0), np.sin(2 * np.pi * 1.0 * t)]),  # flat / slow sine (1 Hz)
        np.column_stack([np.full(128, 1.0), np.sin(2 * np.pi * 6.0 * t)]),  # flat / fast sine (6 Hz)
    ])
    d = window_descriptors(windows, 50.0, ("u", "v"))
    assert d.shape == (2, 8)
    assert list(d.columns[:4]) == ["u_mean", "u_std", "u_log_power_low", "u_log_power_high"]
    assert d.loc[0, "u_std"] == 0 and d.loc[0, "u_mean"] == 1
    assert d.loc[0, "v_log_power_low"] > d.loc[0, "v_log_power_high"]
    assert d.loc[1, "v_log_power_high"] > d.loc[1, "v_log_power_low"]
