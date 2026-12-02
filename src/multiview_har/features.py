"""Statistical features of each window for the baseline B01 (Phase 5; protocol, section 6).

82 features per window, computed in physical units (g, rad/s) from the windows of the six variables:
- per variable (6 x 12 = 72): mean, std, min, max, median, IQR, skewness, excess kurtosis, log10 power in
  [0.3, 3) Hz and in [3, 20) Hz (Hann periodogram), dominant frequency in [0.3, 20) Hz, mean absolute
  difference between consecutive samples;
- within-window Pearson correlation between the axes of each sensor (6);
- mean and std of the norm of the acceleration and of the angular velocity (4).
Every feature depends on one window only: no statistic is shared between windows, sets or participants.
"""

import numpy as np
import pandas as pd

from multiview_har.partitions import VARIABLES
from multiview_har.preprocessing import load_parameters, six_variables
from multiview_har.spectral import band_power, periodogram

FS = 50.0
EPSILON = 1e-12  # avoids log10(0) and divisions by zero for perfectly flat signals
SENSOR_AXES = {"a": (0, 1, 2), "g": (3, 4, 5)}


def physical_windows(arrays: dict[str, np.ndarray], split: str) -> np.ndarray:
    """Six variables of one set back in physical units (inverse of the Phase 3 standardisation), float64."""
    parameters = load_parameters()
    acc = parameters["acc"].inverse_transform(arrays[f"{split}_acc"])
    gyro = parameters["gyro"].inverse_transform(arrays[f"{split}_gyro"])
    return np.concatenate([acc, gyro], axis=-1)


def _skewness_and_kurtosis(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = x - x.mean(axis=1, keepdims=True)
    std = centered.std(axis=1)
    safe = np.where(std > EPSILON, std, 1.0)
    z = centered / safe[:, None, :]
    skewness = np.where(std > EPSILON, (z ** 3).mean(axis=1), 0.0)
    kurtosis = np.where(std > EPSILON, (z ** 4).mean(axis=1) - 3.0, 0.0)
    return skewness, kurtosis


def _within_window_correlation(x: np.ndarray, i: int, j: int) -> np.ndarray:
    a = x[:, :, i] - x[:, :, i].mean(axis=1, keepdims=True)
    b = x[:, :, j] - x[:, :, j].mean(axis=1, keepdims=True)
    denominator = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return np.where(denominator > EPSILON, (a * b).sum(axis=1) / np.where(denominator > EPSILON, denominator, 1.0), 0.0)


def window_features(windows: np.ndarray) -> pd.DataFrame:
    """Features of windows of the six variables (n_windows, n_timesteps, 6), in physical units -> (n_windows, 82)."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != len(VARIABLES):
        raise ValueError(f"expected windows of shape (n, T, 6), got {x.shape}")
    columns = {}
    q25, median, q75 = np.quantile(x, [0.25, 0.5, 0.75], axis=1)
    skewness, kurtosis = _skewness_and_kurtosis(x)
    freqs, psd = periodogram(np.moveaxis(x, 1, 2), FS)               # psd: (n, 6, n_freqs)
    in_band = (freqs >= 0.3) & (freqs < 20.0)
    dominant = freqs[in_band][np.argmax(psd[:, :, in_band], axis=2)]  # (n, 6)
    statistics = {
        "mean": x.mean(axis=1), "std": x.std(axis=1), "min": x.min(axis=1), "max": x.max(axis=1),
        "median": median, "iqr": q75 - q25, "skewness": skewness, "kurtosis": kurtosis,
        "log_power_0.3_3hz": np.log10(band_power(freqs, psd, 0.3, 3.0) + EPSILON),
        "log_power_3_20hz": np.log10(band_power(freqs, psd, 3.0, 20.0) + EPSILON),
        "dominant_frequency": dominant,
        "mean_abs_diff": np.abs(np.diff(x, axis=1)).mean(axis=1),
    }
    for c, variable in enumerate(VARIABLES):
        for name, values in statistics.items():
            columns[f"{variable}_{name}"] = values[:, c]
    for sensor, axes in SENSOR_AXES.items():
        for i, j in ((0, 1), (0, 2), (1, 2)):
            columns[f"{sensor}_corr_{'xyz'[i]}{'xyz'[j]}"] = _within_window_correlation(x, axes[i], axes[j])
    for sensor, axes in SENSOR_AXES.items():
        norm = np.linalg.norm(x[:, :, list(axes)], axis=2)
        columns[f"{sensor}_norm_mean"] = norm.mean(axis=1)
        columns[f"{sensor}_norm_std"] = norm.std(axis=1)
    return pd.DataFrame(columns)


def feature_groups(columns) -> dict[str, list[str]]:
    """Features of each sensor: 'acc' (41 features of a_x, a_y, a_z) and 'gyro' (41 features of g_x, g_y, g_z)."""
    return {"acc": [c for c in columns if c.startswith("a_")], "gyro": [c for c in columns if c.startswith("g_")]}


def split_features(arrays: dict[str, np.ndarray], split: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Features, labels (0..5) and participants of one set."""
    return window_features(physical_windows(arrays, split)), arrays[f"{split}_labels"], arrays[f"{split}_subjects"]


__all__ = ["window_features", "feature_groups", "split_features", "physical_windows", "six_variables"]
