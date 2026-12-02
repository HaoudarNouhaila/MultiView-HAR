"""Interpretable descriptors of each window and each channel (Phase 2.5; reusable for the baseline).

For a window x (128 samples) of one channel:
- mean            : level of the signal (for total_acc: projection of gravity, i.e. orientation);
- std             : variability (movement intensity);
- log_power_low   : log10 of the power in [0.3, 3) Hz (slow body movements, step rhythm);
- log_power_high  : log10 of the power in [3, 20) Hz (faster components: impacts, vibrations).
Band powers come from the Hann periodogram of the window (resolution 50 / 128 = 0.39 Hz).
"""

import numpy as np
import pandas as pd

from multiview_har.spectral import band_power, periodogram

BANDS_HZ = {"log_power_low": (0.3, 3.0), "log_power_high": (3.0, 20.0)}
EPSILON = 1e-12  # avoids log10(0) for perfectly flat signals


def window_descriptors(windows: np.ndarray, fs: float, channel_names: tuple[str, ...]) -> pd.DataFrame:
    """Descriptors of every (window, channel): DataFrame of shape (n_windows, 4 * n_channels).

    Columns are named "<channel>_<descriptor>", e.g. "a_x_mean".
    """
    columns = {}
    freqs, psd = periodogram(np.moveaxis(windows, 1, 2), fs)  # psd: (n_windows, n_channels, n_freqs)
    for c, name in enumerate(channel_names):
        columns[f"{name}_mean"] = windows[:, :, c].mean(axis=1)
        columns[f"{name}_std"] = windows[:, :, c].std(axis=1)
        for descriptor, (low, high) in BANDS_HZ.items():
            columns[f"{name}_{descriptor}"] = np.log10(band_power(freqs, psd[:, c], low, high) + EPSILON)
    return pd.DataFrame(columns)
