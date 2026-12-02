"""Spectral and temporal descriptors of sampled signals (NumPy only).

Conventions: the time axis is the last axis; fs is the sampling rate in Hz.
Power spectral densities are one-sided, in (unit^2 / Hz), computed after removing the mean of each signal.
"""

import numpy as np


def hann_window(n: int) -> np.ndarray:
    """Periodic Hann window of length n: w[t] = 0.5 - 0.5 cos(2 pi t / n)."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def periodogram(x: np.ndarray, fs: float, window: str = "hann") -> tuple[np.ndarray, np.ndarray]:
    """One-sided power spectral density of each signal along the last axis.

    psd[k] = c * |DFT(w * (x - mean(x)))[k]|^2 / (fs * sum(w^2)), with c = 2 except at 0 Hz and Nyquist.
    With window="boxcar", sum(psd) * df equals the variance of x (Parseval's theorem).
    Returns frequencies of shape (n // 2 + 1,) and psd of shape x.shape[:-1] + (n // 2 + 1,).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    if window == "hann":
        w = hann_window(n)
    elif window == "boxcar":
        w = np.ones(n)
    else:
        raise ValueError(f"window must be 'hann' or 'boxcar', got {window!r}")
    centered = x - x.mean(axis=-1, keepdims=True)
    psd = np.abs(np.fft.rfft(centered * w, axis=-1)) ** 2 / (fs * np.sum(w ** 2))
    psd[..., 1:] *= 2  # fold the negative frequencies onto the positive ones
    if n % 2 == 0:
        psd[..., -1] /= 2  # the Nyquist frequency has no negative counterpart
    return np.fft.rfftfreq(n, d=1 / fs), psd


def welch(x: np.ndarray, fs: float, nperseg: int, noverlap: int | None = None,
          window: str = "hann") -> tuple[np.ndarray, np.ndarray, int]:
    """Welch estimate for a 1D signal: average of the periodograms of overlapping segments.

    Returns frequencies, psd and the number of averaged segments (0 if the signal is shorter than nperseg).
    """
    noverlap = nperseg // 2 if noverlap is None else noverlap
    starts = range(0, len(x) - nperseg + 1, nperseg - noverlap)
    if len(starts) == 0:
        return np.fft.rfftfreq(nperseg, d=1 / fs), np.full(nperseg // 2 + 1, np.nan), 0
    freqs, psd = periodogram(np.stack([x[s:s + nperseg] for s in starts]), fs, window)
    return freqs, psd.mean(axis=0), len(starts)


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> np.ndarray:
    """Power in the band [low, high) Hz: sum of psd * df over the bins of the band."""
    df = freqs[1] - freqs[0]
    mask = (freqs >= low) & (freqs < high)
    return psd[..., mask].sum(axis=-1) * df


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Normalised autocorrelation r(0..max_lag) of a 1D signal (biased estimator, r(0) = 1)."""
    centered = np.asarray(x, dtype=np.float64) - np.mean(x)
    denominator = np.sum(centered ** 2)
    return np.array([np.sum(centered[:len(centered) - lag] * centered[lag:]) / denominator
                     for lag in range(max_lag + 1)])


def dominant_period(x: np.ndarray, fs: float, min_period: float, max_period: float) -> tuple[float, float]:
    """Lag (in s) of the highest autocorrelation within [min_period, max_period] s, and its value."""
    lags = np.arange(int(round(min_period * fs)), int(round(max_period * fs)) + 1)
    r = autocorrelation(x, lags[-1])[lags]
    best = int(np.argmax(r))
    return lags[best] / fs, float(r[best])
