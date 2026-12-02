"""Overlap structure of the sliding windows and reconstruction of continuous segments.

Two consecutive windows of the same recording share half of their samples (stride = WINDOW_LENGTH / 2):
the second half of window k is the first half of window k + 1. A "chain" is a maximal run of consecutive
rows linked in this way. Its samples form one continuous segment of length (n_windows + 1) * stride.

Uses:
- unique samples (each measurement counted once) for statistics on the time samples;
- long continuous segments for spectral estimates with a finer frequency resolution than one window.
"""

import numpy as np


def overlap_links(windows: np.ndarray) -> np.ndarray:
    """For consecutive rows k and k + 1, True if the second half of k equals the first half of k + 1.

    Input : windows of shape (n_windows, n_timesteps, n_channels) or (n_windows, n_timesteps).
    Output: boolean array of shape (n_windows - 1,).
    """
    half = windows.shape[1] // 2
    equal = windows[:-1, half:] == windows[1:, :half]
    return equal.reshape(len(equal), -1).all(axis=1)


def chain_ids(windows: np.ndarray) -> np.ndarray:
    """Chain index of each window: shape (n_windows,), consecutive integers starting at 0."""
    breaks = ~overlap_links(windows)
    return np.concatenate([[0], np.cumsum(breaks)])


def continuous_segments(windows: np.ndarray, chains: np.ndarray) -> list[np.ndarray]:
    """Rebuild the continuous signal of each chain.

    For a chain of windows k0..k1: segment = window k0, then the second half of windows k0+1..k1.
    Output: list of arrays of shape ((n + 1) * half, ...) where n is the number of windows of the chain.
    """
    half = windows.shape[1] // 2
    segments = []
    for chain in np.unique(chains):
        rows = np.flatnonzero(chains == chain)
        parts = [windows[rows[0]]] + [windows[k, half:] for k in rows[1:]]
        segments.append(np.concatenate(parts, axis=0))
    return segments


def unique_samples(windows: np.ndarray, chains: np.ndarray) -> np.ndarray:
    """All measurements counted once: the continuous segments concatenated along the time axis."""
    return np.concatenate(continuous_segments(windows, chains), axis=0)
