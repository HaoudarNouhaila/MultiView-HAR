"""Tests of the overlap chains and continuous segments (src/multiview_har/windows.py)."""

import numpy as np
import pytest

from multiview_har.data import DEFAULT_DATASET_ROOT, is_dataset_complete, load_split
from multiview_har.windows import chain_ids, continuous_segments, overlap_links, unique_samples

requires_dataset = pytest.mark.skipif(not is_dataset_complete(DEFAULT_DATASET_ROOT), reason="dataset not downloaded")


def sliding_windows(signal, length, stride):
    """Cut a (T, C) signal into windows of `length` samples every `stride` samples."""
    starts = range(0, len(signal) - length + 1, stride)
    return np.stack([signal[s:s + length] for s in starts])


def test_one_continuous_signal_gives_one_chain_and_is_rebuilt_exactly():
    signal = np.random.default_rng(0).normal(size=(40, 2))
    windows = sliding_windows(signal, length=8, stride=4)  # 9 windows
    assert overlap_links(windows).all()
    assert np.array_equal(chain_ids(windows), np.zeros(9))
    (segment,) = continuous_segments(windows, chain_ids(windows))
    assert np.array_equal(segment, signal)


def test_two_recordings_give_two_chains():
    rng = np.random.default_rng(1)
    first = sliding_windows(rng.normal(size=(24, 3)), 8, 4)   # 5 windows
    second = sliding_windows(rng.normal(size=(16, 3)), 8, 4)  # 3 windows
    windows = np.concatenate([first, second])
    chains = chain_ids(windows)
    assert np.array_equal(chains, [0, 0, 0, 0, 0, 1, 1, 1])
    assert [len(s) for s in continuous_segments(windows, chains)] == [24, 16]
    assert unique_samples(windows, chains).shape == (40, 3)


@requires_dataset
def test_training_set_chains_match_the_phase_1_count():
    data = load_split(DEFAULT_DATASET_ROOT, "train")
    windows = np.concatenate([data["acc"], data["gyro"]], axis=-1)
    chains = chain_ids(windows)
    assert chains.max() + 1 == 600
    assert len(unique_samples(windows, chains)) == 508_928
