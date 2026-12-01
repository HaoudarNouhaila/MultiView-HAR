"""Tests of the data loading module (src/multiview_har/data.py).

Two groups of tests:
1. Unit tests on tiny synthetic files written in a temporary folder. They check the logic of the
   code (paths, error handling, stacking order) and run everywhere, even without the dataset.
2. Tests on the real UCI HAR files. They check the facts verified in Phase 1.1 and the alignment
   of the files. They are skipped when the dataset has not been downloaded (fresh clone, Colab).
"""

import numpy as np
import pytest

from multiview_har.data import (
    ACTIVITY_LABELS,
    BODY_ACC_SIGNALS,
    DEFAULT_DATASET_ROOT,
    SPLITS,
    VIEWS,
    WINDOW_LENGTH,
    load_signal_file,
    load_split,
    load_subjects,
    load_view,
    signal_file_path,
)

# --- Facts verified on the downloaded files (Phase 1.1) ---------------------------------------
EXPECTED_N_WINDOWS = {"train": 7352, "test": 2947}
EXPECTED_TEST_SUBJECTS = {2, 4, 9, 10, 12, 13, 18, 20, 24}
EXPECTED_SUBJECTS = {
    "train": set(range(1, 31)) - EXPECTED_TEST_SUBJECTS,
    "test": EXPECTED_TEST_SUBJECTS,
}

requires_dataset = pytest.mark.skipif(
    not DEFAULT_DATASET_ROOT.exists(),
    reason=f"UCI HAR dataset not found in {DEFAULT_DATASET_ROOT}",
)


# =============================================================================================
# 1. Unit tests on synthetic files (no dataset needed)
# =============================================================================================


def write_fake_signal(root, split, signal, values):
    """Write a 2D array in the official layout and number format, and return its path."""
    path = signal_file_path(root, split, signal)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, values, fmt="%.7e")
    return path


def test_invalid_split_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="split must be one of"):
        signal_file_path(tmp_path, "val", "total_acc_x")


def test_wrong_window_length_is_rejected(tmp_path):
    path = write_fake_signal(tmp_path, "train", "total_acc_x", np.zeros((2, WINDOW_LENGTH - 1)))
    with pytest.raises(ValueError, match="expected shape"):
        load_signal_file(path)


def test_files_with_different_numbers_of_windows_are_rejected(tmp_path):
    write_fake_signal(tmp_path, "train", "sig_a", np.zeros((2, WINDOW_LENGTH)))
    write_fake_signal(tmp_path, "train", "sig_b", np.zeros((3, WINDOW_LENGTH)))
    with pytest.raises(ValueError, match="different shapes"):
        load_view(tmp_path, "train", ("sig_a", "sig_b"))


def test_load_view_stacks_signals_on_last_axis(tmp_path):
    # Value of file c, window i, time step t = 1000 * (c + 1) + 200 * i + t.
    # Every value is a distinct integer, so we can read (c, i, t) back from it.
    window = np.arange(2)[:, None]  # shape (2, 1)
    time = np.arange(WINDOW_LENGTH)[None, :]  # shape (1, 128)
    signals = ("sig_a", "sig_b", "sig_c")
    for c, signal in enumerate(signals):
        write_fake_signal(tmp_path, "train", signal, 1000 * (c + 1) + 200 * window + time)  # (2, 128)

    view = load_view(tmp_path, "train", signals)

    assert view.shape == (2, WINDOW_LENGTH, 3)
    assert view[1, 5, 2] == 3000 + 200 + 5  # window 1, time step 5, channel 2 (file sig_c)
    assert view[0, 127, 0] == 1000 + 0 + 127  # window 0, last time step, channel 0 (file sig_a)
    for c in range(3):
        np.testing.assert_array_equal(view[:, :, c], 1000 * (c + 1) + 200 * window + time)


# =============================================================================================
# 2. Tests on the real UCI HAR files (skipped if the dataset is absent)
# =============================================================================================


@pytest.fixture(scope="module", params=SPLITS)
def split(request):
    """Load each official split only once for the whole module: returns (split_name, data)."""
    return request.param, load_split(DEFAULT_DATASET_ROOT, request.param)


@requires_dataset
def test_shapes(split):
    name, data = split
    n = EXPECTED_N_WINDOWS[name]
    assert data["acc"].shape == (n, WINDOW_LENGTH, 3)
    assert data["gyro"].shape == (n, WINDOW_LENGTH, 3)
    assert data["labels"].shape == (n,)
    assert data["subjects"].shape == (n,)


@requires_dataset
def test_dtypes(split):
    _, data = split
    assert data["acc"].dtype == np.float64
    assert data["gyro"].dtype == np.float64
    assert data["labels"].dtype == np.int64
    assert data["subjects"].dtype == np.int64


@requires_dataset
def test_signal_values_are_finite(split):
    _, data = split
    for view in VIEWS:
        assert np.isfinite(data[view]).all(), f"NaN or infinite value in view {view!r}"


@requires_dataset
def test_all_six_activities_are_present(split):
    _, data = split
    assert set(np.unique(data["labels"]).tolist()) == set(ACTIVITY_LABELS)


@requires_dataset
def test_subjects_match_official_split(split):
    name, data = split
    assert set(np.unique(data["subjects"]).tolist()) == EXPECTED_SUBJECTS[name]


@requires_dataset
def test_train_and_test_subjects_are_disjoint():
    train_subjects = set(load_subjects(DEFAULT_DATASET_ROOT, "train").tolist())
    test_subjects = set(load_subjects(DEFAULT_DATASET_ROOT, "test").tolist())
    assert train_subjects.isdisjoint(test_subjects)
    assert train_subjects | test_subjects == set(range(1, 31))


@requires_dataset
@pytest.mark.parametrize("view", list(VIEWS))
def test_channels_follow_signal_order(split, view):
    """Round trip: channel c of a view is exactly the file of signal VIEWS[view][c]."""
    name, data = split
    for c, signal in enumerate(VIEWS[view]):
        from_file = load_signal_file(signal_file_path(DEFAULT_DATASET_ROOT, name, signal))
        np.testing.assert_array_equal(data[view][:, :, c], from_file)


@requires_dataset
def test_gravity_component_is_physically_consistent(split):
    """total_acc - body_acc is the gravity: its norm stays close to 1 g and it varies slowly.

    This would fail if the total_acc and body_acc files were misaligned (rows or axes).
    Thresholds: 1 g +/- 15 % and steps 10 times smaller than those of total_acc
    (observed in Phase 1.2b: norms in [0.894, 1.109] g, step ratio about 0.009).
    """
    name, data = split
    body = load_view(DEFAULT_DATASET_ROOT, name, BODY_ACC_SIGNALS)  # (N, 128, 3)
    gravity = data["acc"] - body  # (N, 128, 3)
    norm = np.linalg.norm(gravity, axis=-1)  # (N, 128)
    assert norm.min() > 0.85 and norm.max() < 1.15

    step_gravity = np.abs(np.diff(gravity, axis=1)).mean()
    step_total = np.abs(np.diff(data["acc"], axis=1)).mean()
    assert step_gravity < 0.1 * step_total
