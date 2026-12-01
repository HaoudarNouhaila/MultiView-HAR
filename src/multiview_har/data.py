"""Loading of the UCI HAR dataset (Inertial Signals).

Scope of Phase 1: read the files faithfully.
- signal values are kept as float64, exactly as parsed from the text files;
- activity labels keep their official ids 1..6;
- subject ids keep their official values 1..30.
Conversion to float32, label encoding (0..5), normalisation and the validation split belong to Phase 3.

Tensor convention ("channels last"): a view has shape (n_windows, n_timesteps, n_channels),
and X[i, t, c] is the value of channel c at time step t of window i.
"""

from pathlib import Path

import numpy as np

# --- Dataset constants (verified on the downloaded files in Phase 1.1) -------------------------

DATASET_DIRNAME = "UCI HAR Dataset"
SPLITS = ("train", "test")
WINDOW_LENGTH = 128  # time steps per window (2.56 s at 50 Hz)
SAMPLING_RATE_HZ = 50  # documented in the dataset README (not verifiable from the files alone)

# Official activity ids, as in activity_labels.txt.
ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

# The two views of the main experiments.
# The order of the signals defines the order of the channels in the last axis: 0 = x, 1 = y, 2 = z.
VIEWS = {
    "acc": ("total_acc_x", "total_acc_y", "total_acc_z"),  # accelerometer, unit: g
    "gyro": ("body_gyro_x", "body_gyro_y", "body_gyro_z"),  # gyroscope, unit: rad/s
}
BODY_ACC_SIGNALS = ("body_acc_x", "body_acc_y", "body_acc_z")  # complementary experiment only

# Default location of the extracted dataset, valid for the editable install of this project
# (src/multiview_har/data.py -> parents[2] is the project root), locally and on Colab.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / DATASET_DIRNAME


# --- Paths ------------------------------------------------------------------------------------


def _check_split(split: str) -> None:
    """Fail early on a typo such as 'Train' or 'val' (the official dataset only has train and test)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def signal_file_path(root: Path, split: str, signal: str) -> Path:
    """Path of one Inertial Signals file.

    Example: signal_file_path(root, "train", "total_acc_x")
             -> <root>/train/Inertial Signals/total_acc_x_train.txt
    """
    _check_split(split)
    return Path(root) / split / "Inertial Signals" / f"{signal}_{split}.txt"


# --- Loading ----------------------------------------------------------------------------------


def load_signal_file(path: Path) -> np.ndarray:
    """Load one signal file: one row per window, one column per time step.

    Input : a text file with n_windows lines of WINDOW_LENGTH numbers separated by spaces.
    Output: array of shape (n_windows, WINDOW_LENGTH), dtype float64.
    """
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != WINDOW_LENGTH:
        raise ValueError(f"{path}: expected shape (n_windows, {WINDOW_LENGTH}), got {values.shape}")
    return values


def load_view(root: Path, split: str, signals: tuple[str, ...]) -> np.ndarray:
    """Load several signals of one split and stack them as channels.

    Input : the names of C signals (for example the 3 axes of one sensor).
    Each file gives an array of shape (n_windows, WINDOW_LENGTH).
    Output: array of shape (n_windows, WINDOW_LENGTH, C), dtype float64,
            where channel c comes from signals[c].
    """
    arrays = [load_signal_file(signal_file_path(root, split, signal)) for signal in signals]

    shapes = {array.shape for array in arrays}
    if len(shapes) != 1:
        raise ValueError(f"signals {signals} of split {split!r} have different shapes: {shapes}")

    # Each array is (N, T); stacking along a NEW last axis gives (N, T, C).
    return np.stack(arrays, axis=-1)


def load_labels(root: Path, split: str) -> np.ndarray:
    """Activity label of each window: shape (n_windows,), dtype int64, official ids 1..6."""
    _check_split(split)
    labels = np.loadtxt(Path(root) / split / f"y_{split}.txt", dtype=np.int64)
    unexpected = set(np.unique(labels)) - set(ACTIVITY_LABELS)
    if labels.ndim != 1 or unexpected:
        raise ValueError(f"y_{split}.txt: expected a 1D array of ids in 1..6, "
                         f"got shape {labels.shape} and unexpected ids {sorted(unexpected)}")
    return labels


def load_subjects(root: Path, split: str) -> np.ndarray:
    """Subject id of each window: shape (n_windows,), dtype int64, official ids 1..30."""
    _check_split(split)
    subjects = np.loadtxt(Path(root) / split / f"subject_{split}.txt", dtype=np.int64)
    if subjects.ndim != 1 or subjects.min() < 1 or subjects.max() > 30:
        raise ValueError(f"subject_{split}.txt: expected a 1D array of ids in 1..30, "
                         f"got shape {subjects.shape}, range [{subjects.min()}, {subjects.max()}]")
    return subjects


def load_split(root: Path, split: str) -> dict[str, np.ndarray]:
    """Load everything needed for one official split, aligned on the first axis (row i = window i).

    Output: {"acc":      (N, 128, 3) float64,
             "gyro":     (N, 128, 3) float64,
             "labels":   (N,)        int64, ids 1..6,
             "subjects": (N,)        int64, ids 1..30}
    """
    data = {name: load_view(root, split, signals) for name, signals in VIEWS.items()}
    data["labels"] = load_labels(root, split)
    data["subjects"] = load_subjects(root, split)

    n_windows = {name: array.shape[0] for name, array in data.items()}
    if len(set(n_windows.values())) != 1:
        raise ValueError(f"split {split!r}: arrays are not aligned, number of windows = {n_windows}")
    return data
