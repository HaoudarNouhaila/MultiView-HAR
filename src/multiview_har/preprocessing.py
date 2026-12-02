"""Preprocessing of the inertial signals (Phase 3).

Decisions (docs/protocol.md, section 4):
- per-variable standardisation z = (x - mu_c) / sigma_c, where mu_c and sigma_c are the mean and the population
  standard deviation of variable c over all time samples of the windows of the 16 training participants only;
  the same parameters are applied unchanged to the validation and test sets;
- no per-window centring (it would erase the orientation, i.e. posture, information carried by total_acc);
- float32 storage; activity labels encoded 0..5 (official id - 1); participant ids kept for grouped analyses;
- channels-last layout (n_windows, 128, n_channels), as loaded in Phase 1.

The raw files are only read. Processed arrays are written to data/processed/ (not versioned); the
standardisation parameters are written to configs/standardization.json (versioned).

Command (from the project root): python -m multiview_har.preprocessing
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from multiview_har.data import (
    ACTIVITY_LABELS,
    BODY_ACC_SIGNALS,
    DEFAULT_DATASET_ROOT,
    PROJECT_ROOT,
    VIEWS,
    load_split,
    load_view,
)
from multiview_har.splits import VALIDATION_SUBJECTS, split_masks

# Views stored in the processed dataset; body_acc is kept for the complementary experiment of the protocol.
CHANNELS = {"acc": VIEWS["acc"], "gyro": VIEWS["gyro"], "body_acc": BODY_ACC_SIGNALS}
SPLIT_NAMES = ("train", "validation", "test")
CLASS_NAMES = tuple(ACTIVITY_LABELS[k] for k in sorted(ACTIVITY_LABELS))  # index = encoded label
PARAMETERS_PATH = PROJECT_ROOT / "configs" / "standardization.json"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "uci_har_standardized.npz"


@dataclass(frozen=True)
class Standardizer:
    """Affine, invertible transform z = (x - mean) / std applied channel by channel (last axis)."""

    names: tuple[str, ...]
    mean: np.ndarray  # (n_channels,), float64
    std: np.ndarray   # (n_channels,), float64

    def transform(self, windows: np.ndarray) -> np.ndarray:
        """Standardise in float64, then store in float32."""
        return ((np.asarray(windows, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, standardized: np.ndarray) -> np.ndarray:
        return np.asarray(standardized, dtype=np.float64) * self.std + self.mean

    def to_dict(self) -> dict:
        return {"channels": list(self.names), "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, values: dict) -> "Standardizer":
        return cls(tuple(values["channels"]), np.array(values["mean"], dtype=np.float64),
                   np.array(values["std"], dtype=np.float64))


def fit_standardizer(windows: np.ndarray, names: tuple[str, ...]) -> Standardizer:
    """Mean and population standard deviation of each channel over all time samples of all windows.

    Every window has the same weight, as in the training of a model on windows.
    Input: (n_windows, n_timesteps, n_channels) of the training participants only.
    """
    samples = np.asarray(windows, dtype=np.float64).reshape(-1, windows.shape[-1])
    std = samples.std(axis=0)
    if np.any(std == 0):
        raise ValueError("a channel is constant: standardisation is undefined")
    return Standardizer(tuple(names), samples.mean(axis=0), std)


def encode_labels(labels: np.ndarray) -> np.ndarray:
    """Official activity ids 1..6 -> class indices 0..5 (int64, as expected by a cross-entropy loss)."""
    labels = np.asarray(labels, dtype=np.int64)
    if labels.min() < min(ACTIVITY_LABELS) or labels.max() > max(ACTIVITY_LABELS):
        raise ValueError("activity ids must be in 1..6")
    return labels - min(ACTIVITY_LABELS)


def decode_labels(codes: np.ndarray) -> np.ndarray:
    """Class indices 0..5 -> official activity ids 1..6."""
    return np.asarray(codes, dtype=np.int64) + min(ACTIVITY_LABELS)


def build_processed_dataset(root: Path = DEFAULT_DATASET_ROOT, validation_subjects=VALIDATION_SUBJECTS
                            ) -> tuple[dict[str, np.ndarray], dict[str, Standardizer]]:
    """Load the raw files, fit the standardisation on the training participants and transform every split.

    Output arrays, for split in (train, validation, test):
        {split}_acc, {split}_gyro, {split}_body_acc : (n_windows, 128, 3) float32
        {split}_labels : (n_windows,) int64, 0..5 ;  {split}_subjects : (n_windows,) int64
    """
    official = {split: load_split(root, split) for split in ("train", "test")}
    for split in official:
        official[split]["body_acc"] = load_view(root, split, BODY_ACC_SIGNALS)
    training, validation = split_masks(official["train"]["subjects"], validation_subjects)
    sources = {
        "train": (official["train"], training),
        "validation": (official["train"], validation),
        "test": (official["test"], np.ones(len(official["test"]["labels"]), dtype=bool)),
    }
    # Parameters are estimated on the training participants only.
    standardizers = {view: fit_standardizer(official["train"][view][training], names) for view, names in CHANNELS.items()}

    dataset = {}
    for split, (data, mask) in sources.items():
        for view in CHANNELS:
            dataset[f"{split}_{view}"] = standardizers[view].transform(data[view][mask])
        dataset[f"{split}_labels"] = encode_labels(data["labels"][mask])
        dataset[f"{split}_subjects"] = data["subjects"][mask].astype(np.int64)
    return dataset, standardizers


def save_parameters(standardizers: dict[str, Standardizer], path: Path = PARAMETERS_PATH,
                    validation_subjects=VALIDATION_SUBJECTS) -> None:
    """Write the standardisation parameters and the conventions needed to reproduce the processed data."""
    content = {
        "description": "Per-variable standardisation z = (x - mean) / std; mean and population std computed on all "
                       "time samples of the windows of the training participants only (Phase 3).",
        "validation_subjects": list(validation_subjects),
        "class_names": list(CLASS_NAMES),
        "label_encoding": "class index = official activity id - 1",
        "layout": "(n_windows, n_timesteps, n_channels), float32",
        "views": {view: standardizer.to_dict() for view, standardizer in standardizers.items()},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def load_parameters(path: Path = PARAMETERS_PATH) -> dict[str, Standardizer]:
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    return {view: Standardizer.from_dict(values) for view, values in content["views"].items()}


def array_digest(array: np.ndarray) -> str:
    """SHA-256 of the dtype, shape and bytes of an array (independent of the file format)."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(f"{array.dtype.str}{array.shape}".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def save_processed(dataset: dict[str, np.ndarray], path: Path = PROCESSED_PATH) -> dict[str, dict]:
    """Save the arrays (uncompressed .npz) and return a manifest {name: {shape, dtype, sha256}}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **dataset)
    return {name: {"shape": list(array.shape), "dtype": str(array.dtype), "sha256": array_digest(array)}
            for name, array in dataset.items()}


def load_processed(path: Path = PROCESSED_PATH) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


def six_variables(dataset: dict[str, np.ndarray], split: str) -> np.ndarray:
    """Concatenate acc and gyro along the channel axis: (n_windows, 128, 6), order a_x a_y a_z g_x g_y g_z."""
    return np.concatenate([dataset[f"{split}_acc"], dataset[f"{split}_gyro"]], axis=-1)


def main() -> None:
    dataset, standardizers = build_processed_dataset()
    save_parameters(standardizers)
    manifest = save_processed(dataset)
    for name, info in manifest.items():
        print(f"{name:<20} {str(tuple(info['shape'])):<16} {info['dtype']:<8} {info['sha256'][:12]}")
    print(f"parameters: {PARAMETERS_PATH.relative_to(PROJECT_ROOT)} | arrays: {PROCESSED_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
