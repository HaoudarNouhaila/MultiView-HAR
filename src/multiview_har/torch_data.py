"""PyTorch datasets and data loaders built from the processed arrays of Phase 3.

Every sample is a tuple (views, label, subject):
- views  : tuple of 1 or 2 float32 tensors, one per input view of the experiment;
- label  : int64 class index 0..5;
- subject: int64 participant id (kept for analyses by participant).

Two layouts are available for each view:
- "time_major"    : (T, C) = (128, n_channels), for LSTM layers with batch_first=True;
- "channel_major" : (C, T) = (n_channels, 128), for torch.nn.Conv1d.
A batch therefore contains views of shape (B, 128, C) or (B, C, 128).

Leakage safeguards: the processed arrays are checked against the SHA-256 manifest of Phase 3, participants of
the three sets must be disjoint, and the test loader is only built on explicit request (final evaluation).
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from multiview_har.data import PROJECT_ROOT
from multiview_har.partitions import PARTITIONS, partition_views
from multiview_har.preprocessing import PROCESSED_PATH, array_digest, load_processed, six_variables
from multiview_har.reproducibility import make_generator, seed_worker

MANIFEST_PATH = PROJECT_ROOT / "results" / "tables" / "phase3" / "processed_arrays.csv"
LAYOUTS = ("time_major", "channel_major")
SPLITS = ("train", "validation", "test")

# Input of each experiment of the protocol (section 6).
INPUTS = {
    "acc": "accelerometer view, 3 channels (E01, E03, mono-view models of E09)",
    "gyro": "gyroscope view, 3 channels (E02, E04, mono-view models of E10)",
    "early_fusion": "6 variables concatenated on the channel axis (E05, E06)",
    "two_views": "accelerometer view and gyroscope view (E07, E08)",
    "body_acc": "body acceleration view, 3 channels (complementary experiment)",
    **{pid: f"two views of partition {pid} (Variable Grouping Study)" for pid in PARTITIONS},
}


def load_verified_arrays(path: Path = PROCESSED_PATH, manifest_path: Path = MANIFEST_PATH) -> dict[str, np.ndarray]:
    """Load the processed arrays and check every array against the SHA-256 manifest of Phase 3."""
    arrays = load_processed(path)
    with open(manifest_path, encoding="utf-8", newline="") as file:
        expected = {row["array"]: row["sha256"] for row in csv.DictReader(file)}
    if set(expected) != set(arrays):
        raise ValueError(f"arrays {sorted(arrays)} do not match the manifest {sorted(expected)}")
    mismatched = [name for name, array in arrays.items() if array_digest(array) != expected[name]]
    if mismatched:
        raise ValueError(f"SHA-256 mismatch for {mismatched}: regenerate the processed data (Phase 3)")
    return arrays


def check_disjoint_subjects(arrays: dict[str, np.ndarray]) -> None:
    """Raise if a participant appears in two of the train, validation and test sets."""
    present = [s for s in SPLITS if f"{s}_subjects" in arrays]
    subjects = {s: set(np.unique(arrays[f"{s}_subjects"]).tolist()) for s in present}
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            if subjects[a] & subjects[b]:
                raise ValueError(f"participants shared between {a} and {b}: {sorted(subjects[a] & subjects[b])}")


def select_inputs(arrays: dict[str, np.ndarray], split: str, input_name: str) -> tuple[np.ndarray, ...]:
    """Views of one experiment for one set, each of shape (N, 128, C)."""
    if input_name in ("acc", "gyro", "body_acc"):
        return (arrays[f"{split}_{input_name}"],)
    if input_name == "early_fusion":
        return (six_variables(arrays, split),)
    if input_name == "two_views":
        return arrays[f"{split}_acc"], arrays[f"{split}_gyro"]
    if input_name in PARTITIONS:
        return partition_views(six_variables(arrays, split), input_name)
    raise ValueError(f"unknown input {input_name!r}; expected one of {list(INPUTS)}")


class WindowDataset(Dataset):
    """Aligned views, labels and participants of one set."""

    def __init__(self, views: tuple[np.ndarray, ...], labels: np.ndarray, subjects: np.ndarray,
                 layout: str = "time_major"):
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        n = len(labels)
        if len(subjects) != n or any(v.ndim != 3 or len(v) != n for v in views):
            raise ValueError("views, labels and subjects must be aligned on the first axis")
        order = (0, 1, 2) if layout == "time_major" else (0, 2, 1)
        self.views = tuple(torch.from_numpy(np.ascontiguousarray(np.transpose(v, order), dtype=np.float32)) for v in views)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.subjects = torch.as_tensor(subjects, dtype=torch.long)
        self.layout = layout

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return tuple(view[index] for view in self.views), self.labels[index], self.subjects[index]

    @property
    def sample_shapes(self) -> list[tuple[int, ...]]:
        """Shape of one sample of each view, e.g. [(128, 3)] or [(3, 128), (3, 128)]."""
        return [tuple(view.shape[1:]) for view in self.views]


def build_dataset(arrays: dict[str, np.ndarray], split: str, input_name: str, layout: str) -> WindowDataset:
    return WindowDataset(select_inputs(arrays, split, input_name), arrays[f"{split}_labels"],
                         arrays[f"{split}_subjects"], layout)


def make_loaders(arrays: dict[str, np.ndarray], input_name: str, layout: str, batch_size: int, seed: int,
                 include_test: bool = False, num_workers: int = 0) -> dict[str, DataLoader]:
    """Training loader (shuffled with a generator seeded by `seed`), validation loader, and test loader only if
    `include_test` is True (final evaluation, protocol section 4)."""
    check_disjoint_subjects(arrays)
    common = {"batch_size": batch_size, "num_workers": num_workers, "worker_init_fn": seed_worker}
    loaders = {
        "train": DataLoader(build_dataset(arrays, "train", input_name, layout), shuffle=True,
                            generator=make_generator(seed), **common),
        "validation": DataLoader(build_dataset(arrays, "validation", input_name, layout), shuffle=False, **common),
    }
    if include_test:
        loaders["test"] = DataLoader(build_dataset(arrays, "test", input_name, layout), shuffle=False, **common)
    return loaders
