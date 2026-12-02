"""Smoke tests of the PyTorch pipeline (Phase 4). NOT experimental models and NOT experimental results.

The tiny models below only check tensor layouts, forward and backward passes, training, checkpointing and
reproducibility on a small subset of the data, for 1 or 2 epochs. The architectures of the experiments are
defined in Phases 6 to 10.

Command (from the project root): python -m multiview_har.smoke [--device cpu|cuda|auto] [--epochs 2]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from multiview_har.preprocessing import SPLIT_NAMES
from multiview_har.torch_data import load_verified_arrays
from multiview_har.training import TrainingConfig, count_parameters, train
from multiview_har.tracking import runs_root

N_CLASSES = 6


class TinyConv1d(nn.Module):
    """Input (B, C, 128) -> logits (B, 6). One convolution, global average pooling, linear layer."""

    def __init__(self, in_channels: int, width: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(in_channels, width, kernel_size=5, padding=2), nn.ReLU(),
                                     nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Linear(width, N_CLASSES)

    def forward(self, x):
        return self.head(self.encoder(x))


class TinyLSTM(nn.Module):
    """Input (B, 128, C) -> logits (B, 6). One LSTM layer (batch_first), last hidden state, linear layer."""

    def __init__(self, in_channels: int, hidden: int = 16):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.head(hidden[-1])


class TinyTwoView(nn.Module):
    """Two inputs (B, 3, 128) -> one convolutional encoder per view -> concatenation -> logits (B, 6)."""

    def __init__(self, width: int = 8):
        super().__init__()
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Conv1d(3, width, kernel_size=5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            for _ in range(2))
        self.head = nn.Linear(2 * width, N_CLASSES)

    def forward(self, view_1, view_2):
        return self.head(torch.cat([self.encoders[0](view_1), self.encoders[1](view_2)], dim=1))


# (smoke id, input, layout, model factory)
SMOKE_CASES = [
    ("SMOKE-CNN", "acc", "channel_major", lambda: TinyConv1d(3)),
    ("SMOKE-LSTM", "gyro", "time_major", lambda: TinyLSTM(3)),
    ("SMOKE-CNN", "early_fusion", "channel_major", lambda: TinyConv1d(6)),
    ("SMOKE-TWO-VIEW", "two_views", "channel_major", lambda: TinyTwoView()),
    ("SMOKE-TWO-VIEW", "P02", "channel_major", lambda: TinyTwoView()),
]


def subsample(arrays: dict[str, np.ndarray], n_train: int, n_validation: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Random subset of the training and validation windows (same rows for all arrays of a set); no test."""
    rng = np.random.default_rng(seed)
    subset = {}
    for split, n in (("train", n_train), ("validation", n_validation)):
        keys = [k for k in arrays if k.startswith(f"{split}_")]
        rows = np.sort(rng.choice(len(arrays[f"{split}_labels"]), size=min(n, len(arrays[f"{split}_labels"])), replace=False))
        subset.update({k: arrays[k][rows] for k in keys})
    return subset


def run_smoke_tests(device: str = "auto", epochs: int = 2, n_train: int = 1024, n_validation: int = 512,
                    root: Path | None = None) -> pd.DataFrame:
    """Train every smoke case on a subset, then repeat the first case to check reproducibility."""
    arrays = subsample(load_verified_arrays(), n_train, n_validation)
    root = Path(root or runs_root()) / "smoke"
    rows = []
    for smoke_id, input_name, layout, factory in SMOKE_CASES:
        config = TrainingConfig(experiment_id=smoke_id, input_name=input_name, layout=layout, seed=0, batch_size=64,
                                max_epochs=epochs, patience=epochs, device=device, notes={"purpose": "smoke test"})
        result = train(factory, config, arrays, save=True, runs_root=root)
        rows.append({"case": f"{smoke_id} / {input_name}", "layout": layout,
                     "input shapes": " + ".join(str(tuple(v.shape)) for v in next(iter(_first_batch(arrays, config)))),
                     "parameters": count_parameters(result.model),
                     "first train loss": result.history["train_loss"].iloc[0],
                     "last train loss": result.history["train_loss"].iloc[-1],
                     "validation macro-F1 (smoke)": result.summary["validation_macro_f1"],
                     "seconds": result.summary["training_seconds"]})
    first = SMOKE_CASES[0]
    config = TrainingConfig(experiment_id=first[0], input_name=first[1], layout=first[2], seed=0, batch_size=64,
                            max_epochs=epochs, patience=epochs, device=device)
    repeat_a = train(first[3], config, arrays, save=False)
    repeat_b = train(first[3], config, arrays, save=False)
    columns = ["train_loss", "validation_loss", "validation_macro_f1"]
    identical = repeat_a.history[columns].equals(repeat_b.history[columns])
    table = pd.DataFrame(rows)
    table.attrs["reproducible"] = identical
    return table


def _first_batch(arrays, config):
    from multiview_har.torch_data import make_loaders
    loader = make_loaders(arrays, config.input_name, config.layout, config.batch_size, config.seed)["train"]
    views, _, _ = next(iter(loader))
    yield views


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke tests of the PyTorch pipeline (not experimental results).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    table = run_smoke_tests(device=args.device, epochs=args.epochs)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(4).to_string(index=False))
    print("two identical runs with the same seed give identical histories:", table.attrs["reproducible"])
    print("splits available:", [s for s in SPLIT_NAMES if s != "test"], "(test not loaded into the loaders)")


if __name__ == "__main__":
    main()
