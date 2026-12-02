"""Generic training, validation and evaluation (protocol, sections 7 and 8).

Model convention: model(*views) -> logits of shape (B, 6), where views are the tensors of one batch.
Selection (best epoch, early stopping) relies on the validation macro-F1 only; the test set is evaluated only
through `evaluate_split(..., split="test", allow_test=True)`, reserved for the final evaluation (Phase 11).
Hyperparameter values of TrainingConfig are defaults for the pipeline; the experimental values are fixed in
Phase 6 (and Phase 10 for the VGS) and are the same for all compared experiments.
"""

import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from multiview_har.metrics import classification_metrics, per_subject_macro_f1
from multiview_har.reproducibility import configure_determinism, set_seed
from multiview_har.torch_data import build_dataset, make_loaders
from multiview_har.tracking import create_run_directory, environment_info, git_state, write_json


@dataclass
class TrainingConfig:
    experiment_id: str
    input_name: str
    layout: str
    seed: int
    batch_size: int = 64
    max_epochs: int = 50
    patience: int = 10
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip_norm: float | None = None
    deterministic: bool = True
    device: str = "auto"
    notes: dict = field(default_factory=dict)


@dataclass
class TrainingResult:
    model: nn.Module
    history: pd.DataFrame
    best_epoch: int
    validation: dict
    run_dir: Path | None
    summary: dict


def resolve_device(name: str | torch.device = "auto") -> torch.device:
    """'auto' -> CUDA if available, otherwise CPU; any other name or device is returned as a torch.device."""
    if isinstance(name, str) and name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def model_device(model: nn.Module) -> torch.device:
    """Device holding the parameters of the model (CPU for a model without parameters)."""
    parameter = next(model.parameters(), None)
    return parameter.device if parameter is not None else torch.device("cpu")


def place_model(model: nn.Module, device: str | torch.device | None = None) -> torch.device:
    """Device rule of the pipeline for evaluation and inference.

    - device is None: the model stays where it is and the data are sent to the model's device;
    - device is given ('auto', 'cpu', 'cuda', ...): the model is moved there first.
    The model and the data are therefore always on the same device.
    """
    if device is None:
        return model_device(model)
    device = resolve_device(device)
    model.to(device)
    return device


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (cost measure, protocol section 8)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if config.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    raise ValueError(f"optimizer must be 'adam' or 'adamw', got {config.optimizer!r}")


def _to_device(views, device):
    return [view.to(device, non_blocking=True) for view in views]


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip_norm=None) -> float:
    """One pass over the training loader; returns the mean loss over the windows."""
    model.train()
    total, count = 0.0, 0
    for views, labels, _ in loader:
        views, labels = _to_device(views, device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(*views), labels)
        loss.backward()
        if grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


@torch.no_grad()
def evaluate(model, loader, device: str | torch.device | None = None, criterion=None) -> dict:
    """Predictions of a loader: loss, labels, predictions, probabilities, participants and metrics.

    Device rule: see place_model (default: the device of the model).
    """
    device = place_model(model, device)
    model.eval()
    criterion = criterion or nn.CrossEntropyLoss()
    losses, labels_all, probabilities_all, subjects_all = [], [], [], []
    for views, labels, subjects in loader:
        logits = model(*_to_device(views, device))
        losses.append(criterion(logits, labels.to(device)).item() * len(labels))
        probabilities_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels_all.append(labels.numpy())
        subjects_all.append(subjects.numpy())
    labels = np.concatenate(labels_all)
    probabilities = np.concatenate(probabilities_all)
    predictions = probabilities.argmax(axis=1)
    subjects = np.concatenate(subjects_all)
    return {"loss": float(np.sum(losses) / len(labels)), "labels": labels, "predictions": predictions,
            "probabilities": probabilities, "subjects": subjects,
            "metrics": classification_metrics(labels, predictions),
            "macro_f1_per_subject": per_subject_macro_f1(labels, predictions, subjects)}


def train(model_factory: Callable[[], nn.Module], config: TrainingConfig, arrays: dict[str, np.ndarray],
          save: bool = True, runs_root: Path | None = None, run_dir: Path | None = None) -> TrainingResult:
    """Train with early stopping on the validation macro-F1, restore the best epoch and save the run.

    The run is saved in `run_dir` if given (fixed location, used by the campaign to resume), otherwise in a new
    timestamped directory under `runs_root`. summary.json is written last and atomically: its presence marks a
    completed run.
    """
    configure_determinism(config.deterministic)
    set_seed(config.seed)
    device = resolve_device(config.device)
    loaders = make_loaders(arrays, config.input_name, config.layout, config.batch_size, config.seed)
    model = model_factory().to(device)  # created after set_seed: same seed -> same initial weights
    optimizer = make_optimizer(model, config)
    criterion = nn.CrossEntropyLoss()
    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    elif save:
        run_dir = create_run_directory(config.experiment_id, config.input_name, config.seed, runs_root)

    history, best_f1, best_epoch, best_state, waited = [], -1.0, 0, None, 0
    start = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device, config.grad_clip_norm)
        validation = evaluate(model, loaders["validation"], device, criterion)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation["loss"],
                        "validation_macro_f1": validation["metrics"]["macro_f1"],
                        "validation_accuracy": validation["metrics"]["accuracy"],
                        "seconds": time.perf_counter() - epoch_start})
        if validation["metrics"]["macro_f1"] > best_f1:  # strict improvement: the earliest best epoch is kept
            best_f1, best_epoch, waited = validation["metrics"]["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= config.patience:
                break
    training_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    validation = evaluate(model, loaders["validation"], device, criterion)
    history = pd.DataFrame(history)
    summary = {"experiment_id": config.experiment_id, "input_name": config.input_name, "seed": config.seed,
               "trainable_parameters": count_parameters(model), "best_epoch": best_epoch,
               "epochs_run": int(history["epoch"].max()), "early_stopped": bool(history["epoch"].max() < config.max_epochs),
               "training_seconds": training_seconds, "validation_macro_f1": validation["metrics"]["macro_f1"],
               "validation_accuracy": validation["metrics"]["accuracy"]}
    if run_dir is not None:
        write_json(run_dir / "config.json", asdict(config))
        write_json(run_dir / "environment.json", {**environment_info(device), **git_state()})
        write_json(run_dir / "validation_metrics.json",
                   {**validation["metrics"], "macro_f1_per_subject": validation["macro_f1_per_subject"]})
        history.to_csv(run_dir / "history.csv", index=False)
        np.savez(run_dir / "validation_predictions.npz", labels=validation["labels"],
                 probabilities=validation["probabilities"], subjects=validation["subjects"])
        torch.save({"model_state": best_state, "epoch": best_epoch, "validation_macro_f1": best_f1,
                    "config": asdict(config)}, run_dir / "checkpoint_best.pt")
        write_json(run_dir / "summary.json.tmp", summary)
        (run_dir / "summary.json.tmp").replace(run_dir / "summary.json")  # completion marker, written last
    return TrainingResult(model, history, best_epoch, validation, run_dir, summary)


def evaluate_split(model: nn.Module, arrays: dict[str, np.ndarray], config: TrainingConfig, split: str,
                   allow_test: bool = False, device: str | torch.device | None = None) -> dict:
    """Evaluate a trained model on one set. The test set requires allow_test=True (final evaluation only).

    The evaluation runs on the device of the model, or on `device` if given (the model is then moved there);
    config.device only concerns training.
    """
    if split == "test" and not allow_test:
        raise PermissionError("the test set is reserved for the final evaluation (protocol, section 4)")
    loader = torch.utils.data.DataLoader(build_dataset(arrays, split, config.input_name, config.layout),
                                         batch_size=config.batch_size, shuffle=False)
    return evaluate(model, loader, device)


def load_checkpoint(model: nn.Module, path: Path, device: str | torch.device | None = None) -> dict:
    """Load the best weights of a run into `model` and return the checkpoint metadata.

    The weights are read on the CPU (a checkpoint written on a GPU can be read without one), then the model is
    moved to `device` if given; otherwise it stays on its current device.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    if device is not None:
        place_model(model, device)
    return {k: v for k, v in checkpoint.items() if k != "model_state"}


@torch.no_grad()
def measure_inference_time(model: nn.Module, loader, device: str | torch.device | None = None, repeats: int = 3) -> dict:
    """Median time of `repeats` full passes over a loader (after one warm-up pass), per window and in total.

    Protocol, section 8: all models are timed in the same session, on the same hardware, with the same batch
    size and number of threads. Device rule: see place_model.
    """
    device = place_model(model, device)
    model.eval()
    timings = []
    for repeat in range(repeats + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        n = 0
        for views, labels, _ in loader:
            model(*_to_device(views, device))
            n += len(labels)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if repeat > 0:  # the first pass is a warm-up
            timings.append(time.perf_counter() - start)
    total = float(np.median(timings))
    return {"seconds_per_pass": total, "milliseconds_per_window": 1000 * total / n, "windows": n,
            "batch_size": loader.batch_size, "threads": torch.get_num_threads(), "device": device.type}
