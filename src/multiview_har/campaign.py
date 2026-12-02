"""Training campaign of Phases 6 to 10: ordered execution, resumption, progress, cost estimate and late fusion.

Layout of the campaign directory (a Google Drive folder during the Colab campaign):
    <experiment>/search/<configuration>_seed<SEARCH_SEED>/   one run per configuration of the grid
    <experiment>/selection.json                             configuration selected on the validation macro-F1
    <experiment>/main/seed<s>/                              runs of the selected configuration (MAIN_SEEDS)
    E09/main/seed<s>/, E10/main/seed<s>/                     late fusion (no training)
    calibration.json, status.csv, progress.csv, summary.csv
A run is completed when its summary.json exists (written last by `training.train`). An incomplete run directory
(interrupted session) is deleted and the run restarts from its beginning; since training is deterministic for a
given seed, this gives the run that an uninterrupted session would have produced.
The test set is never loaded by the campaign (evaluation reserved for Phase 11).
"""

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from multiview_har.experiments import (EXPERIMENTS, FIXED_SETTINGS, HYPERPARAMETER_GRID, LATE_FUSION_WEIGHTS,
                                       MAIN_SEEDS, SEARCH_SEED, Experiment)
from multiview_har.metrics import classification_metrics, per_subject_macro_f1
from multiview_har.reproducibility import configure_determinism, set_seed
from multiview_har.torch_data import make_loaders
from multiview_har.tracking import environment_info, write_json
from multiview_har.training import (TrainingConfig, evaluate, make_optimizer, measure_inference_time, resolve_device,
                                    train, train_one_epoch)


def configuration_id(hyperparameters: dict) -> str:
    return f"lr{hyperparameters['learning_rate']:g}_wd{hyperparameters['weight_decay']:g}"


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    stage: str                     # "search" | "main"
    hyperparameters: tuple         # sorted (name, value) pairs
    seed: int

    @property
    def params(self) -> dict:
        return dict(self.hyperparameters)

    @property
    def relative_dir(self) -> Path:
        name = f"{configuration_id(self.params)}_seed{self.seed}" if self.stage == "search" else f"seed{self.seed}"
        return Path(self.experiment) / self.stage / name


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Campaign:
    def __init__(self, arrays: dict[str, np.ndarray], root: Path, device: str = "auto", experiment_ids=None,
                 grid=HYPERPARAMETER_GRID, search_seed: int = SEARCH_SEED, main_seeds=MAIN_SEEDS,
                 fixed_settings=FIXED_SETTINGS, log=print):
        self.arrays = {k: v for k, v in arrays.items() if not k.startswith("test_")}  # never the test set
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.experiments = [EXPERIMENTS[i] for i in (experiment_ids or EXPERIMENTS)]
        self.grid, self.search_seed, self.main_seeds = list(grid), search_seed, tuple(main_seeds)
        self.fixed = dict(fixed_settings)
        self.log = log

    # --- plan --------------------------------------------------------------------------------------------

    def run_dir(self, spec: RunSpec) -> Path:
        return self.root / spec.relative_dir

    def is_done(self, spec: RunSpec) -> bool:
        return (self.run_dir(spec) / "summary.json").exists()

    def search_specs(self, experiment: Experiment) -> list[RunSpec]:
        return [RunSpec(experiment.id, "search", tuple(sorted(h.items())), self.search_seed) for h in self.grid]

    def selection(self, experiment: Experiment) -> dict | None:
        """Configuration of best validation macro-F1 among the search runs (ties: first configuration of the grid)."""
        path = self.root / experiment.id / "selection.json"
        if path.exists():
            return _read_json(path)
        specs = self.search_specs(experiment)
        if not all(self.is_done(s) for s in specs):
            return None
        scores = [_read_json(self.run_dir(s) / "summary.json")["validation_macro_f1"] for s in specs]
        best = int(np.argmax(scores))
        selection = {"experiment": experiment.id, "hyperparameters": specs[best].params,
                     "configuration": configuration_id(specs[best].params), "search_seed": self.search_seed,
                     "search_validation_macro_f1": dict(zip([configuration_id(s.params) for s in specs], scores))}
        write_json(path, selection)
        return selection

    def main_specs(self, experiment: Experiment) -> list[RunSpec]:
        selection = self.selection(experiment)
        if selection is None:
            return []
        return [RunSpec(experiment.id, "main", tuple(sorted(selection["hyperparameters"].items())), s)
                for s in self.main_seeds]

    def late_dir(self, experiment: Experiment, seed: int) -> Path:
        return self.root / experiment.id / "main" / f"seed{seed}"

    # --- execution ---------------------------------------------------------------------------------------

    def _config(self, experiment: Experiment, spec: RunSpec) -> TrainingConfig:
        return TrainingConfig(experiment_id=experiment.id, input_name=experiment.input_name, layout=experiment.layout,
                              seed=spec.seed, device=self.device, **self.fixed, **spec.params,
                              notes={"stage": spec.stage, "campaign": True})

    def run_spec(self, spec: RunSpec) -> dict:
        experiment = EXPERIMENTS[spec.experiment]
        directory = self.run_dir(spec)
        if directory.exists():
            shutil.rmtree(directory)  # incomplete run of an interrupted session
        result = train(experiment.build, self._config(experiment, spec), self.arrays, run_dir=directory)
        if spec.stage == "main":  # indicative inference time on the training device (controlled measure: Phase 11)
            loader = make_loaders(self.arrays, experiment.input_name, experiment.layout, 256, spec.seed)["validation"]
            write_json(directory / "inference.json", measure_inference_time(result.model, loader, repeats=3))
        return result.summary

    def late_fusion(self, experiment: Experiment, seed: int) -> dict:
        """Weighted mean of the validation probabilities of the two mono-view models of the same seed.

        Weight w of the accelerometer model in {0, 0.05, ..., 1}, chosen on the validation macro-F1 (ties: the
        weight closest to 0.5); the simple mean (w = 0.5) is reported as well. The same validation set serves for
        the early stopping of the components and for the choice of w (bias documented, protocol section 7).
        """
        component_dirs = [self.root / c / "main" / f"seed{seed}" for c in experiment.components]
        predictions = [np.load(d / "validation_predictions.npz") for d in component_dirs]
        labels, subjects = predictions[0]["labels"], predictions[0]["subjects"]
        if not (np.array_equal(labels, predictions[1]["labels"]) and np.array_equal(subjects, predictions[1]["subjects"])):
            raise ValueError("the validation predictions of the two components are not aligned")
        p_acc, p_gyro = predictions[0]["probabilities"], predictions[1]["probabilities"]
        scores = {w: classification_metrics(labels, (w * p_acc + (1 - w) * p_gyro).argmax(axis=1))["macro_f1"]
                  for w in LATE_FUSION_WEIGHTS}
        best = max(scores.values())
        weight = min((w for w, s in scores.items() if s == best), key=lambda w: abs(w - 0.5))
        probabilities = weight * p_acc + (1 - weight) * p_gyro
        metrics = classification_metrics(labels, probabilities.argmax(axis=1))
        directory = self.late_dir(experiment, seed)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "validation_metrics.json",
                   {**metrics, "macro_f1_per_subject": per_subject_macro_f1(labels, probabilities.argmax(axis=1), subjects)})
        np.savez(directory / "validation_predictions.npz", labels=labels, probabilities=probabilities, subjects=subjects)
        summary = {"experiment_id": experiment.id, "seed": seed, "components": list(experiment.components),
                   "weight_accelerometer": weight, "validation_macro_f1": metrics["macro_f1"],
                   "validation_accuracy": metrics["accuracy"], "simple_mean_validation_macro_f1": scores[0.5],
                   "macro_f1_by_weight": {str(w): s for w, s in scores.items()}}
        write_json(directory / "summary.json.tmp", summary)
        (directory / "summary.json.tmp").replace(directory / "summary.json")
        return summary

    def run(self, max_runs: int | None = None) -> int:
        """Execute every pending run in the order of the registry; returns the number of runs executed."""
        executed = 0
        for experiment in self.experiments:
            if experiment.trainable:
                stages = [self.search_specs(experiment), None]  # None: main runs, known after the selection
                for specs in stages:
                    for spec in (specs if specs is not None else self.main_specs(experiment)):
                        if self.is_done(spec):
                            continue
                        if max_runs is not None and executed >= max_runs:
                            return executed
                        start = time.perf_counter()
                        summary = self.run_spec(spec)
                        executed += 1
                        self._report(spec, summary, time.perf_counter() - start)
            else:
                ready = all((self.root / c / "main" / f"seed{s}" / "summary.json").exists()
                            for c in experiment.components for s in self.main_seeds)
                if not ready:
                    continue
                for seed in self.main_seeds:
                    if not (self.late_dir(experiment, seed) / "summary.json").exists():
                        summary = self.late_fusion(experiment, seed)
                        self.log(f"{experiment.id} seed{seed}: late fusion, weight {summary['weight_accelerometer']}, "
                                 f"validation macro-F1 {summary['validation_macro_f1']:.4f}")
        self.save_tables()
        return executed

    def _report(self, spec: RunSpec, summary: dict, seconds: float) -> None:
        self.save_tables()
        progress = self.progress_table()
        done, total = int(progress["done"].sum()), int(progress["total"].sum())
        remaining = self.estimate()["expected_seconds"].sum()
        self.log(f"[{done}/{total}] {spec.experiment} {spec.stage} {configuration_id(spec.params)} seed{spec.seed}: "
                 f"validation macro-F1 {summary['validation_macro_f1']:.4f}, {summary['epochs_run']} epochs, "
                 f"{seconds:.0f} s | remaining about {remaining / 3600:.1f} h")

    # --- follow-up ---------------------------------------------------------------------------------------

    def status_table(self) -> pd.DataFrame:
        rows = []
        for e in self.experiments:
            if e.trainable:
                main = self.main_specs(e) or [RunSpec(e.id, "main", (), s) for s in self.main_seeds]
                for spec in self.search_specs(e) + main:
                    done = bool(spec.hyperparameters) and self.is_done(spec)
                    summary = _read_json(self.run_dir(spec) / "summary.json") if done else {}
                    rows.append({"experiment": e.id, "phase": e.phase, "kind": e.kind, "stage": spec.stage,
                                 "configuration": configuration_id(spec.params) if spec.hyperparameters else "(after search)",
                                 "seed": spec.seed, "status": "done" if done else "pending",
                                 "validation_macro_f1": summary.get("validation_macro_f1"),
                                 "epochs_run": summary.get("epochs_run"), "training_seconds": summary.get("training_seconds")})
            else:
                for seed in self.main_seeds:
                    path = self.late_dir(e, seed) / "summary.json"
                    summary = _read_json(path) if path.exists() else {}
                    rows.append({"experiment": e.id, "phase": e.phase, "kind": e.kind, "stage": "main",
                                 "configuration": "late fusion", "seed": seed,
                                 "status": "done" if path.exists() else "pending",
                                 "validation_macro_f1": summary.get("validation_macro_f1"), "epochs_run": None,
                                 "training_seconds": 0.0 if path.exists() else None})
        return pd.DataFrame(rows)

    def progress_table(self) -> pd.DataFrame:
        status = self.status_table()
        table = status.groupby(["phase", "experiment"], sort=False).agg(
            done=("status", lambda s: int((s == "done").sum())), total=("status", "size")).reset_index()
        table["selected"] = [(self.selection(EXPERIMENTS[e]) or {}).get("configuration", "")
                             if EXPERIMENTS[e].trainable else "" for e in table["experiment"]]
        return table

    def calibrate(self, epochs: int = 1, force: bool = False) -> pd.DataFrame:
        """Measured seconds per epoch (training + validation) of each model type on the campaign device."""
        path = self.root / "calibration.json"
        if path.exists() and not force:
            return pd.DataFrame(_read_json(path)["seconds_per_epoch"].items(), columns=["kind", "seconds_per_epoch"])
        device = resolve_device(self.device)
        measures = {}
        for experiment in self.experiments:
            if not experiment.trainable or experiment.kind in measures:
                continue
            configure_determinism(True)
            set_seed(0)
            loaders = make_loaders(self.arrays, experiment.input_name, experiment.layout, self.fixed["batch_size"], 0)
            model = experiment.build().to(device)
            optimizer = make_optimizer(model, TrainingConfig(experiment.id, experiment.input_name, experiment.layout, 0))
            criterion = torch.nn.CrossEntropyLoss()
            start = time.perf_counter()
            for _ in range(epochs):
                train_one_epoch(model, loaders["train"], criterion, optimizer, device)
                evaluate(model, loaders["validation"], device, criterion)
            measures[experiment.kind] = (time.perf_counter() - start) / epochs
        write_json(path, {"seconds_per_epoch": measures, "epochs": epochs, "environment": environment_info(device)})
        return pd.DataFrame(measures.items(), columns=["kind", "seconds_per_epoch"])

    def estimate(self) -> pd.DataFrame:
        """Remaining computing time per experiment, from measured durations.

        Seconds per epoch: mean over the completed runs of the same model type, otherwise the calibration.
        Epochs per run: mean over the completed runs (expected value) and max_epochs (upper bound).
        """
        status = self.status_table()
        done = status[(status["status"] == "done") & status["epochs_run"].notna()]
        calibration = {}
        if (self.root / "calibration.json").exists():
            calibration = _read_json(self.root / "calibration.json")["seconds_per_epoch"]
        mean_epochs = float(done["epochs_run"].mean()) if len(done) else float(self.fixed["max_epochs"])
        rows = []
        for (phase, experiment, kind), group in status.groupby(["phase", "experiment", "kind"], sort=False):
            pending = int(((group["status"] == "pending") & (group["configuration"] != "late fusion")).sum())
            observed = done[done["kind"] == kind]
            per_epoch = (float((observed["training_seconds"] / observed["epochs_run"]).mean()) if len(observed)
                         else calibration.get(kind, np.nan))
            rows.append({"phase": phase, "experiment": experiment, "pending_runs": pending, "seconds_per_epoch": per_epoch,
                         "expected_seconds": pending * per_epoch * mean_epochs,
                         "upper_bound_seconds": pending * per_epoch * self.fixed["max_epochs"]})
        return pd.DataFrame(rows)

    def summary_table(self) -> pd.DataFrame:
        """Validation results of the main runs, per experiment (mean and standard deviation over the seeds)."""
        rows = []
        for e in self.experiments:
            directories = [self.late_dir(e, s) for s in self.main_seeds]
            summaries = [_read_json(d / "summary.json") for d in directories if (d / "summary.json").exists()]
            if not summaries:
                continue
            scores = [s["validation_macro_f1"] for s in summaries]
            row = {"experiment": e.id, "phase": e.phase, "architecture": e.architecture, "strategy": e.strategy,
                   "input": e.input_name or "+".join(e.components), "seeds_done": len(summaries),
                   "validation_macro_f1_mean": float(np.mean(scores)),
                   "validation_macro_f1_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else np.nan,
                   "validation_accuracy_mean": float(np.mean([s["validation_accuracy"] for s in summaries]))}
            if e.trainable:
                row.update({"selected": (self.selection(e) or {}).get("configuration"),
                            "trainable_parameters": summaries[0]["trainable_parameters"],
                            "epochs_mean": float(np.mean([s["epochs_run"] for s in summaries])),
                            "training_seconds_mean": float(np.mean([s["training_seconds"] for s in summaries]))})
            else:
                row.update({"weight_accelerometer_mean": float(np.mean([s["weight_accelerometer"] for s in summaries])),
                            "simple_mean_validation_macro_f1_mean":
                                float(np.mean([s["simple_mean_validation_macro_f1"] for s in summaries]))})
            rows.append(row)
        return pd.DataFrame(rows)

    def save_tables(self) -> None:
        self.status_table().to_csv(self.root / "status.csv", index=False)
        self.progress_table().to_csv(self.root / "progress.csv", index=False)
        self.summary_table().to_csv(self.root / "summary.csv", index=False)
