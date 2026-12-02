"""Final evaluation on the official test set (Phase 11), run once with the decisions frozen beforehand.

Plan: protocol, section 9.1. Decisions: results/tables/phase11/frozen_selection.json (validation set only).
Steps, in this order:
1. checks on the validation set only: the frozen decisions match the campaign files, and every checkpoint, once
   reloaded, reproduces the validation predictions of the campaign; any failure stops before the test set;
2. test predictions of the 84 main runs, of the late fusions with the frozen weights and of B01 (logistic
   regression refitted deterministically; its Phase 5 validation macro-F1 is checked first);
3. inference cost of every model on the same GPU and the same CPU (fixed number of threads), in the same session.
The output directory can be written only once (completion marker); the archive <output>.zip gathers the results.

Usage (Colab, notebook 14):
    python -m multiview_har.final_evaluation --campaign <campaign directory> --output <output directory>
"""

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from multiview_har.campaign_analysis import FROZEN_PATH, sha256
from multiview_har.experiments import EXPERIMENTS
from multiview_har.metrics import classification_metrics, per_subject_macro_f1
from multiview_har.reproducibility import configure_determinism
from multiview_har.tracking import environment_info, git_state, write_json
from multiview_har.training import TrainingConfig, evaluate_split, load_checkpoint, measure_inference_time
from multiview_har.torch_data import build_dataset

MARKER = "COMPLETED"
IN_PROGRESS = ".in_progress"
EVALUATION_BATCH = 64      # batch of the campaign evaluations (same numerical path as the stored predictions)
BATCH_SIZE = 256           # timing batch (protocol, section 9.1)
TIMING_REPEATS = 3
PROBABILITY_TOLERANCE = 1e-4


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _config(experiment_id: str, seed: int) -> TrainingConfig:
    e = EXPERIMENTS[experiment_id]
    return TrainingConfig(experiment_id=e.id, input_name=e.input_name, layout=e.layout, seed=seed,
                          batch_size=EVALUATION_BATCH)


def _trained_runs(frozen: dict):
    for experiment_id, entry in frozen["experiments"].items():
        if "hyperparameters" in entry:
            for seed, run in entry["seeds"].items():
                yield experiment_id, int(seed), run


def verify_frozen(frozen: dict, root: Path) -> list[str]:
    """Differences between the frozen decisions and the campaign files (empty list: consistent)."""
    errors = []
    for experiment_id, entry in frozen["experiments"].items():
        if "hyperparameters" in entry:
            selection = _json(root / experiment_id / "selection.json")
            if selection["hyperparameters"] != entry["hyperparameters"]:
                errors.append(f"{experiment_id}: selected hyperparameters differ")
        for seed, run in entry["seeds"].items():
            directory = root / run["run"]
            summary = _json(directory / "summary.json")
            if summary["validation_macro_f1"] != run["validation_macro_f1"]:
                errors.append(f"{run['run']}: validation macro-F1 differs")
            if "best_epoch" in run and summary["best_epoch"] != run["best_epoch"]:
                errors.append(f"{run['run']}: best epoch differs")
            if "weight_accelerometer" in run and summary["weight_accelerometer"] != run["weight_accelerometer"]:
                errors.append(f"{run['run']}: late-fusion weight differs")
            if sha256(directory / "validation_predictions.npz") != run["validation_predictions_sha256"]:
                errors.append(f"{run['run']}: validation predictions differ (SHA-256)")
    return errors


def load_run_model(experiment_id: str, directory: Path, run: dict, device) -> torch.nn.Module:
    model = EXPERIMENTS[experiment_id].build()
    metadata = load_checkpoint(model, directory / "checkpoint_best.pt", device=device)
    if metadata["epoch"] != run["best_epoch"] or abs(metadata["validation_macro_f1"] - run["validation_macro_f1"]) > 1e-9:
        raise ValueError(f"{directory}: checkpoint metadata do not match the frozen run")
    return model


def check_checkpoints(frozen: dict, root: Path, arrays: dict, device) -> pd.DataFrame:
    """Reload every checkpoint and compare its validation predictions with those of the campaign."""
    rows = []
    for experiment_id, seed, run in _trained_runs(frozen):
        directory = root / run["run"]
        model = load_run_model(experiment_id, directory, run, device)
        result = evaluate_split(model, arrays, _config(experiment_id, seed), "validation", device=device)
        stored = np.load(directory / "validation_predictions.npz")
        rows.append({"run": run["run"], "same_predicted_classes": float(np.mean(result["predictions"] == stored["probabilities"].argmax(axis=1))),
                     "max_probability_difference": float(np.abs(result["probabilities"] - stored["probabilities"]).max()),
                     "validation_macro_f1": result["metrics"]["macro_f1"], "campaign_validation_macro_f1": run["validation_macro_f1"]})
    table = pd.DataFrame(rows)
    table["passed"] = (table["same_predicted_classes"] == 1.0) & (table["max_probability_difference"] <= PROBABILITY_TOLERANCE)
    return table


def _record(results: dict, name: str, experiment_id: str, seed, labels, probabilities, subjects, extra=None):
    predictions = probabilities.argmax(axis=1)
    metrics = classification_metrics(labels, predictions)
    results[name] = {"experiment": experiment_id, "seed": seed, **(extra or {}), "metrics": metrics,
                     "macro_f1_per_subject": per_subject_macro_f1(labels, predictions, subjects)}


def evaluate_test(frozen: dict, root: Path, arrays: dict, device, output: Path) -> dict:
    """Test predictions of every network run and late fusion; probabilities saved in <output>/test_predictions."""
    predictions_dir = output / "test_predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    results, probabilities = {}, {}
    labels, subjects = arrays["test_labels"], arrays["test_subjects"]
    for experiment_id, seed, run in _trained_runs(frozen):
        model = load_run_model(experiment_id, root / run["run"], run, device)
        result = evaluate_split(model, arrays, _config(experiment_id, seed), "test", allow_test=True, device=device)
        probabilities[(experiment_id, seed)] = result["probabilities"]
        np.savez(predictions_dir / f"{experiment_id}_seed{seed}.npz", labels=result["labels"],
                 probabilities=result["probabilities"], subjects=result["subjects"])
        _record(results, f"{experiment_id}_seed{seed}", experiment_id, seed, labels, result["probabilities"], subjects)
    for experiment_id, entry in frozen["experiments"].items():
        if "components" not in entry:
            continue
        accelerometer, gyroscope = entry["components"]
        for seed, run in entry["seeds"].items():
            w = run["weight_accelerometer"]
            p_acc, p_gyro = probabilities[(accelerometer, int(seed))], probabilities[(gyroscope, int(seed))]
            fused = w * p_acc + (1 - w) * p_gyro
            np.savez(predictions_dir / f"{experiment_id}_seed{seed}.npz", labels=labels, probabilities=fused, subjects=subjects)
            simple = classification_metrics(labels, (0.5 * p_acc + 0.5 * p_gyro).argmax(axis=1))["macro_f1"]
            _record(results, f"{experiment_id}_seed{seed}", experiment_id, int(seed), labels, fused, subjects,
                    {"weight_accelerometer": w, "simple_mean_macro_f1": simple})
    return results


def fit_b01(frozen: dict, arrays: dict, tolerance: float = 1e-9):
    """B01 refitted on the training participants; returns (model, validation macro-F1, reproduced?)."""
    from multiview_har.baselines import make_model
    from multiview_har.features import split_features

    X_train, y_train, _ = split_features(arrays, "train")
    X_validation, y_validation, _ = split_features(arrays, "validation")
    model = make_model(frozen["b01"]["family"], {"C": frozen["b01"]["C"]})
    model.fit(X_train, y_train)
    score = classification_metrics(y_validation, model.predict_proba(X_validation).argmax(axis=1))["macro_f1"]
    return model, score, abs(score - frozen["b01"]["validation_macro_f1"]) <= tolerance


def b01_test(model, arrays: dict, results: dict, output: Path) -> None:
    from multiview_har.features import split_features

    X_test, labels, subjects = split_features(arrays, "test")
    probabilities = model.predict_proba(X_test)
    np.savez(output / "test_predictions" / "B01.npz", labels=labels, probabilities=probabilities, subjects=subjects)
    _record(results, "B01", "B01", None, labels, probabilities, subjects)


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def measure_costs(frozen: dict, root: Path, arrays: dict, devices, threads: int, b01_model=None,
                  repeats: int = TIMING_REPEATS) -> pd.DataFrame:
    """Inference time per window of every trained experiment (seed 0) on each device; late fusion = sum of its
    two components; B01 on the CPU, from the raw window (feature computation included)."""
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(threads)
    rows = []
    for experiment_id, seed, run in _trained_runs(frozen):
        if seed != 0:
            continue
        e = EXPERIMENTS[experiment_id]
        loader = torch.utils.data.DataLoader(build_dataset(arrays, "test", e.input_name, e.layout),
                                             batch_size=BATCH_SIZE, shuffle=False)
        for device in devices:
            model = load_run_model(experiment_id, root / run["run"], run, device)
            timing = measure_inference_time(model, loader, device=device, repeats=repeats)
            rows.append({"experiment": experiment_id, "device": timing["device"],
                         "milliseconds_per_window": timing["milliseconds_per_window"], "threads": timing["threads"]})
    table = pd.DataFrame(rows)
    for experiment_id, entry in frozen["experiments"].items():
        if "components" in entry:
            for device in table["device"].unique():
                parts = table[(table["device"] == device) & table["experiment"].isin(entry["components"])]
                rows.append({"experiment": experiment_id, "device": device,
                             "milliseconds_per_window": parts["milliseconds_per_window"].sum(), "threads": threads})
    if b01_model is not None:
        from multiview_har.features import physical_windows, window_features

        with threadpool_limits(threads):
            timings = []
            for repeat in range(repeats + 1):
                start = time.perf_counter()
                b01_model.predict_proba(window_features(physical_windows(arrays, "test")))
                if repeat > 0:
                    timings.append(time.perf_counter() - start)
        rows.append({"experiment": "B01", "device": "cpu",
                     "milliseconds_per_window": 1000 * float(np.median(timings)) / len(arrays["test_labels"]),
                     "threads": threads})
    return pd.DataFrame(rows)


def run_tables(results: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-run metrics, per-participant macro-F1 (long format) and per-class F1."""
    runs, subjects, classes = [], [], []
    for name, r in results.items():
        m = r["metrics"]
        runs.append({"run": name, "experiment": r["experiment"], "seed": r["seed"], "macro_f1": m["macro_f1"],
                     "accuracy": m["accuracy"], "macro_precision": m["macro_precision"],
                     "macro_recall": m["macro_recall"], "weight_accelerometer": r.get("weight_accelerometer"),
                     "simple_mean_macro_f1": r.get("simple_mean_macro_f1")})
        subjects += [{"run": name, "experiment": r["experiment"], "seed": r["seed"], "participant": int(p), "macro_f1": v}
                     for p, v in r["macro_f1_per_subject"].items()]
        classes.append({"run": name, "experiment": r["experiment"], "seed": r["seed"], **m["f1_per_class"]})
    return pd.DataFrame(runs), pd.DataFrame(subjects), pd.DataFrame(classes)


def run_final_evaluation(campaign_root: Path, output: Path, device: str = "cuda", threads: int = 2,
                         arrays: dict | None = None, frozen: dict | None = None, frozen_path: Path = FROZEN_PATH,
                         timing_devices=None, repeats: int = TIMING_REPEATS) -> dict:
    root, output = Path(campaign_root), Path(output)
    if (output / MARKER).exists():
        raise RuntimeError(f"{output} already holds the final evaluation: the test set is evaluated only once")
    if output.exists() and any(output.iterdir()):
        if not (output / IN_PROGRESS).exists():
            raise FileExistsError(f"{output} is not empty and was not created by the final evaluation")
        shutil.rmtree(output)  # interrupted attempt: discarded entirely and run again from the beginning
    output.mkdir(parents=True, exist_ok=True)
    (output / IN_PROGRESS).write_text("final evaluation in progress", encoding="utf-8")
    frozen_from_file = frozen is None
    frozen = frozen if frozen is not None else _json(frozen_path)
    configure_determinism(True)
    errors = verify_frozen(frozen, root)
    if errors:
        raise RuntimeError("frozen decisions do not match the campaign: " + "; ".join(errors[:5]))
    if arrays is None:
        from multiview_har.torch_data import load_verified_arrays
        arrays = load_verified_arrays()

    # 1. Checks on the validation set only, before any test prediction.
    checkpoints = check_checkpoints(frozen, root, arrays, device)
    checkpoints.to_csv(output / "checkpoint_checks.csv", index=False)
    if not checkpoints["passed"].all():
        raise RuntimeError(f"checkpoints do not reproduce the validation predictions:\n{checkpoints[~checkpoints['passed']]}")
    b01_model, b01_validation, b01_reproduced = fit_b01(frozen, arrays)

    # 2. Test set, once.
    results = evaluate_test(frozen, root, arrays, device, output)
    if b01_reproduced:
        b01_test(b01_model, arrays, results, output)
    runs, subjects, classes = run_tables(results)
    runs.to_csv(output / "test_runs.csv", index=False)
    subjects.to_csv(output / "test_per_subject.csv", index=False)
    classes.to_csv(output / "test_per_class.csv", index=False)
    write_json(output / "test_metrics.json", results)

    # 3. Inference cost on the same GPU and CPU.
    devices = timing_devices or ([device, "cpu"] if device != "cpu" else ["cpu"])
    costs = measure_costs(frozen, root, arrays, devices, threads, b01_model if b01_reproduced else None, repeats)
    costs.to_csv(output / "inference_costs.csv", index=False)

    environment = {**environment_info(torch.device(device)), **git_state(), "cpu": _cpu_name(), "timing_threads": threads,
                   "evaluation_batch_size": EVALUATION_BATCH, "timing_batch_size": BATCH_SIZE,
                   "frozen_selection_sha256": sha256(frozen_path) if frozen_from_file else None,
                   "b01_validation_macro_f1": b01_validation, "b01_reproduced": b01_reproduced,
                   "checkpoints_checked": len(checkpoints), "test_windows": int(len(arrays["test_labels"]))}
    write_json(output / "environment.json", environment)
    (output / IN_PROGRESS).unlink()
    (output / MARKER).write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n", encoding="utf-8")
    archive = shutil.make_archive(str(output), "zip", root_dir=output.parent, base_dir=output.name)
    return {"runs": runs, "costs": costs, "checkpoints": checkpoints, "environment": environment, "archive": archive}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--campaign", type=Path, required=True, help="campaign directory with the checkpoints")
    parser.add_argument("--output", type=Path, required=True, help="output directory (written once)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for the timings")
    args = parser.parse_args()
    result = run_final_evaluation(args.campaign, args.output, args.device, args.threads)
    print(result["runs"].groupby("experiment", sort=False)["macro_f1"].agg(["mean", "std"]).round(4).to_string())
    print("archive:", result["archive"])


if __name__ == "__main__":
    main()
