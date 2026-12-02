"""Baseline B01 (Phase 5): logistic regression and random forest on the statistical features.

Training on the training participants only, selection on the validation macro-F1, no refit on
training + validation; the test set is not used (final evaluation in Phase 11).
"""

import os
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from multiview_har.metrics import classification_metrics, per_subject_macro_f1

# scikit-learn 1.6 passes an option removed from recent SciPy optimisers; the warning has no effect on the fit.
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")

LOGISTIC_GRID = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)]
FOREST_GRID = [{"max_features": mf, "min_samples_leaf": leaf} for mf in ("sqrt", 0.3) for leaf in (1, 5, 20)]
FOREST_SEEDS = (0, 1, 2)
N_TREES = 500


@dataclass
class FitResult:
    family: str
    params: dict
    seed: int | None
    metrics: dict
    macro_f1_per_subject: dict
    probabilities: np.ndarray
    fit_seconds: float
    predict_seconds_per_window: float
    model_size: int
    model: object


def make_model(family: str, params: dict, seed: int | None = None):
    if family == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=5000))
    if family == "random_forest":
        return RandomForestClassifier(n_estimators=N_TREES, max_features=params["max_features"],
                                      min_samples_leaf=params["min_samples_leaf"], random_state=seed, n_jobs=-1)
    raise ValueError(f"unknown family {family!r}")


def model_size(model) -> int:
    """Logistic regression: number of coefficients and intercepts; random forest: total number of tree nodes."""
    if hasattr(model, "named_steps"):
        classifier = model.named_steps["logisticregression"]
        return int(classifier.coef_.size + classifier.intercept_.size)
    return int(sum(tree.tree_.node_count for tree in model.estimators_))


def fit_and_evaluate(family, params, seed, X_train, y_train, X_validation, y_validation, subjects_validation,
                     timing_repeats: int = 3) -> FitResult:
    model = make_model(family, params, seed)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    timings = []
    for _ in range(timing_repeats):
        start = time.perf_counter()
        probabilities = model.predict_proba(X_validation)
        timings.append(time.perf_counter() - start)
    predictions = probabilities.argmax(axis=1)
    return FitResult(family, params, seed, classification_metrics(y_validation, predictions),
                     per_subject_macro_f1(y_validation, predictions, subjects_validation), probabilities, fit_seconds,
                     float(np.median(timings)) / len(y_validation), model_size(model), model)


def run_grid(X_train, y_train, X_validation, y_validation, subjects_validation) -> list[FitResult]:
    """Every configuration of both grids (3 seeds for the random forest)."""
    results = [fit_and_evaluate("logistic_regression", p, None, X_train, y_train, X_validation, y_validation,
                                subjects_validation) for p in LOGISTIC_GRID]
    results += [fit_and_evaluate("random_forest", p, s, X_train, y_train, X_validation, y_validation,
                                 subjects_validation) for p in FOREST_GRID for s in FOREST_SEEDS]
    return results


def grid_table(results: list[FitResult]) -> pd.DataFrame:
    rows = [{"family": r.family, "configuration": str(r.params), "seed": r.seed, "macro_f1": r.metrics["macro_f1"],
             "accuracy": r.metrics["accuracy"], "fit_seconds": r.fit_seconds,
             "predict_ms_per_window": 1000 * r.predict_seconds_per_window, "model_size": r.model_size} for r in results]
    return pd.DataFrame(rows)


def select(results: list[FitResult]) -> dict:
    """Best configuration of each family (mean validation macro-F1 over seeds) and the selected family (B01).

    Ties are broken by the order of the grids (first configuration wins).
    """
    table = grid_table(results)
    summary = (table.groupby(["family", "configuration"], sort=False)
               .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"), runs=("macro_f1", "size"))
               .reset_index())
    best = {family: group.iloc[int(np.argmax(group["macro_f1_mean"].to_numpy()))].to_dict()
            for family, group in summary.groupby("family", sort=False)}
    b01_family = max(best, key=lambda f: best[f]["macro_f1_mean"])
    return {"per_configuration": summary, "best_per_family": best, "b01_family": b01_family}


def grouped_permutation_importance(model, X_validation: pd.DataFrame, y_validation: np.ndarray, groups: dict,
                                   repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Drop of the validation macro-F1 when all the features of a group are permuted together (same row order).

    Permuting a whole group keeps the correlations inside the group and breaks its link with the labels.
    """
    rng = np.random.default_rng(seed)
    reference = classification_metrics(y_validation, model.predict(X_validation))["macro_f1"]
    rows = []
    for group, columns in groups.items():
        drops = []
        for _ in range(repeats):
            permuted = X_validation.copy()
            order = rng.permutation(len(permuted))
            permuted[columns] = permuted[columns].to_numpy()[order]
            drops.append(reference - classification_metrics(y_validation, model.predict(permuted))["macro_f1"])
        rows.append({"group": group, "features": len(columns), "macro_f1_drop_mean": float(np.mean(drops)),
                     "macro_f1_drop_std": float(np.std(drops))})
    return pd.DataFrame(rows)


def cpu_description() -> dict:
    """Hardware of the CPU measurements (needed to read the timings; not comparable with GPU timings)."""
    import platform
    return {"processor": platform.processor(), "logical_cpus": os.cpu_count(), "random_forest_n_jobs": -1}
