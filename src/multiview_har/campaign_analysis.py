"""Verification and analysis of the complete training campaign (Phases 6 to 10), on the validation set only.

Input: the export of the campaign directory (zip or directory, read by `campaign_report.extract`).
Outputs:
- results/tables/phase6_10/: verification checks, every run, summary per experiment, comparisons between
  architectures and fusion strategies, Variable Grouping Study, validation macro-F1 per participant;
- results/figures/phase6_10/: validation macro-F1 per experiment, VGS partitions and cohesion, F1 per activity;
- results/tables/phase11/frozen_selection.json: every decision of the final evaluation, fixed on the validation
  set before any access to the test set (protocol, section 9.1).
The test set is never read.

Usage:  python -m multiview_har.campaign_analysis results/runs/campaign_results_partial.zip
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from multiview_har.campaign import Campaign, configuration_id
from multiview_har.campaign_report import b01_reference, extract
from multiview_har.data import PROJECT_ROOT
from multiview_har.experiments import EXPERIMENTS, FIXED_SETTINGS, LATE_FUSION_WEIGHTS, MAIN_SEEDS
from multiview_har.metrics import classification_metrics
from multiview_har.partitions import ALIGNED_AXES_PARTITIONS, PARTITIONS
from multiview_har.preprocessing import CLASS_NAMES
from multiview_har.stats import friedman_test, permutation_mean_difference, spearman_exact
from multiview_har.training import count_parameters

TABLES = PROJECT_ROOT / "results" / "tables" / "phase6_10"
FIGURES = PROJECT_ROOT / "results" / "figures" / "phase6_10"
FROZEN_PATH = PROJECT_ROOT / "results" / "tables" / "phase11" / "frozen_selection.json"
COHESION_PATH = PROJECT_ROOT / "results" / "tables" / "phase2" / "cohesion_scores.csv"
B01_SELECTION = PROJECT_ROOT / "results" / "tables" / "phase5" / "b01_selection.json"
TRAINING_CODE = [f"src/multiview_har/{name}.py" for name in
                 ("models", "experiments", "campaign", "training", "torch_data", "reproducibility", "metrics",
                  "partitions", "preprocessing", "tracking", "data")]
COLORS = {"cnn": "#2a78d6", "lstm": "#eb6834"}
REFERENCE_GRAY = "#6b6b6b"
SHORT = {"WALKING": "WALK", "WALKING_UPSTAIRS": "UP", "WALKING_DOWNSTAIRS": "DOWN", "SITTING": "SIT",
         "STANDING": "STAND", "LAYING": "LAY"}


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trainable(campaign: Campaign):
    return [e for e in campaign.experiments if e.trainable]


def late(campaign: Campaign):
    return [e for e in campaign.experiments if not e.trainable]


# --- Verification -----------------------------------------------------------------------------------------


def _same_training_code(commits: set[str]) -> tuple[bool, str]:
    commits = sorted(c for c in commits if c)
    try:
        reference = commits[0]
        differing = [c[:7] for c in commits[1:] if subprocess.run(
            ["git", "diff", "--quiet", reference, c, "--", *TRAINING_CODE], cwd=PROJECT_ROOT).returncode != 0]
    except (IndexError, OSError):
        return False, "commits unavailable"
    return not differing, f"commits {[c[:7] for c in commits]}; differing training code: {differing or 'none'}"


def verify_campaign(campaign: Campaign, labels: np.ndarray, subjects: np.ndarray) -> pd.DataFrame:
    """Completeness and consistency of every run; `labels` and `subjects` are those of the local validation set."""
    rows = []

    def check(name, failures, detail=""):
        rows.append({"check": name, "passed": not failures, "detail": "; ".join(failures[:5]) if failures else detail})

    status = campaign.status_table()
    trained = status[status["configuration"] != "late fusion"]
    incomplete = [f"{r.experiment} {r.stage} seed{r.seed}" for r in status.itertuples() if r.status != "done"]
    check("executions completed", incomplete or ([] if len(trained) == 196 and len(status) == 202 else ["count"]),
          f"{len(trained)} trainings + {len(status) - len(trained)} late fusions, all completed")

    errors = {k: [] for k in ("config", "environment", "parameters", "history", "metrics", "predictions", "selection")}
    commits, gpus, max_restore_gap, parameters = set(), set(), 0.0, {}
    for experiment in trainable(campaign):
        for spec in campaign.search_specs(experiment) + campaign.main_specs(experiment):
            directory, name = campaign.run_dir(spec), spec.relative_dir.as_posix()
            config, environment = _json(directory / "config.json"), _json(directory / "environment.json")
            summary = _json(directory / "summary.json")
            expected = {"experiment_id": experiment.id, "input_name": experiment.input_name, "layout": experiment.layout,
                        "seed": spec.seed, "deterministic": True, **campaign.fixed, **spec.params}
            if any(config.get(k) != v for k, v in expected.items()) or config.get("notes", {}).get("stage") != spec.stage:
                errors["config"].append(name)
            commits.add(environment.get("commit"))
            gpus.add(environment.get("gpu"))
            if environment.get("device") != "cuda" or environment.get("uncommitted_changes") is not False:
                errors["environment"].append(name)
            parameters.setdefault(experiment.kind, count_parameters(experiment.build()))
            if summary["trainable_parameters"] != parameters[experiment.kind]:
                errors["parameters"].append(name)
            history = pd.read_csv(directory / "history.csv")
            curve = history["validation_macro_f1"].to_numpy()
            best = int(np.argmax(curve)) + 1  # first maximum: strict-improvement rule of the early stopping
            stopped = len(history) < campaign.fixed["max_epochs"]
            if not (summary["best_epoch"] == best and summary["epochs_run"] == len(history)
                    and summary["early_stopped"] == stopped
                    and (not stopped or len(history) - best == campaign.fixed["patience"])):
                errors["history"].append(name)
            max_restore_gap = max(max_restore_gap, abs(curve[best - 1] - summary["validation_macro_f1"]))
            if abs(_json(directory / "validation_metrics.json")["macro_f1"] - summary["validation_macro_f1"]) > 1e-12:
                errors["metrics"].append(name)
            if spec.stage == "main":
                predictions = np.load(directory / "validation_predictions.npz")
                recomputed = classification_metrics(predictions["labels"], predictions["probabilities"].argmax(axis=1))
                if not (np.array_equal(predictions["labels"], labels) and np.array_equal(predictions["subjects"], subjects)
                        and abs(recomputed["macro_f1"] - summary["validation_macro_f1"]) < 1e-12):
                    errors["predictions"].append(name)
        specs = campaign.search_specs(experiment)
        scores = [_json(campaign.run_dir(s) / "summary.json")["validation_macro_f1"] for s in specs]
        selection = _json(campaign.root / experiment.id / "selection.json")
        if (selection["configuration"] != configuration_id(specs[int(np.argmax(scores))].params)
                or sorted(s.seed for s in campaign.main_specs(experiment)) != list(campaign.main_seeds)
                or any(s.seed in campaign.main_seeds for s in specs)):
            errors["selection"].append(experiment.id)

    late_errors = []
    for experiment in late(campaign):
        for seed in campaign.main_seeds:
            components = [np.load(campaign.late_dir(EXPERIMENTS[c], seed) / "validation_predictions.npz")
                          for c in experiment.components]
            p_acc, p_gyro = components[0]["probabilities"], components[1]["probabilities"]
            scores = {w: classification_metrics(labels, (w * p_acc + (1 - w) * p_gyro).argmax(axis=1))["macro_f1"]
                      for w in LATE_FUSION_WEIGHTS}
            best = max(scores.values())
            weight = min((w for w, s in scores.items() if s == best), key=lambda w: abs(w - 0.5))
            summary = _json(campaign.late_dir(experiment, seed) / "summary.json")
            if (summary["weight_accelerometer"] != weight or abs(summary["validation_macro_f1"] - best) > 1e-12
                    or abs(summary["simple_mean_validation_macro_f1"] - scores[0.5]) > 1e-12):
                late_errors.append(f"{experiment.id} seed{seed}")

    check("configurations (fixed settings, grid, seeds, stage)", errors["config"], "196 runs as specified")
    check("environment (GPU, committed code)", errors["environment"] + ([] if gpus == {"Tesla T4"} else [str(gpus)]),
          f"GPU {sorted(gpus)}, no uncommitted change")
    same, detail = _same_training_code(commits)
    check("same training code for every run", [] if same else [detail], detail)
    check("trainable parameters", errors["parameters"], f"{parameters}")
    check("early stopping and histories", errors["history"],
          f"best epoch = first maximum; patience 10; restored-model score equals the best epoch (max gap {max_restore_gap:.1e})")
    check("validation metrics files", errors["metrics"], "summary = validation_metrics.json")
    check("validation predictions (main runs)", errors["predictions"],
          "aligned with the local validation set; macro-F1 recomputed from the probabilities")
    check("hyperparameter selection", errors["selection"],
          "selected configuration = best search score (first in the grid on ties); main seeds 0, 1, 2")
    check("late fusion recomputed", late_errors, "weights, weighted and simple-mean scores identical")
    return pd.DataFrame(rows)


# --- Tables -----------------------------------------------------------------------------------------------


def runs_table(campaign: Campaign) -> pd.DataFrame:
    rows = []
    for experiment in campaign.experiments:
        if experiment.trainable:
            for spec in campaign.search_specs(experiment) + campaign.main_specs(experiment):
                directory = campaign.run_dir(spec)
                summary, environment = _json(directory / "summary.json"), _json(directory / "environment.json")
                rows.append({"experiment": experiment.id, "phase": experiment.phase, "stage": spec.stage,
                             "configuration": configuration_id(spec.params), "seed": spec.seed,
                             "validation_macro_f1": summary["validation_macro_f1"],
                             "validation_accuracy": summary["validation_accuracy"],
                             "best_epoch": summary["best_epoch"], "epochs_run": summary["epochs_run"],
                             "early_stopped": summary["early_stopped"],
                             "training_seconds": summary["training_seconds"],
                             "trainable_parameters": summary["trainable_parameters"], "gpu": environment["gpu"],
                             "commit": environment["commit"][:7]})
        else:
            for seed in MAIN_SEEDS:
                summary = _json(campaign.late_dir(experiment, seed) / "summary.json")
                rows.append({"experiment": experiment.id, "phase": experiment.phase, "stage": "main",
                             "configuration": f"late fusion, w = {summary['weight_accelerometer']}", "seed": seed,
                             "validation_macro_f1": summary["validation_macro_f1"],
                             "validation_accuracy": summary["validation_accuracy"]})
    return pd.DataFrame(rows)


def seed_scores(campaign: Campaign) -> pd.DataFrame:
    """Validation macro-F1 of the main runs: experiments x seeds."""
    return pd.DataFrame({e.id: {s: _json(campaign.late_dir(e, s) / "summary.json")["validation_macro_f1"]
                                for s in MAIN_SEEDS} for e in campaign.experiments}).T


def experiment_summary(campaign: Campaign) -> pd.DataFrame:
    rows = []
    for e in campaign.experiments:
        summaries = [_json(campaign.late_dir(e, s) / "summary.json") for s in MAIN_SEEDS]
        scores = [s["validation_macro_f1"] for s in summaries]
        row = {"experiment": e.id, "phase": e.phase, "architecture": e.architecture, "strategy": e.strategy,
               "input": e.input_name or "+".join(e.components),
               "validation_macro_f1_mean": float(np.mean(scores)), "validation_macro_f1_std": float(np.std(scores, ddof=1)),
               "validation_accuracy_mean": float(np.mean([s["validation_accuracy"] for s in summaries]))}
        if e.trainable:
            inference = [_json(campaign.late_dir(e, s) / "inference.json") for s in MAIN_SEEDS]
            row.update({"selected": _json(campaign.root / e.id / "selection.json")["configuration"],
                        "trainable_parameters": summaries[0]["trainable_parameters"],
                        "epochs_mean": float(np.mean([s["epochs_run"] for s in summaries])),
                        "best_epoch_mean": float(np.mean([s["best_epoch"] for s in summaries])),
                        "training_seconds_mean_gpu": float(np.mean([s["training_seconds"] for s in summaries])),
                        "seconds_per_epoch_gpu": float(np.mean([s["training_seconds"] / s["epochs_run"] for s in summaries])),
                        "inference_ms_per_window_gpu_indicative": float(np.median([i["milliseconds_per_window"] for i in inference]))})
        else:
            components = [_json(campaign.late_dir(EXPERIMENTS[c], 0) / "summary.json") for c in e.components]
            row.update({"selected": "weights " + ", ".join(str(s["weight_accelerometer"]) for s in summaries),
                        "trainable_parameters": sum(c["trainable_parameters"] for c in components),
                        "simple_mean_validation_macro_f1_mean": float(np.mean([s["simple_mean_validation_macro_f1"] for s in summaries]))})
        rows.append(row)
    return pd.DataFrame(rows)


def per_subject_table(campaign: Campaign) -> pd.DataFrame:
    """Validation macro-F1 per participant (mean over the three seeds): experiments x participants."""
    rows = {}
    for e in campaign.experiments:
        values = [_json(campaign.late_dir(e, s) / "validation_metrics.json")["macro_f1_per_subject"] for s in MAIN_SEEDS]
        rows[e.id] = pd.DataFrame(values).astype(float).mean()
    table = pd.DataFrame(rows).T
    table.columns = [f"participant {c}" for c in table.columns]
    return table


def per_class_table(campaign: Campaign) -> pd.DataFrame:
    rows = {}
    for e in campaign.experiments:
        values = [_json(campaign.late_dir(e, s) / "validation_metrics.json")["f1_per_class"] for s in MAIN_SEEDS]
        rows[e.id] = pd.DataFrame(values).mean()
    return pd.DataFrame(rows).T.reindex(columns=list(CLASS_NAMES))


def architecture_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """CNN vs LSTM for each strategy (protocol, H3): means over seeds and difference CNN - LSTM."""
    s = summary.set_index("experiment")
    pairs = [("mono, accelerometer", "E01", "E03"), ("mono, gyroscope", "E02", "E04"), ("early fusion", "E05", "E06"),
             ("intermediate fusion", "E07", "E08"), ("late fusion", "E09", "E10"),
             ("VGS, P01", "VGS-CNN-P01", "VGS-LSTM-P01")]
    rows = [{"comparison": name, "cnn": c, "lstm": l,
             "cnn_mean": s.loc[c, "validation_macro_f1_mean"], "cnn_std": s.loc[c, "validation_macro_f1_std"],
             "lstm_mean": s.loc[l, "validation_macro_f1_mean"], "lstm_std": s.loc[l, "validation_macro_f1_std"]}
            for name, c, l in pairs]
    cnn_vgs = s.loc[[f"VGS-CNN-{p}" for p in PARTITIONS], "validation_macro_f1_mean"]
    lstm_vgs = s.loc[[f"VGS-LSTM-{p}" for p in PARTITIONS], "validation_macro_f1_mean"]
    rows.append({"comparison": "VGS, mean of the 10 partitions", "cnn": "VGS-CNN", "lstm": "VGS-LSTM",
                 "cnn_mean": cnn_vgs.mean(), "cnn_std": cnn_vgs.std(ddof=1), "lstm_mean": lstm_vgs.mean(),
                 "lstm_std": lstm_vgs.std(ddof=1)})
    table = pd.DataFrame(rows)
    table["difference_cnn_minus_lstm"] = table["cnn_mean"] - table["lstm_mean"]
    return table


def fusion_comparison(summary: pd.DataFrame, b01: float) -> pd.DataFrame:
    """Strategies of each architecture (H1, H2, H4): validation scores, capacity, difference with the best mono-view."""
    s = summary.set_index("experiment")
    rows = []
    for architecture, ids in {"cnn": ("E01", "E02", "E05", "E07", "E09"), "lstm": ("E03", "E04", "E06", "E08", "E10")}.items():
        best_mono = max(ids[:2], key=lambda i: s.loc[i, "validation_macro_f1_mean"])
        for i in ids:
            rows.append({"architecture": architecture, "experiment": i, "strategy": s.loc[i, "strategy"],
                         "input": s.loc[i, "input"], "trainable_parameters": int(s.loc[i, "trainable_parameters"]),
                         "validation_macro_f1_mean": s.loc[i, "validation_macro_f1_mean"],
                         "validation_macro_f1_std": s.loc[i, "validation_macro_f1_std"],
                         "difference_with_best_mono": s.loc[i, "validation_macro_f1_mean"] - s.loc[best_mono, "validation_macro_f1_mean"],
                         "difference_with_b01": s.loc[i, "validation_macro_f1_mean"] - b01})
    return pd.DataFrame(rows)


def vgs_analysis(campaign: Campaign, summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partitions table (cohesion and validation scores) and statistics of H6 / H7 on the validation set.

    Pre-registered on the validation set (protocol, section 5.5): Spearman correlation between S(P) and the mean
    validation macro-F1 (H7). Reported here on the validation set and repeated on the test set in Phase 11:
    Friedman test with seeds as blocks (H6); exploratory: mixed partitions only, aligned-axes partitions.
    """
    cohesion = pd.read_csv(COHESION_PATH).set_index("partition")["Pearson"]
    scores = seed_scores(campaign)
    s = summary.set_index("experiment")
    table = pd.DataFrame({"partition": list(PARTITIONS),
                          "type": ["natural" if p == "P01" else "mixed, aligned axes" if p in ALIGNED_AXES_PARTITIONS
                                   else "mixed" for p in PARTITIONS],
                          "cohesion_S": [cohesion[p] for p in PARTITIONS]})
    table["cohesion_rank"] = table["cohesion_S"].rank(ascending=False).astype(int)
    statistics = []
    for architecture in ("cnn", "lstm"):
        ids = [f"VGS-{architecture.upper()}-{p}" for p in PARTITIONS]
        means = s.loc[ids, "validation_macro_f1_mean"].to_numpy()
        table[f"{architecture}_mean"] = means
        table[f"{architecture}_std"] = s.loc[ids, "validation_macro_f1_std"].to_numpy()
        table[f"{architecture}_rank"] = pd.Series(means).rank(ascending=False).astype(int).to_numpy()
        friedman = friedman_test(scores.loc[ids].to_numpy().T)  # blocks = seeds, treatments = partitions
        h7 = spearman_exact(table["cohesion_S"], means)
        mixed = spearman_exact(table["cohesion_S"][1:], means[1:])
        aligned = [i for i, p in enumerate(PARTITIONS) if p in ALIGNED_AXES_PARTITIONS]
        others = [i for i, p in enumerate(PARTITIONS) if p not in ALIGNED_AXES_PARTITIONS and p != "P01"]
        axes = permutation_mean_difference(means[aligned], means[others])
        statistics += [
            {"architecture": architecture, "analysis": "H6: Friedman, blocks = 3 seeds, 10 partitions",
             "statistic": friedman["statistic"], "p_value": friedman["p_permutation"],
             "detail": f"chi-square p = {friedman['p_chi2']:.4f}; Kendall W = {friedman['kendall_w']:.3f}"},
            {"architecture": architecture, "analysis": "H6: rank of P01 (1 = best)", "statistic": float(table.loc[0, f'{architecture}_rank']),
             "p_value": np.nan, "detail": f"P_val = {list(PARTITIONS)[int(np.argmax(means))]}"},
            {"architecture": architecture, "analysis": "H6: spread of partition means vs seed spread",
             "statistic": float(np.std(means, ddof=1)), "p_value": np.nan,
             "detail": f"std of the 10 means {np.std(means, ddof=1):.4f}; mean within-partition seed std "
                       f"{table[f'{architecture}_std'].mean():.4f}"},
            {"architecture": architecture, "analysis": "H7: Spearman S(P) vs mean validation macro-F1 (n = 10)",
             "statistic": h7["rho"], "p_value": h7["p_value"], "detail": "exact permutation p-value (10! pairings)"},
            {"architecture": architecture, "analysis": "H7 exploratory: 9 mixed partitions",
             "statistic": mixed["rho"], "p_value": mixed["p_value"], "detail": "exact permutation p-value (9! pairings)"},
            {"architecture": architecture, "analysis": "Exploratory: aligned axes (P02, P06, P10) - other mixed",
             "statistic": axes["difference"], "p_value": axes["p_value"], "detail": f"exact permutation over {axes['splits']} splits"},
        ]
    return table, pd.DataFrame(statistics)


# --- Decisions of the final evaluation --------------------------------------------------------------------


def frozen_selection(campaign: Campaign, summary: pd.DataFrame) -> dict:
    """Every choice needed by Phase 11, made on the validation set only (protocol, sections 7 and 9.1)."""
    s = summary.set_index("experiment")

    def best(ids):
        available = [i for i in ids if i in s.index]
        return max(available, key=lambda i: s.loc[i, "validation_macro_f1_mean"]) if available else None

    experiments = {}
    for e in campaign.experiments:
        runs = {}
        for seed in MAIN_SEEDS:
            directory = campaign.late_dir(e, seed)
            summary_json = _json(directory / "summary.json")
            runs[str(seed)] = {"run": directory.relative_to(campaign.root).as_posix(),
                               "validation_macro_f1": summary_json["validation_macro_f1"],
                               "validation_predictions_sha256": sha256(directory / "validation_predictions.npz")}
            if e.trainable:
                runs[str(seed)]["best_epoch"] = summary_json["best_epoch"]
            else:
                runs[str(seed)]["weight_accelerometer"] = summary_json["weight_accelerometer"]
        entry = {"phase": e.phase, "architecture": e.architecture, "strategy": e.strategy, "seeds": runs}
        if e.trainable:
            entry.update({"input": e.input_name, "layout": e.layout,
                          "hyperparameters": _json(campaign.root / e.id / "selection.json")["hyperparameters"]})
        else:
            entry["components"] = list(e.components)
        experiments[e.id] = entry
    vgs = {a: [f"VGS-{a.upper()}-{p}" for p in PARTITIONS] for a in ("cnn", "lstm")}
    networks = [e.id for e in campaign.experiments]
    b01 = _json(B01_SELECTION)
    return {
        "frozen_on": "validation set only, before any evaluation on the test set",
        "test_set": "official UCI HAR test set (9 participants), evaluated once in Phase 11",
        "experiments": experiments,
        "selected": {
            "best_mono": {"cnn": best(["E01", "E02"]), "lstm": best(["E03", "E04"])},
            "best_fusion": {"cnn": best(["E05", "E07", "E09"]), "lstm": best(["E06", "E08", "E10"])},
            "p_val": {a: best(ids).split("-")[-1] if best(ids) else None for a, ids in vgs.items()},
            "p_stat": "P01",
            "best_network": best(networks),
        },
        "b01": {"family": b01["family"], "configuration": b01["configuration"], "C": 0.1,
                "validation_macro_f1": b01["validation_macro_f1_mean"]},
    }


# --- Figures ----------------------------------------------------------------------------------------------


def _style(ax):
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_experiments(scores: pd.DataFrame, summary: pd.DataFrame, b01: float, path: Path) -> None:
    order = ["E01", "E03", "E02", "E04", "E05", "E06", "E07", "E08", "E09", "E10"]
    s = summary.set_index("experiment")
    names = {"mono": {"acc": "acc", "gyro": "gyro"}, "early": "early", "intermediate": "intermediate", "late": "late"}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for x, i in enumerate(order):
        architecture = s.loc[i, "architecture"]
        values = scores.loc[i].to_numpy()
        ax.scatter(np.full(3, x), values, s=22, color=COLORS[architecture], alpha=0.55, linewidths=0, zorder=3)
        ax.hlines(values.mean(), x - 0.3, x + 0.3, color=COLORS[architecture], linewidth=2, zorder=4)
    ax.axhline(b01, color=REFERENCE_GRAY, linestyle="--", linewidth=1, zorder=2)
    ax.annotate(f"B01 {b01:.3f}", (-0.5, b01), xytext=(2, -11), textcoords="offset points", ha="left",
                fontsize=8, color="#4a4a4a")
    labels = []
    for i in order:
        strategy = s.loc[i, "strategy"]
        label = names[strategy][s.loc[i, "input"]] if strategy == "mono" else names[strategy]
        labels.append(f"{i}\n{label}")
    ax.set_xticks(range(len(order)), labels, fontsize=8)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("validation macro-F1")
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=a.upper()) for a, c in COLORS.items()]
    handles.append(plt.Line2D([], [], color=REFERENCE_GRAY, linestyle="--", label="B01"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Validation macro-F1 of E01–E10 (points: seeds 0–2; bar: mean)", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_vgs(scores: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for offset, architecture in ((-0.15, "cnn"), (0.15, "lstm")):
        for x, p in enumerate(PARTITIONS):
            values = scores.loc[f"VGS-{architecture.upper()}-{p}"].to_numpy()
            left.scatter(np.full(3, x + offset), values, s=16, color=COLORS[architecture], alpha=0.5, linewidths=0, zorder=3)
            left.hlines(values.mean(), x + offset - 0.12, x + offset + 0.12, color=COLORS[architecture], linewidth=2, zorder=4)
        right.scatter(table["cohesion_S"], table[f"{architecture}_mean"], s=30, color=COLORS[architecture],
                      label=f"VGS-{architecture.upper()}", zorder=3)
    offsets = {"P02": (3, -10), "P03": (-3, 6), "P05": (-16, 4), "P08": (-4, -11), "P09": (2, 5)}
    for row in table.itertuples():
        right.annotate(row.partition, (row.cohesion_S, row.cnn_mean), xytext=offsets.get(row.partition, (3, 4)),
                       textcoords="offset points", fontsize=7, color="#4a4a4a")
    left.set_xticks(range(len(PARTITIONS)), list(PARTITIONS), fontsize=8)
    left.set_ylabel("validation macro-F1")
    left.set_title("Partitions (points: seeds; bar: mean)", fontsize=10)
    right.set_xlabel("cohesion S(P), training participants (Phase 2.4)")
    right.set_ylabel("mean validation macro-F1")
    right.set_title("Cohesion vs performance (H7)", fontsize=10)
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=f"VGS-{a.upper()}") for a, c in COLORS.items()]
    left.legend(handles=handles, frameon=False, fontsize=8, loc="lower left")
    for ax in (left, right):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(per_class: pd.DataFrame, path: Path) -> None:
    ids = [f"E{k:02d}" for k in range(1, 11)]
    data = per_class.loc[ids]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    image = ax.imshow(data.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (r, c), value in np.ndenumerate(data.to_numpy()):
        ax.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=7.5, color="white" if value > 0.6 else "#1a1a1a")
    ax.set_xticks(range(data.shape[1]), [SHORT[c] for c in data.columns], fontsize=8)
    ax.set_yticks(range(len(ids)), ids, fontsize=8)
    ax.set_title("Validation F1 per activity (mean over seeds)", fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Entry point ------------------------------------------------------------------------------------------


def analyse(source: Path, work: Path, tables: Path = TABLES, figures: Path = FIGURES,
            frozen_path: Path | None = FROZEN_PATH, validation: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Extract the export into `work`, verify it, write the tables, figures and the frozen decisions."""
    if validation is None:
        from multiview_har.torch_data import load_verified_arrays
        arrays = load_verified_arrays()
        validation = (arrays["validation_labels"], arrays["validation_subjects"])
    campaign = Campaign({}, extract(source, Path(work)), device="cpu", log=lambda *_: None)
    tables, figures = Path(tables), Path(figures)
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    checks = verify_campaign(campaign, *validation)
    checks.to_csv(tables / "verification.csv", index=False)
    if not checks["passed"].all():
        raise RuntimeError(f"verification failed:\n{checks[~checks['passed']].to_string()}")
    b01 = b01_reference(B01_SELECTION)
    summary = experiment_summary(campaign)
    scores = seed_scores(campaign)
    per_class = per_class_table(campaign)
    vgs, vgs_statistics = vgs_analysis(campaign, summary)
    runs_table(campaign).to_csv(tables / "runs.csv", index=False)
    summary.to_csv(tables / "summary.csv", index=False)
    scores.rename(columns=lambda s: f"seed{s}").to_csv(tables / "validation_macro_f1_by_seed.csv", index_label="experiment")
    per_subject_table(campaign).to_csv(tables / "validation_macro_f1_per_subject.csv", index_label="experiment")
    per_class.to_csv(tables / "validation_f1_per_class.csv", index_label="experiment")
    architecture_comparison(summary).to_csv(tables / "architecture_comparison.csv", index=False)
    fusion_comparison(summary, b01).to_csv(tables / "fusion_comparison.csv", index=False)
    vgs.to_csv(tables / "vgs_partitions.csv", index=False)
    vgs_statistics.to_csv(tables / "vgs_statistics.csv", index=False)
    plot_experiments(scores, summary, b01, figures / "validation_macro_f1_experiments.png")
    plot_vgs(scores, vgs, figures / "vgs_partitions_validation.png")
    plot_per_class(per_class, figures / "validation_f1_per_activity.png")
    frozen = frozen_selection(campaign, summary)
    if frozen_path is not None:
        Path(frozen_path).parent.mkdir(parents=True, exist_ok=True)
        # LF line endings on every system: the SHA-256 of the file equals that of the versioned file
        Path(frozen_path).write_bytes((json.dumps(frozen, indent=2) + "\n").encode("utf-8"))
    return {"checks": checks, "summary": summary, "vgs": vgs, "vgs_statistics": vgs_statistics, "frozen": frozen}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path, help="campaign export (zip or directory)")
    parser.add_argument("--work", type=Path, default=PROJECT_ROOT / "results" / "runs" / "campaign_analysis",
                        help="working copy of the light files (not versioned)")
    args = parser.parse_args()
    result = analyse(args.source, args.work)
    print(result["checks"].to_string(index=False))
    print(f"frozen decisions: {FROZEN_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
