"""Statistical analysis of the final evaluation (Phases 11 and 12), following the plan frozen before the test
(protocol, section 9.1).

Inputs: the output of `final_evaluation` (directory or zip), the frozen decisions and the validation summary of
Phases 6 to 10. Outputs:
- results/tables/phase11/: test results per experiment, per participant, per activity; inference costs;
- results/tables/phase12/: pre-registered comparisons (Wilcoxon, Holm), VGS tests (Friedman, Spearman),
  exploratory analyses, variability between participants and seeds;
- results/figures/phase11_12/: test macro-F1 per experiment, per participant, VGS, cost vs performance.

Usage:  python -m multiview_har.final_analysis results/runs/phase11.zip
"""

import argparse
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from multiview_har.campaign_analysis import COHESION_PATH, COLORS, FROZEN_PATH, REFERENCE_GRAY, TABLES as PHASE6_10
from multiview_har.data import PROJECT_ROOT
from multiview_har.experiments import EXPERIMENTS
from multiview_har.partitions import ALIGNED_AXES_PARTITIONS, PARTITIONS
from multiview_har.stats import (bootstrap_mean_ci, friedman_test, holm, permutation_mean_difference, spearman_exact,
                                 wilcoxon_signed_rank_exact)

TABLES_11 = PROJECT_ROOT / "results" / "tables" / "phase11"
TABLES_12 = PROJECT_ROOT / "results" / "tables" / "phase12"
FIGURES = PROJECT_ROOT / "results" / "figures" / "phase11_12"
ALPHA = 0.05
B01_COLOR = "#1baf7a"


def locate(source: Path, work: Path) -> Path:
    """Directory holding test_runs.csv: `source` itself, or extracted from a zip into `work` (safe paths only)."""
    source = Path(source)
    if source.is_dir():
        return next(p.parent for p in source.rglob("test_runs.csv"))
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for name in archive.namelist():
            target = (work / name).resolve()
            if not target.is_relative_to(work.resolve()):
                raise ValueError(f"unsafe path in the archive: {name}")
        archive.extractall(work)
    return next(p.parent for p in work.rglob("test_runs.csv"))


# --- Test results -----------------------------------------------------------------------------------------


def _family(experiment: str) -> dict:
    if experiment == "B01":
        return {"architecture": "features", "strategy": "baseline"}
    e = EXPERIMENTS[experiment]
    return {"architecture": e.architecture, "strategy": e.strategy}


def test_summary(runs: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Test macro-F1 per experiment (mean and std over the seeds) next to the validation score."""
    grouped = runs.groupby("experiment", sort=False)
    table = pd.DataFrame({"test_macro_f1_mean": grouped["macro_f1"].mean(), "test_macro_f1_std": grouped["macro_f1"].std(ddof=1),
                          "test_accuracy_mean": grouped["accuracy"].mean(), "seeds": grouped["macro_f1"].size()})
    if "simple_mean_macro_f1" in runs:
        table["test_simple_mean_macro_f1_mean"] = grouped["simple_mean_macro_f1"].mean()
    v = validation.set_index("experiment")["validation_macro_f1_mean"]
    table["validation_macro_f1_mean"] = [v.get(e, np.nan) for e in table.index]
    table["validation_minus_test"] = table["validation_macro_f1_mean"] - table["test_macro_f1_mean"]
    table.insert(0, "architecture", [_family(e)["architecture"] for e in table.index])
    table.insert(1, "strategy", [_family(e)["strategy"] for e in table.index])
    return table.reset_index()


def participant_matrix(per_subject: pd.DataFrame) -> pd.DataFrame:
    """Macro-F1 per test participant, mean over the seeds: experiments x participants (unit of the tests)."""
    return per_subject.groupby(["experiment", "participant"], sort=False)["macro_f1"].mean().unstack("participant")


# --- Pre-registered comparisons ---------------------------------------------------------------------------


def families(frozen: dict) -> dict[str, list[tuple[str, str]]]:
    selected = frozen["selected"]
    best_fusion, best_mono, p_val = selected["best_fusion"], selected["best_mono"], selected["p_val"]
    result = {
        "H1": [("E01", "E02"), ("E03", "E04")],
        "H2": [(best_fusion["cnn"], best_mono["cnn"]), (best_fusion["lstm"], best_mono["lstm"])],
        "H3": [("E01", "E03"), ("E02", "E04"), ("E05", "E06"), ("E07", "E08"), ("E09", "E10"),
               ("VGS-CNN-P01", "VGS-LSTM-P01")],
        "H4": [("E07", "E05"), ("E07", "E09"), ("E08", "E06"), ("E08", "E10")],
        "H6 secondary": [(f"VGS-{a.upper()}-{p_val[a]}", f"VGS-{a.upper()}-P01") for a in ("cnn", "lstm")
                         if p_val.get(a) and p_val[a] != "P01"],
        "B01 (secondary)": [(selected["best_network"], "B01")],
    }
    return {name: [(a, b) for a, b in pairs if a and b] for name, pairs in result.items()}


def paired_comparison(matrix: pd.DataFrame, a: str, b: str, seed: int = 0) -> dict:
    differences = (matrix.loc[a] - matrix.loc[b]).to_numpy(dtype=float)
    test = wilcoxon_signed_rank_exact(differences)
    low, high = bootstrap_mean_ci(differences, seed=seed)
    return {"model_a": a, "model_b": b, "mean_a": float(matrix.loc[a].mean()), "mean_b": float(matrix.loc[b].mean()),
            "difference": float(differences.mean()), "ci95_low": low, "ci95_high": high,
            "participants_a_better": int((differences > 0).sum()), "participants_b_better": int((differences < 0).sum()),
            "n": test["n"], "w_plus": test["w_plus"], "p_value": test["p_value"]}


def comparisons(matrix: pd.DataFrame, frozen: dict) -> pd.DataFrame:
    rows = []
    for family, pairs in families(frozen).items():
        pairs = [(a, b) for a, b in pairs if a in matrix.index and b in matrix.index]
        if not pairs:
            continue
        results = [paired_comparison(matrix, a, b) for a, b in pairs]
        adjusted = holm([r["p_value"] for r in results])
        for r, p in zip(results, adjusted):
            rows.append({"family": family, **r, "p_holm": float(p), "significant": bool(p < ALPHA)})
    return pd.DataFrame(rows)


def _seed_matrix(runs: pd.DataFrame, ids: list[str]) -> np.ndarray:
    """Test macro-F1 of the main runs: blocks = seeds (rows) x treatments = experiments (columns)."""
    table = runs[runs["experiment"].isin(ids)].pivot(index="seed", columns="experiment", values="macro_f1")
    return table[ids].to_numpy()


def vgs_tests(runs: pd.DataFrame, matrix: pd.DataFrame, frozen: dict, validation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H6 (Friedman on the test set, blocks = seeds; Holm over the two architectures), rank of P01, H7 on the
    validation set (pre-registered) and on the test set (secondary), exploratory analyses."""
    cohesion = pd.read_csv(COHESION_PATH).set_index("partition")["Pearson"]
    v = validation.set_index("experiment")["validation_macro_f1_mean"]
    partitions = list(PARTITIONS)
    table = pd.DataFrame({"partition": partitions, "cohesion_S": [cohesion[p] for p in partitions]})
    statistics, friedman_rows = [], []
    for architecture in ("cnn", "lstm"):
        ids = [f"VGS-{architecture.upper()}-{p}" for p in partitions]
        if not set(ids) <= set(runs["experiment"]):
            continue
        test_means = runs[runs["experiment"].isin(ids)].groupby("experiment")["macro_f1"].mean()[ids].to_numpy()
        validation_means = np.array([v[i] for i in ids])
        table[f"{architecture}_validation_mean"] = validation_means
        table[f"{architecture}_test_mean"] = test_means
        table[f"{architecture}_test_std"] = runs[runs["experiment"].isin(ids)].groupby("experiment")["macro_f1"].std(ddof=1)[ids].to_numpy()
        table[f"{architecture}_test_rank"] = pd.Series(test_means).rank(ascending=False).astype(int).to_numpy()
        friedman = friedman_test(_seed_matrix(runs, ids))
        friedman_rows.append({"architecture": architecture, **friedman})
        by_participant = friedman_test(matrix.loc[ids].to_numpy().T)
        h7_validation = spearman_exact(table["cohesion_S"], validation_means)
        h7_test = spearman_exact(table["cohesion_S"], test_means)
        aligned = [i for i, p in enumerate(partitions) if p in ALIGNED_AXES_PARTITIONS]
        others = [i for i, p in enumerate(partitions) if p not in ALIGNED_AXES_PARTITIONS and p != "P01"]
        axes = permutation_mean_difference(test_means[aligned], test_means[others])
        statistics += [
            {"architecture": architecture, "analysis": "H6 secondary: rank of P01 on the test set (1 = best)",
             "statistic": float(table.loc[0, f"{architecture}_test_rank"]), "p_value": np.nan, "status": "descriptive"},
            {"architecture": architecture, "analysis": "H7: Spearman S(P) vs mean validation macro-F1 (pre-registered)",
             "statistic": h7_validation["rho"], "p_value": h7_validation["p_value"], "status": "confirmatory"},
            {"architecture": architecture, "analysis": "H7: Spearman S(P) vs mean test macro-F1",
             "statistic": h7_test["rho"], "p_value": h7_test["p_value"], "status": "secondary"},
            {"architecture": architecture, "analysis": "Friedman, blocks = 9 participants (seed means)",
             "statistic": by_participant["statistic"], "p_value": by_participant["p_permutation"],
             "status": f"exploratory (Kendall W = {by_participant['kendall_w']:.3f})"},
            {"architecture": architecture, "analysis": "Aligned axes (P02, P06, P10) - other mixed partitions, test",
             "statistic": axes["difference"], "p_value": axes["p_value"], "status": "exploratory"},
        ]
    friedman = pd.DataFrame(friedman_rows)
    if len(friedman):
        friedman["p_holm"] = holm(friedman["p_permutation"])
        friedman["significant"] = friedman["p_holm"] < ALPHA
    return table, pd.concat([friedman.assign(analysis="H6: Friedman, blocks = 3 seeds (test)"), pd.DataFrame(statistics)],
                            ignore_index=True)


def variability(runs: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    """Spread between seeds (std of the test macro-F1 over the 3 seeds) and between participants (std of the
    seed-averaged per-participant macro-F1), with the hardest and easiest participants."""
    seeds = runs.groupby("experiment", sort=False)["macro_f1"].std(ddof=1)
    rows = []
    for experiment in matrix.index:
        values = matrix.loc[experiment]
        rows.append({"experiment": experiment, "seed_std": seeds.get(experiment, np.nan),
                     "participant_std": float(values.std(ddof=1)), "participant_min": float(values.min()),
                     "hardest_participant": int(values.idxmin()), "participant_max": float(values.max()),
                     "easiest_participant": int(values.idxmax())})
    return pd.DataFrame(rows)


def per_class_summary(classes: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in classes.columns if c not in ("run", "experiment", "seed")]
    return classes.groupby("experiment", sort=False)[columns].mean()


def cost_table(costs: pd.DataFrame, validation: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """H5: capacity, training cost (campaign, same GPU), inference cost (same session), test macro-F1."""
    inference = costs.pivot_table(index="experiment", columns="device", values="milliseconds_per_window", sort=False)
    inference.columns = [f"inference_ms_per_window_{c}" for c in inference.columns]
    v = validation.set_index("experiment")
    rows = []
    for experiment in summary["experiment"]:
        row = {"experiment": experiment}
        if experiment in v.index:
            for column in ("trainable_parameters", "seconds_per_epoch_gpu", "training_seconds_mean_gpu", "epochs_mean"):
                row[column] = v.loc[experiment].get(column, np.nan)
        if experiment in inference.index:
            row.update(inference.loc[experiment].to_dict())
        row["test_macro_f1_mean"] = summary.set_index("experiment").loc[experiment, "test_macro_f1_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


# --- Figures ----------------------------------------------------------------------------------------------


def _style(ax):
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_test(runs: pd.DataFrame, frozen: dict, path: Path) -> None:
    p_val = frozen["selected"]["p_val"]
    order = [e for e in ["E01", "E03", "E02", "E04", "E05", "E06", "E07", "E08", "E09", "E10", "VGS-CNN-P01",
                         "VGS-LSTM-P01", f"VGS-CNN-{p_val.get('cnn')}", f"VGS-LSTM-{p_val.get('lstm')}"]
             if e in set(runs["experiment"])]
    order = list(dict.fromkeys(order))
    fig, ax = plt.subplots(figsize=(max(7.0, 0.75 * len(order) + 1.5), 4.3))
    for x, experiment in enumerate(order):
        values = runs.loc[runs["experiment"] == experiment, "macro_f1"].to_numpy()
        color = COLORS[EXPERIMENTS[experiment].architecture]
        ax.scatter(np.full(len(values), x), values, s=22, color=color, alpha=0.55, linewidths=0, zorder=3)
        ax.hlines(values.mean(), x - 0.3, x + 0.3, color=color, linewidth=2, zorder=4)
    if "B01" in set(runs["experiment"]):
        b01 = float(runs.loc[runs["experiment"] == "B01", "macro_f1"].iloc[0])
        ax.axhline(b01, color=REFERENCE_GRAY, linestyle="--", linewidth=1, zorder=2)
        ax.annotate(f"B01 {b01:.3f}", (len(order) - 0.5, b01), xytext=(0, 3), textcoords="offset points", ha="right",
                    fontsize=8, color="#4a4a4a")
    labels = [e.replace("VGS-", "VGS-\n") if e.startswith("VGS") else e for e in order]
    ax.set_xticks(range(len(order)), labels, fontsize=7.5)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("test macro-F1")
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=a.upper()) for a, c in COLORS.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Test macro-F1 (points: seeds 0–2; bar: mean)", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_participants(matrix: pd.DataFrame, path: Path) -> None:
    rows = [e for e in ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E10", "VGS-CNN-P01",
                        "VGS-LSTM-P01", "B01"] if e in matrix.index]
    data = matrix.loc[rows]
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(rows) + 1.4))
    image = ax.imshow(data.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (r, c), value in np.ndenumerate(data.to_numpy()):
        ax.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if value > 0.6 else "#1a1a1a")
    ax.set_xticks(range(data.shape[1]), [str(c) for c in data.columns], fontsize=8)
    ax.set_xlabel("test participant")
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.set_title("Test macro-F1 per participant (mean over seeds)", fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_vgs(table: pd.DataFrame, path: Path) -> None:
    architectures = [a for a in ("cnn", "lstm") if f"{a}_test_mean" in table]
    fig, axes = plt.subplots(1, len(architectures), figsize=(5.2 * len(architectures), 4), squeeze=False)
    for ax, architecture in zip(axes[0], architectures):
        ax.scatter(table[f"{architecture}_validation_mean"], table[f"{architecture}_test_mean"], s=30,
                   color=COLORS[architecture], zorder=3)
        for row in table.itertuples():
            ax.annotate(row.partition, (getattr(row, f"{architecture}_validation_mean"), getattr(row, f"{architecture}_test_mean")),
                        xytext=(3, 3), textcoords="offset points", fontsize=7, color="#4a4a4a")
        ax.set_xlabel("mean validation macro-F1")
        ax.set_ylabel("mean test macro-F1")
        ax.set_title(f"VGS-{architecture.upper()}: partitions, validation vs test", fontsize=10)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_costs(costs: pd.DataFrame, path: Path) -> None:
    column = "inference_ms_per_window_cpu"
    data = costs.dropna(subset=[column])
    offsets = {"E01": (4, 3), "E05": (4, -9), "E02": (4, 3), "E06": (4, 3), "E03": (4, 3), "E04": (4, 3),
               "E07": (-14, 6), "E09": (4, 4), "E08": (-6, 6), "E10": (4, -10), "B01": (4, 3)}
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for row in data.itertuples():
        architecture = "b01" if row.experiment == "B01" else EXPERIMENTS[row.experiment].architecture
        color = B01_COLOR if architecture == "b01" else COLORS[architecture]
        vgs = row.experiment.startswith("VGS")
        ax.scatter(getattr(row, column), row.test_macro_f1_mean, s=18 if vgs else 28, color=color,
                   alpha=0.45 if vgs else 1.0, linewidths=0, zorder=3)
        if row.experiment in offsets:
            ax.annotate(row.experiment, (getattr(row, column), row.test_macro_f1_mean), xytext=offsets[row.experiment],
                        textcoords="offset points", fontsize=7, color="#4a4a4a")
    for architecture in ("cnn", "lstm"):  # one label per group of 10 partitions
        group = data[data["experiment"].str.startswith(f"VGS-{architecture.upper()}")]
        if len(group):
            anchor, offset = (((group[column].max(), group["test_macro_f1_mean"].mean()), (6, 0)) if architecture == "cnn"
                              else ((group[column].min(), group["test_macro_f1_mean"].min()), (0, -12)))
            ax.annotate(f"VGS-{architecture.upper()} (10 partitions)", anchor, xytext=offset, textcoords="offset points",
                        fontsize=7, color=COLORS[architecture], va="center")
    ax.set_xlabel("CPU inference time per window (ms; 4 threads, batch 256)")
    ax.set_ylabel("mean test macro-F1")
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=a.upper()) for a, c in COLORS.items()]
    handles.append(plt.Line2D([], [], color=B01_COLOR, marker="o", linestyle="", label="B01 (features included)"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Performance vs inference cost (same CPU, same session)", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Entry point ------------------------------------------------------------------------------------------


def analyse(source: Path, work: Path, frozen: dict | None = None, validation: pd.DataFrame | None = None,
            tables_11: Path = TABLES_11, tables_12: Path = TABLES_12, figures: Path = FIGURES) -> dict:
    directory = locate(source, work)
    frozen = frozen if frozen is not None else json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    validation = validation if validation is not None else pd.read_csv(PHASE6_10 / "summary.csv")
    runs = pd.read_csv(directory / "test_runs.csv")
    per_subject = pd.read_csv(directory / "test_per_subject.csv")
    classes = pd.read_csv(directory / "test_per_class.csv")
    costs = pd.read_csv(directory / "inference_costs.csv")
    for folder in (tables_11, tables_12, figures):
        Path(folder).mkdir(parents=True, exist_ok=True)
    summary = test_summary(runs, validation)
    matrix = participant_matrix(per_subject)
    tests = comparisons(matrix, frozen)
    vgs, vgs_statistics = vgs_tests(runs, matrix, frozen, validation)
    cost = cost_table(costs, validation, summary)
    summary.to_csv(Path(tables_11) / "test_summary.csv", index=False)
    runs.to_csv(Path(tables_11) / "test_runs.csv", index=False)
    matrix.to_csv(Path(tables_11) / "test_macro_f1_per_participant.csv", index_label="experiment")
    per_class_summary(classes).to_csv(Path(tables_11) / "test_f1_per_class.csv", index_label="experiment")
    cost.to_csv(Path(tables_11) / "costs.csv", index=False)
    tests.to_csv(Path(tables_12) / "comparisons.csv", index=False)
    vgs.to_csv(Path(tables_12) / "vgs_test.csv", index=False)
    vgs_statistics.to_csv(Path(tables_12) / "vgs_statistics.csv", index=False)
    variability(runs, matrix).to_csv(Path(tables_12) / "variability.csv", index=False)
    plot_test(runs, frozen, Path(figures) / "test_macro_f1_experiments.png")
    plot_participants(matrix, Path(figures) / "test_macro_f1_per_participant.png")
    if any(c.endswith("_test_mean") for c in vgs.columns):
        plot_vgs(vgs, Path(figures) / "vgs_validation_vs_test.png")
    plot_costs(cost, Path(figures) / "cost_vs_performance.png")
    return {"summary": summary, "comparisons": tests, "vgs": vgs, "vgs_statistics": vgs_statistics, "costs": cost}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path, help="phase11.zip or the output directory of final_evaluation")
    parser.add_argument("--work", type=Path, default=PROJECT_ROOT / "results" / "runs" / "phase11_extracted")
    args = parser.parse_args()
    result = analyse(args.source, args.work)
    print(result["summary"].round(4).to_string(index=False))
    print(result["comparisons"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
