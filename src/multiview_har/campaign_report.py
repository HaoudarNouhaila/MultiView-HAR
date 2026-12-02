"""Analysis of partial or complete campaign results (Phases 6 to 10), on the validation set only.

Input: an export of the campaign directory, as a zip file (notebook 11 or 12, or a Google Drive folder download)
or as a directory (for instance a Google Drive for desktop folder). Only light files are read (no checkpoint).
Output (default: results/runs/campaign_report/, not versioned):
    campaign/                copy of the light files, rebuilt into the campaign layout
    status.csv, progress.csv, summary.csv     tables of `Campaign`, recomputed from the run files
    search.csv               validation macro-F1 of the 4 search configurations of each experiment
    f1_per_class.csv         validation F1 per activity, mean over the completed main runs
    validation_macro_f1.png  validation macro-F1 per experiment (seeds and mean), B01 as reference
    report.md                short report, marked PARTIAL while runs are pending
The test set is never read: the campaign does not produce test predictions (evaluation reserved for Phase 11).
No statistical test is run here; the analyses of the hypotheses are made once the campaign is complete.

Usage:  python -m multiview_har.campaign_report results/runs/campaign_results.zip
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from multiview_har.campaign import Campaign, configuration_id
from multiview_har.data import PROJECT_ROOT
from multiview_har.experiments import EXPERIMENTS, HYPERPARAMETER_GRID
from multiview_har.preprocessing import CLASS_NAMES
from multiview_har.tracking import runs_root

RUN_FILES = {"summary.json", "config.json", "environment.json", "history.csv", "validation_metrics.json",
             "inference.json", "selection.json", "validation_predictions.npz"}
ROOT_FILES = {"calibration.json"}
B01_SELECTION = PROJECT_ROOT / "results" / "tables" / "phase5" / "b01_selection.json"
MARKER = ".campaign_report"  # marks an output directory created by this module (safe to clear)
COLORS = {"cnn": "#2a78d6", "lstm": "#eb6834"}


def _campaign_path(name: str, checkpoints: bool = False) -> PurePosixPath | None:
    """Path of an exported file inside the campaign layout, or None if the file is not kept.

    Kept: light result files and, if `checkpoints` is True, the checkpoints of the main runs (final evaluation).
    The prefix before the first experiment identifier ('campaign/', a Drive folder name, ...) is removed.
    """
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if ".." in parts or not parts:
        return None
    if parts[-1] in ROOT_FILES:
        return PurePosixPath(parts[-1])
    for i, part in enumerate(parts):
        if part in EXPERIMENTS:
            relative = PurePosixPath(*parts[i:])
            kept = parts[-1] in RUN_FILES or (checkpoints and parts[-1] == "checkpoint_best.pt" and "main" in relative.parts)
            return relative if kept and len(relative.parts) >= 2 else None
    return None


def extract(source, destination: Path, checkpoints: bool = False) -> Path:
    """Copy the kept files of `source` (a zip, a directory, or a list of them, e.g. a Google Drive download split
    into several zips) into a fresh `destination` campaign directory."""
    sources = [Path(s) for s in (source if isinstance(source, (list, tuple)) else [source])]
    destination = Path(destination)
    if any(s.resolve().is_relative_to(destination.resolve()) for s in sources):
        raise ValueError("the source must not be inside the destination directory")
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for source in sources:
        if source.is_dir():
            items = [(p.relative_to(source).as_posix(), p) for p in source.rglob("*") if p.is_file()]
            for name, path in items:
                target = _campaign_path(name, checkpoints)
                if target is not None:
                    (destination / target).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination / target)
        else:
            with zipfile.ZipFile(source) as archive:
                for name in archive.namelist():
                    target = _campaign_path(name, checkpoints)
                    if target is not None and not name.endswith("/"):
                        (destination / target).parent.mkdir(parents=True, exist_ok=True)
                        (destination / target).write_bytes(archive.read(name))
    return destination


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def search_table(status: pd.DataFrame) -> pd.DataFrame:
    search = status[(status["stage"] == "search") & (status["status"] == "done")]
    if search.empty:
        return pd.DataFrame()
    table = search.pivot(index="experiment", columns="configuration", values="validation_macro_f1")
    order = [configuration_id(h) for h in HYPERPARAMETER_GRID]
    table = table.reindex(columns=[c for c in order if c in table.columns] + [c for c in table.columns if c not in order])
    return table.reindex([e for e in status["experiment"].unique() if e in table.index])


def per_class_table(campaign: Campaign) -> pd.DataFrame:
    """Validation F1 per activity of the completed main runs, mean over the seeds (columns: activities)."""
    rows = {}
    for experiment in campaign.experiments:
        scores = [_read_json(campaign.late_dir(experiment, s) / "validation_metrics.json")["f1_per_class"]
                  for s in campaign.main_seeds
                  if (campaign.late_dir(experiment, s) / "summary.json").exists()]
        if scores:
            rows[experiment.id] = pd.DataFrame(scores).mean()
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).T.reindex(columns=list(CLASS_NAMES))
    table.index.name = "experiment"
    return table


def not_early_stopped(campaign: Campaign) -> list[str]:
    """Completed trained runs that reached the maximum number of epochs (possible under-training)."""
    runs = []
    for path in sorted(campaign.root.glob("*/*/*/summary.json")):
        summary = _read_json(path)
        if "early_stopped" in summary and not summary["early_stopped"]:
            runs.append(path.parent.relative_to(campaign.root).as_posix())
    return runs


def b01_reference(path: Path = B01_SELECTION) -> float | None:
    return _read_json(path)["validation_macro_f1_mean"] if Path(path).exists() else None


def plot_validation(campaign: Campaign, summary: pd.DataFrame, b01: float | None, title: str, path: Path) -> None:
    """Validation macro-F1 of the main runs: one point per seed, a horizontal tick for the mean."""
    fig, ax = plt.subplots(figsize=(max(6.0, 0.42 * len(summary) + 2.0), 4.2))
    for x, row in enumerate(summary.itertuples()):
        experiment = EXPERIMENTS[row.experiment]
        scores = [_read_json(campaign.late_dir(experiment, s) / "summary.json")["validation_macro_f1"]
                  for s in campaign.main_seeds if (campaign.late_dir(experiment, s) / "summary.json").exists()]
        color = COLORS[experiment.architecture]
        ax.scatter(np.full(len(scores), x), scores, s=22, color=color, alpha=0.55, linewidths=0, zorder=3)
        ax.hlines(np.mean(scores), x - 0.3, x + 0.3, color=color, linewidth=2, zorder=4)
    if b01 is not None:
        ax.axhline(b01, color="#6b6b6b", linestyle="--", linewidth=1, zorder=2)
        ax.annotate(f"B01 {b01:.3f}", (len(summary) - 0.5, b01), xytext=(0, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color="#4a4a4a")
    ax.set_xticks(range(len(summary)), [f"{e}\n({n}/3)" if n < 3 else e
                                        for e, n in zip(summary["experiment"], summary["seeds_done"])],
                  rotation=90 if len(summary) > 10 else 0, fontsize=8)
    ax.set_xlim(-0.6, len(summary) - 0.4)
    ax.set_ylabel("validation macro-F1")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=a.upper()) for a, c in COLORS.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower left")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _markdown(table: pd.DataFrame, index: bool = False) -> str:
    table = table.reset_index() if index else table
    rows = [[("" if pd.isna(v) else f"{v:.4f}" if isinstance(v, float) else str(v)) for v in row]
            for row in table.itertuples(index=False)]
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|" * len(table.columns)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def analyse(source: Path, output: Path | None = None) -> dict:
    """Extract an export, rebuild the campaign tables and write the partial report; returns the main counts."""
    output = Path(output or runs_root() / "campaign_report")
    if output.exists() and any(output.iterdir()) and not (output / MARKER).exists():
        raise FileExistsError(f"{output} exists and was not created by campaign_report: choose another --output")
    output.mkdir(parents=True, exist_ok=True)
    (output / MARKER).write_text("generated by multiview_har.campaign_report\n", encoding="utf-8")
    campaign = Campaign({}, extract(source, output / "campaign"), device="cpu", log=lambda *_: None)

    status, progress, summary = campaign.status_table(), campaign.progress_table(), campaign.summary_table()
    trained = status[status["configuration"] != "late fusion"]
    done, total = int((trained["status"] == "done").sum()), len(trained)
    complete = done == total and (status["status"] == "done").all()
    label = "complete campaign" if complete else f"PARTIAL: {done}/{total} trainings done"
    status.to_csv(output / "status.csv", index=False)
    progress.to_csv(output / "progress.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    search = search_table(status)
    search.to_csv(output / "search.csv")
    per_class = per_class_table(campaign)
    per_class.to_csv(output / "f1_per_class.csv")
    b01 = b01_reference()
    if not summary.empty:
        plot_validation(campaign, summary, b01, f"Validation macro-F1 of the main runs ({label})",
                        output / "validation_macro_f1.png")
    elif (output / "validation_macro_f1.png").exists():
        (output / "validation_macro_f1.png").unlink()
    long_runs = not_early_stopped(campaign)
    estimate = campaign.estimate()
    pending = estimate[estimate["pending_runs"] > 0]
    remaining = float(pending["expected_seconds"].sum()) if pending["expected_seconds"].notna().all() else np.nan

    columns = [c for c in ("experiment", "architecture", "strategy", "input", "seeds_done", "selected",
                           "validation_macro_f1_mean", "validation_macro_f1_std", "epochs_mean",
                           "weight_accelerometer_mean") if c in summary.columns]
    report = [f"# Campaign results — {label}", "",
              "Validation set only (participants 8, 14, 21, 25, 27); the test set is not used (Phase 11). "
              "Experiments with fewer than 3 seeds are incomplete. No statistical test is run on partial results; "
              "the hypotheses are analysed once the campaign is complete.", "",
              f"- Trainings done: {done} / {total}; experiments with at least one main run: {len(summary)}",
              f"- Estimated remaining computing time: {remaining / 3600:.1f} h (mean epochs observed so far)"
              if np.isfinite(remaining) else "- Estimated remaining computing time: not available",
              f"- Reference B01 (logistic regression on statistical features): validation macro-F1 {b01:.4f}"
              if b01 is not None else "- Reference B01: not found",
              f"- Trained runs that reached the maximum of epochs (no early stopping): {len(long_runs)}", ""]
    report += ["## Main runs", "", _markdown(summary[columns]) if not summary.empty else "No main run completed.", ""]
    report += ["## Hyperparameter search (validation macro-F1, search seed)", "",
               _markdown(search, index=True) if not search.empty else "No search run completed.", ""]
    report += ["## Validation F1 per activity (mean over completed seeds)", "",
               _markdown(per_class, index=True) if not per_class.empty else "No main run completed.", ""]
    if long_runs:
        report += ["## Runs without early stopping", ""] + [f"- `{run}`" for run in long_runs] + [""]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    return {"done": done, "total": total, "experiments_with_results": len(summary), "complete": complete,
            "output": output}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path, help="campaign_results.zip or campaign directory")
    parser.add_argument("--output", type=Path, default=None, help="output directory (default: results/runs/campaign_report)")
    args = parser.parse_args()
    result = analyse(args.source, args.output)
    print(f"trainings done: {result['done']}/{result['total']} | experiments with results: "
          f"{result['experiments_with_results']} | report: {result['output'] / 'report.md'}")


if __name__ == "__main__":
    main()
