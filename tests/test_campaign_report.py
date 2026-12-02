"""Tests of the export (notebook 12) and of the analysis of partial campaign results (campaign_report.py)."""

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from multiview_har.campaign import Campaign
from multiview_har.campaign_report import _campaign_path, analyse

from test_pipeline import fake_arrays

TINY = {"optimizer": "adamw", "batch_size": 16, "max_epochs": 2, "patience": 2, "grad_clip_norm": 1.0}
NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "12_export_partial_results_colab.ipynb"


def export_light():
    """export_light function of notebook 12, executed from the notebook source (the tested code is the shipped code)."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells if "def export_light" in "".join(c["source"]))
    namespace = {}
    exec(source, namespace)
    return namespace["export_light"]


@pytest.fixture(scope="module")
def partial_campaign(tmp_path_factory):
    """Default grid and seeds (same layout as the real campaign), tiny training; E01 interrupted after 5 runs."""
    root = tmp_path_factory.mktemp("drive") / "campaign"
    campaign = Campaign(fake_arrays(), root, device="cpu", experiment_ids=["E01", "E02", "E09"],
                        fixed_settings=TINY, log=lambda *_: None)
    assert campaign.run(max_runs=5) == 5  # 4 search runs and 1 main run of E01
    (root / "E01" / "main" / "seed1").mkdir(parents=True)  # run in progress: no summary.json yet
    (root / "E01" / "main" / "seed1" / "history.csv").write_text("epoch\n1\n")
    return root


def test_campaign_paths_keep_light_files_only():
    assert str(_campaign_path("campaign/E01/main/seed0/summary.json")) == "E01/main/seed0/summary.json"
    assert str(_campaign_path("MultiView-HAR/campaign/E01/selection.json")) == "E01/selection.json"
    assert str(_campaign_path("campaign/calibration.json")) == "calibration.json"
    assert _campaign_path("campaign/E01/main/seed0/checkpoint_best.pt") is None
    assert _campaign_path("campaign/status.csv") is None  # rebuilt from the run files
    assert _campaign_path("campaign/../E01/main/seed0/summary.json") is None


def test_partial_export_and_analysis(partial_campaign, tmp_path):
    archive = tmp_path / "campaign_results_partial.zip"
    written, completed = export_light()(partial_campaign, archive)
    assert completed == 5 and written > completed
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    assert all(n.startswith("campaign/") for n in names) and not any(n.endswith(".pt") for n in names)

    result = analyse(archive, tmp_path / "report")
    assert result["done"] == 5 and result["total"] == 196 and not result["complete"]
    report = tmp_path / "report"
    assert (report / "report.md").read_text(encoding="utf-8").startswith("# Campaign results — PARTIAL: 5/196")
    summary = pd.read_csv(report / "summary.csv")
    assert summary["experiment"].tolist() == ["E01"] and summary["seeds_done"].tolist() == [1]
    assert pd.read_csv(report / "search.csv", index_col=0).shape == (1, 4)
    assert (report / "validation_macro_f1.png").exists()
    status = pd.read_csv(report / "status.csv")
    in_progress = status[(status["experiment"] == "E01") & (status["stage"] == "main") & (status["seed"] == 1)]
    assert in_progress["status"].tolist() == ["pending"]  # run in progress is not counted

    direct = analyse(partial_campaign, tmp_path / "report_from_directory")  # same result from the Drive folder
    assert direct["done"] == result["done"]
    assert pd.read_csv(tmp_path / "report_from_directory" / "summary.csv").equals(summary)


def test_analysis_never_overwrites_a_foreign_directory(partial_campaign, tmp_path):
    (tmp_path / "notes.txt").write_text("user file")
    with pytest.raises(FileExistsError):
        analyse(partial_campaign, tmp_path)
    assert (tmp_path / "notes.txt").exists()
