"""Tests of the architectures (models.py), of the experiment registry (experiments.py) and of the campaign."""

import json

import numpy as np
import pytest
import torch

from multiview_har.campaign import Campaign, RunSpec
from multiview_har.experiments import EXPERIMENTS, HYPERPARAMETER_GRID, MAIN_SEEDS, SEARCH_SEED
from multiview_har.training import count_parameters

from test_pipeline import fake_arrays

TINY = {"optimizer": "adamw", "batch_size": 16, "max_epochs": 2, "patience": 2, "grad_clip_norm": 1.0}
GRID = HYPERPARAMETER_GRID[:2]


def test_registry_follows_the_protocol():
    assert [e.id for e in EXPERIMENTS.values()][:10] == [f"E{k:02d}" for k in range(1, 11)]
    trainable = [e for e in EXPERIMENTS.values() if e.trainable]
    assert len(trainable) == 28 and len(EXPERIMENTS) == 30
    assert sum(1 for e in trainable if e.strategy == "vgs") == 20
    assert len(HYPERPARAMETER_GRID) == 4 and SEARCH_SEED not in MAIN_SEEDS and len(MAIN_SEEDS) == 3
    assert len(trainable) * (len(HYPERPARAMETER_GRID) + len(MAIN_SEEDS)) == 196
    assert EXPERIMENTS["E09"].components == ("E01", "E02") and EXPERIMENTS["E10"].components == ("E03", "E04")


@pytest.mark.parametrize("experiment_id", ["E01", "E03", "E05", "E06", "E07", "E08", "VGS-CNN-P04", "VGS-LSTM-P09"])
def test_models_accept_their_inputs_and_return_logits(experiment_id):
    experiment = EXPERIMENTS[experiment_id]
    channels = 6 if experiment.strategy == "early" else 3
    shape = (5, channels, 128) if experiment.layout == "channel_major" else (5, 128, channels)
    views = 2 if experiment.strategy in ("intermediate", "vgs") else 1
    logits = experiment.build()(*[torch.randn(shape) for _ in range(views)])
    assert logits.shape == (5, 6)


def test_vgs_partitions_have_identical_numbers_of_parameters():
    for architecture in ("CNN", "LSTM"):
        counts = {count_parameters(EXPERIMENTS[f"VGS-{architecture}-P{k:02d}"].build()) for k in range(1, 11)}
        assert len(counts) == 1


def make_campaign(root, ids=("E01", "E02", "E09", "VGS-CNN-P02")):
    return Campaign(fake_arrays(), root, device="cpu", experiment_ids=list(ids), grid=GRID, search_seed=7,
                    main_seeds=(0, 1), fixed_settings=TINY, log=lambda *_: None)


def test_campaign_runs_in_order_selects_on_validation_and_fuses(tmp_path):
    campaign = make_campaign(tmp_path)
    assert campaign.run() == 3 * (2 + 2)  # 3 trainable experiments x (2 configurations + 2 seeds)
    status = campaign.status_table()
    assert (status["status"] == "done").all() and len(status) == 3 * 4 + 2
    for experiment in ("E01", "E02", "VGS-CNN-P02"):
        selection = json.loads((tmp_path / experiment / "selection.json").read_text())
        scores = selection["search_validation_macro_f1"]
        assert scores[selection["configuration"]] == max(scores.values())
    fusion = json.loads((tmp_path / "E09" / "main" / "seed0" / "summary.json").read_text())
    assert 0 <= fusion["weight_accelerometer"] <= 1
    assert fusion["validation_macro_f1"] >= fusion["simple_mean_validation_macro_f1"]
    summary = campaign.summary_table().set_index("experiment")
    assert set(summary.index) == {"E01", "E02", "E09", "VGS-CNN-P02"} and (summary["seeds_done"] == 2).all()
    assert {"status.csv", "progress.csv", "summary.csv"} <= {p.name for p in tmp_path.iterdir()}
    assert not (tmp_path / "E01" / "main" / "seed0" / "test_predictions.npz").exists()


def test_campaign_skips_completed_runs_and_resumes_interrupted_ones(tmp_path):
    campaign = make_campaign(tmp_path, ids=("E01",))
    assert campaign.run() == 4
    assert campaign.run() == 0                                     # nothing is computed twice
    interrupted = tmp_path / "E01" / "main" / "seed1"
    before = json.loads((interrupted / "summary.json").read_text())["validation_macro_f1"]
    (interrupted / "summary.json").unlink()                       # run interrupted before its completion marker
    (interrupted / "partial_file.tmp").write_text("partial")
    assert campaign.run() == 1                                     # only the interrupted run is executed again
    assert not (interrupted / "partial_file.tmp").exists()
    assert json.loads((interrupted / "summary.json").read_text())["validation_macro_f1"] == before  # deterministic


def test_max_runs_progress_and_cost_estimate(tmp_path):
    campaign = make_campaign(tmp_path, ids=("E01", "E03"))
    calibration = campaign.calibrate(epochs=1)
    assert set(calibration["kind"]) == {"mono-cnn", "mono-lstm"} and (calibration["seconds_per_epoch"] > 0).all()
    before = campaign.estimate()
    assert before["pending_runs"].sum() == 2 * 2 + 2 * 2 - 0 and (before["upper_bound_seconds"] > 0).all()
    assert campaign.run(max_runs=3) == 3
    progress = campaign.progress_table().set_index("experiment")
    assert progress.loc["E01", "done"] == 3 and progress.loc["E03", "done"] == 0
    after = campaign.estimate().set_index("experiment")
    assert after.loc["E01", "pending_runs"] == 1


def test_late_fusion_refuses_misaligned_predictions(tmp_path):
    campaign = make_campaign(tmp_path, ids=("E01", "E02"))
    campaign.run()
    path = tmp_path / "E02" / "main" / "seed0" / "validation_predictions.npz"
    data = dict(np.load(path))
    data["labels"] = np.roll(data["labels"], 1)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="not aligned"):
        campaign.late_fusion(EXPERIMENTS["E09"], 0)


def test_run_directories_are_deterministic():
    spec = RunSpec("E05", "search", tuple(sorted({"learning_rate": 1e-3, "weight_decay": 1e-4}.items())), 100)
    assert str(spec.relative_dir).replace("\\", "/") == "E05/search/lr0.001_wd0.0001_seed100"
    assert str(RunSpec("E05", "main", spec.hyperparameters, 2).relative_dir).replace("\\", "/") == "E05/main/seed2"
