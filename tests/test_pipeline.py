"""Tests of the PyTorch pipeline (Phase 4): reproducibility, metrics, tracking, datasets, loaders and training.

Synthetic arrays are used for the unit tests; the tests on the processed data are skipped when they are absent.
"""

import json

import numpy as np
import pytest
import torch

from multiview_har.metrics import classification_metrics, per_subject_macro_f1
from multiview_har.partitions import PARTITIONS
from multiview_har.preprocessing import PROCESSED_PATH, array_digest, save_processed
from multiview_har.reproducibility import make_generator, set_seed
from multiview_har.smoke import TinyConv1d, TinyLSTM, TinyTwoView
from multiview_har.splits import VALIDATION_SUBJECTS
from multiview_har.torch_data import (INPUTS, WindowDataset, check_disjoint_subjects, load_verified_arrays,
                                      make_loaders, select_inputs)
from multiview_har.tracking import RUNS_ENV_VARIABLE, create_run_directory, environment_info, runs_root
from multiview_har.training import (TrainingConfig, count_parameters, evaluate, evaluate_split, load_checkpoint,
                                    measure_inference_time, model_device, train)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on this machine")
DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]


def fake_arrays(n=(96, 48, 48), separable=True, seed=0):
    """Processed-like arrays: labels cycling over 0..5, disjoint participants, a class-dependent level on a_x."""
    rng = np.random.default_rng(seed)
    arrays, first_subject = {}, 1
    for split, size in zip(("train", "validation", "test"), n):
        labels = np.arange(size) % 6
        for view in ("acc", "gyro", "body_acc"):
            arrays[f"{split}_{view}"] = rng.normal(size=(size, 128, 3)).astype(np.float32)
        if separable:
            arrays[f"{split}_acc"][:, :, 0] += 2.0 * labels[:, None]
        arrays[f"{split}_labels"] = labels.astype(np.int64)
        arrays[f"{split}_subjects"] = (first_subject + np.arange(size) % 3).astype(np.int64)
        first_subject += 3
    return arrays


# --- Reproducibility and metrics -------------------------------------------------------------------


def test_seed_and_generator_reproducibility():
    set_seed(3)
    a = torch.rand(5)
    set_seed(3)
    assert torch.equal(a, torch.rand(5))
    assert torch.equal(torch.randperm(10, generator=make_generator(1)), torch.randperm(10, generator=make_generator(1)))


def test_classification_metrics_on_known_examples():
    perfect = classification_metrics(np.arange(6), np.arange(6))
    assert perfect["macro_f1"] == 1.0 and perfect["accuracy"] == 1.0
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    predictions = np.array([0, 0, 1, 0, 2, 2, 3, 3, 4, 4, 5, 5])  # one error: a class-1 window predicted as 0
    metrics = classification_metrics(labels, predictions)
    # F1(class 0) = 2*(2/3)*1/(2/3+1) = 0.8 ; F1(class 1) = 2*1*0.5/1.5 = 2/3 ; four classes at 1.
    assert metrics["macro_f1"] == pytest.approx((0.8 + 2 / 3 + 4) / 6)
    assert metrics["micro_f1"] == pytest.approx(metrics["accuracy"]) == pytest.approx(11 / 12)
    assert np.array(metrics["confusion_matrix"]).sum() == 12
    assert per_subject_macro_f1(labels, labels, np.repeat([1, 2], 6)) == {1: 1.0, 2: 1.0}


def test_tracking_has_no_personal_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv(RUNS_ENV_VARIABLE, str(tmp_path))
    assert runs_root() == tmp_path
    created = [create_run_directory("E00", "acc", 0) for _ in range(20)]  # faster than the clock resolution
    assert len(set(created)) == 20 and all(p.is_dir() and p.parent == tmp_path / "E00" for p in created)
    info = environment_info(torch.device("cpu"))
    assert {"python", "torch", "numpy", "device"} <= set(info)
    assert not {"node", "hostname", "user", "path"} & set(info)


# --- Datasets and loaders --------------------------------------------------------------------------


def test_inputs_of_every_experiment_have_the_expected_views():
    arrays = fake_arrays()
    expected = {"acc": [3], "gyro": [3], "body_acc": [3], "early_fusion": [6], "two_views": [3, 3],
                **{pid: [3, 3] for pid in PARTITIONS}}
    assert set(INPUTS) == set(expected)
    for name, channels in expected.items():
        views = select_inputs(arrays, "train", name)
        assert [v.shape[-1] for v in views] == channels and all(v.shape[:2] == (96, 128) for v in views)


def test_dataset_layouts_and_alignment():
    arrays = fake_arrays()
    for layout, shape in (("time_major", (128, 3)), ("channel_major", (3, 128))):
        dataset = WindowDataset(select_inputs(arrays, "train", "two_views"), arrays["train_labels"],
                                arrays["train_subjects"], layout)
        views, label, subject = dataset[7]
        assert dataset.sample_shapes == [shape, shape]
        assert label.item() == arrays["train_labels"][7] and subject.item() == arrays["train_subjects"][7]
        expected = arrays["train_acc"][7] if layout == "time_major" else arrays["train_acc"][7].T
        assert torch.equal(views[0], torch.from_numpy(np.ascontiguousarray(expected)))
    with pytest.raises(ValueError):
        WindowDataset((arrays["train_acc"],), arrays["train_labels"][:-1], arrays["train_subjects"])
    with pytest.raises(ValueError):
        WindowDataset((arrays["train_acc"],), arrays["train_labels"], arrays["train_subjects"], layout="other")


def test_loaders_exclude_test_by_default_and_reject_shared_participants():
    arrays = fake_arrays()
    loaders = make_loaders(arrays, "acc", "channel_major", batch_size=16, seed=0)
    assert set(loaders) == {"train", "validation"}
    assert "test" in make_loaders(arrays, "acc", "channel_major", batch_size=16, seed=0, include_test=True)
    views, labels, subjects = next(iter(loaders["train"]))
    assert views[0].shape == (16, 3, 128) and views[0].dtype == torch.float32 and labels.dtype == torch.int64
    shared = dict(arrays, validation_subjects=arrays["train_subjects"].copy())
    with pytest.raises(ValueError, match="shared"):
        check_disjoint_subjects(shared)


def test_same_seed_gives_the_same_batch_order_for_every_partition():
    arrays = fake_arrays()

    def label_order(input_name, seed):
        loader = make_loaders(arrays, input_name, "channel_major", batch_size=16, seed=seed)["train"]
        return torch.cat([labels for _, labels, _ in loader])

    assert torch.equal(label_order("P02", 0), label_order("P05", 0))     # paired by seed
    assert torch.equal(label_order("P02", 0), label_order("P02", 0))     # reproducible
    assert not torch.equal(label_order("P02", 0), label_order("P02", 1))  # another seed, another order


def test_verified_loading_detects_modified_arrays(tmp_path):
    arrays = fake_arrays()
    manifest = save_processed(arrays, tmp_path / "data.npz")
    lines = ["array,shape,dtype,sha256"] + [f"{k},\"{tuple(v['shape'])}\",{v['dtype']},{v['sha256']}" for k, v in manifest.items()]
    (tmp_path / "manifest.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert set(load_verified_arrays(tmp_path / "data.npz", tmp_path / "manifest.csv")) == set(arrays)
    arrays["train_acc"][0, 0, 0] += 1.0
    save_processed(arrays, tmp_path / "data.npz")
    with pytest.raises(ValueError, match="SHA-256"):
        load_verified_arrays(tmp_path / "data.npz", tmp_path / "manifest.csv")


# --- Models, training and evaluation ---------------------------------------------------------------


@pytest.mark.parametrize("factory, input_name, layout", [
    (lambda: TinyConv1d(3), "acc", "channel_major"),
    (lambda: TinyLSTM(6), "early_fusion", "time_major"),
    (lambda: TinyTwoView(), "P07", "channel_major"),
])
def test_forward_and_backward_passes(factory, input_name, layout):
    arrays = fake_arrays()
    views, labels, _ = next(iter(make_loaders(arrays, input_name, layout, batch_size=8, seed=0)["train"]))
    model = factory()
    logits = model(*views)
    assert logits.shape == (8, 6)
    torch.nn.functional.cross_entropy(logits, labels).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_same_seed_gives_the_same_initial_weights_for_every_partition():
    states = []
    for _ in ("P02", "P10"):
        set_seed(5)
        states.append(TinyTwoView().state_dict())
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_training_learns_saves_and_is_reproducible(tmp_path):
    arrays = fake_arrays()
    config = TrainingConfig(experiment_id="TEST", input_name="acc", layout="channel_major", seed=0, batch_size=16,
                            max_epochs=40, patience=40, learning_rate=3e-2)
    result = train(lambda: TinyConv1d(3), config, arrays, save=True, runs_root=tmp_path)
    assert result.validation["metrics"]["macro_f1"] > 0.9            # separable synthetic data
    assert result.history["train_loss"].iloc[-1] < result.history["train_loss"].iloc[0]
    files = {p.name for p in result.run_dir.iterdir()}
    assert {"config.json", "environment.json", "summary.json", "history.csv", "validation_metrics.json",
            "validation_predictions.npz", "checkpoint_best.pt"} <= files
    assert json.loads((result.run_dir / "summary.json").read_text())["trainable_parameters"] == count_parameters(result.model)

    reloaded = TinyConv1d(3)  # created on the CPU; moved to the training device by load_checkpoint
    metadata = load_checkpoint(reloaded, result.run_dir / "checkpoint_best.pt", device=model_device(result.model))
    assert metadata["epoch"] == result.best_epoch
    again = evaluate_split(reloaded, arrays, config, "validation")
    assert np.array_equal(again["predictions"], result.validation["predictions"])

    repeat = train(lambda: TinyConv1d(3), config, arrays, save=False)
    assert repeat.history.drop(columns="seconds").equals(result.history.drop(columns="seconds"))


def test_early_stopping_and_test_protection():
    arrays = fake_arrays()
    config = TrainingConfig(experiment_id="TEST", input_name="acc", layout="channel_major", seed=0, batch_size=16,
                            max_epochs=20, patience=3, learning_rate=0.0)  # no learning: no improvement after epoch 1
    result = train(lambda: TinyConv1d(3), config, arrays, save=False)
    assert result.best_epoch == 1 and result.summary["epochs_run"] == 4 and result.summary["early_stopped"]
    with pytest.raises(PermissionError):
        evaluate_split(result.model, arrays, config, "test")
    assert "metrics" in evaluate_split(result.model, arrays, config, "test", allow_test=True)


def test_evaluation_runs_on_the_model_device_whatever_the_training_device():
    # Non-regression (Colab, CUDA available): a model reloaded on the CPU was evaluated with data sent to the
    # device of config.device, hence "Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor)".
    arrays = fake_arrays()
    config = TrainingConfig(experiment_id="TEST", input_name="acc", layout="channel_major", seed=0, batch_size=16,
                            device="cuda")  # training device only; must not drive the evaluation
    model = TinyConv1d(3)
    result = evaluate_split(model, arrays, config, "validation")
    assert model_device(model).type == "cpu" and len(result["predictions"]) == 48
    loader = make_loaders(arrays, "acc", "channel_major", batch_size=16, seed=0)["validation"]
    assert measure_inference_time(model, loader, repeats=1)["device"] == "cpu"


@pytest.mark.parametrize("eval_device", DEVICES)
@pytest.mark.parametrize("train_device", DEVICES)
def test_checkpoint_reload_and_evaluation_across_devices(tmp_path, train_device, eval_device):
    arrays = fake_arrays()
    config = TrainingConfig(experiment_id="TEST", input_name="acc", layout="channel_major", seed=0, batch_size=16,
                            max_epochs=40, patience=40, learning_rate=3e-2, device=train_device)
    result = train(lambda: TinyConv1d(3), config, arrays, save=True, runs_root=tmp_path)
    assert model_device(result.model).type == train_device

    reloaded = TinyConv1d(3)
    load_checkpoint(reloaded, result.run_dir / "checkpoint_best.pt", device=eval_device)
    assert model_device(reloaded).type == eval_device
    again = evaluate_split(reloaded, arrays, config, "validation")  # on the device of the reloaded model
    assert np.array_equal(again["predictions"], result.validation["predictions"])
    assert np.allclose(again["probabilities"], result.validation["probabilities"], atol=1e-4)

    loader = make_loaders(arrays, "acc", "channel_major", batch_size=16, seed=0)["validation"]
    fresh = TinyConv1d(3)  # on the CPU: an explicit device moves it before the evaluation
    evaluate(fresh, loader, device=eval_device)
    assert model_device(fresh).type == eval_device
    assert measure_inference_time(reloaded, loader, repeats=1)["device"] == eval_device


def test_inference_timing_reports_per_window_time():
    arrays = fake_arrays()
    loader = make_loaders(arrays, "acc", "channel_major", batch_size=16, seed=0)["validation"]
    timing = measure_inference_time(TinyConv1d(3), loader, torch.device("cpu"), repeats=2)
    assert timing["windows"] == 48 and timing["milliseconds_per_window"] > 0


# --- Processed data of Phase 3 ---------------------------------------------------------------------

requires_processed = pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="processed data not generated")


@requires_processed
def test_processed_data_load_verified_and_feed_every_input():
    arrays = load_verified_arrays()
    for name in INPUTS:
        for layout in ("time_major", "channel_major"):
            loaders = make_loaders(arrays, name, layout, batch_size=32, seed=0)
            views, labels, subjects = next(iter(loaders["validation"]))
            channels = [v.shape[2] if layout == "time_major" else v.shape[1] for v in views]
            assert sum(channels) in (3, 6) and all(v.shape[0] == 32 for v in views)
            assert set(subjects.tolist()) <= set(VALIDATION_SUBJECTS)
    assert array_digest(arrays["train_labels"]) == array_digest(arrays["train_labels"].copy())
