"""Tests of the preprocessing (src/multiview_har/preprocessing.py) and of the partition views."""

import numpy as np
import pytest

import multiview_har.preprocessing as preprocessing
from multiview_har.data import DEFAULT_DATASET_ROOT, is_dataset_complete, load_split
from multiview_har.partitions import partition_views
from multiview_har.preprocessing import (
    PARAMETERS_PATH,
    Standardizer,
    array_digest,
    build_processed_dataset,
    decode_labels,
    encode_labels,
    fit_standardizer,
    load_parameters,
    load_processed,
    save_parameters,
    save_processed,
    six_variables,
)
from multiview_har.splits import VALIDATION_SUBJECTS

requires_dataset = pytest.mark.skipif(not is_dataset_complete(DEFAULT_DATASET_ROOT), reason="dataset not downloaded")


def synthetic_windows(n=50, t=16, offsets=(1.0, -2.0, 0.5), scales=(0.1, 3.0, 1.0), seed=0):
    rng = np.random.default_rng(seed)
    return np.asarray(offsets) + np.asarray(scales) * rng.normal(size=(n, t, len(offsets)))


# --- Unit tests on synthetic data ------------------------------------------------------------------


def test_standardisation_gives_zero_mean_unit_variance_in_float32():
    windows = synthetic_windows()
    standardizer = fit_standardizer(windows, ("u", "v", "w"))
    z = standardizer.transform(windows)
    assert z.dtype == np.float32
    assert np.allclose(z.reshape(-1, 3).mean(axis=0), 0, atol=1e-6)
    assert np.allclose(z.reshape(-1, 3).std(axis=0), 1, atol=1e-6)
    assert np.allclose(standardizer.inverse_transform(z), windows, rtol=1e-6, atol=1e-6)


def test_standardisation_keeps_differences_between_windows():
    # Two windows at different constant levels (two "postures") stay distinct and ordered after the transform.
    windows = np.stack([np.full((16, 1), 0.2), np.full((16, 1), 0.9), np.full((16, 1), 0.5)])
    z = fit_standardizer(windows, ("u",)).transform(windows)
    assert z[0, 0, 0] < z[2, 0, 0] < z[1, 0, 0]


def test_constant_channel_is_rejected():
    windows = np.ones((4, 8, 2))
    windows[:, :, 1] = np.arange(8)
    with pytest.raises(ValueError, match="constant"):
        fit_standardizer(windows, ("u", "v"))


def test_label_encoding_round_trip():
    labels = np.array([1, 2, 3, 4, 5, 6, 6])
    codes = encode_labels(labels)
    assert codes.dtype == np.int64 and codes.min() == 0 and codes.max() == 5
    assert np.array_equal(decode_labels(codes), labels)
    with pytest.raises(ValueError):
        encode_labels(np.array([0, 1]))


def test_parameters_and_arrays_round_trip(tmp_path):
    standardizer = fit_standardizer(synthetic_windows(), ("u", "v", "w"))
    save_parameters({"acc": standardizer}, tmp_path / "parameters.json", validation_subjects=(1, 2))
    loaded = load_parameters(tmp_path / "parameters.json")["acc"]
    assert loaded.names == standardizer.names
    assert np.array_equal(loaded.mean, standardizer.mean) and np.array_equal(loaded.std, standardizer.std)

    arrays = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.array([1, 2], dtype=np.int64)}
    manifest = save_processed(arrays, tmp_path / "arrays.npz")
    reloaded = load_processed(tmp_path / "arrays.npz")
    assert all(np.array_equal(reloaded[k], arrays[k]) for k in arrays)
    assert manifest["a"]["sha256"] == array_digest(reloaded["a"])


def test_array_digest_depends_on_content_dtype_and_shape():
    a = np.zeros((2, 3), dtype=np.float32)
    assert array_digest(a) == array_digest(a.copy())
    assert array_digest(a) != array_digest(a.astype(np.float64))
    assert array_digest(a) != array_digest(a.reshape(3, 2))


def test_partition_views_and_early_fusion_order():
    windows = np.arange(2 * 4 * 6).reshape(2, 4, 6)
    acc, gyro = partition_views(windows, "P01")
    assert np.array_equal(acc, windows[..., :3]) and np.array_equal(gyro, windows[..., 3:])
    view_1, view_2 = partition_views(windows, "P02")  # (a_y, a_z, g_x) | (a_x, g_y, g_z)
    assert np.array_equal(view_1, windows[..., [1, 2, 3]]) and np.array_equal(view_2, windows[..., [0, 4, 5]])
    dataset = {"s_acc": windows[..., :3], "s_gyro": windows[..., 3:]}
    assert np.array_equal(six_variables(dataset, "s"), windows)


# --- Tests on the real dataset ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def processed():
    return build_processed_dataset()


@requires_dataset
def test_shapes_dtypes_and_labels(processed):
    dataset, _ = processed
    expected = {"train": 5555, "validation": 1797, "test": 2947}
    for split, n in expected.items():
        for view in ("acc", "gyro", "body_acc"):
            assert dataset[f"{split}_{view}"].shape == (n, 128, 3)
            assert dataset[f"{split}_{view}"].dtype == np.float32
            assert np.isfinite(dataset[f"{split}_{view}"]).all()
        assert dataset[f"{split}_labels"].dtype == np.int64
        assert set(np.unique(dataset[f"{split}_labels"])) == set(range(6))
        assert len(dataset[f"{split}_subjects"]) == n


@requires_dataset
def test_participants_are_disjoint_and_match_the_split(processed):
    dataset, _ = processed
    subjects = {split: set(np.unique(dataset[f"{split}_subjects"]).tolist()) for split in ("train", "validation", "test")}
    assert subjects["validation"] == set(VALIDATION_SUBJECTS)
    assert len(subjects["train"]) == 16 and len(subjects["test"]) == 9
    assert not (subjects["train"] & subjects["validation"]) and not (subjects["train"] & subjects["test"])
    assert not (subjects["validation"] & subjects["test"])


@requires_dataset
def test_training_data_are_standardised_and_aligned_with_the_raw_files(processed):
    dataset, standardizers = processed
    for view in ("acc", "gyro", "body_acc"):
        samples = dataset[f"train_{view}"].reshape(-1, 3).astype(np.float64)
        assert np.allclose(samples.mean(axis=0), 0, atol=1e-5)
        assert np.allclose(samples.std(axis=0), 1, atol=1e-5)
    raw = load_split(DEFAULT_DATASET_ROOT, "train")
    validation_rows = np.flatnonzero(np.isin(raw["subjects"], VALIDATION_SUBJECTS))
    for k in (0, 500, len(validation_rows) - 1):  # windows of the validation set, compared with the raw files
        row = validation_rows[k]
        expected = (raw["acc"][row] - standardizers["acc"].mean) / standardizers["acc"].std
        assert np.allclose(dataset["validation_acc"][k], expected, atol=1e-6)
        assert dataset["validation_labels"][k] == raw["labels"][row] - 1
        assert dataset["validation_subjects"][k] == raw["subjects"][row]


@requires_dataset
def test_parameters_do_not_depend_on_validation_or_test_data(processed, monkeypatch):
    _, reference = processed
    real_load_split = preprocessing.load_split

    def perturbed_load_split(root, split):
        data = real_load_split(root, split)
        rows = np.isin(data["subjects"], VALIDATION_SUBJECTS) if split == "train" else np.ones(len(data["labels"]), bool)
        for view in ("acc", "gyro"):
            data[view][rows] = data[view][rows] * 100 + 7  # drastic change of validation and test data
        return data

    monkeypatch.setattr(preprocessing, "load_split", perturbed_load_split)
    _, perturbed = build_processed_dataset()
    for view in ("acc", "gyro"):
        assert np.array_equal(perturbed[view].mean, reference[view].mean)
        assert np.array_equal(perturbed[view].std, reference[view].std)


@requires_dataset
def test_no_window_is_shared_between_splits(processed):
    dataset, _ = processed

    def halves(split):
        x = np.concatenate([dataset[f"{split}_acc"], dataset[f"{split}_gyro"]], axis=-1)
        return {h.tobytes() for h in x[:, :64]} | {h.tobytes() for h in x[:, 64:]}

    train, validation, test = halves("train"), halves("validation"), halves("test")
    assert not (train & validation) and not (train & test) and not (validation & test)


@requires_dataset
def test_versioned_parameters_match_a_fresh_computation(processed):
    if not PARAMETERS_PATH.exists():
        pytest.skip("parameters not generated yet")
    _, standardizers = processed
    stored = load_parameters(PARAMETERS_PATH)
    for view, standardizer in standardizers.items():
        assert np.array_equal(stored[view].mean, standardizer.mean)
        assert np.array_equal(stored[view].std, standardizer.std)
