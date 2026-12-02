"""Tests of the subject-wise training / validation split (src/multiview_har/splits.py)."""

from math import comb

import numpy as np
import pytest

from multiview_har.data import DEFAULT_DATASET_ROOT, is_dataset_complete, load_labels, load_subjects
from multiview_har.splits import (
    VALIDATION_SUBJECTS,
    candidate_splits,
    class_distribution,
    select_validation_subjects,
    split_masks,
    total_variation,
)

requires_dataset = pytest.mark.skipif(not is_dataset_complete(DEFAULT_DATASET_ROOT), reason="dataset not downloaded")


def synthetic_labels_and_subjects(n_subjects=8, windows_per_class=5, seed=0):
    """Every subject performs every activity; class counts vary slightly between subjects."""
    rng = np.random.default_rng(seed)
    labels, subjects = [], []
    for s in range(1, n_subjects + 1):
        for activity in range(1, 7):
            n = windows_per_class + int(rng.integers(0, 3))
            labels += [activity] * n
            subjects += [s] * n
    return np.array(labels), np.array(subjects)


def test_class_distribution_sums_to_one():
    p = class_distribution(np.array([1, 1, 2, 6]))
    assert p.shape == (6,)
    assert np.allclose(p, [0.5, 0.25, 0, 0, 0, 0.25])


def test_total_variation_known_values():
    assert total_variation([0.5, 0.5], [0.5, 0.5]) == 0
    assert total_variation([1.0, 0.0], [0.0, 1.0]) == 1
    assert total_variation([0.6, 0.4], [0.5, 0.5]) == pytest.approx(0.1)


def test_every_subset_is_a_candidate():
    labels, subjects = synthetic_labels_and_subjects(n_subjects=8)
    assert len(candidate_splits(labels, subjects, 3)) == comb(8, 3)


def test_selection_is_deterministic_and_representative():
    labels, subjects = synthetic_labels_and_subjects(n_subjects=8)
    selected = select_validation_subjects(labels, subjects, n_validation=3, seed=0)
    assert selected == select_validation_subjects(labels, subjects, n_validation=3, seed=0)
    assert len(selected) == 3 and set(selected) <= set(np.unique(subjects).tolist())
    distances = dict(candidate_splits(labels, subjects, 3))
    assert distances[selected] <= np.median(list(distances.values()))


def test_split_masks_are_complementary():
    subjects = np.array([1, 1, 2, 3, 3, 4])
    training, validation = split_masks(subjects, validation_subjects=(2, 4))
    assert np.array_equal(validation, [False, False, True, False, False, True])
    assert np.array_equal(training, ~validation)


@requires_dataset
def test_official_split_reproduces_the_recorded_validation_subjects():
    labels = load_labels(DEFAULT_DATASET_ROOT, "train")
    subjects = load_subjects(DEFAULT_DATASET_ROOT, "train")
    assert select_validation_subjects(labels, subjects) == VALIDATION_SUBJECTS

    training, validation = split_masks(subjects)
    assert len(np.unique(subjects[training])) == 16
    assert len(np.unique(subjects[validation])) == 5
    assert set(np.unique(labels[validation])) == set(range(1, 7))
    test_subjects = set(np.unique(load_subjects(DEFAULT_DATASET_ROOT, "test")).tolist())
    assert not set(VALIDATION_SUBJECTS) & test_subjects
