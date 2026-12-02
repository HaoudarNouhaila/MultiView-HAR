"""Subject-wise split of the official training set into training and validation participants.

The official test set is never used here. Validation participants are drawn from the official
training participants, so that no participant is shared between training, validation and test.

Selection rule (decided in Phase 2.0, before any statistic of the EDA is computed):
1. enumerate every set of N_VALIDATION_SUBJECTS participants among the official training participants;
2. for each set, measure the total variation distance between the class distribution of its windows
   and the class distribution of the windows of the remaining (training) participants;
3. keep the half of the candidate sets that are the most representative (distance <= median distance);
4. draw one of them uniformly at random with a fixed seed (SPLIT_SEED).
Step 3 avoids unrepresentative validation sets; step 4 avoids hand-picking the participants.
"""

from itertools import combinations

import numpy as np

from multiview_har.data import ACTIVITY_LABELS

N_VALIDATION_SUBJECTS = 5
SPLIT_SEED = 0

# Result of select_validation_subjects() on the official training set (Phase 2.0).
# tests/test_splits.py checks that the selection rule reproduces this tuple exactly.
VALIDATION_SUBJECTS = (8, 14, 21, 25, 27)


def class_distribution(labels: np.ndarray) -> np.ndarray:
    """Proportion of each activity id 1..6 among the given labels: shape (6,), sums to 1."""
    counts = np.bincount(labels, minlength=max(ACTIVITY_LABELS) + 1)[min(ACTIVITY_LABELS):]
    return counts / counts.sum()


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance between two discrete distributions: 0.5 * sum |p_k - q_k|, in [0, 1]."""
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def candidate_splits(labels: np.ndarray, subjects: np.ndarray, n_validation: int) -> list[tuple[tuple[int, ...], float]]:
    """Every set of n_validation participants, with the total variation distance between the class
    distribution of its windows and that of the other participants' windows.

    The sets are enumerated in lexicographic order of the sorted participant ids (deterministic).
    """
    subject_ids = np.unique(subjects)
    # Per-subject class counts, so that each candidate is evaluated without re-scanning the windows.
    counts = np.stack([np.bincount(labels[subjects == s], minlength=max(ACTIVITY_LABELS) + 1)[min(ACTIVITY_LABELS):]
                       for s in subject_ids])
    total = counts.sum(axis=0)
    candidates = []
    for combo in combinations(range(len(subject_ids)), n_validation):
        validation_counts = counts[list(combo)].sum(axis=0)
        training_counts = total - validation_counts
        distance = total_variation(validation_counts / validation_counts.sum(), training_counts / training_counts.sum())
        candidates.append((tuple(int(subject_ids[k]) for k in combo), distance))
    return candidates


def select_validation_subjects(labels: np.ndarray, subjects: np.ndarray,
                               n_validation: int = N_VALIDATION_SUBJECTS, seed: int = SPLIT_SEED) -> tuple[int, ...]:
    """Apply the selection rule described in the module docstring and return the validation participants."""
    candidates = candidate_splits(labels, subjects, n_validation)
    distances = np.array([distance for _, distance in candidates])
    eligible = [combo for combo, distance in candidates if distance <= np.median(distances)]
    rng = np.random.default_rng(seed)
    return eligible[int(rng.integers(len(eligible)))]


def split_masks(subjects: np.ndarray, validation_subjects=VALIDATION_SUBJECTS) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (training, validation) over the windows of the official training set."""
    is_validation = np.isin(subjects, validation_subjects)
    return ~is_validation, is_validation
