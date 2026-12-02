"""Classification metrics of the protocol (section 8). Main metric: macro-F1."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from multiview_har.preprocessing import CLASS_NAMES

CLASSES = list(range(len(CLASS_NAMES)))  # encoded labels 0..5


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    """Macro-F1 (main metric), accuracy, macro precision and recall, micro-F1, F1 per class, confusion matrix.

    Classes absent from the predictions get a precision of 0 (zero_division=0). For single-label multi-class
    classification, micro-F1 equals accuracy; it is reported for completeness.
    """
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    per_class = f1_score(labels, predictions, labels=CLASSES, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(labels, predictions, labels=CLASSES, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(precision_score(labels, predictions, labels=CLASSES, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, predictions, labels=CLASSES, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, predictions, labels=CLASSES, average="micro", zero_division=0)),
        "f1_per_class": {CLASS_NAMES[k]: float(per_class[k]) for k in CLASSES},
        "confusion_matrix": confusion_matrix(labels, predictions, labels=CLASSES).tolist(),
    }


def per_subject_macro_f1(labels: np.ndarray, predictions: np.ndarray, subjects: np.ndarray) -> dict[int, float]:
    """Macro-F1 computed separately for each participant (unit of the paired comparisons, protocol section 9).

    The average runs over the classes present in the participant's labels or predictions, so that a class
    the participant never performed does not count as an F1 of 0 (every participant of UCI HAR performed the
    six activities, so all classes are normally present).
    """
    labels, predictions, subjects = np.asarray(labels), np.asarray(predictions), np.asarray(subjects)
    scores = {}
    for s in np.unique(subjects):
        mask = subjects == s
        present = np.union1d(labels[mask], predictions[mask])
        scores[int(s)] = float(f1_score(labels[mask], predictions[mask], labels=present, average="macro", zero_division=0))
    return scores
