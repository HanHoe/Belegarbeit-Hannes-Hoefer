"""Deterministic classification metrics for model experiments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    labels: Sequence[str],
) -> dict[str, Any]:
    """Return JSON-serializable class metrics in a fixed label order.

    The explicit ``labels`` argument ensures that confusion-matrix rows and
    per-class metrics remain stable even when a validation partition contains
    no prediction for one of the classes.
    """
    ordered_labels = [str(label) for label in labels]
    if not ordered_labels or len(set(ordered_labels)) != len(ordered_labels):
        raise ValueError("labels must contain at least one unique class label")

    true_values = np.asarray(y_true, dtype=object)
    predicted_values = np.asarray(y_pred, dtype=object)
    if true_values.ndim != 1 or predicted_values.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if len(true_values) != len(predicted_values):
        raise ValueError(
            "y_true and y_pred must contain the same number of observations"
        )
    if len(true_values) == 0:
        raise ValueError("cannot evaluate an empty validation partition")

    allowed = set(ordered_labels)
    observed = {str(value) for value in np.concatenate((true_values, predicted_values))}
    unknown = sorted(observed - allowed)
    if unknown:
        raise ValueError(f"unknown class label(s) not in active labels: {unknown}")

    precision = precision_score(
        true_values,
        predicted_values,
        labels=ordered_labels,
        average=None,
        zero_division=0,
    )
    recall = recall_score(
        true_values,
        predicted_values,
        labels=ordered_labels,
        average=None,
        zero_division=0,
    )
    class_f1 = f1_score(
        true_values,
        predicted_values,
        labels=ordered_labels,
        average=None,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(class_f1[index]),
        }
        for index, label in enumerate(ordered_labels)
    }

    return {
        "labels": ordered_labels,
        "accuracy": float(accuracy_score(true_values, predicted_values)),
        "macro_f1": float(
            f1_score(
                true_values,
                predicted_values,
                labels=ordered_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "per_class": per_class,
        "per_class_precision": {
            label: values["precision"] for label, values in per_class.items()
        },
        "per_class_recall": {
            label: values["recall"] for label, values in per_class.items()
        },
        "per_class_f1": {label: values["f1"] for label, values in per_class.items()},
        "confusion_matrix": confusion_matrix(
            true_values, predicted_values, labels=ordered_labels
        ).astype(int).tolist(),
    }
