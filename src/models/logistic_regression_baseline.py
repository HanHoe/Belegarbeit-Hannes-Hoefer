"""Reproducible Logistic Regression baseline."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import classification_metrics
from src.models.random_forest_baseline import (
    ACTIVE_LABELS,
    EXPECTED_FEATURE_COUNT,
    RANDOM_STATE,
    MedianImputer,
    _default_config_snapshot,
    _json_safe,
    _normalise_feature_names,
    _resolve_feature_names,
    _row_count,
)


def build_logistic_regression_pipeline(
    feature_names: Sequence[str] | None = None,
    **classifier_params: Any,
) -> Pipeline:
    """Build the exact three-step Logistic Regression pipeline.

    The median imputer owns the fixed 45-feature schema validation. Both the
    imputer and scaler are fitted by ``Pipeline.fit`` on training data only.
    """
    ordered_names = _normalise_feature_names(feature_names)
    params = dict(classifier_params)

    requested_seed = params.get("random_state", RANDOM_STATE)
    if requested_seed != RANDOM_STATE:
        raise ValueError("Logistic Regression random_state must be 42")
    params["random_state"] = RANDOM_STATE

    requested_max_iter = params.get("max_iter", 1000)
    try:
        max_iter = int(requested_max_iter)
    except (TypeError, ValueError) as exc:
        raise ValueError("Logistic Regression max_iter must be an integer >= 1000") from exc
    if max_iter < 1000:
        raise ValueError("Logistic Regression max_iter must be >= 1000")
    params["max_iter"] = max_iter

    return Pipeline(
        steps=[
            (
                "imputer",
                MedianImputer(
                    strategy="median",
                    feature_names=ordered_names,
                    expected_feature_count=EXPECTED_FEATURE_COUNT,
                ),
            ),
            ("scaler", StandardScaler()),
            ("logistic_regression", LogisticRegression(**params)),
        ]
    )


def evaluate_logistic_regression(
    pipeline: Pipeline,
    X_val: Any,
    y_val: Sequence[Any],
    *,
    active_labels: Sequence[str] = ACTIVE_LABELS,
) -> dict[str, Any]:
    """Predict and evaluate one validation partition."""
    return classification_metrics(
        y_val,
        pipeline.predict(X_val),
        labels=active_labels,
    )


def _persist_artifacts(
    pipeline: Pipeline,
    metrics: Mapping[str, Any],
    *,
    output_dir: Path,
    feature_names: Sequence[str],
    active_labels: Sequence[str],
    split_ids: Mapping[str, Any] | None,
    config_snapshot: Mapping[str, Any] | None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = output_dir / "logistic_regression_pipeline.joblib"
    metadata_path = output_dir / "logistic_regression_artifact.json"

    classifier = pipeline.named_steps["logistic_regression"]
    ordered_names = [str(name) for name in feature_names]
    effective_config_snapshot = (
        dict(config_snapshot)
        if config_snapshot is not None
        else _default_config_snapshot()
    )
    metadata: dict[str, Any] = {
        "model": "logistic_regression",
        "random_state": RANDOM_STATE,
        "pipeline_steps": [name for name, _ in pipeline.steps],
        "active_labels": [str(label) for label in active_labels],
        "feature_names": ordered_names,
        "ordered_feature_names": ordered_names,
        "split_ids": _json_safe(split_ids or {}),
        "config_snapshot": _json_safe(effective_config_snapshot),
        "selected_hyperparameters": _json_safe(classifier.get_params(deep=False)),
        "metrics": _json_safe(dict(metrics)),
        "validation_macro_f1": float(metrics["macro_f1"]),
        "validation_f1": float(metrics["macro_f1"]),
    }

    joblib.dump(pipeline, pipeline_path)
    with metadata_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")

    return {
        "pipeline": pipeline_path,
        "metadata": metadata_path,
    }, metadata


def train_logistic_regression_baseline(
    X_train: Any,
    y_train: Sequence[Any],
    X_val: Any,
    y_val: Sequence[Any],
    *,
    feature_names: Sequence[str] | None = None,
    active_labels: Sequence[str] = ACTIVE_LABELS,
    split_ids: Mapping[str, Any] | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    output_dir: Path | None = None,
    classifier_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit on train, evaluate on validation, and optionally persist artifacts.

    There is intentionally no ``X_test``/``y_test`` parameter. This keeps the
    train/validation boundary explicit and prevents premature test-set access.
    """
    ordered_names = _resolve_feature_names(X_train, feature_names)
    labels = tuple(str(label) for label in active_labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("active_labels must contain unique labels")

    train_values = np.asarray(y_train, dtype=object)
    validation_values = np.asarray(y_val, dtype=object)
    if train_values.ndim != 1 or validation_values.ndim != 1:
        raise ValueError("y_train and y_val must be one-dimensional")
    if len(train_values) == 0 or len(validation_values) == 0:
        raise ValueError("training and validation partitions must not be empty")
    if len(train_values) != _row_count(X_train):
        raise ValueError("X_train and y_train must contain the same number of rows")
    if len(validation_values) != _row_count(X_val):
        raise ValueError("X_val and y_val must contain the same number of rows")

    allowed = set(labels)
    observed = {str(value) for value in np.concatenate((train_values, validation_values))}
    unknown = sorted(observed - allowed)
    if unknown:
        raise ValueError(f"unknown class label(s) not in active labels: {unknown}")

    pipeline = build_logistic_regression_pipeline(
        feature_names=ordered_names,
        **dict(classifier_params or {}),
    )
    pipeline.fit(X_train, train_values)
    metrics = evaluate_logistic_regression(
        pipeline,
        X_val,
        validation_values,
        active_labels=labels,
    )

    effective_config_snapshot = (
        dict(config_snapshot)
        if config_snapshot is not None
        else _default_config_snapshot()
    )
    artifact_paths: dict[str, Path] = {}
    metadata: dict[str, Any] = {
        "model": "logistic_regression",
        "random_state": RANDOM_STATE,
        "pipeline_steps": [name for name, _ in pipeline.steps],
        "active_labels": list(labels),
        "feature_names": list(ordered_names),
        "ordered_feature_names": list(ordered_names),
        "split_ids": _json_safe(split_ids or {}),
        "config_snapshot": _json_safe(effective_config_snapshot),
        "selected_hyperparameters": _json_safe(
            pipeline.named_steps["logistic_regression"].get_params(deep=False)
        ),
        "metrics": _json_safe(metrics),
        "validation_macro_f1": float(metrics["macro_f1"]),
        "validation_f1": float(metrics["macro_f1"]),
    }
    if output_dir is not None:
        artifact_paths, metadata = _persist_artifacts(
            pipeline,
            metrics,
            output_dir=Path(output_dir),
            feature_names=ordered_names,
            active_labels=labels,
            split_ids=split_ids,
            config_snapshot=effective_config_snapshot,
        )

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "metadata": metadata,
        "artifact_paths": artifact_paths,
    }


__all__ = [
    "ACTIVE_LABELS",
    "EXPECTED_FEATURE_COUNT",
    "RANDOM_STATE",
    "build_logistic_regression_pipeline",
    "evaluate_logistic_regression",
    "train_logistic_regression_baseline",
]
