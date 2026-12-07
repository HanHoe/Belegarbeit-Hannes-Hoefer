"""Reproducible XGBoost baseline."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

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


class _StringLabelXGBClassifier(XGBClassifier):
    """XGBClassifier that accepts and returns string class labels.

    XGBoost's native classifier requires integer-encoded targets; this thin
    wrapper performs the encode/decode round trip transparently so it can
    slot into the same pipeline contract as the other classifiers.
    """

    def fit(self, X: Any, y: Any, **kwargs: Any) -> "_StringLabelXGBClassifier":
        self.label_encoder_ = LabelEncoder()
        encoded = self.label_encoder_.fit_transform(np.asarray(y))
        return super().fit(X, encoded, **kwargs)

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray:
        encoded = super().predict(X, **kwargs)
        return self.label_encoder_.inverse_transform(np.asarray(encoded).astype(int))


def build_xgboost_pipeline(
    feature_names: Sequence[str] | None = None,
    **classifier_params: Any,
) -> Pipeline:
    """Build the exact two-step XGBoost pipeline.

    The median imputer owns the fixed 45-feature schema validation. Tree-based
    boosting needs no scaler, matching the Random Forest pattern. The random
    seed and evaluation metric are fixed; other
    XGBClassifier parameters remain configurable.
    """
    ordered_names = _normalise_feature_names(feature_names)
    params = dict(classifier_params)

    requested_seed = params.get("random_state", RANDOM_STATE)
    if requested_seed != RANDOM_STATE:
        raise ValueError("XGBoost random_state must be 42")
    params["random_state"] = RANDOM_STATE

    requested_eval_metric = params.get("eval_metric", "mlogloss")
    if requested_eval_metric != "mlogloss":
        raise ValueError("XGBoost eval_metric must be 'mlogloss'")
    params["eval_metric"] = "mlogloss"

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
            ("xgboost", _StringLabelXGBClassifier(**params)),
        ]
    )


def evaluate_xgboost(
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
    pipeline_path = output_dir / "xgboost_pipeline.joblib"
    metadata_path = output_dir / "xgboost_artifact.json"

    classifier = pipeline.named_steps["xgboost"]
    ordered_names = [str(name) for name in feature_names]
    effective_config_snapshot = (
        dict(config_snapshot)
        if config_snapshot is not None
        else _default_config_snapshot()
    )
    metadata: dict[str, Any] = {
        "model": "xgboost",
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


def train_xgboost_baseline(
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

    pipeline = build_xgboost_pipeline(
        feature_names=ordered_names,
        **dict(classifier_params or {}),
    )
    pipeline.fit(X_train, train_values)
    metrics = evaluate_xgboost(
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
        "model": "xgboost",
        "random_state": RANDOM_STATE,
        "pipeline_steps": [name for name, _ in pipeline.steps],
        "active_labels": list(labels),
        "feature_names": list(ordered_names),
        "ordered_feature_names": list(ordered_names),
        "split_ids": _json_safe(split_ids or {}),
        "config_snapshot": _json_safe(effective_config_snapshot),
        "selected_hyperparameters": _json_safe(
            pipeline.named_steps["xgboost"].get_params(deep=False)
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
    "build_xgboost_pipeline",
    "evaluate_xgboost",
    "train_xgboost_baseline",
]
