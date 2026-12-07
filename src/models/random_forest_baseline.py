"""Reproducible Random Forest baseline.

The public training helper deliberately accepts only train and validation
partitions. Test data is not needed at this stage and therefore cannot be
accidentally evaluated by this module.
"""

from __future__ import annotations

import json
import inspect
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import classification_metrics

ACTIVE_LABELS: tuple[str, ...] = ("vh_counter", "bh_konter", "vh_topspin", "bh_topspin")
EXPECTED_FEATURE_COUNT = 45
RANDOM_STATE = 42


def _normalise_feature_names(feature_names: Sequence[str] | None) -> tuple[str, ...] | None:
    if feature_names is None:
        return None
    names = tuple(str(name) for name in feature_names)
    if len(names) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            "expected 45 ordered angle feature names, "
            f"received {len(names)}"
        )
    if len(set(names)) != len(names):
        raise ValueError("ordered angle feature names must be unique")
    return names


def _canonical_feature_names() -> tuple[str, ...]:
    """Return the 45 names emitted by the existing pose feature pipeline."""
    from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline

    names = tuple(PoseFeaturePipeline().feature_names)
    if len(names) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            "PoseFeaturePipeline must emit exactly 45 angle features, "
            f"received {len(names)}"
        )
    return names


def _feature_count(X: Any) -> int:
    try:
        shape = X.shape
    except AttributeError:
        shape = np.asarray(X).shape
    if len(shape) != 2:
        raise ValueError(
            "expected 45 angle features in a two-dimensional feature matrix; "
            f"received shape {shape}"
        )
    return int(shape[1])


def _row_count(X: Any) -> int:
    try:
        shape = X.shape
    except AttributeError:
        shape = np.asarray(X).shape
    if len(shape) != 2:
        raise ValueError(
            "expected a two-dimensional feature matrix; "
            f"received shape {shape}"
        )
    return int(shape[0])


class MedianImputer(SimpleImputer):
    """Median imputer that enforces the fixed 45-feature input contract."""

    def __init__(
        self,
        *,
        missing_values: Any = np.nan,
        strategy: str = "median",
        fill_value: Any = None,
        copy: bool = True,
        add_indicator: bool = False,
        keep_empty_features: bool = True,
        feature_names: Sequence[str] | None = None,
        expected_feature_count: int = EXPECTED_FEATURE_COUNT,
    ) -> None:
        imputer_params = {
            "missing_values": missing_values,
            "strategy": strategy,
            "fill_value": fill_value,
            "copy": copy,
            "add_indicator": add_indicator,
        }
        if "keep_empty_features" in inspect.signature(SimpleImputer).parameters:
            imputer_params["keep_empty_features"] = keep_empty_features
        super().__init__(
            **imputer_params,
        )
        _normalise_feature_names(feature_names)
        # Keep the constructor parameter unchanged for sklearn's clone API.
        self.feature_names = feature_names
        self.expected_feature_count = int(expected_feature_count)

    def _validate_schema(self, X: Any) -> None:
        received_count = _feature_count(X)
        if received_count != self.expected_feature_count:
            raise ValueError(
                f"expected {self.expected_feature_count} angle features, "
                f"received {received_count}; expected the 45-feature angle schema"
            )

        if isinstance(X, pd.DataFrame):
            received_names = tuple(str(column) for column in X.columns)
            expected_names = self.feature_names
            if expected_names is None:
                expected_names = getattr(self, "feature_names_", None)
            if expected_names is not None and received_names != tuple(expected_names):
                raise ValueError(
                    "feature schema mismatch: expected 45 ordered angle features "
                    f"{list(expected_names)}, received {list(received_names)}"
                )

    def fit(self, X: Any, y: Any = None) -> "MedianImputer":
        self._validate_schema(X)
        if self.feature_names is not None:
            self.feature_names_ = tuple(self.feature_names)
        elif isinstance(X, pd.DataFrame):
            self.feature_names_ = tuple(str(column) for column in X.columns)
        else:
            self.feature_names_ = None
        return super().fit(X, y)

    def transform(self, X: Any) -> Any:
        self._validate_schema(X)
        return super().transform(X)


def build_random_forest_pipeline(
    feature_names: Sequence[str] | None = None,
    **classifier_params: Any,
) -> Pipeline:
    """Build the exact two-step Random Forest pipeline.

    Args:
        feature_names: Ordered angle feature names. If omitted, only the
            fixed 45-column count is enforced and names are learned from a
            DataFrame during ``fit``.
        **classifier_params: Optional Random Forest parameters. The seed is
            always forced to 42 for reproducibility.
    """
    ordered_names = _normalise_feature_names(feature_names)
    params = dict(classifier_params)
    requested_seed = params.get("random_state", RANDOM_STATE)
    if requested_seed != RANDOM_STATE:
        raise ValueError("Random Forest random_state must be 42")
    params["random_state"] = RANDOM_STATE
    params.setdefault("n_jobs", 1)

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
            ("random_forest", RandomForestClassifier(**params)),
        ]
    )


def evaluate_random_forest(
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


def _resolve_feature_names(
    X_train: Any,
    feature_names: Sequence[str] | None,
) -> tuple[str, ...]:
    explicit = _normalise_feature_names(feature_names)
    if explicit is not None:
        return explicit
    if isinstance(X_train, pd.DataFrame):
        inferred = tuple(str(column) for column in X_train.columns)
        _normalise_feature_names(inferred)
        return inferred
    return _canonical_feature_names()


def _json_safe(value: Any) -> Any:
    """Convert experiment metadata values into deterministic JSON values."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _default_config_snapshot() -> dict[str, Any]:
    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    if not config_path.is_file():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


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
    pipeline_path = output_dir / "random_forest_pipeline.joblib"
    metadata_path = output_dir / "random_forest_artifact.json"

    classifier = pipeline.named_steps["random_forest"]
    ordered_names = [str(name) for name in feature_names]
    effective_config_snapshot = (
        dict(config_snapshot)
        if config_snapshot is not None
        else _default_config_snapshot()
    )
    metadata: dict[str, Any] = {
        "model": "random_forest",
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


def train_random_forest_baseline(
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

    pipeline = build_random_forest_pipeline(
        feature_names=ordered_names,
        **dict(classifier_params or {}),
    )
    pipeline.fit(X_train, train_values)
    metrics = evaluate_random_forest(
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
        "model": "random_forest",
        "random_state": RANDOM_STATE,
        "pipeline_steps": [name for name, _ in pipeline.steps],
        "active_labels": list(labels),
        "feature_names": list(ordered_names),
        "ordered_feature_names": list(ordered_names),
        "split_ids": _json_safe(split_ids or {}),
        "config_snapshot": _json_safe(effective_config_snapshot),
        "selected_hyperparameters": _json_safe(
            pipeline.named_steps["random_forest"].get_params(deep=False)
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
    "MedianImputer",
    "build_random_forest_pipeline",
    "evaluate_random_forest",
    "train_random_forest_baseline",
]
