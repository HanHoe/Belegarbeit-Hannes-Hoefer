"""Train-only CV tuning and guarded final evaluation for baseline models.

The module deliberately separates the workflow into two boundaries:

* :func:`tune_models_with_cross_validation` accepts train and validation data
  only. It performs all grid searches on the training partition and persists
  the validation-based production-candidate decision.
* :func:`evaluate_selected_model_on_test` accepts test data only after that
  decision exists and refuses a second evaluation in the same artifact store.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import classification_metrics
from src.models.hyperparameter_grids import (
    MODEL_ORDER,
    get_all_hyperparameter_grids,
    validate_hyperparameter_grids,
)
from src.models.logistic_regression_baseline import build_logistic_regression_pipeline
from src.models.random_forest_baseline import (
    ACTIVE_LABELS,
    EXPECTED_FEATURE_COUNT,
    RANDOM_STATE,
    _canonical_feature_names,
    _default_config_snapshot,
    _feature_count,
    _json_safe,
    _resolve_feature_names,
    _row_count,
    build_random_forest_pipeline,
)
from src.models.svm_baseline import build_svm_pipeline
from src.models.xgboost_baseline import build_xgboost_pipeline
from src.feature_extraction.mirror_augmentation import apply_train_only_mirror_augmentation


_PIPELINE_FACTORIES = {
    "random_forest": build_random_forest_pipeline,
    "logistic_regression": build_logistic_regression_pipeline,
    "svm": build_svm_pipeline,
    "xgboost": build_xgboost_pipeline,
}
_CLASSIFIER_STEPS = {
    "random_forest": "random_forest",
    "logistic_regression": "logistic_regression",
    "svm": "svm",
    "xgboost": "xgboost",
}


def _write_json(
    path: Path,
    payload: Mapping[str, Any],
    *,
    exclusive: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        json.dump(_json_safe(payload), handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def _as_1d_labels(values: Sequence[Any], name: str) -> np.ndarray:
    labels = np.asarray(values, dtype=object)
    if labels.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if len(labels) == 0:
        raise ValueError(f"{name} must not be empty")
    return labels


def _validate_feature_frame(
    X: Any,
    *,
    name: str,
    feature_names: Sequence[str],
) -> None:
    count = _feature_count(X)
    if count != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"{name} must contain exactly {EXPECTED_FEATURE_COUNT} angle features; "
            f"received {count}"
        )
    if isinstance(X, pd.DataFrame):
        received = tuple(str(column) for column in X.columns)
        expected = tuple(str(column) for column in feature_names)
        if received != expected:
            raise ValueError(
                f"{name} feature schema mismatch: expected 45 ordered angle features "
                f"{list(expected)}, received {list(received)}"
            )


def _validate_train_and_validation(
    X_train: Any,
    y_train: Sequence[Any],
    X_val: Any,
    y_val: Sequence[Any],
    *,
    feature_names: Sequence[str] | None,
    active_labels: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray, np.ndarray]:
    ordered_names = _resolve_feature_names(X_train, feature_names)
    labels = tuple(str(label) for label in active_labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("active_labels must contain unique labels")

    train_values = _as_1d_labels(y_train, "y_train")
    validation_values = _as_1d_labels(y_val, "y_val")
    _validate_feature_frame(X_train, name="X_train", feature_names=ordered_names)
    _validate_feature_frame(X_val, name="X_val", feature_names=ordered_names)
    if len(train_values) != _row_count(X_train):
        raise ValueError("X_train and y_train must contain the same number of rows")
    if len(validation_values) != _row_count(X_val):
        raise ValueError("X_val and y_val must contain the same number of rows")

    allowed = set(labels)
    observed = {str(value) for value in np.concatenate((train_values, validation_values))}
    unknown = sorted(observed - allowed)
    if unknown:
        raise ValueError(f"unknown class label(s) not in active labels: {unknown}")

    class_counts = {label: int(np.sum(train_values == label)) for label in labels}
    if min(class_counts.values()) < 5:
        raise ValueError(
            "training partition must contain at least 5 observations per active "
            f"class for five-fold stratified CV; counts={class_counts}"
        )
    return ordered_names, labels, train_values, validation_values


def _validate_train_only(
    X_train: Any,
    y_train: Sequence[Any],
    *,
    feature_names: Sequence[str] | None,
    active_labels: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
    ordered_names = _resolve_feature_names(X_train, feature_names)
    labels = tuple(str(label) for label in active_labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("active_labels must contain unique labels")
    train_values = _as_1d_labels(y_train, "y_train")
    _validate_feature_frame(X_train, name="X_train", feature_names=ordered_names)
    if len(train_values) != _row_count(X_train):
        raise ValueError("X_train and y_train must contain the same number of rows")
    unknown = sorted({str(value) for value in train_values} - set(labels))
    if unknown:
        raise ValueError(f"unknown class label(s) not in active labels: {unknown}")
    class_counts = {label: int(np.sum(train_values == label)) for label in labels}
    if min(class_counts.values()) < 5:
        raise ValueError(
            "training partition must contain at least 5 observations per active "
            f"class for five inner folds; counts={class_counts}"
        )
    return ordered_names, labels, train_values


def _build_pipeline(model_name: str, feature_names: Sequence[str]) -> Pipeline:
    try:
        factory = _PIPELINE_FACTORIES[model_name]
    except KeyError as exc:
        raise ValueError(f"unknown model {model_name!r}; expected {list(MODEL_ORDER)}") from exc
    return factory(feature_names=feature_names)


def _model_name_from_pipeline(pipeline: Pipeline) -> str:
    step_names = set(pipeline.named_steps)
    for model_name in MODEL_ORDER:
        if _CLASSIFIER_STEPS[model_name] in step_names:
            return model_name
    raise ValueError("pipeline must be one of the four Epic 5 baseline pipelines")


def _validate_model_grid(
    model_name: str,
    pipeline: Pipeline,
    grid: Mapping[str, Sequence[Any]],
) -> dict[str, list[Any]]:
    classifier_prefix = f"{_CLASSIFIER_STEPS[model_name]}__"
    available = pipeline.get_params(deep=True)
    normalized: dict[str, list[Any]] = {}
    for parameter, values in grid.items():
        if not parameter.startswith(classifier_prefix):
            raise ValueError(
                f"{model_name} grid may tune classifier parameters only; "
                f"received {parameter!r}"
            )
        if parameter not in available:
            raise ValueError(
                f"unknown {model_name} hyperparameter {parameter!r}; "
                f"available parameters include {sorted(available)}"
            )
        normalized[parameter] = list(values)
    if not normalized or any(not values for values in normalized.values()):
        raise ValueError(f"hyperparameter grid for {model_name!r} must not be empty")
    return normalized


def _candidate_scores(search: GridSearchCV, cv_folds: int) -> list[dict[str, Any]]:
    results = search.cv_results_
    candidates: list[dict[str, Any]] = []
    for index, params in enumerate(results["params"]):
        fold_scores = [
            float(results[f"split{fold}_test_score"][index]) for fold in range(cv_folds)
        ]
        candidates.append(
            {
                "params": _json_safe(params),
                "fold_scores": fold_scores,
                "mean_macro_f1": float(results["mean_test_score"][index]),
                "std_macro_f1": float(results["std_test_score"][index]),
                "rank": int(results["rank_test_score"][index]),
            }
        )
    return candidates


def cross_validate_model(
    pipeline: Pipeline,
    X_train: Any,
    y_train: Sequence[Any],
    *,
    param_grid: Mapping[str, Sequence[Any]],
    cv_folds: int = 5,
    random_state: int = RANDOM_STATE,
    scoring: str = "f1_macro",
    n_jobs: int = 1,
    verbose: int = 0,
    cv_splits: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Run one deterministic grid search on the supplied training partition.

    When ``cv_splits`` is given, those positional ``(train_idx, test_idx)``
    pairs replace the default stratified folds (used for blocked nested CV).
    """
    if random_state != RANDOM_STATE:
        raise ValueError("cross-validation random_state must be 42")
    if scoring != "f1_macro":
        raise ValueError("Story 5-4 requires macro F1 scoring ('f1_macro')")
    if cv_folds != 5:
        raise ValueError("Story 5-4 requires exactly five stratified CV folds")
    train_values = _as_1d_labels(y_train, "y_train")
    if len(train_values) != _row_count(X_train):
        raise ValueError("X_train and y_train must contain the same number of rows")
    model_name = _model_name_from_pipeline(pipeline)
    normalized_grid = _validate_model_grid(model_name, pipeline, param_grid)
    if cv_splits is None:
        cv: Any = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        cv_strategy, cv_shuffle = "stratified", True
    else:
        cv = [(np.asarray(train_idx), np.asarray(test_idx)) for train_idx, test_idx in cv_splits]
        if len(cv) != cv_folds:
            raise ValueError(f"cv_splits must contain exactly {cv_folds} folds; received {len(cv)}")
        cv_strategy, cv_shuffle = "blocked", False
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=normalized_grid,
        scoring=scoring,
        cv=cv,
        refit=True,
        n_jobs=n_jobs,
        verbose=verbose,
        return_train_score=False,
    )
    search.fit(X_train, train_values)
    candidates = _candidate_scores(search, cv_folds)
    best_index = int(search.best_index_)
    return {
        "search": search,
        "pipeline": search.best_estimator_,
        "best_params": _json_safe(search.best_params_),
        "best_index": best_index,
        "best_score": float(search.best_score_),
        "fold_scores": candidates[best_index]["fold_scores"],
        "candidate_scores": candidates,
        "cv_folds": cv_folds,
        "cv_strategy": cv_strategy,
        "cv_shuffle": cv_shuffle,
        "random_state": RANDOM_STATE,
        "scoring": scoring,
    }


def _model_metadata(
    model_name: str,
    result: Mapping[str, Any],
    *,
    feature_names: Sequence[str],
    active_labels: Sequence[str],
    split_ids: Mapping[str, Any] | None,
    config_snapshot: Mapping[str, Any] | None,
) -> dict[str, Any]:
    pipeline = result["pipeline"]
    classifier = pipeline.named_steps[_CLASSIFIER_STEPS[model_name]]
    train_metrics = result.get("train_metrics", {})
    validation_metrics = result["validation_metrics"]
    return {
        "model": model_name,
        "random_state": RANDOM_STATE,
        "pipeline_steps": [name for name, _ in pipeline.steps],
        "active_labels": [str(label) for label in active_labels],
        "feature_names": [str(name) for name in feature_names],
        "ordered_feature_names": [str(name) for name in feature_names],
        "train_metrics": _json_safe(train_metrics),
        "train_accuracy": float(train_metrics.get("accuracy", 0.0)),
        "validation_accuracy": float(validation_metrics["accuracy"]),
        "split_ids": _json_safe(split_ids or {}),
        "config_snapshot": _json_safe(config_snapshot or {}),
        "selected_hyperparameters": _json_safe(classifier.get_params(deep=False)),
        "best_params": _json_safe(result["best_params"]),
        "cv_folds": int(result["cv_folds"]),
        "cv_strategy": result["cv_strategy"],
        "cv_shuffle": bool(result["cv_shuffle"]),
        "scoring": result["scoring"],
        "fold_scores": _json_safe(result["fold_scores"]),
        "cv_scores": _json_safe(result["fold_scores"]),
        "per_fold_scores": _json_safe(result["fold_scores"]),
        "cv_mean_macro_f1": float(result["best_score"]),
        "mean_cv_macro_f1": float(result["best_score"]),
        "cv_std_macro_f1": float(np.std(result["fold_scores"], ddof=0)),
        "candidate_scores": _json_safe(result["candidate_scores"]),
        "cv_results": _json_safe(result["candidate_scores"]),
        "validation_metrics": _json_safe(validation_metrics),
        "validation_macro_f1": float(validation_metrics["macro_f1"]),
        "validation_f1": float(validation_metrics["macro_f1"]),
    }


def _persist_model(
    model_name: str,
    pipeline: Pipeline,
    metadata: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = output_dir / f"{model_name}_tuned_pipeline.joblib"
    metadata_path = output_dir / f"{model_name}_tuned_artifact.json"
    joblib.dump(pipeline, pipeline_path)
    _write_json(metadata_path, metadata)
    return {"pipeline": pipeline_path, "metadata": metadata_path}


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _json_safe(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def select_production_candidate(
    model_results: Mapping[str, Mapping[str, Any]],
    *,
    output_dir: Path | None,
    score_key: str = "validation_macro_f1",
) -> dict[str, Any]:
    """Persist the highest-macro-F1 model (by ``score_key``) before test access."""
    missing = [model for model in MODEL_ORDER if model not in model_results]
    if missing:
        raise ValueError(f"candidate selection requires all Epic 5 models: missing {missing}")

    scores: dict[str, float] = {}
    for model in MODEL_ORDER:
        entry = model_results[model]
        raw_score = entry.get(score_key)
        if raw_score is None and score_key == "validation_macro_f1":
            raw_score = entry.get("validation_metrics", {}).get("macro_f1")
        if raw_score is None:
            raise ValueError(f"{score_key} is missing for {model}")
        scores[model] = float(raw_score)
    if not all(np.isfinite(score) for score in scores.values()):
        raise ValueError(f"{score_key} values must be finite: {scores}")
    candidate = max(
        MODEL_ORDER,
        key=lambda model: (scores[model], -MODEL_ORDER.index(model)),
    )
    selected = model_results[candidate]
    feature_names = [str(name) for name in selected.get("feature_names", [])]
    if not feature_names:
        feature_names = [str(name) for name in _canonical_feature_names()]
    active_labels = [str(label) for label in selected.get("active_labels", ACTIVE_LABELS)]
    split_ids = _json_safe(selected.get("split_ids", {}))
    config_snapshot = _json_safe(selected.get("config_snapshot", {}))
    comparisons = {
        model: {
            "selection_score": scores[model],
            **({"validation_macro_f1": scores[model]} if score_key == "validation_macro_f1" else {}),
            "cv_mean_macro_f1": float(model_results[model].get("cv_mean_macro_f1", 0.0)),
            "best_params": _json_safe(model_results[model].get("best_params", {})),
        }
        for model in MODEL_ORDER
    }
    version_payload = {
        "production_candidate": candidate,
        "selected_hyperparameters": comparisons[candidate]["best_params"],
        "feature_names": feature_names,
        "active_labels": active_labels,
        "split_ids": split_ids,
        "config_snapshot": config_snapshot,
    }
    metadata: dict[str, Any] = {
        "production_candidate": candidate,
        "candidate_model_version": _canonical_digest(version_payload),
        "selection_rationale": (
            "highest validation macro F1"
            if score_key == "validation_macro_f1"
            else f"highest {score_key} (inner blocked CV macro F1)"
        ),
        "selection_metric": score_key,
        "model_comparison": comparisons,
        "active_labels": active_labels,
        "feature_names": feature_names,
        "ordered_feature_names": feature_names,
        "split_ids": split_ids,
        "config_snapshot": config_snapshot,
        "random_state": RANDOM_STATE,
    }
    if output_dir is not None:
        output_path = Path(output_dir)
        test_path = output_path / "test_evaluation.json"
        if test_path.exists():
            raise RuntimeError("test partition already evaluated; selection is immutable")
        selection_path = output_path / "production_candidate.json"
        _write_json(selection_path, metadata)
        metadata["artifact_path"] = selection_path
        metadata["selection_path"] = selection_path
    else:
        metadata["artifact_path"] = None
        metadata["selection_path"] = None
    return metadata


def tune_models_with_cross_validation(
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
    param_grids: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
    cv_folds: int = 5,
    n_jobs: int = 1,
    verbose: int = 0,
    mirror_augmentation: bool = False,
) -> dict[str, Any]:
    """Tune all baselines on train, compare them on validation, and persist selection.

    There is intentionally no test-partition argument. Test evaluation is a
    separate guarded operation exposed by :func:`evaluate_selected_model_on_test`.
    """
    if output_dir is not None and (Path(output_dir) / "test_evaluation.json").exists():
        raise RuntimeError("test partition already evaluated; start a fresh artifact store")
    if cv_folds != 5:
        raise ValueError("Story 5-4 requires exactly five stratified CV folds")

    if mirror_augmentation:
        X_train, y_train = apply_train_only_mirror_augmentation(X_train, y_train)

    ordered_names, labels, train_values, validation_values = _validate_train_and_validation(
        X_train,
        y_train,
        X_val,
        y_val,
        feature_names=feature_names,
        active_labels=active_labels,
    )
    effective_config_snapshot = (
        dict(config_snapshot)
        if config_snapshot is not None
        else _default_config_snapshot()
    )
    grids = (
        {
            model: {parameter: list(values) for parameter, values in grid.items()}
            for model, grid in param_grids.items()
        }
        if param_grids is not None
        else get_all_hyperparameter_grids()
    )
    validate_hyperparameter_grids(grids)

    model_results: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        pipeline = _build_pipeline(model_name, ordered_names)
        grid = _validate_model_grid(model_name, pipeline, grids[model_name])
        cv_result = cross_validate_model(
            pipeline,
            X_train,
            train_values,
            param_grid=grid,
            cv_folds=cv_folds,
            random_state=RANDOM_STATE,
            scoring="f1_macro",
            n_jobs=n_jobs,
            verbose=verbose,
        )
        validation_metrics = classification_metrics(
            validation_values,
            cv_result["pipeline"].predict(X_val),
            labels=labels,
        )
        train_metrics = classification_metrics(
            train_values,
            cv_result["pipeline"].predict(X_train),
            labels=labels,
        )
        model_result: dict[str, Any] = {
            **cv_result,
            "model": model_name,
            "feature_names": list(ordered_names),
            "ordered_feature_names": list(ordered_names),
            "active_labels": list(labels),
            "split_ids": _json_safe(split_ids or {}),
            "config_snapshot": _json_safe(effective_config_snapshot),
            "train_metrics": train_metrics,
            "train_accuracy": float(train_metrics["accuracy"]),
            "validation_accuracy": float(validation_metrics["accuracy"]),
            "validation_metrics": validation_metrics,
            "validation_macro_f1": float(validation_metrics["macro_f1"]),
        }
        metadata = _model_metadata(
            model_name,
            model_result,
            feature_names=ordered_names,
            active_labels=labels,
            split_ids=split_ids,
            config_snapshot=effective_config_snapshot,
        )
        artifact_paths: dict[str, Path] = {}
        if output_dir is not None:
            artifact_paths = _persist_model(
                model_name,
                cv_result["pipeline"],
                metadata,
                output_dir=Path(output_dir),
            )
        model_result["metadata"] = metadata
        model_result["artifact_paths"] = artifact_paths
        model_results[model_name] = model_result

    selection = select_production_candidate(model_results, output_dir=output_dir)
    return {"models": model_results, "selection": selection}


def tune_models_with_nested_cv(
    X_train: Any,
    y_train: Sequence[Any],
    *,
    inner_folds: Sequence[tuple[np.ndarray, np.ndarray]],
    feature_names: Sequence[str] | None = None,
    active_labels: Sequence[str] = ACTIVE_LABELS,
    split_ids: Mapping[str, Any] | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    output_dir: Path | None = None,
    param_grids: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
    n_jobs: int = 1,
    verbose: int = 0,
    mirror_augmentation: bool = False,
) -> dict[str, Any]:
    """Tune all baselines on one outer training set using inner blocked CV only.

    The production candidate is the model with the highest mean inner-CV macro
    F1. Each model is refit on the full outer training set. No validation or
    test partition is accepted; the caller evaluates the returned candidate once
    on the outer test fold through :func:`evaluate_selected_model_on_test`.

    With ``mirror_augmentation`` a mirrored copy of every outer-training row is
    appended. Inner training folds receive the mirrored copies of their own rows
    only; inner validation folds stay original, so no mirrored copy of a
    validation clip is ever used for fitting in the same inner fold.
    """
    if output_dir is not None and (Path(output_dir) / "test_evaluation.json").exists():
        raise RuntimeError("test partition already evaluated; start a fresh artifact store")
    folds = [(np.asarray(train_idx), np.asarray(test_idx)) for train_idx, test_idx in inner_folds]
    if len(folds) != 5:
        raise ValueError(f"nested tuning requires exactly five inner folds; received {len(folds)}")
    if mirror_augmentation:
        n_original = _row_count(X_train)
        X_train, y_train = apply_train_only_mirror_augmentation(X_train, y_train)
        folds = [
            (np.concatenate([train_idx, train_idx + n_original]), test_idx)
            for train_idx, test_idx in folds
        ]

    ordered_names, labels, train_values = _validate_train_only(
        X_train,
        y_train,
        feature_names=feature_names,
        active_labels=active_labels,
    )
    effective_config_snapshot = (
        dict(config_snapshot)
        if config_snapshot is not None
        else _default_config_snapshot()
    )
    grids = (
        {
            model: {parameter: list(values) for parameter, values in grid.items()}
            for model, grid in param_grids.items()
        }
        if param_grids is not None
        else get_all_hyperparameter_grids()
    )
    validate_hyperparameter_grids(grids)

    model_results: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        pipeline = _build_pipeline(model_name, ordered_names)
        grid = _validate_model_grid(model_name, pipeline, grids[model_name])
        cv_result = cross_validate_model(
            pipeline,
            X_train,
            train_values,
            param_grid=grid,
            cv_folds=5,
            random_state=RANDOM_STATE,
            scoring="f1_macro",
            n_jobs=n_jobs,
            verbose=verbose,
            cv_splits=folds,
        )
        model_result: dict[str, Any] = {
            **cv_result,
            "model": model_name,
            "feature_names": list(ordered_names),
            "ordered_feature_names": list(ordered_names),
            "active_labels": list(labels),
            "split_ids": _json_safe(split_ids or {}),
            "config_snapshot": _json_safe(effective_config_snapshot),
            "cv_mean_macro_f1": float(cv_result["best_score"]),
            "cv_std_macro_f1": float(np.std(cv_result["fold_scores"], ddof=0)),
        }
        if output_dir is not None:
            output_path = Path(output_dir)
            joblib.dump(cv_result["pipeline"], output_path / f"{model_name}_nested_pipeline.joblib")
            _write_json(
                output_path / f"{model_name}_nested_cv.json",
                {
                    "model": model_name,
                    "best_params": model_result["best_params"],
                    "cv_mean_macro_f1": model_result["cv_mean_macro_f1"],
                    "cv_std_macro_f1": model_result["cv_std_macro_f1"],
                    "fold_scores": model_result["fold_scores"],
                    "candidate_scores": model_result["candidate_scores"],
                    "cv_strategy": model_result["cv_strategy"],
                    "cv_folds": model_result["cv_folds"],
                    "scoring": model_result["scoring"],
                    "random_state": RANDOM_STATE,
                    "feature_names": model_result["feature_names"],
                    "active_labels": model_result["active_labels"],
                    "split_ids": model_result["split_ids"],
                },
            )
        model_results[model_name] = model_result

    selection = select_production_candidate(
        model_results,
        output_dir=output_dir,
        score_key="cv_mean_macro_f1",
    )
    return {"models": model_results, "selection": selection}


def evaluate_selected_model_on_test(
    pipeline: Pipeline,
    X_test: Any,
    y_test: Sequence[Any],
    *,
    selection_path: Path,
    active_labels: Sequence[str] = ACTIVE_LABELS,
    output_dir: Path | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Evaluate the persisted production candidate once and write an audit artifact."""
    selection_file = Path(selection_path)
    if not selection_file.is_file():
        raise RuntimeError(
            "production candidate is not persisted; run model selection before test evaluation"
        )
    try:
        selection = json.loads(selection_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("production candidate artifact cannot be loaded") from exc
    candidate = selection.get("production_candidate")
    persisted_version = selection.get("candidate_model_version")
    if not candidate or not persisted_version:
        raise RuntimeError("production candidate artifact is incomplete")
    effective_version = model_version or persisted_version
    if effective_version != persisted_version:
        raise ValueError("model_version does not match the persisted production candidate")

    target_dir = Path(output_dir) if output_dir is not None else selection_file.parent
    test_path = target_dir / "test_evaluation.json"
    if test_path.exists():
        raise RuntimeError("test partition already evaluated; repeated evaluation is blocked")

    labels = tuple(str(label) for label in active_labels)
    feature_names = tuple(str(name) for name in selection.get("feature_names", []))
    if len(feature_names) != EXPECTED_FEATURE_COUNT:
        feature_names = _canonical_feature_names()
    _validate_feature_frame(X_test, name="X_test", feature_names=feature_names)
    test_values = _as_1d_labels(y_test, "y_test")
    if len(test_values) != _row_count(X_test):
        raise ValueError("X_test and y_test must contain the same number of rows")
    unknown = sorted({str(value) for value in test_values} - set(labels))
    if unknown:
        raise ValueError(f"unknown class label(s) not in active labels: {unknown}")

    metrics = classification_metrics(
        test_values,
        pipeline.predict(X_test),
        labels=labels,
    )
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    metadata: dict[str, Any] = {
        "model": candidate,
        "model_version": effective_version,
        "candidate_model_version": effective_version,
        "evaluation_timestamp": timestamp,
        "test_evaluation": True,
        "active_labels": list(labels),
        "feature_names": list(feature_names),
        "ordered_feature_names": list(feature_names),
        "metrics": _json_safe(metrics),
    }
    try:
        _write_json(test_path, metadata, exclusive=True)
    except FileExistsError as exc:
        raise RuntimeError("test partition already evaluated; repeated evaluation is blocked") from exc
    return {
        "metrics": metrics,
        "model": candidate,
        "model_version": effective_version,
        "evaluation_timestamp": timestamp,
        "artifact_path": test_path,
        "metadata": metadata,
    }


# Descriptive aliases keep the public boundary discoverable for callers.
run_cross_validation_tuning = tune_models_with_cross_validation
tune_models = tune_models_with_cross_validation
evaluate_on_test_partition = evaluate_selected_model_on_test


__all__ = [
    "cross_validate_model",
    "evaluate_on_test_partition",
    "evaluate_selected_model_on_test",
    "run_cross_validation_tuning",
    "select_production_candidate",
    "tune_models",
    "tune_models_with_cross_validation",
]
