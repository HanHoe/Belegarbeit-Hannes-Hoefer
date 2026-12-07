"""Tests for train-only CV tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.cross_validation_tuning import (
    evaluate_selected_model_on_test,
    select_production_candidate,
    tune_models_with_cross_validation,
    tune_models_with_nested_cv,
)
from src.models.random_forest_baseline import (
    EXPECTED_FEATURE_COUNT,
    RANDOM_STATE,
    build_random_forest_pipeline,
)

FEATURE_NAMES = [f"angle_{index:02d}" for index in range(EXPECTED_FEATURE_COUNT)]
ACTIVE_LABELS = ("vh_counter", "bh_konter")
SMALL_GRIDS = {
    "random_forest": {
        "random_forest__n_estimators": [5, 7],
        "random_forest__max_depth": [None],
    },
    "logistic_regression": {
        "logistic_regression__C": [0.1, 1.0],
    },
    "svm": {
        "svm__C": [0.5, 1.0],
        "svm__gamma": ["scale"],
    },
    "xgboost": {
        "xgboost__n_estimators": [5, 7],
        "xgboost__max_depth": [3],
    },
}


def _dataset() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(RANDOM_STATE)
    x_train = pd.DataFrame(
        rng.normal(size=(40, EXPECTED_FEATURE_COUNT)), columns=FEATURE_NAMES
    )
    x_val = pd.DataFrame(
        rng.normal(size=(12, EXPECTED_FEATURE_COUNT)), columns=FEATURE_NAMES
    )
    x_test = pd.DataFrame(
        rng.normal(size=(12, EXPECTED_FEATURE_COUNT)), columns=FEATURE_NAMES
    )
    y_train = np.array([ACTIVE_LABELS[index % 2] for index in range(len(x_train))])
    y_val = np.array([ACTIVE_LABELS[index % 2] for index in range(len(x_val))])
    y_test = np.array([ACTIVE_LABELS[index % 2] for index in range(len(x_test))])
    x_train.iloc[2, 0] = np.nan
    return x_train, y_train, x_val, y_val, x_test, y_test


def _inner_folds(n_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    positions = np.arange(n_rows)
    return [(positions[positions % 5 != k], positions[positions % 5 == k]) for k in range(5)]


def _run(output_dir: Path) -> dict:
    x_train, y_train, x_val, y_val, _, _ = _dataset()
    return tune_models_with_cross_validation(
        x_train,
        y_train,
        x_val,
        y_val,
        feature_names=FEATURE_NAMES,
        active_labels=ACTIVE_LABELS,
        split_ids={"train": [f"train-{i}" for i in range(40)], "val": ["val"]},
        config_snapshot={"random_state": RANDOM_STATE},
        output_dir=output_dir,
        param_grids=SMALL_GRIDS,
        n_jobs=1,
    )


def test_runs_five_fold_stratified_grid_search_on_train_only(tmp_path: Path) -> None:
    result = _run(tmp_path)

    assert set(result["models"]) == {"random_forest", "logistic_regression", "svm", "xgboost"}
    assert not (tmp_path / "test_evaluation.json").exists()
    for model_name, model_result in result["models"].items():
        assert model_result["cv_folds"] == 5
        assert model_result["cv_strategy"] == "stratified"
        assert model_result["random_state"] == RANDOM_STATE
        assert len(model_result["fold_scores"]) == 5
        assert len(model_result["candidate_scores"]) == 2
        assert model_result["best_params"]
        assert model_result["validation_metrics"]["macro_f1"] == model_result[
            "validation_macro_f1"
        ]
        assert Path(model_result["artifact_paths"]["pipeline"]).is_file()
        assert Path(model_result["artifact_paths"]["metadata"]).is_file()

    selection = result["selection"]
    assert selection["production_candidate"] in result["models"]
    assert selection["selection_rationale"] == "highest validation macro F1"
    selection_path = Path(selection["artifact_path"])
    assert selection_path.is_file()
    persisted_selection = json.loads(selection_path.read_text(encoding="utf-8"))
    assert persisted_selection["candidate_model_version"] == selection[
        "candidate_model_version"
    ]


def test_candidate_selection_uses_stable_model_order_for_ties(tmp_path: Path) -> None:
    model_results = {
        model_name: {
            "validation_macro_f1": 0.5,
            "cv_mean_macro_f1": 0.4,
            "best_params": {},
            "feature_names": FEATURE_NAMES,
            "active_labels": list(ACTIVE_LABELS),
            "split_ids": {},
            "config_snapshot": {},
        }
        for model_name in ("random_forest", "logistic_regression", "svm", "xgboost")
    }

    selection = select_production_candidate(model_results, output_dir=tmp_path)

    assert selection["production_candidate"] == "random_forest"
    assert selection["candidate_model_version"]
    assert (tmp_path / "production_candidate.json").is_file()


def test_test_partition_is_blocked_without_persisted_selection(tmp_path: Path) -> None:
    x_train, y_train, _, _, x_test, y_test = _dataset()
    pipeline = build_random_forest_pipeline(
        feature_names=FEATURE_NAMES, n_estimators=5
    ).fit(x_train, y_train)

    with pytest.raises(RuntimeError, match="production candidate"):
        evaluate_selected_model_on_test(
            pipeline,
            x_test,
            y_test,
            selection_path=tmp_path / "missing-selection.json",
            active_labels=ACTIVE_LABELS,
            output_dir=tmp_path,
        )


def test_test_partition_is_evaluated_once_and_audited(tmp_path: Path) -> None:
    result = _run(tmp_path)
    _, _, _, _, x_test, y_test = _dataset()
    model_result = result["models"][result["selection"]["production_candidate"]]

    test_result = evaluate_selected_model_on_test(
        model_result["pipeline"],
        x_test,
        y_test,
        selection_path=result["selection"]["artifact_path"],
        active_labels=ACTIVE_LABELS,
        output_dir=tmp_path,
    )

    assert test_result["metrics"]["labels"] == list(ACTIVE_LABELS)
    assert test_result["model_version"] == result["selection"]["candidate_model_version"]
    assert test_result["evaluation_timestamp"].endswith("Z")
    assert Path(test_result["artifact_path"]).is_file()

    with pytest.raises(RuntimeError, match="already evaluated"):
        evaluate_selected_model_on_test(
            model_result["pipeline"],
            x_test,
            y_test,
            selection_path=result["selection"]["artifact_path"],
            active_labels=ACTIVE_LABELS,
            output_dir=tmp_path,
        )


def test_tuning_and_selection_metadata_are_deterministic(tmp_path: Path) -> None:
    first = _run(tmp_path / "first")
    second = _run(tmp_path / "second")

    assert json.loads(
        (tmp_path / "first" / "production_candidate.json").read_text(encoding="utf-8")
    ) == json.loads(
        (tmp_path / "second" / "production_candidate.json").read_text(encoding="utf-8")
    )
    for model_name in first["models"]:
        first_metadata = Path(first["models"][model_name]["artifact_paths"]["metadata"])
        second_metadata = Path(second["models"][model_name]["artifact_paths"]["metadata"])
        assert first_metadata.read_bytes() == second_metadata.read_bytes()
        assert first["models"][model_name]["fold_scores"] == second["models"][model_name]["fold_scores"]
        assert first["models"][model_name]["validation_metrics"] == second["models"][model_name]["validation_metrics"]

    _, _, _, _, x_test, y_test = _dataset()
    first_model = first["models"][first["selection"]["production_candidate"]]
    second_model = second["models"][second["selection"]["production_candidate"]]
    first_test = evaluate_selected_model_on_test(
        first_model["pipeline"],
        x_test,
        y_test,
        selection_path=first["selection"]["artifact_path"],
        active_labels=ACTIVE_LABELS,
        output_dir=tmp_path / "first",
    )
    second_test = evaluate_selected_model_on_test(
        second_model["pipeline"],
        x_test,
        y_test,
        selection_path=second["selection"]["artifact_path"],
        active_labels=ACTIVE_LABELS,
        output_dir=tmp_path / "second",
    )
    assert first_test["metrics"] == second_test["metrics"]
    assert first_test["model_version"] == second_test["model_version"]


def test_nested_tuning_uses_inner_folds_only_and_selects_by_inner_cv(tmp_path: Path) -> None:
    x_train, y_train, _, _, x_test, y_test = _dataset()

    result = tune_models_with_nested_cv(
        x_train,
        y_train,
        inner_folds=_inner_folds(len(x_train)),
        feature_names=FEATURE_NAMES,
        active_labels=ACTIVE_LABELS,
        split_ids={"train": [f"train-{i}" for i in range(len(x_train))]},
        config_snapshot={"random_state": RANDOM_STATE},
        output_dir=tmp_path,
        param_grids=SMALL_GRIDS,
    )

    assert set(result["models"]) == {"random_forest", "logistic_regression", "svm", "xgboost"}
    for model_result in result["models"].values():
        assert model_result["cv_strategy"] == "blocked"
        assert model_result["cv_shuffle"] is False
        assert len(model_result["fold_scores"]) == 5
        assert model_result["cv_mean_macro_f1"] == model_result["best_score"]
        assert (tmp_path / f"{model_result['model']}_nested_cv.json").is_file()
    assert not (tmp_path / "test_evaluation.json").exists()

    selection = result["selection"]
    assert selection["selection_metric"] == "cv_mean_macro_f1"
    assert selection["production_candidate"] in result["models"]
    candidate = result["models"][selection["production_candidate"]]

    test_result = evaluate_selected_model_on_test(
        candidate["pipeline"],
        x_test,
        y_test,
        selection_path=selection["artifact_path"],
        active_labels=ACTIVE_LABELS,
        output_dir=tmp_path,
    )
    assert test_result["model_version"] == selection["candidate_model_version"]
    assert (tmp_path / "test_evaluation.json").is_file()


def test_nested_tuning_rejects_wrong_inner_fold_count() -> None:
    x_train, y_train, _, _, _, _ = _dataset()

    with pytest.raises(ValueError, match="five inner folds"):
        tune_models_with_nested_cv(
            x_train,
            y_train,
            inner_folds=_inner_folds(len(x_train))[:4],
            feature_names=FEATURE_NAMES,
            active_labels=ACTIVE_LABELS,
            param_grids=SMALL_GRIDS,
        )


def test_nested_mirror_augmentation_mirrors_only_inner_training_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.feature_extraction.mirror_augmentation import mirror_feature_matrix
    from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline
    import src.models.cross_validation_tuning as tuning

    names = list(PoseFeaturePipeline().feature_names)
    rng = np.random.default_rng(RANDOM_STATE)
    x_train = pd.DataFrame(rng.normal(size=(40, len(names))), columns=names)
    y_train = np.array([ACTIVE_LABELS[index % 2] for index in range(len(x_train))])
    captured: dict = {}

    class _Stop(Exception):
        pass

    def _capture(pipeline, X, y, **kwargs):
        captured.update(X=X, y=y, cv_splits=kwargs["cv_splits"])
        raise _Stop

    monkeypatch.setattr(tuning, "cross_validate_model", _capture)
    with pytest.raises(_Stop):
        tune_models_with_nested_cv(
            x_train,
            y_train,
            inner_folds=_inner_folds(len(x_train)),
            feature_names=names,
            active_labels=ACTIVE_LABELS,
            param_grids=SMALL_GRIDS,
            mirror_augmentation=True,
        )

    n = len(x_train)
    assert len(captured["X"]) == 2 * n
    np.testing.assert_allclose(
        captured["X"].iloc[n:].to_numpy(),
        mirror_feature_matrix(x_train).to_numpy(),
    )
    assert list(captured["y"][n:]) == list(y_train)
    for (orig_train, orig_val), (train_idx, val_idx) in zip(_inner_folds(n), captured["cv_splits"]):
        np.testing.assert_array_equal(val_idx, orig_val)
        assert set(train_idx) == set(orig_train) | {i + n for i in orig_train}
        assert not set(train_idx) & ({*orig_val} | {i + n for i in orig_val})
