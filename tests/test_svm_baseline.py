"""Tests for the SVM baseline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.models.random_forest_baseline import MedianImputer
from src.models.svm_baseline import (
    EXPECTED_FEATURE_COUNT,
    RANDOM_STATE,
    build_svm_pipeline,
    train_svm_baseline,
)


FEATURE_NAMES = [f"angle_{index:02d}" for index in range(EXPECTED_FEATURE_COUNT)]


def _dataset() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(RANDOM_STATE)
    x_train = pd.DataFrame(
        rng.normal(size=(32, EXPECTED_FEATURE_COUNT)), columns=FEATURE_NAMES
    )
    x_val = pd.DataFrame(
        rng.normal(size=(10, EXPECTED_FEATURE_COUNT)), columns=FEATURE_NAMES
    )
    x_train.iloc[2, 0] = np.nan
    y_train = np.array(["vh_counter", "bh_konter"] * 16)
    y_val = np.array(["vh_counter", "bh_konter"] * 5)
    return x_train, y_train, x_val, y_val


def test_pipeline_has_exactly_imputer_scaler_and_rbf_svm() -> None:
    pipeline = build_svm_pipeline(feature_names=FEATURE_NAMES, C=1.0)

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["imputer", "scaler", "svm"]
    assert len(pipeline.steps) == 3
    assert isinstance(pipeline.named_steps["imputer"], MedianImputer)
    assert isinstance(pipeline.named_steps["imputer"], SimpleImputer)
    assert pipeline.named_steps["imputer"].strategy == "median"
    assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
    assert isinstance(pipeline.named_steps["svm"], SVC)
    assert pipeline.named_steps["svm"].kernel == "rbf"
    assert pipeline.named_steps["svm"].random_state == RANDOM_STATE
    assert pipeline.named_steps["svm"].probability is True


def test_imputer_and_scaler_are_fitted_exclusively_on_training_data() -> None:
    x_train, y_train, x_val, _ = _dataset()
    x_train.iloc[:, 1] = [1.0, np.nan, 3.0, *([2.0] * 29)]
    x_val.iloc[:, 1] = 10_000.0

    pipeline = build_svm_pipeline(feature_names=FEATURE_NAMES, C=1.0).fit(
        x_train, y_train
    )

    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    assert imputer.statistics_[1] == 2.0

    imputed_train = imputer.transform(x_train)
    expected_train_mean = float(imputed_train[:, 1].mean())
    assert scaler.mean_[1] == pytest.approx(expected_train_mean)
    assert scaler.mean_[1] != pytest.approx(float(x_val.iloc[:, 1].mean()))


@pytest.mark.parametrize("feature_count", [EXPECTED_FEATURE_COUNT - 1, EXPECTED_FEATURE_COUNT + 1])
def test_prediction_rejects_wrong_feature_count(feature_count: int) -> None:
    x_train, y_train, _, _ = _dataset()
    pipeline = build_svm_pipeline(feature_names=FEATURE_NAMES, C=1.0).fit(
        x_train, y_train
    )

    invalid = np.zeros((2, feature_count), dtype=float)
    with pytest.raises(ValueError, match=rf"expected {EXPECTED_FEATURE_COUNT}.*feature"):
        pipeline.predict(invalid)


def test_validation_predictions_survive_joblib_round_trip(tmp_path: Path) -> None:
    x_train, y_train, x_val, _ = _dataset()
    pipeline = build_svm_pipeline(feature_names=FEATURE_NAMES, C=1.0).fit(
        x_train, y_train
    )
    expected = pipeline.predict(x_val)

    path = tmp_path / "svm_pipeline.joblib"
    joblib.dump(pipeline, path)
    restored = joblib.load(path)

    np.testing.assert_array_equal(restored.predict(x_val), expected)


def test_training_persists_metrics_and_required_metadata(tmp_path: Path) -> None:
    x_train, y_train, x_val, y_val = _dataset()
    result = train_svm_baseline(
        x_train,
        y_train,
        x_val,
        y_val,
        feature_names=FEATURE_NAMES,
        active_labels=("vh_counter", "bh_konter"),
        split_ids={"train": ["tr-1"], "val": ["val-1"], "test": ["te-1"]},
        config_snapshot={"random_state": RANDOM_STATE},
        output_dir=tmp_path,
        classifier_params={"C": 1.0},
    )

    metadata_path = result["artifact_paths"]["metadata"]
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    assert Path(result["artifact_paths"]["pipeline"]).is_file()
    assert metadata["model"] == "svm"
    assert metadata["pipeline_steps"] == ["imputer", "scaler", "svm"]
    assert metadata["active_labels"] == ["vh_counter", "bh_konter"]
    assert metadata["feature_names"] == FEATURE_NAMES
    assert metadata["ordered_feature_names"] == FEATURE_NAMES
    assert metadata["split_ids"]["val"] == ["val-1"]
    assert metadata["config_snapshot"] == {"random_state": RANDOM_STATE}
    assert "macro_f1" in metadata["metrics"]
    assert "accuracy" in metadata["metrics"]
    assert set(metadata["metrics"]["per_class"]) == {"vh_counter", "bh_konter"}
    assert "confusion_matrix" in metadata["metrics"]
    assert metadata["validation_macro_f1"] == metadata["metrics"]["macro_f1"]
    assert metadata["selected_hyperparameters"]["kernel"] == "rbf"
    assert metadata["selected_hyperparameters"]["probability"] is True


def test_repeated_training_is_deterministic(tmp_path: Path) -> None:
    x_train, y_train, x_val, y_val = _dataset()
    common = {
        "feature_names": FEATURE_NAMES,
        "active_labels": ("vh_counter", "bh_konter"),
        "split_ids": {"train": ["a"], "val": ["b"]},
        "config_snapshot": {"seed": RANDOM_STATE},
        "classifier_params": {"C": 1.0},
    }
    first = train_svm_baseline(
        x_train, y_train, x_val, y_val, output_dir=tmp_path / "first", **common
    )
    second = train_svm_baseline(
        x_train, y_train, x_val, y_val, output_dir=tmp_path / "second", **common
    )

    np.testing.assert_array_equal(
        first["pipeline"].predict(x_val), second["pipeline"].predict(x_val)
    )
    first_json = Path(first["artifact_paths"]["metadata"]).read_bytes()
    second_json = Path(second["artifact_paths"]["metadata"]).read_bytes()
    assert first_json == second_json


def test_pipeline_rejects_non_rbf_or_non_probabilistic_configuration() -> None:
    with pytest.raises(ValueError, match="kernel must be 'rbf'"):
        build_svm_pipeline(kernel="linear")
    with pytest.raises(ValueError, match="probability must be True"):
        build_svm_pipeline(probability=False)
    with pytest.raises(ValueError, match="random_state must be 42"):
        build_svm_pipeline(random_state=7)
