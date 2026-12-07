from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.comparison_report import build_error_analysis
from src.evaluation.plots import save_confusion_matrix, save_macro_f1_comparison, save_roc_curve
from src.evaluation.shap_explainer import aggregate_shap_values
from src.evaluation.test_predictions import validate_prediction_records


def test_prediction_record_schema_and_probability_validation():
    labels = ["bh_konter", "vh_counter", "vh_topspin"]
    records = [
        {
            "clip_id": "clip_001",
            "y_true": "bh_konter",
            "y_pred": "bh_konter",
            "proba": {"bh_konter": 0.7, "vh_counter": 0.2, "vh_topspin": 0.1},
        },
        {
            "clip_id": "clip_002",
            "y_true": "vh_counter",
            "y_pred": "vh_topspin",
            "proba": {"bh_konter": 0.1, "vh_counter": 0.1, "vh_topspin": 0.8},
        },
    ]

    validated = validate_prediction_records(records, labels)

    assert len(validated) == 2
    assert validated[0]["clip_id"] == "clip_001"
    assert validated[0]["proba"]["bh_konter"] == pytest.approx(0.7)
    assert sum(validated[0]["proba"].values()) == pytest.approx(1.0)
    assert sum(validated[1]["proba"].values()) == pytest.approx(1.0)


def test_plot_helpers_create_files(tmp_path):
    cm = [[8, 0, 1], [1, 7, 0], [0, 1, 8]]
    labels = ["bh_konter", "vh_counter", "vh_topspin"]
    confusion_path = tmp_path / "confusion.png"
    macro_path = tmp_path / "macro_f1.png"
    roc_path = tmp_path / "roc.png"

    save_confusion_matrix(cm, labels, confusion_path)
    save_macro_f1_comparison(
        [
            {"model": "svm", "test_macro_f1": 0.96},
            {"model": "tcn", "test_macro_f1": 0.95},
        ],
        macro_path,
    )
    save_roc_curve(
        ["bh_konter", "vh_counter", "vh_topspin"],
        {
            "svm": {
                "y_true": ["bh_konter", "vh_counter", "vh_topspin", "bh_konter"],
                "y_score": [
                    [0.9, 0.05, 0.05],
                    [0.1, 0.8, 0.1],
                    [0.05, 0.15, 0.8],
                    [0.7, 0.2, 0.1],
                ],
            },
            "tcn": {
                "y_true": ["bh_konter", "vh_counter", "vh_topspin", "bh_konter"],
                "y_score": [
                    [0.85, 0.1, 0.05],
                    [0.2, 0.7, 0.1],
                    [0.1, 0.2, 0.7],
                    [0.6, 0.25, 0.15],
                ],
            },
        },
        roc_path,
    )

    assert confusion_path.exists()
    assert macro_path.exists()
    assert roc_path.exists()


def test_build_error_analysis_counts_and_disagreements():
    ml_records = [
        {"clip_id": "a", "y_true": "bh_konter", "y_pred": "bh_konter", "proba": {}},
        {"clip_id": "b", "y_true": "vh_counter", "y_pred": "vh_topspin", "proba": {}},
        {"clip_id": "c", "y_true": "vh_topspin", "y_pred": "vh_topspin", "proba": {}},
        {"clip_id": "d", "y_true": "bh_konter", "y_pred": "vh_counter", "proba": {}},
    ]
    tcn_records = [
        {"clip_id": "a", "y_true": "bh_konter", "y_pred": "bh_konter", "proba": {}},
        {"clip_id": "b", "y_true": "vh_counter", "y_pred": "vh_counter", "proba": {}},
        {"clip_id": "c", "y_true": "vh_topspin", "y_pred": "bh_konter", "proba": {}},
        {"clip_id": "d", "y_true": "bh_konter", "y_pred": "bh_konter", "proba": {}},
    ]

    summary = build_error_analysis(ml_records, tcn_records)

    assert summary["both_correct"] == 1
    assert summary["both_wrong"] == 0
    assert summary["only_path_a_correct"] == 1
    assert summary["only_path_b_correct"] == 2
    assert summary["disagreement_count"] == 3
    assert summary["disagreement_rate"] == pytest.approx(0.75)
    assert len(summary["ml_errors"]) == 2
    assert len(summary["tcn_errors"]) == 1
    assert len(summary["disagreements"]) == 3


def test_shap_aggregates_mean_absolute_values():
    feature_names = ["angle_a", "angle_b", "angle_c"]
    shap_values = [
        [[0.1, 0.2, 0.3], [0.5, 0.1, 0.4]],
        [[0.2, 0.1, 0.1], [0.4, 0.2, 0.3]],
    ]

    summary = aggregate_shap_values(shap_values, feature_names)

    assert summary["feature_names"] == feature_names
    assert len(summary["mean_abs_shap"]) == 2
    assert len(summary["mean_abs_shap"][0]) == 3
    assert all(value >= 0.0 for class_values in summary["mean_abs_shap"] for value in class_values)
    assert summary["top_features"][0]["feature_name"] in feature_names
