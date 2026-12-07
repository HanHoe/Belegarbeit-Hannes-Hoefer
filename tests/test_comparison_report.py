"""Tests for src/evaluation/comparison_report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.comparison_report import (
    build_comparison_rows,
    format_markdown_table,
    load_ml_artifacts,
    load_tcn_report,
    save_report,
)

# ─── shared fixture data ─────────────────────────────────────────────────────

_LABELS = ["bh_konter", "vh_counter", "vh_topspin"]
_PER_CLASS_F1 = {"bh_konter": 1.0, "vh_counter": 0.933, "vh_topspin": 0.933}
_CONFUSION = [[8, 0, 0], [0, 7, 1], [0, 1, 7]]

_METRICS_BLOCK = {
    "accuracy": 0.96,
    "macro_f1": 0.9556,
    "labels": _LABELS,
    "per_class": {k: {"precision": v, "recall": v, "f1": v} for k, v in _PER_CLASS_F1.items()},
    "per_class_f1": _PER_CLASS_F1,
    "per_class_precision": _PER_CLASS_F1,
    "per_class_recall": _PER_CLASS_F1,
    "confusion_matrix": _CONFUSION,
}


def _write_ml_fixture(root: Path) -> Path:
    models = ["random_forest", "logistic_regression", "svm", "xgboost"]
    for name in models:
        artifact = {
            "model": name,
            "cv_mean_macro_f1": 0.95,
            "cv_std_macro_f1": 0.02,
            "train_accuracy": 0.99,
            "validation_accuracy": 0.97,
            "validation_macro_f1": 1.0 if name == "svm" else 0.93,
            "validation_metrics": {**_METRICS_BLOCK, "macro_f1": 1.0 if name == "svm" else 0.93},
            "active_labels": _LABELS,
            "best_params": {},
            "fold_scores": [0.94, 0.95, 0.96, 0.95, 0.95],
        }
        (root / f"{name}_tuned_artifact.json").write_text(json.dumps(artifact))

    (root / "production_candidate.json").write_text(json.dumps({
        "production_candidate": "svm",
        "active_labels": _LABELS,
        "model_comparison": {
            name: {"cv_mean_macro_f1": 0.0, "validation_macro_f1": 0.93, "best_params": {}}
            for name in models
        },
    }))

    (root / "test_evaluation.json").write_text(json.dumps({
        "model": "svm",
        "test_evaluation": True,
        "metrics": _METRICS_BLOCK,
    }))
    return root


def _write_tcn_fixture(root: Path) -> Path:
    (root / "test_report.json").write_text(json.dumps({
        "labels": _LABELS,
        "seed": 42,
        "best_val_macro_f1": 0.9582,
        "history": [{"epoch": 1, "train_loss": 1.0, "val_accuracy": 0.5, "val_macro_f1": 0.5}],
        "test": _METRICS_BLOCK,
        "checkpoint": "best_model.pt",
    }))
    return root


# ─── tests ───────────────────────────────────────────────────────────────────


def test_load_ml_artifacts(tmp_path):
    ml_dir = tmp_path / "ml"
    ml_dir.mkdir()
    _write_ml_fixture(ml_dir)
    data = load_ml_artifacts(ml_dir)

    assert data["production_candidate"] == "svm"
    assert set(data["artifacts"].keys()) == {"random_forest", "logistic_regression", "svm", "xgboost"}
    assert data["test_metrics"]["macro_f1"] == pytest.approx(0.9556)
    assert data["artifacts"]["svm"]["cv_mean_macro_f1"] == pytest.approx(0.95)
    assert data["artifacts"]["svm"]["cv_std_macro_f1"] == pytest.approx(0.02)


def test_load_tcn_report(tmp_path):
    tcn_dir = tmp_path / "tcn"
    tcn_dir.mkdir()
    _write_tcn_fixture(tcn_dir)
    data = load_tcn_report(tcn_dir)

    assert data["best_val_macro_f1"] == pytest.approx(0.9582)
    assert data["test_metrics"]["macro_f1"] == pytest.approx(0.9556)
    assert data["labels"] == _LABELS


def test_build_comparison_rows_count_and_paths(tmp_path):
    ml_dir, tcn_dir = tmp_path / "ml", tmp_path / "tcn"
    ml_dir.mkdir(); tcn_dir.mkdir()
    rows = build_comparison_rows(
        load_ml_artifacts(_write_ml_fixture(ml_dir)),
        load_tcn_report(_write_tcn_fixture(tcn_dir)),
    )

    assert len(rows) == 5
    paths = [r["path"] for r in rows]
    assert paths.count("A") == 4
    assert paths.count("B") == 1


def test_build_comparison_rows_production_candidate(tmp_path):
    ml_dir, tcn_dir = tmp_path / "ml", tmp_path / "tcn"
    ml_dir.mkdir(); tcn_dir.mkdir()
    rows = build_comparison_rows(
        load_ml_artifacts(_write_ml_fixture(ml_dir)),
        load_tcn_report(_write_tcn_fixture(tcn_dir)),
    )

    svm_row = next(r for r in rows if r["model"] == "svm")
    assert svm_row["is_production_candidate"] is True
    assert svm_row["per_class_source"] == "test"
    assert svm_row["test_macro_f1"] == pytest.approx(0.9556)
    assert svm_row["train_accuracy"] == pytest.approx(0.99)
    assert svm_row["val_accuracy"] == pytest.approx(0.97)
    assert svm_row["test_accuracy"] == pytest.approx(0.96)

    rf_row = next(r for r in rows if r["model"] == "random_forest")
    assert rf_row["is_production_candidate"] is False
    assert rf_row["per_class_source"] == "val"
    assert rf_row["test_macro_f1"] is None


def test_build_comparison_rows_tcn(tmp_path):
    ml_dir, tcn_dir = tmp_path / "ml", tmp_path / "tcn"
    ml_dir.mkdir(); tcn_dir.mkdir()
    rows = build_comparison_rows(
        load_ml_artifacts(_write_ml_fixture(ml_dir)),
        load_tcn_report(_write_tcn_fixture(tcn_dir)),
    )

    tcn_row = next(r for r in rows if r["model"] == "tcn")
    assert tcn_row["path"] == "B"
    assert tcn_row["cv_macro_f1"] is None
    assert tcn_row["cv_std"] is None
    assert tcn_row["val_macro_f1"] == pytest.approx(0.9582)
    assert tcn_row["test_macro_f1"] == pytest.approx(0.9556)


def test_format_markdown_table_structure(tmp_path):
    ml_dir, tcn_dir = tmp_path / "ml", tmp_path / "tcn"
    ml_dir.mkdir(); tcn_dir.mkdir()
    rows = build_comparison_rows(
        load_ml_artifacts(_write_ml_fixture(ml_dir)),
        load_tcn_report(_write_tcn_fixture(tcn_dir)),
    )
    table = format_markdown_table(rows)

    assert "| Model |" in table
    assert "Svm (✓)" in table
    assert "Tcn" in table
    assert "Train Acc" in table
    assert "Val Acc" in table
    assert "Test Acc" in table
    assert "0.9556" in table
    assert "0.9582" in table
    assert "—" in table  # non-production ML models have no test score


def test_format_markdown_table_row_count(tmp_path):
    ml_dir, tcn_dir = tmp_path / "ml", tmp_path / "tcn"
    ml_dir.mkdir(); tcn_dir.mkdir()
    rows = build_comparison_rows(
        load_ml_artifacts(_write_ml_fixture(ml_dir)),
        load_tcn_report(_write_tcn_fixture(tcn_dir)),
    )
    data_lines = [
        ln for ln in format_markdown_table(rows).splitlines()
        if ln.startswith("|") and "---" not in ln and "Model" not in ln
    ]
    assert len(data_lines) == 5


def test_save_report_creates_files(tmp_path):
    ml_dir, tcn_dir = tmp_path / "ml", tmp_path / "tcn"
    ml_dir.mkdir(); tcn_dir.mkdir()
    rows = build_comparison_rows(
        load_ml_artifacts(_write_ml_fixture(ml_dir)),
        load_tcn_report(_write_tcn_fixture(tcn_dir)),
    )
    out_dir = tmp_path / "out"
    save_report(rows, out_dir)

    assert (out_dir / "comparison_report.json").exists()
    assert (out_dir / "comparison_table.md").exists()


def test_save_report_json_content(tmp_path):
    ml_dir, tcn_dir = tmp_path / "ml", tmp_path / "tcn"
    ml_dir.mkdir(); tcn_dir.mkdir()
    rows = build_comparison_rows(
        load_ml_artifacts(_write_ml_fixture(ml_dir)),
        load_tcn_report(_write_tcn_fixture(tcn_dir)),
    )
    out_dir = tmp_path / "out"
    save_report(rows, out_dir)

    saved = json.loads((out_dir / "comparison_report.json").read_text())
    assert len(saved["rows"]) == 5
    assert "note" in saved


def test_save_report_markdown_ends_with_newline(tmp_path):
    ml_dir, tcn_dir = tmp_path / "ml", tmp_path / "tcn"
    ml_dir.mkdir(); tcn_dir.mkdir()
    rows = build_comparison_rows(
        load_ml_artifacts(_write_ml_fixture(ml_dir)),
        load_tcn_report(_write_tcn_fixture(tcn_dir)),
    )
    out_dir = tmp_path / "out"
    save_report(rows, out_dir)

    md = (out_dir / "comparison_table.md").read_text()
    assert md.endswith("\n")
