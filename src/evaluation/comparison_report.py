"""Side-by-side comparison report for ML (Path A) and DL (Path B) experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Canonical model order matches MODEL_ORDER.
_ML_MODELS = ("random_forest", "logistic_regression", "svm", "xgboost")


def load_ml_artifacts(artifact_dir: Path) -> dict[str, Any]:
    """Load ML result data from *artifact_dir*.

    Reads per-model ``*_tuned_artifact.json`` files for CV/val metrics,
    ``production_candidate.json`` for the winner, and
    ``test_evaluation.json`` for the single test-partition run.
    """
    candidate_data = json.loads(
        (artifact_dir / "production_candidate.json").read_text(encoding="utf-8")
    )
    test_eval_data = json.loads(
        (artifact_dir / "test_evaluation.json").read_text(encoding="utf-8")
    )

    artifacts: dict[str, Any] = {}
    for name in _ML_MODELS:
        path = artifact_dir / f"{name}_tuned_artifact.json"
        if path.exists():
            artifacts[name] = json.loads(path.read_text(encoding="utf-8"))

    return {
        "production_candidate": candidate_data["production_candidate"],
        "active_labels": candidate_data["active_labels"],
        "artifacts": artifacts,
        "test_metrics": test_eval_data["metrics"],
    }


def load_tcn_report(tcn_dir: Path) -> dict[str, Any]:
    """Load TCN results from ``test_report.json``."""
    report = json.loads(
        (tcn_dir / "test_report.json").read_text(encoding="utf-8")
    )
    history = report.get("history") or []
    best_val_accuracy = None
    if history:
        best_val_accuracy = max(
            (float(entry.get("val_accuracy")) for entry in history if entry.get("val_accuracy") is not None),
            default=None,
        )
    return {
        "best_val_macro_f1": report["best_val_macro_f1"],
        "best_val_accuracy": best_val_accuracy,
        "test_metrics": report["test"],
        "labels": report["labels"],
    }


def build_comparison_rows(
    ml_data: dict[str, Any],
    tcn_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return one row per model with unified metric columns.

    Test metrics are available only for the ML production candidate and TCN;
    the other three ML models report validation metrics to preserve the
    "use test partition once" constraint.
    """
    rows: list[dict[str, Any]] = []
    production = ml_data["production_candidate"]

    for name in _ML_MODELS:
        artifact = ml_data["artifacts"].get(name, {})
        val_metrics = artifact.get("validation_metrics", {})
        train_accuracy = artifact.get("train_accuracy")
        val_accuracy = artifact.get("validation_accuracy")
        is_production = name == production

        if is_production:
            per_class_f1 = ml_data["test_metrics"].get("per_class_f1")
            confusion_matrix = ml_data["test_metrics"].get("confusion_matrix")
            test_macro_f1: float | None = ml_data["test_metrics"]["macro_f1"]
            test_accuracy: float | None = ml_data["test_metrics"].get("accuracy")
            per_class_source = "test"
        else:
            per_class_f1 = val_metrics.get("per_class_f1")
            confusion_matrix = val_metrics.get("confusion_matrix")
            test_macro_f1 = None
            test_accuracy = None
            per_class_source = "val"

        rows.append({
            "model": name,
            "path": "A",
            "cv_macro_f1": artifact.get("cv_mean_macro_f1"),
            "cv_std": artifact.get("cv_std_macro_f1"),
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
            "val_macro_f1": artifact.get("validation_macro_f1"),
            "test_macro_f1": test_macro_f1,
            "test_accuracy": test_accuracy,
            "per_class_f1": per_class_f1,
            "per_class_source": per_class_source,
            "confusion_matrix": confusion_matrix,
            "is_production_candidate": is_production,
        })

    test = tcn_data["test_metrics"]
    rows.append({
        "model": "tcn",
        "path": "B",
        "cv_macro_f1": None,
        "cv_std": None,
        "train_accuracy": None,
        "val_accuracy": tcn_data.get("best_val_accuracy"),
        "val_macro_f1": tcn_data["best_val_macro_f1"],
        "test_macro_f1": test["macro_f1"],
        "test_accuracy": test.get("accuracy"),
        "per_class_f1": test.get("per_class_f1"),
        "labels": tcn_data.get("labels"),
        "per_class_source": "test",
        "confusion_matrix": test.get("confusion_matrix"),
        "is_production_candidate": False,
    })

    return rows


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Render comparison rows as a Markdown table."""
    lines = [
        "| Model | Path | Train Acc | Val Acc | Test Acc | CV Macro-F1 | Val Macro-F1 | Test Macro-F1 |",
        "|-------|------|-----------|---------|----------|-------------|-------------|--------------|",
    ]
    for row in rows:
        name = row["model"].replace("_", " ").title()
        if row.get("is_production_candidate"):
            name += " (✓)"

        train_acc = f"{row['train_accuracy']:.4f}" if row.get("train_accuracy") is not None else "—"
        val_acc = f"{row['val_accuracy']:.4f}" if row.get("val_accuracy") is not None else "—"
        test_acc = f"{row['test_accuracy']:.4f}" if row.get("test_accuracy") is not None else "—"

        cv_val = row["cv_macro_f1"]
        if cv_val is not None:
            cv = f"{cv_val:.4f}"
            if row["cv_std"] is not None:
                cv += f" ±{row['cv_std']:.4f}"
        else:
            cv = "—"

        val = f"{row['val_macro_f1']:.4f}" if row["val_macro_f1"] is not None else "—"
        test = f"{row['test_macro_f1']:.4f}" if row["test_macro_f1"] is not None else "—"
        lines.append(
            f"| {name} | {row['path']} | {train_acc} | {val_acc} | {test_acc} | {cv} | {val} | {test} |"
        )

    return "\n".join(lines)


def save_report(rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Write ``comparison_report.json`` and ``comparison_table.md`` to *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "rows": rows,
        # test_macro_f1 is populated only for the ML winner and TCN
        "note": (
            "test_macro_f1 available only for the ML production candidate and TCN; "
            "remaining ML models show val_macro_f1 to preserve the test-once contract"
        ),
    }
    (output_dir / "comparison_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (output_dir / "comparison_table.md").write_text(
        format_markdown_table(rows) + "\n", encoding="utf-8"
    )


def build_error_analysis(
    ml_records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    tcn_records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> dict[str, Any]:
    """Compare matching Clip IDs between the ML and TCN predictions."""
    ml_by_clip = {str(record["clip_id"]): record for record in ml_records}
    tcn_by_clip = {str(record["clip_id"]): record for record in tcn_records}
    clip_ids = sorted(set(ml_by_clip) & set(tcn_by_clip))

    records: list[dict[str, Any]] = []
    ml_errors: list[dict[str, Any]] = []
    tcn_errors: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    both_correct = 0
    both_wrong = 0
    only_path_a_correct = 0
    only_path_b_correct = 0

    for clip_id in clip_ids:
        ml_record = ml_by_clip[clip_id]
        tcn_record = tcn_by_clip[clip_id]
        y_true = str(ml_record["y_true"])
        ml_pred = str(ml_record["y_pred"])
        tcn_pred = str(tcn_record["y_pred"])
        ml_correct = ml_pred == y_true
        tcn_correct = tcn_pred == y_true
        agreement = ml_pred == tcn_pred

        record = {
            "clip_id": clip_id,
            "y_true": y_true,
            "ml_pred": ml_pred,
            "tcn_pred": tcn_pred,
            "ml_correct": ml_correct,
            "tcn_correct": tcn_correct,
            "agreement": agreement,
        }
        records.append(record)

        if ml_correct and tcn_correct:
            both_correct += 1
        elif not ml_correct and not tcn_correct:
            both_wrong += 1
        elif ml_correct and not tcn_correct:
            only_path_a_correct += 1
        elif not ml_correct and tcn_correct:
            only_path_b_correct += 1

        if not ml_correct:
            ml_errors.append({"clip_id": clip_id, "y_true": y_true, "y_pred": ml_pred})
        if not tcn_correct:
            tcn_errors.append({"clip_id": clip_id, "y_true": y_true, "y_pred": tcn_pred})
        if ml_pred != tcn_pred:
            disagreements.append({
                "clip_id": clip_id,
                "y_true": y_true,
                "ml_pred": ml_pred,
                "tcn_pred": tcn_pred,
            })

    disagreement_count = len(disagreements)
    disagreement_rate = disagreement_count / len(records) if records else 0.0

    result = {
        "records": records,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "only_path_a_correct": only_path_a_correct,
        "only_path_b_correct": only_path_b_correct,
        "disagreement_count": disagreement_count,
        "disagreement_rate": float(disagreement_rate),
        "ml_errors": ml_errors,
        "tcn_errors": tcn_errors,
        "disagreements": disagreements,
    }
    return result


def format_error_analysis_markdown(summary: dict[str, Any]) -> str:
    """Render a concise Markdown summary for the error analysis report."""
    stats = summary["records"]
    if not stats:
        return "# Error analysis\n\nNo matching test clips were available.\n"

    total = len(stats)
    summary_block = summary
    lines = [
        "# Error analysis",
        "",
        f"Compared {total} matching test clips between Path A and Path B.",
        "",
        f"- Both correct: {summary_block['both_correct']}",
        f"- Both wrong: {summary_block['both_wrong']}",
        f"- Only Path A correct: {summary_block['only_path_a_correct']}",
        f"- Only Path B correct: {summary_block['only_path_b_correct']}",
        f"- Disagreements: {summary_block['disagreement_count']} ({summary_block['disagreement_rate']:.2%})",
        "",
        "## Model disagreement examples",
    ]

    for entry in summary_block["disagreements"][:10]:
        lines.append(
            f"- {entry['clip_id']}: true={entry['y_true']}, ML={entry['ml_pred']}, TCN={entry['tcn_pred']}"
        )

    if not summary_block["disagreements"]:
        lines.append("- No disagreements between the two paths on matching clips.")

    return "\n".join(lines) + "\n"
