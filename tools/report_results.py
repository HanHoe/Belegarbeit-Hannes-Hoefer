from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.data_splitter import load_clip_id_list
from src.models.random_forest_baseline import ACTIVE_LABELS

FOLDS = tuple(range(5))
EVAL_SETS = ("T1", "T2", "U")
PER_FOLD_CLASSICAL = "per_fold_selected"
REPORT_LABELS = tuple(sorted(ACTIVE_LABELS))
METRICS = (
    "accuracy",
    "macro_f1",
    *(f"recall_{label}" for label in REPORT_LABELS),
)
CSV_FIELDS = (
    "record_type",
    "training_model",
    "model_family",
    "model_name",
    "selected_model",
    "eval_set",
    "fold",
    "n_clips",
    *METRICS,
    "confusion_labels",
    "confusion_matrix",
)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _record(
    training_model: str,
    model_family: str,
    model_name: str,
    eval_set: str,
    fold: int,
    n_clips: int,
    metrics: dict[str, Any],
    selected_model: str = "",
) -> dict[str, Any]:
    labels = metrics.get("labels", [])
    matrix = metrics.get("confusion_matrix", [])
    if len(labels) != len(ACTIVE_LABELS) or set(labels) != set(ACTIVE_LABELS):
        raise ValueError(f"{training_model} {model_name} {eval_set} fold{fold}: incomplete labels {labels}")
    if len(matrix) != len(ACTIVE_LABELS) or any(len(row) != len(ACTIVE_LABELS) for row in matrix):
        raise ValueError(f"{training_model} {model_name} {eval_set} fold{fold}: invalid confusion matrix")
    if sum(sum(row) for row in matrix) != n_clips:
        raise ValueError(f"{training_model} {model_name} {eval_set} fold{fold}: confusion matrix count mismatch")
    recalls = metrics.get("per_class_recall", {})
    if set(recalls) != set(ACTIVE_LABELS):
        raise ValueError(f"{training_model} {model_name} {eval_set} fold{fold}: incomplete per-class recall")
    return {
        "record_type": "fold",
        "training_model": training_model,
        "model_family": model_family,
        "model_name": model_name,
        "eval_set": eval_set,
        "fold": fold,
        "selected_model": selected_model,
        "n_clips": n_clips,
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        **{f"recall_{label}": float(recalls[label]) for label in REPORT_LABELS},
        "confusion_labels": json.dumps(labels, separators=(",", ":")),
        "confusion_matrix": json.dumps(matrix, separators=(",", ":")),
    }


def load_result_records(results_root: Path, eval_sets_dir: Path) -> list[dict[str, Any]]:
    eval_ids = {
        "T1": {fold: load_clip_id_list(eval_sets_dir / f"T1_fold{fold}.json") for fold in FOLDS},
        "T2": {fold: load_clip_id_list(eval_sets_dir / f"T2_fold{fold}.json") for fold in FOLDS},
        "U": {fold: load_clip_id_list(eval_sets_dir / "U.json") for fold in FOLDS},
    }
    records: list[dict[str, Any]] = []
    for fold in FOLDS:
        for training_model in ("A", "B"):
            run_dir = results_root / training_model / f"fold{fold}"
            classical_dir = run_dir / "classical"
            candidate = _read_json(classical_dir / "production_candidate.json")["production_candidate"]
            classical_t1 = _read_json(classical_dir / "test_evaluation.json")
            if classical_t1["model"] != candidate:
                raise ValueError(f"{training_model} fold{fold}: T1 model differs from validation-selected model")
            for eval_set in EVAL_SETS:
                expected_ids = eval_ids[eval_set][fold]
                if eval_set == "T1":
                    classical_metrics = classical_t1["metrics"]
                else:
                    report = _read_json(classical_dir / "eval" / eval_set / f"{candidate}_report.json")
                    if report["model"] != candidate or report["n_holdout_clips"] != len(expected_ids):
                        raise ValueError(f"{training_model} fold{fold} {eval_set}: classical report mismatch")
                    classical_metrics = report["metrics"]
                records.append(
                    _record(
                        training_model,
                        "classical",
                        PER_FOLD_CLASSICAL,
                        eval_set,
                        fold,
                        len(expected_ids),
                        classical_metrics,
                        selected_model=candidate,
                    )
                )

                tcn_dir = run_dir / "tcn"
                if eval_set == "T1":
                    tcn_report = _read_json(tcn_dir / "test_report.json")
                    if set(tcn_report["test_eval_ids"]) != set(expected_ids):
                        raise ValueError(f"{training_model} fold{fold}: T1 TCN IDs differ from eval set")
                    tcn_metrics = tcn_report["test"]
                else:
                    tcn_report = _read_json(tcn_dir / "eval" / eval_set / "tcn_report.json")
                    if tcn_report["n_holdout_clips"] != len(expected_ids):
                        raise ValueError(f"{training_model} fold{fold} {eval_set}: TCN report mismatch")
                    tcn_metrics = tcn_report["metrics"]
                records.append(
                    _record(
                        training_model,
                        "tcn",
                        "tcn",
                        eval_set,
                        fold,
                        len(expected_ids),
                        tcn_metrics,
                    )
                )
    return records


def summarize_metric_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[
            (
                record["training_model"],
                record["model_family"],
                record["model_name"],
                record["eval_set"],
            )
        ].append(record)

    summaries = []
    for key, group in sorted(groups.items()):
        if {record["fold"] for record in group} != set(FOLDS):
            raise ValueError(f"Expected exactly five folds for {key}")
        for statistic, operation in (("mean", statistics.mean), ("std", statistics.stdev)):
            summary = dict(zip(("training_model", "model_family", "model_name", "eval_set"), key))
            summary.update(
                {
                    "record_type": statistic,
                    "fold": "",
                    "n_clips": "",
                    **{
                        metric: operation([record[metric] for record in group])
                        for metric in METRICS
                    },
                    "confusion_labels": "",
                    "confusion_matrix": "",
                }
            )
            summaries.append(summary)
    return summaries


def paired_metric_differences(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_run = {
        (record["training_model"], record["model_family"], record["eval_set"], record["fold"]): record
        for record in records
    }
    paired = []
    for model_family in ("classical", "tcn"):
        for eval_set in ("T1", "T2"):
            pairs = []
            for fold in FOLDS:
                record_a = by_run[("A", model_family, eval_set, fold)]
                record_b = by_run[("B", model_family, eval_set, fold)]
                if record_a["model_name"] != record_b["model_name"]:
                    raise ValueError(f"Paired model differs for {model_family} {eval_set} fold{fold}")
                pairs.append((record_a, record_b))
            for metric in METRICS:
                differences = [record_b[metric] - record_a[metric] for record_a, record_b in pairs]
                paired.append(
                    {
                        "model_family": model_family,
                        "model_name": pairs[0][0]["model_name"],
                        "eval_set": eval_set,
                        "metric": metric,
                        **{f"fold{fold}": difference for fold, difference in zip(FOLDS, differences)},
                        "mean_difference": statistics.mean(differences),
                        "sample_std": statistics.stdev(differences),
                        "positive": sum(value > 0 for value in differences),
                        "negative": sum(value < 0 for value in differences),
                        "zero": sum(value == 0 for value in differences),
                    }
                )
    return paired


def _format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.3f} +/- {std:.3f}"


def _markdown_report(
    records: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    paired: list[dict[str, Any]],
    extra_limitations: tuple[str, ...] = (),
) -> str:
    eval_sizes = {}
    for eval_set in EVAL_SETS:
        sizes = [row["n_clips"] for row in records if row["eval_set"] == eval_set]
        eval_sizes[eval_set] = str(min(sizes)) if min(sizes) == max(sizes) else f"{min(sizes)}-{max(sizes)}"
    summary_map = {
        (row["training_model"], row["model_family"], row["model_name"], row["eval_set"], row["record_type"]): row
        for row in summaries
    }
    lines = [
        "# Angle Comparison Results",
        "",
        "Classical model selection used the inner blocked 5-fold macro-F1 on each outer training set only, separately for each outer fold; the selected model was refit on that outer training set and evaluated once on T1, T2, and U. TCN epochs were selected by inner blocked early stopping on each outer training set. Test metrics were not used for selection. The selected models are listed per fold below. The classical learner is therefore the nested procedure \"choose among logistic regression, random forest, SVM and XGBoost by inner CV, then refit\", not one fixed model. Picking the single model with the best mean over the five outer folds would need outer-test scores, or inner scores that already contain other folds' test clips, so it was not done.",
        "",
        "Means and sample standard deviations are over the five blocked outer folds. Per-fold confusion matrices are serialized in `metrics.csv`; `confusion_labels` records their row/column order. `paired_differences.csv` contains B-minus-A differences for accuracy, macro-F1, and each class recall.",
        "",
        "## Results by evaluation set",
        "",
        "| Training data | Learner | Eval set | Clips/fold | Accuracy, mean +/- SD | Macro-F1, mean +/- SD | "
        + " | ".join(f"Recall {label}, mean +/- SD" for label in REPORT_LABELS)
        + " |",
        "|---|---|---:|---:|---:|---:|" + "---:|" * len(REPORT_LABELS),
    ]
    groups = sorted(
        {
            (row["training_model"], row["model_family"], row["model_name"], row["eval_set"])
            for row in records
        }
    )
    for training_model, model_family, model_name, eval_set in groups:
        mean = summary_map[(training_model, model_family, model_name, eval_set, "mean")]
        std = summary_map[(training_model, model_family, model_name, eval_set, "std")]
        recalls = [
            _format_mean_std(mean[f"recall_{label}"], std[f"recall_{label}"])
            for label in REPORT_LABELS
        ]
        sizes = [
            row["n_clips"]
            for row in records
            if (row["training_model"], row["model_family"], row["model_name"], row["eval_set"])
            == (training_model, model_family, model_name, eval_set)
        ]
        count = str(min(sizes)) if min(sizes) == max(sizes) else f"{min(sizes)}-{max(sizes)}"
        learner = "Classical (selected per fold)" if model_family == "classical" else "TCN"
        lines.append(
            f"| {training_model} | {learner} | {eval_set} | {count} | "
            f"{_format_mean_std(mean['accuracy'], std['accuracy'])} | "
            f"{_format_mean_std(mean['macro_f1'], std['macro_f1'])} | "
            + " | ".join(recalls)
            + " |"
        )

    lines.extend(
        [
            "",
            "## Classical models selected per fold",
            "",
            "| Training data | " + " | ".join(f"fold{fold}" for fold in FOLDS) + " |",
            "|---|" + "---|" * len(FOLDS),
        ]
    )
    for training_model in ("A", "B"):
        selected = [
            next(
                row["selected_model"]
                for row in records
                if row["training_model"] == training_model
                and row["model_family"] == "classical"
                and row["eval_set"] == "T1"
                and row["fold"] == fold
            )
            for fold in FOLDS
        ]
        lines.append(f"| {training_model} | " + " | ".join(selected) + " |")
    lines.extend(
        [
            "",
            "## Paired B-minus-A differences",
            "",
            "Positive values favor B. Sign counts are positive/negative/zero across five folds.",
            "",
            "| Learner | Eval set | Accuracy differences by fold | Mean +/- SD | Signs | Macro-F1 differences by fold | Mean +/- SD | Signs |",
            "|---|---|---|---:|---:|---|---:|---:|",
        ]
    )
    for model_family in ("classical", "tcn"):
        learner = "Selected classical" if model_family == "classical" else "TCN"
        for eval_set in ("T1", "T2"):
            accuracy = next(
                row
                for row in paired
                if row["model_family"] == model_family and row["eval_set"] == eval_set and row["metric"] == "accuracy"
            )
            macro_f1 = next(
                row
                for row in paired
                if row["model_family"] == model_family and row["eval_set"] == eval_set and row["metric"] == "macro_f1"
            )
            signs = lambda row: f"{row['positive']}/{row['negative']}/{row['zero']}"
            acc_values = ", ".join(f"{accuracy[f'fold{fold}']:+.3f}" for fold in FOLDS)
            f1_values = ", ".join(f"{macro_f1[f'fold{fold}']:+.3f}" for fold in FOLDS)
            lines.append(
                f"| {learner} | {eval_set} | {acc_values} | "
                f"{_format_mean_std(accuracy['mean_difference'], accuracy['sample_std'])} | {signs(accuracy)} | "
                f"{f1_values} | {_format_mean_std(macro_f1['mean_difference'], macro_f1['sample_std'])} | {signs(macro_f1)} |"
            )

    lines.extend(
        [
            "",
            "## Angle and player effects",
            "",
            "Angle effect is B minus A on T2. Player effect is U minus T2 within the same training condition; negative values indicate a drop on U.",
            "",
            "| Effect | Learner | Contrast | Macro-F1 difference by fold | Mean +/- SD |",
            "|---|---|---|---|---:|",
        ]
    )
    for model_family in ("classical", "tcn"):
        learner = "Selected classical" if model_family == "classical" else "TCN"
        angle = next(
            row
            for row in paired
            if row["model_family"] == model_family and row["eval_set"] == "T2" and row["metric"] == "macro_f1"
        )
        values = [angle[f"fold{fold}"] for fold in FOLDS]
        lines.append(
            f"| Angle | {learner} | B - A on T2 | {', '.join(f'{value:+.3f}' for value in values)} | "
            f"{_format_mean_std(angle['mean_difference'], angle['sample_std'])} |"
        )
        for training_model in ("A", "B"):
            differences = []
            for fold in FOLDS:
                t2 = next(
                    row
                    for row in records
                    if row["training_model"] == training_model and row["model_family"] == model_family
                    and row["eval_set"] == "T2" and row["fold"] == fold
                )
                unknown = next(
                    row
                    for row in records
                    if row["training_model"] == training_model and row["model_family"] == model_family
                    and row["eval_set"] == "U" and row["fold"] == fold
                )
                differences.append(unknown["macro_f1"] - t2["macro_f1"])
            lines.append(
                f"| Player | {learner} | {training_model}: U - T2 | "
                f"{', '.join(f'{value:+.3f}' for value in differences)} | "
                f"{_format_mean_std(statistics.mean(differences), statistics.stdev(differences))} |"
            )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            f"- T1 has {eval_sizes['T1']} clips and T2 has {eval_sizes['T2']} clips per fold, so their metrics are highly sensitive to individual clips.",
            f"- U contains {eval_sizes['U']} clips from the unknown player (angle recorded as unknown); the same U clips are evaluated by all five fold-trained models.",
            "- Inner-CV macro-F1 of the top classical models is nearly tied within most folds, so the per-fold choice is largely interchangeable; the margins are tabulated on the model-selection backup slide.",
            "- The classical side selects among four model families with tuned hyperparameters, while the TCN only selects epochs; this favors the classical learner in the ML-vs-TCN comparison.",
            *(f"- {text}" for text in extra_limitations),
            "- The 16 known-player source folders are few. The five outer folds partition the same known-player recordings, so fold estimates are not independent samples. No significance claim is made.",
            "- Exact angle_1 feature parity against the prior feature CSV remains unverified because that untracked baseline file was unavailable.",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(records: list[dict[str, Any]], output_dir: Path, extra_limitations: tuple[str, ...] = ()) -> None:
    summaries = summarize_metric_records(records)
    paired = paired_metric_differences(records)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)
        writer.writerows(summaries)

    paired_fields = (
        "model_family",
        "model_name",
        "eval_set",
        "metric",
        *(f"fold{fold}" for fold in FOLDS),
        "mean_difference",
        "sample_std",
        "positive",
        "negative",
        "zero",
    )
    with (output_dir / "paired_differences.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=paired_fields)
        writer.writeheader()
        writer.writerows(paired)
    (output_dir / "report.md").write_text(_markdown_report(records, summaries, paired, extra_limitations), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate held-out evaluation reports.")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results" / "epic11")
    parser.add_argument("--eval-sets-dir", type=Path, default=ROOT / "data" / "metadata" / "splits_5fold_cv" / "eval_sets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "epic11" / "report")
    parser.add_argument("--limitation", action="append", default=[], help="Extra run-specific limitation bullet; repeatable")
    args = parser.parse_args()
    records = load_result_records(args.results_root, args.eval_sets_dir)
    write_report(records, args.output_dir, tuple(args.limitation))
    print(f"Wrote {len(records)} fold-level evaluations and paired summaries to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())