"""Sensitivity check: fixed classical learners vs per-fold selection vs TCN.

Reads the per-model eval reports written by tools/evaluate_generalization_holdout.py
(results/run_1080p60/{A,B}/fold{k}/classical/eval/{T1,T2,U}/{model}_report.json),
the per-fold selected and TCN rows from metrics.csv, and writes
results/run_1080p60/report/sensitivity_fixed_models.csv.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "run_1080p60"
METRICS_CSV = RESULTS / "report" / "metrics.csv"
OUTPUT_CSV = RESULTS / "report" / "sensitivity_fixed_models.csv"

TRAININGS = ("A", "B")
EVAL_SETS = ("T1", "T2", "U")
FOLDS = range(5)
FIXED_MODELS = {
    "logistic_regression": "LogReg fixed",
    "random_forest": "RF fixed",
    "svm": "SVM fixed",
    "xgboost": "XGBoost fixed",
}
TOLERANCE = 1e-9


def fixed_metrics(training: str, fold: int, eval_set: str, model: str) -> dict:
    path = RESULTS / training / f"fold{fold}" / "classical" / "eval" / eval_set / f"{model}_report.json"
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]


def load_metric_rows() -> dict[tuple[str, str, int, str], dict]:
    with METRICS_CSV.open(encoding="utf-8", newline="") as fh:
        rows = [row for row in csv.DictReader(fh) if row["record_type"] == "fold"]
    keyed = {}
    for row in rows:
        if row["model_family"] == "classical" and row["model_name"] == "per_fold_selected":
            name = "selected"
        elif row["model_family"] == "tcn":
            name = "tcn"
        else:
            continue
        keyed[(row["training_model"], row["eval_set"], int(row["fold"]), name)] = row
    return keyed


def selected_model_for(rows: dict, training: str, fold: int) -> str:
    return rows[(training, "T1", fold, "selected")]["selected_model"]


def verify_selected(rows: dict) -> list[str]:
    mismatches = []
    for training in TRAININGS:
        for eval_set in EVAL_SETS:
            for fold in FOLDS:
                model = selected_model_for(rows, training, fold)
                expected = fixed_metrics(training, fold, eval_set, model)
                row = rows[(training, eval_set, fold, "selected")]
                for key, column in (("macro_f1", "macro_f1"), ("accuracy", "accuracy")):
                    if abs(float(row[column]) - expected[key]) > TOLERANCE:
                        mismatches.append(f"{training} fold{fold} {eval_set} {model} {key}")
    return mismatches


def summarize(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def main() -> int:
    rows = load_metric_rows()
    mismatches = verify_selected(rows)
    if mismatches:
        raise SystemExit("selected-model metrics disagree with per-model reports: " + "; ".join(mismatches))

    output = []
    for training in TRAININGS:
        for eval_set in EVAL_SETS:
            tcn_f1 = [float(rows[(training, eval_set, k, "tcn")]["macro_f1"]) for k in FOLDS]
            series = {}
            for model, label in FIXED_MODELS.items():
                series[label] = [fixed_metrics(training, k, eval_set, model) for k in FOLDS]
            series["Selected per fold"] = [
                {"macro_f1": float(rows[(training, eval_set, k, "selected")]["macro_f1"]),
                 "accuracy": float(rows[(training, eval_set, k, "selected")]["accuracy"])}
                for k in FOLDS
            ]
            series["TCN"] = [{"macro_f1": f1, "accuracy": float(rows[(training, eval_set, k, "tcn")]["accuracy"])}
                             for k, f1 in zip(FOLDS, tcn_f1)]
            tcn_mean, tcn_sd = summarize(tcn_f1)
            for label, per_fold in series.items():
                f1 = [m["macro_f1"] for m in per_fold]
                acc = [m["accuracy"] for m in per_fold]
                f1_mean, f1_sd = summarize(f1)
                acc_mean, acc_sd = summarize(acc)
                diffs = [a - b for a, b in zip(f1, tcn_f1)]
                diff_mean, diff_sd = summarize(diffs)
                output.append({
                    "training": training,
                    "eval_set": eval_set,
                    "learner": label,
                    "macro_f1_mean": round(f1_mean, 4),
                    "macro_f1_sd": round(f1_sd, 4),
                    "accuracy_mean": round(acc_mean, 4),
                    "accuracy_sd": round(acc_sd, 4),
                    "macro_f1_diff_vs_tcn_mean": round(diff_mean, 4) if label != "TCN" else "",
                    "macro_f1_diff_vs_tcn_sd": round(diff_sd, 4) if label != "TCN" else "",
                    "folds_above_tcn": sum(d > 0 for d in diffs) if label != "TCN" else "",
                })

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    print("| Train | Eval | Learner | Macro-F1 mean +/- SD | Diff vs TCN mean +/- SD | Folds > TCN |")
    print("|---|---|---|---:|---:|---:|")
    for r in output:
        diff = "" if r["macro_f1_diff_vs_tcn_mean"] == "" else (
            f"{r['macro_f1_diff_vs_tcn_mean']:+.3f} +/- {r['macro_f1_diff_vs_tcn_sd']:.3f}")
        folds = "" if r["folds_above_tcn"] == "" else f"{r['folds_above_tcn']}/5"
        print(f"| {r['training']} | {r['eval_set']} | {r['learner']} | "
              f"{r['macro_f1_mean']:.3f} +/- {r['macro_f1_sd']:.3f} | {diff} | {folds} |")
    print(f"wrote {OUTPUT_CSV.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
