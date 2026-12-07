"""Compare the mirroring run with its unaugmented references, paired per fold.

Classical: results/mirror_1080p60 vs results/run_1080p60 (selected model and each learner).
TCN: results/mirror_1080p60 vs results/tcn_variants/v1b_maskedbn (same code, no mirroring).
Writes results/mirror_1080p60/report/comparison.md and comparison.csv.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIRROR = ROOT / "results" / "mirror_1080p60"
CLASSICAL_REF = ROOT / "results" / "run_1080p60"
TCN_REF = ROOT / "results" / "tcn_variants" / "v1b_maskedbn"
OUT = MIRROR / "report"
FAMILIES = ("A", "B")
FOLDS = range(5)
EVAL_SETS = ("T1", "T2", "U")
LEARNERS = ("selected", "logistic_regression", "random_forest", "svm", "xgboost")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def classical_metrics(root: Path, family: str, fold: int, eval_set: str, learner: str) -> dict:
    base = root / family / f"fold{fold}" / "classical"
    model = _json(base / "test_evaluation.json")["model"] if learner == "selected" else learner
    metrics = _json(base / "eval" / eval_set / f"{model}_report.json")["metrics"]
    return {**metrics, "model": model}


def tcn_metrics(root: Path, family: str, fold: int, eval_set: str) -> dict:
    base = root / family / f"fold{fold}" / "tcn"
    if eval_set == "T1":
        return _json(base / "test_report.json")["test"]
    return _json(base / "eval" / eval_set / "tcn_report.json")["metrics"]


def main() -> int:
    rows = []
    for family in FAMILIES:
        for fold in FOLDS:
            for eval_set in EVAL_SETS:
                configs = [(f"classical_{name}", lambda r, n=name: classical_metrics(r, family, fold, eval_set, n), CLASSICAL_REF) for name in LEARNERS]
                configs.append(("tcn", lambda r: tcn_metrics(r, family, fold, eval_set), TCN_REF))
                for name, read, ref_root in configs:
                    ref, mir = read(ref_root), read(MIRROR)
                    rows.append({
                        "family": family, "fold": fold, "eval_set": eval_set, "config": name,
                        "ref_model": ref.get("model", ""), "mirror_model": mir.get("model", ""),
                        "ref_macro_f1": ref["macro_f1"], "mirror_macro_f1": mir["macro_f1"],
                        "diff_macro_f1": mir["macro_f1"] - ref["macro_f1"],
                        "ref_accuracy": ref["accuracy"], "mirror_accuracy": mir["accuracy"],
                    })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def stat(values: list[float]) -> str:
        return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"

    lines = [
        "# Mirroring vs. no mirroring (macro-F1, mean ± SD over five folds)",
        "",
        "References: classical = `results/run_1080p60`; TCN = `results/tcn_variants/v1b_maskedbn` (masked TCN, same code without mirroring).",
        "Diff = mirror minus reference, paired per fold. Descriptive only; folds are not independent.",
        "",
        "| Family | Config | Set | Reference | Mirror | Diff | Folds improved |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        for config in [f"classical_{n}" for n in LEARNERS] + ["tcn"]:
            for eval_set in EVAL_SETS:
                sel = [r for r in rows if r["family"] == family and r["config"] == config and r["eval_set"] == eval_set]
                diffs = [r["diff_macro_f1"] for r in sel]
                lines.append(
                    f"| {family} | {config} | {eval_set} | {stat([r['ref_macro_f1'] for r in sel])} | "
                    f"{stat([r['mirror_macro_f1'] for r in sel])} | {statistics.mean(diffs):+.3f} | {sum(d > 0 for d in diffs)}/5 |"
                )
    lines += ["", "## Selected classical model per fold", "", "| Family | Reference | Mirror |", "|---|---|---|"]
    for family in FAMILIES:
        sel = [r for r in rows if r["family"] == family and r["config"] == "classical_selected" and r["eval_set"] == "T1"]
        lines.append(f"| {family} | {', '.join(r['ref_model'] for r in sel)} | {', '.join(r['mirror_model'] for r in sel)} |")
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
