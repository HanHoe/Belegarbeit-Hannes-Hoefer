from __future__ import annotations

import pytest

from tools.report_results import METRICS, paired_metric_differences, summarize_metric_records


def _record(training_model: str, fold: int, accuracy: float, macro_f1: float) -> dict[str, object]:
    return {
        "training_model": training_model,
        "model_family": "tcn",
        "model_name": "tcn",
        "eval_set": "T1",
        "fold": fold,
        "n_clips": 9,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "recall_bh_konter": macro_f1,
        "recall_bh_topspin": macro_f1,
        "recall_vh_counter": macro_f1,
        "recall_vh_topspin": macro_f1,
    }


def test_summary_uses_sample_standard_deviation() -> None:
    records = [_record("A", fold, fold / 10, fold / 10) for fold in range(5)]

    summaries = summarize_metric_records(records)

    assert len(summaries) == 2
    mean = next(row for row in summaries if row["record_type"] == "mean")
    std = next(row for row in summaries if row["record_type"] == "std")
    assert mean["accuracy"] == 0.2
    assert std["accuracy"] == pytest.approx(0.158113883)
    assert set(METRICS) <= set(mean)


def test_paired_differences_include_fold_values_and_sign_counts() -> None:
    records = []
    differences = (-0.2, -0.1, 0.0, 0.1, 0.2)
    for model_family in ("classical", "tcn"):
        for eval_set in ("T1", "T2"):
            for fold, difference in enumerate(differences):
                record_a = _record("A", fold, 0.5, 0.4)
                record_b = _record("B", fold, 0.5 + difference, 0.4 + difference)
                for record in (record_a, record_b):
                    record["model_family"] = model_family
                    record["eval_set"] = eval_set
                records.extend((record_a, record_b))

    paired = paired_metric_differences(records)

    accuracy = next(row for row in paired if row["metric"] == "accuracy")
    assert [accuracy[f"fold{fold}"] for fold in range(5)] == pytest.approx(differences)
    assert (accuracy["positive"], accuracy["negative"], accuracy["zero"]) == (2, 2, 1)