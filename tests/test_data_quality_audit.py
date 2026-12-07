"""Regression tests for data-quality and provenance audits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataset.data_quality_audit import audit_feature_quality, write_quality_audit


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "clip_id": "a",
                "stroke_type": "vh_counter",
                "recording_id": "rec_1",
                "n_frames": "38",
                "pose_quality": "0.90",
                "feature_status": "ok",
                "angle_a": 1.0,
                "angle_b": 2.0,
            },
            {
                "clip_id": "b",
                "stroke_type": "vh_counter",
                "recording_id": "rec_1",
                "n_frames": "37",
                "pose_quality": "0.80",
                "feature_status": "failed",
                "angle_a": np.nan,
                "angle_b": np.nan,
            },
            {
                "clip_id": "c",
                "stroke_type": "bh_konter",
                "recording_id": "rec_2",
                "n_frames": "39",
                "pose_quality": "0.95",
                "feature_status": "ok",
                "angle_a": 3.0,
                "angle_b": np.inf,
            },
            {
                "clip_id": "d",
                "stroke_type": "bh_konter",
                "recording_id": "rec_3",
                "n_frames": "",
                "pose_quality": "",
                "feature_status": "ok",
                "angle_a": 4.0,
                "angle_b": 5.0,
            },
        ]
    )


def test_audit_reports_missingness_by_feature_class_and_partition() -> None:
    report = audit_feature_quality(
        _frame(),
        feature_columns=["angle_a", "angle_b"],
        split_ids={"train": ["a", "c"], "val": ["b"], "test": ["d"]},
    )

    assert report["rows"] == 4
    assert report["missingness"]["overall"]["missing_cells"] == 3
    assert report["missingness"]["overall"]["rows_all_features_missing"] == 1
    assert report["missingness"]["by_feature"]["angle_b"]["missing"] == 2
    assert report["missingness"]["by_class"]["vh_counter"]["rows_all_features_missing"] == 1
    assert report["missingness"]["by_partition"]["val"]["rows_all_features_missing"] == 1
    assert report["missingness"]["by_class_and_partition"]["train"]["bh_konter"]["missing_cells"] == 1


def test_audit_exposes_feature_status_and_usable_group_candidate(tmp_path: Path) -> None:
    report = audit_feature_quality(_frame(), feature_columns=["angle_a", "angle_b"])

    assert report["feature_status"] == {"failed": 1, "ok": 3}
    assert report["provenance"]["group_candidates"] == ["recording_id"]
    assert report["provenance"]["grouping_ready"] is True

    output_path = tmp_path / "quality_audit.json"
    write_quality_audit(report, output_path)
    assert json.loads(output_path.read_text(encoding="utf-8")) == report


def test_audit_refuses_duplicate_clip_rows() -> None:
    frame = _frame()
    frame.loc[1, "clip_id"] = "a"

    with pytest.raises(ValueError, match="one row per clip_id"):
        audit_feature_quality(frame, feature_columns=["angle_a", "angle_b"])


def test_audit_refuses_clip_ids_assigned_to_multiple_partitions() -> None:
    with pytest.raises(ValueError, match="multiple partitions"):
        audit_feature_quality(
            _frame(),
            feature_columns=["angle_a", "angle_b"],
            split_ids={"train": ["a"], "val": ["a"], "test": ["b", "c", "d"]},
        )


def test_audit_warns_when_only_clip_level_metadata_exists() -> None:
    frame = _frame().drop(columns=["recording_id"])
    frame["video_path"] = [f"clip_{index}.mp4" for index in range(len(frame))]
    frame["player"] = "unknown"

    report = audit_feature_quality(frame, feature_columns=["angle_a", "angle_b"])

    assert report["provenance"]["group_candidates"] == []
    assert report["provenance"]["grouping_ready"] is False
    assert "No authoritative" in report["provenance"]["warning"]
