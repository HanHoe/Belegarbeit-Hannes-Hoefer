"""Tests for batch pose extraction workflow."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.data_preparation.extract_poses import (
    _print_class_distribution_report,
    extract_all_poses,
)


def _make_annotations(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_extract_all_poses_supports_estimator_selection_and_quality_threshold(tmp_path: Path) -> None:
    annotations_path = tmp_path / "annotations.csv"
    _make_annotations(
        annotations_path,
        [
            {
                "clip_id": "vh_push_010",
                "stroke_type": "vh_push",
                "player": "unknown",
                "clip_path": "data/clip.mp4",
                "status": "raw",
            }
        ],
    )

    mocked_kp = np.zeros((2, 17, 3), dtype=np.float32)
    mocked_kp[0, :, 2] = 0.9
    mocked_kp[1, :, 2] = 0.4

    with patch("src.feature_extraction.pose_extractor.PoseExtractor") as pose_cls:
        instance = MagicMock()
        instance.extract.return_value = mocked_kp
        pose_cls.return_value = instance

        df = extract_all_poses(
            annotations_path=annotations_path,
            poses_dir=tmp_path / "poses",
            estimator="yolov8l",
            quality_threshold=0.7,
            min_keypoint_confidence=0.5,
            project_root=tmp_path,
        )

    pose_cls.assert_called_once_with(project_root=tmp_path, estimator="yolov8l")
    assert df.loc[0, "status"] == "low_quality"
    assert float(df.loc[0, "pose_quality"]) == pytest.approx(0.5, abs=1e-6)


def test_extract_all_poses_applies_keypoint_confidence_filter(tmp_path: Path) -> None:
    annotations_path = tmp_path / "annotations.csv"
    _make_annotations(
        annotations_path,
        [
            {
                "clip_id": "vh_counter_bh_001",
                "stroke_type": "vh_counter",
                "player": "unknown",
                "video_path": "data/clip.mp4",
                "status": "raw",
            }
        ],
    )

    mocked_kp = np.zeros((1, 17, 3), dtype=np.float32)
    mocked_kp[:, :, 0] = 10.0
    mocked_kp[:, :, 1] = 20.0
    mocked_kp[:, :, 2] = 0.8
    mocked_kp[:, 0, 2] = 0.2

    with patch("src.feature_extraction.pose_extractor.PoseExtractor") as pose_cls:
        instance = MagicMock()
        instance.extract.return_value = mocked_kp
        pose_cls.return_value = instance

        df = extract_all_poses(
            annotations_path=annotations_path,
            poses_dir=tmp_path / "poses",
            estimator="yolov8l",
            quality_threshold=0.7,
            min_keypoint_confidence=0.5,
            project_root=tmp_path,
        )

    saved = np.load(tmp_path / "poses" / "vh_counter_bh_001.npy")
    assert np.isnan(saved[0, 0, 0])
    assert np.isnan(saved[0, 0, 1])
    assert float(df.loc[0, "pose_quality"]) == pytest.approx(16 / 17, abs=1e-3)
    assert df.loc[0, "status"] == "extracted"


def test_print_class_distribution_report_emits_blocker_for_under_target(capsys: pytest.CaptureFixture[str]) -> None:
    df = pd.DataFrame(
        [
            {"stroke_type": "vh_push", "status": "extracted"},
            {"stroke_type": "vh_push", "status": "low_quality"},
            {"stroke_type": "bh_konter", "status": "extracted"},
        ]
    )

    _print_class_distribution_report(
        df,
        stroke_types=["vh_push", "bh_konter", "vh_counter"],
        min_clips_per_class=2,
    )

    out = capsys.readouterr().out
    assert "vh_push: 1" in out
    assert "bh_konter: 1" in out
    assert "vh_counter: 0" in out
    assert "BLOCKER: class 'vh_counter' below target (0/2)" in out
