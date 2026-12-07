"""Integration tests for pose angle feature pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline
from tools.build_features import build_features


def _create_valid_clip(path: Path, n_frames: int = 12) -> None:
    arr = np.zeros((n_frames, 17, 3), dtype=np.float32)
    arr[:, :, 2] = 1.0

    for i in range(n_frames):
        t = float(i)
        arr[i, 5] = [0.0, 0.0, 1.0]
        arr[i, 7] = [1.0, 0.0 + 0.01 * t, 1.0]
        arr[i, 9] = [1.0, 1.0 + 0.01 * t, 1.0]

        arr[i, 6] = [2.0, 0.0, 1.0]
        arr[i, 8] = [3.0, 0.0 + 0.01 * t, 1.0]
        arr[i, 10] = [3.0, 1.0 + 0.01 * t, 1.0]

        arr[i, 11] = [0.5, 1.5, 1.0]
        arr[i, 12] = [1.5, 1.5, 1.0]
        arr[i, 13] = [0.5, 2.5, 1.0]
        arr[i, 14] = [1.5, 2.5, 1.0]
        arr[i, 15] = [0.5, 3.5, 1.0]
        arr[i, 16] = [1.5, 3.5, 1.0]

        arr[i, 1] = [0.0, -1.0, 1.0]
        arr[i, 2] = [2.0, -1.0, 1.0]

    np.save(path, arr)


def test_extract_features_from_clip_returns_45_features(tmp_path: Path) -> None:
    clip_path = tmp_path / "clip_a.npy"
    _create_valid_clip(clip_path)

    pipeline = PoseFeaturePipeline(smooth=True)
    features = pipeline.extract_features_from_clip(clip_path)

    assert features.shape == (45,)
    assert np.isfinite(features).all()


def test_dataset_extraction_produces_consistent_columns(tmp_path: Path) -> None:
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)
    _create_valid_clip(poses_dir / "clip_1.npy", n_frames=8)
    _create_valid_clip(poses_dir / "clip_2.npy", n_frames=10)

    pipeline = PoseFeaturePipeline(smooth=False)
    df = pipeline.extract_features_for_dataset(poses_dir)

    assert df.shape == (2, 46)  # clip_id + 45 feature columns
    assert df.columns[0] == "clip_id"
    assert list(df.columns[1:]) == pipeline.feature_names


def test_short_and_broken_sequences_keep_stable_format(tmp_path: Path) -> None:
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)

    # short but valid
    _create_valid_clip(poses_dir / "short.npy", n_frames=3)

    # broken: wrong shape triggers fallback row with NaNs but same width
    np.save(poses_dir / "broken.npy", np.zeros((3, 10, 3), dtype=np.float32))

    pipeline = PoseFeaturePipeline(smooth=True)
    df = pipeline.extract_features_for_dataset(poses_dir)

    assert df.shape == (2, 46)
    assert list(df.columns[1:]) == pipeline.feature_names


def test_dataset_extraction_reports_broken_feature_rows(tmp_path: Path) -> None:
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)
    _create_valid_clip(poses_dir / "valid.npy")
    np.save(poses_dir / "broken.npy", np.zeros((3, 10, 3), dtype=np.float32))

    df = PoseFeaturePipeline(smooth=False).extract_features_for_dataset(
        poses_dir,
        include_status=True,
    )

    status_by_clip = df.set_index("clip_id")["feature_status"].to_dict()
    assert status_by_clip == {"broken": "failed", "valid": "ok"}
    assert "Expected keypoints" in df.set_index("clip_id").loc["broken", "feature_error"]


def test_dataset_extraction_can_fail_fast(tmp_path: Path) -> None:
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)
    np.save(poses_dir / "broken.npy", np.zeros((3, 10, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="Expected keypoints"):
        PoseFeaturePipeline(smooth=False).extract_features_for_dataset(
            poses_dir,
            on_error="raise",
        )


def test_build_features_adds_angle_metadata_and_writes_feature_matrix(tmp_path: Path) -> None:
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir()
    clip_ids = ["clip_angle_1", "clip_angle_2", "clip_unknown"]
    for clip_id in clip_ids:
        _create_valid_clip(poses_dir / f"{clip_id}.npy")

    annotations_path = tmp_path / "annotations.csv"
    pd.DataFrame(
        {
            "clip_id": clip_ids,
            "stroke_type": ["vh_counter"] * 3,
            "angle": ["angle_1", "angle_2", "unknown"],
        }
    ).to_csv(annotations_path, index=False)
    output_path = tmp_path / "features.csv"

    features = build_features(poses_dir, annotations_path, output_path)

    assert output_path.exists()
    assert features.shape == (3, 47)
    assert list(features.columns[:2]) == ["clip_id", "angle"]
    assert set(features["angle"]) == {"angle_1", "angle_2", "unknown"}
    assert list(pd.read_csv(output_path).columns) == list(features.columns)
