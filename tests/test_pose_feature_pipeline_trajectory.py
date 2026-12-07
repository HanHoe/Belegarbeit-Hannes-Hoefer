"""Integration tests for trajectory and full feature pipeline modes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline


def _create_valid_clip(path: Path, n_frames: int = 14) -> None:
    arr = np.zeros((n_frames, 17, 3), dtype=np.float32)
    arr[:, :, 2] = 1.0

    for i in range(n_frames):
        t = float(i)
        arr[i, 5] = [0.0, 0.0, 1.0]
        arr[i, 7] = [1.0, 0.0 + 0.02 * t, 1.0]
        arr[i, 9] = [1.0 + 0.5 * t, 1.0 + 0.02 * t, 1.0]

        arr[i, 6] = [2.0, 0.0, 1.0]
        arr[i, 8] = [3.0, 0.0 + 0.02 * t, 1.0]
        arr[i, 10] = [3.0 + 0.4 * t, 1.0 + 0.02 * t, 1.0]

        arr[i, 11] = [0.5, 1.5 + 0.01 * t, 1.0]
        arr[i, 12] = [1.5, 1.5 + 0.01 * t, 1.0]
        arr[i, 13] = [0.5, 2.5 + 0.01 * t, 1.0]
        arr[i, 14] = [1.5, 2.5 + 0.01 * t, 1.0]
        arr[i, 15] = [0.5, 3.5 + 0.01 * t, 1.0]
        arr[i, 16] = [1.5, 3.5 + 0.01 * t, 1.0]

        arr[i, 1] = [0.0, -1.0, 1.0]
        arr[i, 2] = [2.0, -1.0, 1.0]

    np.save(path, arr)


def test_clip_features_with_trajectory_has_85_values(tmp_path: Path) -> None:
    clip_path = tmp_path / "clip.npy"
    _create_valid_clip(clip_path)

    pipeline = PoseFeaturePipeline(smooth=True)
    features = pipeline.extract_features_from_clip(clip_path, include_trajectory=True)

    assert features.shape == (85,)
    assert np.isfinite(features).all()


def test_clip_features_with_velocity_and_trajectory_has_140_values(tmp_path: Path) -> None:
    clip_path = tmp_path / "clip.npy"
    _create_valid_clip(clip_path)

    pipeline = PoseFeaturePipeline(smooth=True)
    features = pipeline.extract_features_from_clip(
        clip_path,
        include_velocity=True,
        include_trajectory=True,
    )

    assert features.shape == (140,)
    assert np.isfinite(features).all()


def test_dataset_full_mode_columns_are_consistent(tmp_path: Path) -> None:
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)
    _create_valid_clip(poses_dir / "clip_1.npy", n_frames=10)
    _create_valid_clip(poses_dir / "clip_2.npy", n_frames=16)

    pipeline = PoseFeaturePipeline(smooth=False)
    df = pipeline.extract_features_for_dataset(
        poses_dir,
        include_velocity=True,
        include_trajectory=True,
    )

    assert df.shape == (2, 141)
    assert df.columns[0] == "clip_id"
    assert list(df.columns[1:]) == pipeline.full_feature_names
