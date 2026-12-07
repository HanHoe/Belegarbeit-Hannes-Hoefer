"""Unit tests for trajectory feature extraction."""

from __future__ import annotations

import numpy as np

from src.feature_extraction.trajectory_analyzer import TrajectoryFeatureExtractor


def _build_keypoints(n_frames: int) -> np.ndarray:
    kp = np.zeros((n_frames, 17, 3), dtype=np.float32)
    kp[:, :, 2] = 1.0
    for i in range(n_frames):
        t = float(i)
        kp[i, 5] = [0.0, 0.0, 1.0]
        kp[i, 6] = [2.0, 0.0, 1.0]
        kp[i, 9] = [0.5 + t, 1.0 + 0.5 * t, 1.0]
        kp[i, 10] = [1.5 + t, 1.0 + 0.25 * t, 1.0]
    return kp


def test_trajectory_shape_and_names() -> None:
    keypoints = _build_keypoints(10)
    extractor = TrajectoryFeatureExtractor(min_confidence=0.5)

    trajectories = extractor.extract_trajectories(keypoints)

    assert trajectories.shape == (10, 8)
    assert extractor.feature_names() == [
        "left_wrist_dx",
        "left_wrist_dy",
        "right_wrist_dx",
        "right_wrist_dy",
        "left_wrist_shoulder_distance",
        "right_wrist_shoulder_distance",
        "left_wrist_acceleration",
        "right_wrist_acceleration",
    ]


def test_linear_motion_has_stable_dx_dy() -> None:
    keypoints = _build_keypoints(12)
    extractor = TrajectoryFeatureExtractor(dt=1.0)

    trajectories = extractor.extract_trajectories(keypoints)

    assert np.allclose(trajectories[:, 0], 1.0, atol=1e-5)
    assert np.allclose(trajectories[:, 1], 0.5, atol=1e-5)


def test_missing_wrist_points_are_forward_filled() -> None:
    keypoints = _build_keypoints(8)
    keypoints[3, 9, 2] = 0.1
    keypoints[4, 9, 2] = 0.1

    extractor = TrajectoryFeatureExtractor(min_confidence=0.5)
    trajectories = extractor.extract_trajectories(keypoints)

    assert np.isfinite(trajectories[:, 0]).all()
    assert np.isfinite(trajectories[:, 1]).all()
