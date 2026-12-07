"""Unit tests for velocity feature extraction."""

from __future__ import annotations

import numpy as np

from src.feature_extraction.velocity_calculator import VelocityFeatureExtractor


def _keypoints_with_horizontal_torso(n_frames: int) -> np.ndarray:
    kp = np.zeros((n_frames, 17, 3), dtype=np.float32)
    kp[:, :, 2] = 1.0
    for i in range(n_frames):
        t = float(i)
        kp[i, 5] = [0.0, 0.0 + 0.1 * t, 1.0]
        kp[i, 6] = [2.0, 0.0 + 0.1 * t, 1.0]
        kp[i, 11] = [0.0, 2.0 + 0.05 * t, 1.0]
        kp[i, 12] = [2.0, 2.0 + 0.05 * t, 1.0]
    return kp


def test_velocity_shape_and_names() -> None:
    n_frames = 8
    angles = np.tile(np.linspace(10.0, 17.0, n_frames, dtype=np.float32).reshape(-1, 1), (1, 9))
    keypoints = _keypoints_with_horizontal_torso(n_frames)

    extractor = VelocityFeatureExtractor(min_confidence=0.5)
    velocities = extractor.extract_velocities(angles, keypoints)
    names = extractor.feature_names(
        [
            "left_elbow",
            "right_elbow",
            "left_knee",
            "right_knee",
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
            "torso_tilt",
        ]
    )

    assert velocities.shape == (n_frames, 11)
    assert len(names) == 11
    assert names[-2:] == ["shoulder_rotation_velocity", "hip_rotation_velocity"]


def test_linear_angle_growth_has_constant_velocity() -> None:
    n_frames = 12
    angles = np.stack([np.arange(n_frames, dtype=np.float32) for _ in range(9)], axis=1)
    keypoints = _keypoints_with_horizontal_torso(n_frames)

    extractor = VelocityFeatureExtractor(dt=1.0)
    velocities = extractor.extract_velocities(angles, keypoints)

    # First 9 features are angular velocities and should be ~1 for linear growth.
    assert np.allclose(velocities[:, :9], 1.0, atol=1e-5)


def test_nan_in_angles_is_forward_filled_before_derivative() -> None:
    n_frames = 6
    angles = np.tile(np.linspace(20.0, 25.0, n_frames, dtype=np.float32).reshape(-1, 1), (1, 9))
    angles[3, 0] = np.nan
    keypoints = _keypoints_with_horizontal_torso(n_frames)

    extractor = VelocityFeatureExtractor()
    velocities = extractor.extract_velocities(angles, keypoints)

    assert np.isfinite(velocities[:, 0]).all()


def test_single_frame_velocity_is_zero_for_valid_series() -> None:
    angles = np.full((1, 9), 42.0, dtype=np.float32)
    keypoints = _keypoints_with_horizontal_torso(1)

    extractor = VelocityFeatureExtractor()
    velocities = extractor.extract_velocities(angles, keypoints)

    assert velocities.shape == (1, 11)
    assert np.allclose(velocities[0, :9], 0.0, atol=1e-6)
