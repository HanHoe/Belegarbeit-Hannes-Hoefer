"""Unit tests for angle feature extraction."""

from __future__ import annotations

import numpy as np

from src.feature_extraction.angle_calculator import AngleFeatureExtractor


def _empty_sequence(n_frames: int) -> np.ndarray:
    arr = np.zeros((n_frames, 17, 3), dtype=np.float32)
    arr[:, :, 2] = 0.0
    return arr


def test_extract_angles_shape_and_feature_count() -> None:
    keypoints = _empty_sequence(4)
    for frame_idx in range(4):
        keypoints[frame_idx, 5] = [0.0, 0.0, 1.0]
        keypoints[frame_idx, 7] = [1.0, 0.0, 1.0]
        keypoints[frame_idx, 9] = [1.0, 1.0, 1.0]
        keypoints[frame_idx, 6] = [0.0, 0.0, 1.0]
        keypoints[frame_idx, 8] = [1.0, 0.0, 1.0]
        keypoints[frame_idx, 10] = [2.0, 0.0, 1.0]
        keypoints[frame_idx, 11] = [0.0, 1.0, 1.0]
        keypoints[frame_idx, 12] = [1.0, 1.0, 1.0]
        keypoints[frame_idx, 13] = [0.0, 2.0, 1.0]
        keypoints[frame_idx, 14] = [1.0, 2.0, 1.0]
        keypoints[frame_idx, 15] = [0.0, 3.0, 1.0]
        keypoints[frame_idx, 16] = [1.0, 3.0, 1.0]
        keypoints[frame_idx, 1] = [-1.0, -1.0, 1.0]
        keypoints[frame_idx, 2] = [2.0, -1.0, 1.0]

    extractor = AngleFeatureExtractor(min_confidence=0.5)
    angles = extractor.extract_angles_from_sequence(keypoints)

    assert angles.shape == (4, 9)
    assert extractor.feature_names == [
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


def test_known_geometry_90_degree_elbow() -> None:
    keypoints = _empty_sequence(1)
    keypoints[0, 5] = [0.0, 0.0, 1.0]
    keypoints[0, 7] = [1.0, 0.0, 1.0]
    keypoints[0, 9] = [1.0, 1.0, 1.0]

    keypoints[0, 6] = [0.0, 0.0, 1.0]
    keypoints[0, 8] = [1.0, 0.0, 1.0]
    keypoints[0, 10] = [2.0, 0.0, 1.0]
    keypoints[0, 11] = [0.0, 1.0, 1.0]
    keypoints[0, 12] = [1.0, 1.0, 1.0]
    keypoints[0, 13] = [0.0, 2.0, 1.0]
    keypoints[0, 14] = [1.0, 2.0, 1.0]
    keypoints[0, 15] = [0.0, 3.0, 1.0]
    keypoints[0, 16] = [1.0, 3.0, 1.0]
    keypoints[0, 1] = [-1.0, -1.0, 1.0]
    keypoints[0, 2] = [2.0, -1.0, 1.0]

    extractor = AngleFeatureExtractor()
    angles = extractor.extract_angles_from_sequence(keypoints)

    assert np.isclose(angles[0, 0], 90.0, atol=1e-2)


def test_forward_fill_when_keypoints_missing() -> None:
    keypoints = _empty_sequence(3)
    # frame 0 valid left elbow
    keypoints[0, 5] = [0.0, 0.0, 1.0]
    keypoints[0, 7] = [1.0, 0.0, 1.0]
    keypoints[0, 9] = [1.0, 1.0, 1.0]
    # frame 1 invalid confidence
    keypoints[1, 5] = [0.0, 0.0, 0.1]
    keypoints[1, 7] = [1.0, 0.0, 0.1]
    keypoints[1, 9] = [1.0, 1.0, 0.1]
    # frame 2 valid again but different geometry
    keypoints[2, 5] = [0.0, 0.0, 1.0]
    keypoints[2, 7] = [1.0, 0.0, 1.0]
    keypoints[2, 9] = [2.0, 0.0, 1.0]

    # Fill remaining required points valid to avoid all-NaN columns.
    for frame_idx in range(3):
        keypoints[frame_idx, 6] = [0.0, 0.0, 1.0]
        keypoints[frame_idx, 8] = [1.0, 0.0, 1.0]
        keypoints[frame_idx, 10] = [2.0, 0.0, 1.0]
        keypoints[frame_idx, 11] = [0.0, 1.0, 1.0]
        keypoints[frame_idx, 12] = [1.0, 1.0, 1.0]
        keypoints[frame_idx, 13] = [0.0, 2.0, 1.0]
        keypoints[frame_idx, 14] = [1.0, 2.0, 1.0]
        keypoints[frame_idx, 15] = [0.0, 3.0, 1.0]
        keypoints[frame_idx, 16] = [1.0, 3.0, 1.0]
        keypoints[frame_idx, 1] = [-1.0, -1.0, 1.0]
        keypoints[frame_idx, 2] = [2.0, -1.0, 1.0]

    extractor = AngleFeatureExtractor(min_confidence=0.5)
    angles = extractor.extract_angles_from_sequence(keypoints)

    assert np.isfinite(angles[1, 0])
    assert np.isclose(angles[1, 0], angles[0, 0], atol=1e-3)


def test_zero_length_vectors_do_not_crash() -> None:
    keypoints = _empty_sequence(1)
    keypoints[0, 5] = [1.0, 1.0, 1.0]
    keypoints[0, 7] = [1.0, 1.0, 1.0]
    keypoints[0, 9] = [1.0, 1.0, 1.0]

    # Fill required remainder
    keypoints[0, 6] = [0.0, 0.0, 1.0]
    keypoints[0, 8] = [1.0, 0.0, 1.0]
    keypoints[0, 10] = [2.0, 0.0, 1.0]
    keypoints[0, 11] = [0.0, 1.0, 1.0]
    keypoints[0, 12] = [1.0, 1.0, 1.0]
    keypoints[0, 13] = [0.0, 2.0, 1.0]
    keypoints[0, 14] = [1.0, 2.0, 1.0]
    keypoints[0, 15] = [0.0, 3.0, 1.0]
    keypoints[0, 16] = [1.0, 3.0, 1.0]
    keypoints[0, 1] = [-1.0, -1.0, 1.0]
    keypoints[0, 2] = [2.0, -1.0, 1.0]

    extractor = AngleFeatureExtractor()
    angles = extractor.extract_angles_from_sequence(keypoints)

    # Forward-fill cannot recover first frame for this angle, stays NaN.
    assert np.isnan(angles[0, 0])
