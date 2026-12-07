from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_extraction.mirror_augmentation import (
    apply_train_only_mirror_augmentation,
    mirror_feature_matrix,
)


def _canonical_feature_frame() -> pd.DataFrame:
    feature_names = [
        f"{name}_{stat}"
        for name in [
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
        for stat in ["mean", "std", "min", "max", "slope"]
    ]
    values = np.arange(1, len(feature_names) + 1, dtype=np.float32).reshape(1, -1)
    return pd.DataFrame(values, columns=feature_names)


def test_mirror_feature_matrix_swaps_paired_blocks_and_keeps_torso_tilt() -> None:
    frame = _canonical_feature_frame()
    original = frame.copy(deep=True)

    mirrored = mirror_feature_matrix(frame)

    assert not mirrored.equals(original)
    assert frame.equals(original)

    left_elbow = ["left_elbow_mean", "left_elbow_std", "left_elbow_min", "left_elbow_max", "left_elbow_slope"]
    right_elbow = ["right_elbow_mean", "right_elbow_std", "right_elbow_min", "right_elbow_max", "right_elbow_slope"]
    assert mirrored[left_elbow].to_numpy()[0].tolist() == original[right_elbow].to_numpy()[0].tolist()
    assert mirrored[right_elbow].to_numpy()[0].tolist() == original[left_elbow].to_numpy()[0].tolist()

    torso = "torso_tilt_mean"
    assert mirrored[torso].tolist() == original[torso].tolist()
    for name in [
        "left_knee_mean",
        "right_knee_mean",
        "left_shoulder_mean",
        "right_shoulder_mean",
        "left_hip_mean",
        "right_hip_mean",
    ]:
        assert name in mirrored.columns


def test_mirror_feature_matrix_rejects_malformed_schema() -> None:
    frame = pd.DataFrame(np.arange(10, dtype=np.float32).reshape(1, -1), columns=[f"f{i}" for i in range(10)])

    with pytest.raises(ValueError, match="45|schema"):
        mirror_feature_matrix(frame)


def test_apply_train_only_mirror_augmentation_keeps_original_and_appends_reflected_rows() -> None:
    X = np.arange(90, dtype=np.float32).reshape(2, 45)
    y = np.array(["vh_counter", "vh_topspin"], dtype=object)

    X_aug, y_aug = apply_train_only_mirror_augmentation(X, y)

    assert X_aug.shape[0] == 4
    assert y_aug.shape[0] == 4
    assert np.array_equal(X_aug[:2], X)
    assert np.array_equal(y_aug[:2], y)
    assert np.array_equal(X_aug[2], mirror_feature_matrix(X[0]))
    assert np.array_equal(X_aug[3], mirror_feature_matrix(X[1]))
