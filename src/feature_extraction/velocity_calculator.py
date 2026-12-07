"""Velocity feature extraction based on frame-wise angle features."""

from __future__ import annotations

import numpy as np


class VelocityFeatureExtractor:
    """Compute 11 per-frame velocity features from angles and keypoints.

    Features:
    - 9 angular velocities (one per angle feature)
    - shoulder rotation velocity
    - hip rotation velocity
    """

    def __init__(self, min_confidence: float = 0.5, dt: float = 1.0) -> None:
        self.min_confidence = float(min_confidence)
        self.dt = float(dt)

    def feature_names(self, angle_names: list[str]) -> list[str]:
        names = [f"{name}_velocity" for name in angle_names]
        names.extend(["shoulder_rotation_velocity", "hip_rotation_velocity"])
        return names

    def extract_velocities(self, angles: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        """Compute frame-wise velocities.

        Args:
            angles: Array with shape (n_frames, 9).
            keypoints: Pose array with shape (n_frames, 17, 3).

        Returns:
            Velocity array with shape (n_frames, 11).
        """
        angles = np.asarray(angles, dtype=np.float32)
        keypoints = np.asarray(keypoints, dtype=np.float32)

        if angles.ndim != 2:
            raise ValueError("Expected angles with shape (n_frames, n_angles)")
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
            raise ValueError("Expected keypoints with shape (n_frames, 17, 3)")
        if angles.shape[0] != keypoints.shape[0]:
            raise ValueError("angles and keypoints must have same frame count")

        n_frames, n_angles = angles.shape
        velocities = np.full((n_frames, n_angles + 2), np.nan, dtype=np.float32)

        for idx in range(n_angles):
            velocities[:, idx] = self._derivative(angles[:, idx])

        shoulder_orientation = self._segment_orientation(keypoints, left_idx=5, right_idx=6)
        hip_orientation = self._segment_orientation(keypoints, left_idx=11, right_idx=12)
        velocities[:, -2] = self._derivative(shoulder_orientation)
        velocities[:, -1] = self._derivative(hip_orientation)

        return velocities

    def _segment_orientation(self, keypoints: np.ndarray, left_idx: int, right_idx: int) -> np.ndarray:
        n_frames = keypoints.shape[0]
        out = np.full((n_frames,), np.nan, dtype=np.float32)

        for frame_idx in range(n_frames):
            left = keypoints[frame_idx, left_idx]
            right = keypoints[frame_idx, right_idx]

            if not (self._is_valid(left) and self._is_valid(right)):
                continue

            dx = float(right[0] - left[0])
            dy = float(right[1] - left[1])
            out[frame_idx] = float(np.degrees(np.arctan2(dy, dx)))

        return self._forward_fill(out)

    def _is_valid(self, kp: np.ndarray) -> bool:
        x, y, conf = kp
        if conf < self.min_confidence:
            return False
        return bool(np.isfinite(x) and np.isfinite(y) and np.isfinite(conf))

    def _derivative(self, series: np.ndarray) -> np.ndarray:
        series = self._forward_fill(series)
        if not np.isfinite(series).any():
            return series.copy()
        if len(series) == 1:
            return np.array([0.0], dtype=np.float32)
        grad = np.gradient(series.astype(np.float32), self.dt)
        return grad.astype(np.float32)

    @staticmethod
    def _forward_fill(series: np.ndarray) -> np.ndarray:
        out = np.asarray(series, dtype=np.float32).copy()
        valid = np.isfinite(out)
        if not valid.any():
            return out

        first_valid_idx = int(np.argmax(valid))
        out[:first_valid_idx] = out[first_valid_idx]
        for idx in range(first_valid_idx + 1, len(out)):
            if not np.isfinite(out[idx]):
                out[idx] = out[idx - 1]
        return out
