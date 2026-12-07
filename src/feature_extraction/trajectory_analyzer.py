"""Trajectory feature extraction from COCO-17 pose sequences."""

from __future__ import annotations

import numpy as np


class TrajectoryFeatureExtractor:
    """Compute 8 frame-wise trajectory features from wrist and shoulder keypoints."""

    FEATURE_NAMES: tuple[str, ...] = (
        "left_wrist_dx",
        "left_wrist_dy",
        "right_wrist_dx",
        "right_wrist_dy",
        "left_wrist_shoulder_distance",
        "right_wrist_shoulder_distance",
        "left_wrist_acceleration",
        "right_wrist_acceleration",
    )

    def __init__(self, min_confidence: float = 0.5, dt: float = 1.0) -> None:
        self.min_confidence = float(min_confidence)
        self.dt = float(dt)

    def feature_names(self) -> list[str]:
        return list(self.FEATURE_NAMES)

    def extract_trajectories(self, keypoints: np.ndarray) -> np.ndarray:
        """Return trajectory features with shape (n_frames, 8)."""
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
            raise ValueError("Expected keypoints with shape (n_frames, 17, 3)")

        n_frames = keypoints.shape[0]
        out = np.full((n_frames, len(self.FEATURE_NAMES)), np.nan, dtype=np.float32)
        if n_frames == 0:
            return out

        left_wrist_x = self._coord_series(keypoints, idx=9, coord=0)
        left_wrist_y = self._coord_series(keypoints, idx=9, coord=1)
        right_wrist_x = self._coord_series(keypoints, idx=10, coord=0)
        right_wrist_y = self._coord_series(keypoints, idx=10, coord=1)

        out[:, 0] = self._derivative(left_wrist_x)
        out[:, 1] = self._derivative(left_wrist_y)
        out[:, 2] = self._derivative(right_wrist_x)
        out[:, 3] = self._derivative(right_wrist_y)

        left_dist = self._distance_series(keypoints, wrist_idx=9, shoulder_idx=5)
        right_dist = self._distance_series(keypoints, wrist_idx=10, shoulder_idx=6)
        out[:, 4] = left_dist
        out[:, 5] = right_dist

        left_speed = np.sqrt(out[:, 0] ** 2 + out[:, 1] ** 2)
        right_speed = np.sqrt(out[:, 2] ** 2 + out[:, 3] ** 2)
        out[:, 6] = self._derivative(left_speed)
        out[:, 7] = self._derivative(right_speed)

        return out

    def _coord_series(self, keypoints: np.ndarray, idx: int, coord: int) -> np.ndarray:
        series = np.full((keypoints.shape[0],), np.nan, dtype=np.float32)
        for frame_idx in range(keypoints.shape[0]):
            kp = keypoints[frame_idx, idx]
            if self._is_valid(kp):
                series[frame_idx] = kp[coord]
        return self._forward_fill(series)

    def _distance_series(self, keypoints: np.ndarray, wrist_idx: int, shoulder_idx: int) -> np.ndarray:
        series = np.full((keypoints.shape[0],), np.nan, dtype=np.float32)
        for frame_idx in range(keypoints.shape[0]):
            wrist = keypoints[frame_idx, wrist_idx]
            shoulder = keypoints[frame_idx, shoulder_idx]
            if not (self._is_valid(wrist) and self._is_valid(shoulder)):
                continue
            dx = float(wrist[0] - shoulder[0])
            dy = float(wrist[1] - shoulder[1])
            series[frame_idx] = float(np.sqrt(dx * dx + dy * dy))
        return self._forward_fill(series)

    def _is_valid(self, kp: np.ndarray) -> bool:
        x, y, conf = kp
        if conf < self.min_confidence:
            return False
        return bool(np.isfinite(x) and np.isfinite(y) and np.isfinite(conf))

    def _derivative(self, series: np.ndarray) -> np.ndarray:
        series = self._forward_fill(series)
        if len(series) == 0:
            return series
        if not np.isfinite(series).any():
            return series.copy()
        if len(series) == 1:
            return np.array([0.0], dtype=np.float32)
        return np.gradient(series.astype(np.float32), self.dt).astype(np.float32)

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
