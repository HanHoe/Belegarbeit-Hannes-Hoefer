"""Angle feature extraction from COCO-17 pose sequences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AngleDefinition:
    """Defines one 3-point angle by keypoint indices."""

    name: str
    p1_idx: int
    vertex_idx: int
    p2_idx: int


class AngleFeatureExtractor:
    """Extract 9 stable joint-angle features per frame from COCO-17 keypoints."""

    ANGLE_DEFINITIONS: tuple[AngleDefinition, ...] = (
        AngleDefinition("left_elbow", 5, 7, 9),
        AngleDefinition("right_elbow", 6, 8, 10),
        AngleDefinition("left_knee", 11, 13, 15),
        AngleDefinition("right_knee", 12, 14, 16),
        AngleDefinition("left_shoulder", 1, 5, 7),
        AngleDefinition("right_shoulder", 2, 6, 8),
        AngleDefinition("left_hip", 5, 11, 13),
        AngleDefinition("right_hip", 6, 12, 14),
    )

    TORSO_NAME = "torso_tilt"

    def __init__(self, min_confidence: float = 0.5) -> None:
        self.min_confidence = float(min_confidence)

    @property
    def feature_names(self) -> list[str]:
        names = [definition.name for definition in self.ANGLE_DEFINITIONS]
        names.append(self.TORSO_NAME)
        return names

    def extract_angles_from_sequence(self, keypoints: np.ndarray) -> np.ndarray:
        """Return per-frame angles with robust forward-fill for missing keypoints.

        Args:
            keypoints: Pose array with shape (n_frames, 17, 3).

        Returns:
            Array with shape (n_frames, 9), ordered by ``feature_names``.
        """
        return self._forward_fill_columns(self.extract_angles_with_validity(keypoints))

    def extract_angles_with_validity(self, keypoints: np.ndarray) -> np.ndarray:
        """Return per-frame angles with NaN wherever a keypoint is missing (no fill).

        Args:
            keypoints: Pose array with shape (n_frames, 17, 3).

        Returns:
            Array with shape (n_frames, 9), ordered by ``feature_names``.
        """
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
            raise ValueError("Expected keypoints with shape (n_frames, 17, 3)")

        n_frames = keypoints.shape[0]
        n_angles = len(self.feature_names)
        angles = np.full((n_frames, n_angles), np.nan, dtype=np.float32)

        for frame_idx in range(n_frames):
            frame = keypoints[frame_idx]
            for angle_idx, definition in enumerate(self.ANGLE_DEFINITIONS):
                angles[frame_idx, angle_idx] = self._angle_for_definition(frame, definition)
            angles[frame_idx, -1] = self._torso_tilt(frame)

        return angles

    def _angle_for_definition(self, frame: np.ndarray, definition: AngleDefinition) -> float:
        if not (
            self._is_valid_keypoint(frame, definition.p1_idx)
            and self._is_valid_keypoint(frame, definition.vertex_idx)
            and self._is_valid_keypoint(frame, definition.p2_idx)
        ):
            return float("nan")

        p1 = frame[definition.p1_idx, :2]
        vertex = frame[definition.vertex_idx, :2]
        p2 = frame[definition.p2_idx, :2]
        return self._calculate_angle(p1, vertex, p2)

    def _is_valid_keypoint(self, frame: np.ndarray, idx: int) -> bool:
        if idx < 0 or idx >= frame.shape[0]:
            return False
        x, y, confidence = frame[idx]
        if confidence < self.min_confidence:
            return False
        return bool(np.isfinite(x) and np.isfinite(y) and np.isfinite(confidence))

    def _torso_tilt(self, frame: np.ndarray) -> float:
        # Torso tilt from vector hip-center -> shoulder-center against vertical-up.
        required = (5, 6, 11, 12)
        if not all(self._is_valid_keypoint(frame, idx) for idx in required):
            return float("nan")

        left_shoulder = frame[5, :2]
        right_shoulder = frame[6, :2]
        left_hip = frame[11, :2]
        right_hip = frame[12, :2]

        shoulder_center = (left_shoulder + right_shoulder) / 2.0
        hip_center = (left_hip + right_hip) / 2.0
        torso_vector = shoulder_center - hip_center

        norm = np.linalg.norm(torso_vector)
        if norm < 1e-6:
            return float("nan")

        vertical_up = np.array([0.0, -1.0], dtype=np.float32)
        cosine = float(np.dot(torso_vector, vertical_up) / (norm * np.linalg.norm(vertical_up)))
        cosine = float(np.clip(cosine, -1.0, 1.0))
        return float(np.degrees(np.arccos(cosine)))

    @staticmethod
    def _calculate_angle(p1: np.ndarray, vertex: np.ndarray, p2: np.ndarray) -> float:
        """Calculate angle in degrees for p1-vertex-p2."""
        p1 = np.asarray(p1, dtype=np.float32)
        vertex = np.asarray(vertex, dtype=np.float32)
        p2 = np.asarray(p2, dtype=np.float32)

        v1 = p1 - vertex
        v2 = p2 - vertex

        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        if norm_v1 < 1e-6 or norm_v2 < 1e-6:
            return float("nan")

        cosine = float(np.dot(v1, v2) / (norm_v1 * norm_v2))
        cosine = float(np.clip(cosine, -1.0, 1.0))
        return float(np.degrees(np.arccos(cosine)))

    @staticmethod
    def _forward_fill_columns(values: np.ndarray) -> np.ndarray:
        """Forward-fill NaNs per column and head-fill with first valid value."""
        out = np.asarray(values, dtype=np.float32).copy()
        if out.size == 0:
            return out

        for col in range(out.shape[1]):
            series = out[:, col]
            valid_mask = np.isfinite(series)
            if not valid_mask.any():
                continue

            first_valid_idx = int(np.argmax(valid_mask))
            series[:first_valid_idx] = series[first_valid_idx]

            for idx in range(first_valid_idx + 1, len(series)):
                if not np.isfinite(series[idx]):
                    series[idx] = series[idx - 1]

            out[:, col] = series

        return out
