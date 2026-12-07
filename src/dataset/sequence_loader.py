"""Pose-to-angle sequence loader for the Temporal Convolutional Network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.dataset.temporal_grid import block_average_to_rate, interpolate_short_gaps
from src.feature_extraction.angle_calculator import AngleFeatureExtractor


class TemporalAngleSequenceLoader:
    """Convert a pose clip into a fixed-length masked angle sequence.

    Output shape is ``(9 angles + 1 validity, T_max)``; the last row is 1 for
    valid frames and 0 for padding or unfilled gaps.
    """

    def __init__(
        self,
        t_max: int = 32,
        min_confidence: float = 0.5,
        target_fps: float | None = None,
        max_gap_ms: float | None = None,
        forward_fill_missing: bool = False,
        include_validity_channel: bool = True,
    ) -> None:
        self.include_validity_channel = bool(include_validity_channel)
        self.t_max = int(t_max)
        if self.t_max <= 0:
            raise ValueError("t_max must be positive")
        self.target_fps = None if target_fps is None else float(target_fps)
        self.max_gap_ms = None if max_gap_ms is None else float(max_gap_ms)
        self.forward_fill_missing = bool(forward_fill_missing)
        if self.forward_fill_missing and self.max_gap_ms is not None:
            raise ValueError("forward_fill_missing and max_gap_ms are mutually exclusive")
        self.extractor = AngleFeatureExtractor(min_confidence=min_confidence)

    @property
    def output_channels(self) -> int:
        return len(self.extractor.feature_names) + int(self.include_validity_channel)

    def load_sequence(self, pose_path: str | Path, source_fps: float | None = None) -> np.ndarray:
        """Load a pose array and convert it to a masked, fixed-length angle sequence."""
        path = Path(pose_path)
        if not path.exists():
            raise FileNotFoundError(f"Pose file not found: {path}")

        keypoints = np.load(path)
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
            raise ValueError(
                "Expected pose array with shape (T, 17, 3); "
                f"received shape {keypoints.shape} for {path}"
            )
        return self.load_sequence_from_array(keypoints, source_fps=source_fps)

    def load_from_array(self, keypoints: Any, source_fps: float | None = None) -> np.ndarray:
        """Build a sequence directly from a pose ndarray."""
        array = np.asarray(keypoints, dtype=np.float32)
        if array.ndim != 3 or array.shape[1:] != (17, 3):
            raise ValueError(
                "Expected keypoints with shape (T, 17, 3); "
                f"received shape {array.shape}"
            )
        return self.load_sequence_from_array(array, source_fps=source_fps)

    def load_sequence_from_array(self, keypoints: np.ndarray, source_fps: float | None = None) -> np.ndarray:
        """Work with an in-memory pose array, matching the file-based loader."""
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if self.forward_fill_missing or (self.max_gap_ms is None and self.target_fps is None):
            angles = self.extractor.extract_angles_from_sequence(keypoints)
            valid = np.ones(angles.shape[0], dtype=bool)
            if self.target_fps is not None:
                if source_fps is None:
                    raise ValueError("source_fps is required when target_fps is set")
                angles, valid = block_average_to_rate(angles, valid, source_fps, self.target_fps)
        else:
            if source_fps is None:
                raise ValueError("source_fps is required when max_gap_ms or target_fps is set")
            angles = self.extractor.extract_angles_with_validity(keypoints)
            if self.max_gap_ms is not None:
                max_gap_frames = int(round(self.max_gap_ms * 1e-3 * float(source_fps)))
                angles = interpolate_short_gaps(angles, max_gap_frames)
            valid = np.isfinite(angles).all(axis=1)
            if self.target_fps is not None:
                angles, valid = block_average_to_rate(angles, valid, source_fps, self.target_fps)

        angles = np.where(valid[:, None], angles, 0.0).astype(np.float32)
        n_frames = min(angles.shape[0], self.t_max)
        sequence = np.zeros((self.output_channels, self.t_max), dtype=np.float32)
        n_angles = len(self.extractor.feature_names)
        sequence[:n_angles, :n_frames] = angles[:n_frames].T
        if self.include_validity_channel:
            sequence[-1, :n_frames] = valid[:n_frames]
        return np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
