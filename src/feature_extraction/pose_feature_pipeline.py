"""End-to-end pipeline for extracting clip-level angle features."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_extraction.angle_calculator import AngleFeatureExtractor
from src.feature_extraction.angle_smoother import AngleSmoother
from src.feature_extraction.temporal_aggregator import TemporalAggregator
from src.feature_extraction.trajectory_analyzer import TrajectoryFeatureExtractor
from src.feature_extraction.velocity_calculator import VelocityFeatureExtractor


log = logging.getLogger(__name__)


class PoseFeaturePipeline:
    """Generate fixed-size angle feature vectors from pose .npy clips."""

    def __init__(
        self,
        min_confidence: float = 0.5,
        smooth: bool = True,
        smoothing_window: int = 11,
        smoothing_polyorder: int = 3,
    ) -> None:
        self.angle_extractor = AngleFeatureExtractor(min_confidence=min_confidence)
        self.smooth = bool(smooth)
        self.smoother = AngleSmoother(
            window_length=smoothing_window,
            polyorder=smoothing_polyorder,
        )
        self.aggregator = TemporalAggregator()
        self.trajectory_extractor = TrajectoryFeatureExtractor(min_confidence=min_confidence)
        self.velocity_extractor = VelocityFeatureExtractor(min_confidence=min_confidence)

    @property
    def feature_names(self) -> list[str]:
        names: list[str] = []
        for angle_name in self.angle_extractor.feature_names:
            for stat_name in self.aggregator.STAT_NAMES:
                names.append(f"{angle_name}_{stat_name}")
        return names

    @property
    def velocity_feature_names(self) -> list[str]:
        names: list[str] = []
        for velocity_name in self.velocity_extractor.feature_names(self.angle_extractor.feature_names):
            for stat_name in self.aggregator.STAT_NAMES:
                names.append(f"{velocity_name}_{stat_name}")
        return names

    @property
    def combined_feature_names(self) -> list[str]:
        return self.feature_names + self.velocity_feature_names

    @property
    def trajectory_feature_names(self) -> list[str]:
        names: list[str] = []
        for trajectory_name in self.trajectory_extractor.feature_names():
            for stat_name in self.aggregator.STAT_NAMES:
                names.append(f"{trajectory_name}_{stat_name}")
        return names

    @property
    def full_feature_names(self) -> list[str]:
        return self.feature_names + self.velocity_feature_names + self.trajectory_feature_names

    def extract_features_from_clip(
        self,
        keypoints_npy_path: Path,
        include_velocity: bool = False,
        include_trajectory: bool = False,
    ) -> np.ndarray:
        keypoints = np.load(keypoints_npy_path)
        angles = self.angle_extractor.extract_angles_from_sequence(keypoints)
        if self.smooth:
            angles = self.smoother.smooth_angles(angles)
        angle_features = self.aggregator.aggregate_angles(angles)

        chunks = [angle_features]

        if include_velocity:
            velocities = self.velocity_extractor.extract_velocities(angles=angles, keypoints=keypoints)
            velocity_features = self.aggregator.aggregate_angles(velocities)
            chunks.append(velocity_features)

        if include_trajectory:
            trajectories = self.trajectory_extractor.extract_trajectories(keypoints=keypoints)
            trajectory_features = self.aggregator.aggregate_angles(trajectories)
            chunks.append(trajectory_features)

        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks, axis=0)

    def extract_features_for_dataset(
        self,
        poses_dir: Path,
        output_path: Path | None = None,
        include_velocity: bool = False,
        include_trajectory: bool = False,
        on_error: str = "nan",
        include_status: bool = False,
    ) -> pd.DataFrame:
        """Extract features and expose failures instead of hiding them.

        ``on_error='nan'`` preserves the historical stable-width fallback.
        With ``include_status=True`` callers also receive the failure status
        and exception text. ``on_error='raise'`` is intended for strict runs.
        """
        if on_error not in {"nan", "raise"}:
            raise ValueError("on_error must be 'nan' or 'raise'")
        poses_dir = Path(poses_dir)
        rows: list[np.ndarray] = []
        clip_ids: list[str] = []
        statuses: list[str] = []
        errors: list[str] = []
        if include_velocity and include_trajectory:
            target_feature_names = self.full_feature_names
        elif include_velocity:
            target_feature_names = self.combined_feature_names
        elif include_trajectory:
            target_feature_names = self.feature_names + self.trajectory_feature_names
        else:
            target_feature_names = self.feature_names

        for npy_path in sorted(poses_dir.glob("*.npy")):
            try:
                features = self.extract_features_from_clip(
                    npy_path,
                    include_velocity=include_velocity,
                    include_trajectory=include_trajectory,
                )
                status = "ok"
                error = ""
            except Exception as exc:
                if on_error == "raise":
                    raise
                features = np.full((len(target_feature_names),), np.nan, dtype=np.float32)
                status = "failed"
                error = f"{type(exc).__name__}: {exc}"
                log.warning("Feature extraction failed for %s: %s", npy_path.name, error)
            rows.append(features)
            clip_ids.append(npy_path.stem)
            statuses.append(status)
            errors.append(error)

        if rows:
            matrix = np.vstack(rows)
        else:
            matrix = np.zeros((0, len(target_feature_names)), dtype=np.float32)

        df = pd.DataFrame(matrix, columns=target_feature_names)
        df.insert(0, "clip_id", clip_ids)
        if include_status:
            df["feature_status"] = statuses
            df["feature_error"] = errors

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_path.suffix.lower() == ".csv":
                df.to_csv(output_path, index=False)
            else:
                np.save(output_path, matrix)

        return df
