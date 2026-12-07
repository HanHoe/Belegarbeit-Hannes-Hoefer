"""Temporal aggregation for per-frame angle features."""

from __future__ import annotations

import numpy as np
from scipy.stats import linregress


class TemporalAggregator:
    """Aggregate frame-wise features into one clip-level feature vector."""

    STAT_NAMES: tuple[str, ...] = ("mean", "std", "min", "max", "slope")

    def aggregate_angles(self, angles: np.ndarray) -> np.ndarray:
        """Aggregate angle matrix with shape (n_frames, n_angles) into (n_angles*5,)."""
        angles = np.asarray(angles, dtype=np.float32)
        if angles.ndim != 2:
            raise ValueError("Expected angles with shape (n_frames, n_angles)")

        n_frames, n_angles = angles.shape
        if n_angles == 0:
            return np.zeros((0,), dtype=np.float32)
        if n_frames == 0:
            return np.full((n_angles * len(self.STAT_NAMES),), np.nan, dtype=np.float32)

        features: list[float] = []
        for col in range(n_angles):
            series = angles[:, col]
            finite = series[np.isfinite(series)]
            if finite.size == 0:
                features.extend([np.nan, np.nan, np.nan, np.nan, np.nan])
                continue

            mean = float(np.mean(finite))
            std = float(np.std(finite))
            minimum = float(np.min(finite))
            maximum = float(np.max(finite))
            slope = self._compute_slope(series)

            features.extend([mean, std, minimum, maximum, slope])

        return np.asarray(features, dtype=np.float32)

    @staticmethod
    def _compute_slope(series: np.ndarray) -> float:
        valid_idx = np.where(np.isfinite(series))[0]
        if valid_idx.size < 2:
            return 0.0
        x = valid_idx.astype(np.float32)
        y = series[valid_idx].astype(np.float32)
        result = linregress(x, y)
        return float(result.slope)
