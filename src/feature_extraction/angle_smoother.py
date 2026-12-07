"""Temporal smoothing for per-frame angle features."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


class AngleSmoother:
    """Apply Savitzky-Golay smoothing on angle time series."""

    def __init__(self, window_length: int = 11, polyorder: int = 3) -> None:
        if window_length < 3:
            raise ValueError("window_length must be >= 3")
        if polyorder < 1:
            raise ValueError("polyorder must be >= 1")
        self.window_length = int(window_length)
        self.polyorder = int(polyorder)

    def smooth_angles(self, angles: np.ndarray) -> np.ndarray:
        """Smooth angle matrix of shape (n_frames, n_angles)."""
        angles = np.asarray(angles, dtype=np.float32)
        if angles.ndim != 2:
            raise ValueError("Expected angles with shape (n_frames, n_angles)")

        n_frames, _ = angles.shape
        if n_frames == 0:
            return angles.copy()

        smoothed = np.empty_like(angles)
        for col in range(angles.shape[1]):
            smoothed[:, col] = self._smooth_series(angles[:, col])
        return smoothed

    def _smooth_series(self, series: np.ndarray) -> np.ndarray:
        series = np.asarray(series, dtype=np.float32)
        valid = np.isfinite(series)
        if not valid.any():
            return series.copy()

        filled = series.copy()
        first_valid_idx = int(np.argmax(valid))
        filled[:first_valid_idx] = filled[first_valid_idx]
        for i in range(first_valid_idx + 1, len(filled)):
            if not np.isfinite(filled[i]):
                filled[i] = filled[i - 1]

        window = min(self.window_length, len(filled))
        if window % 2 == 0:
            window -= 1

        min_valid_window = self.polyorder + 2
        if min_valid_window % 2 == 0:
            min_valid_window += 1

        if window < min_valid_window:
            return filled

        return savgol_filter(
            filled,
            window_length=window,
            polyorder=self.polyorder,
            mode="nearest",
        ).astype(np.float32)
