"""Unit tests for smoothing and temporal aggregation."""

from __future__ import annotations

import numpy as np

from src.feature_extraction.angle_smoother import AngleSmoother
from src.feature_extraction.temporal_aggregator import TemporalAggregator


def test_savgol_smoothing_keeps_shape() -> None:
    rng = np.random.default_rng(42)
    base = np.linspace(30.0, 90.0, 25, dtype=np.float32)
    noise = rng.normal(0.0, 2.5, size=(25, 9)).astype(np.float32)
    angles = np.tile(base.reshape(-1, 1), (1, 9)) + noise

    smoother = AngleSmoother(window_length=11, polyorder=3)
    smoothed = smoother.smooth_angles(angles)

    assert smoothed.shape == angles.shape
    assert np.isfinite(smoothed).all()


def test_smoothing_short_sequence_fallback() -> None:
    angles = np.array([[10.0] * 9, [20.0] * 9, [30.0] * 9], dtype=np.float32)
    smoother = AngleSmoother(window_length=11, polyorder=3)

    smoothed = smoother.smooth_angles(angles)

    # For very short series, fallback returns filled/original values.
    assert smoothed.shape == angles.shape
    assert np.allclose(smoothed, angles)


def test_aggregation_output_shape_and_stats() -> None:
    angles = np.stack(
        [np.linspace(0.0, 9.0, 10, dtype=np.float32) for _ in range(9)],
        axis=1,
    )
    agg = TemporalAggregator()

    features = agg.aggregate_angles(angles)

    assert features.shape == (45,)
    # First angle stats (mean, std, min, max, slope)
    assert np.isclose(features[0], np.mean(angles[:, 0]), atol=1e-5)
    assert np.isclose(features[1], np.std(angles[:, 0]), atol=1e-5)
    assert np.isclose(features[2], np.min(angles[:, 0]), atol=1e-5)
    assert np.isclose(features[3], np.max(angles[:, 0]), atol=1e-5)
    assert np.isclose(features[4], 1.0, atol=1e-5)


def test_constant_angles_have_zero_std_and_slope() -> None:
    angles = np.full((8, 9), 45.0, dtype=np.float32)
    agg = TemporalAggregator()

    features = agg.aggregate_angles(angles)

    for i in range(0, 45, 5):
        assert np.isclose(features[i + 1], 0.0, atol=1e-6)
        assert np.isclose(features[i + 4], 0.0, atol=1e-6)


def test_single_frame_slope_is_zero() -> None:
    angles = np.full((1, 9), 12.0, dtype=np.float32)
    agg = TemporalAggregator()

    features = agg.aggregate_angles(angles)

    for i in range(0, 45, 5):
        assert np.isclose(features[i + 4], 0.0, atol=1e-6)
