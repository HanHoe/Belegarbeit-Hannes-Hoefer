"""Gap filling and integer-factor block averaging for per-frame angle sequences."""

from __future__ import annotations

import numpy as np


def interpolate_short_gaps(values: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Linearly fill interior NaN runs of at most ``max_gap_frames`` per column.

    Longer runs and runs touching the clip edges stay NaN.
    """
    out = np.array(values, dtype=np.float32, copy=True)
    n_frames = out.shape[0]
    for column in range(out.shape[1]):
        series = out[:, column]
        idx = 0
        while idx < n_frames:
            if np.isfinite(series[idx]):
                idx += 1
                continue
            end = idx
            while end < n_frames and not np.isfinite(series[end]):
                end += 1
            gap = end - idx
            if idx > 0 and end < n_frames and gap <= max_gap_frames:
                left, right = series[idx - 1], series[end]
                fractions = np.arange(1, gap + 1, dtype=np.float32) / (gap + 1)
                series[idx:end] = left + (right - left) * fractions
            idx = end
    return out


def block_average_to_rate(
    values: np.ndarray,
    valid: np.ndarray,
    source_fps: float,
    target_fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample by an integer factor, averaging each block of source frames.

    A block is valid only if all of its source frames are valid. The trailing
    partial block is dropped.
    """
    ratio = float(source_fps) / float(target_fps)
    factor = int(round(ratio))
    if factor < 1 or not np.isclose(ratio, factor):
        raise ValueError(f"source_fps {source_fps} must be an integer multiple of target_fps {target_fps}")
    n_blocks = values.shape[0] // factor
    usable = n_blocks * factor
    blocks = values[:usable].reshape(n_blocks, factor, values.shape[1])
    block_valid = valid[:usable].reshape(n_blocks, factor)
    averaged = np.where(block_valid[..., None], blocks, 0.0).sum(axis=1) / factor
    return averaged.astype(np.float32), block_valid.all(axis=1)
