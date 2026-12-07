"""Train-only augmentation for masked TCN sequences: angle channels first, validity mask last."""

from __future__ import annotations

import numpy as np

# Left/right channel pairs in AngleFeatureExtractor order; torso tilt (8) and the mask stay in place.
MIRROR_CHANNEL_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5), (6, 7))


def mirror_sequence(sequence: np.ndarray) -> np.ndarray:
    """Return a copy of a ``(channels, T)`` sequence with anatomical left/right angle channels swapped."""
    out = np.array(sequence, dtype=np.float32, copy=True)
    if out.ndim != 2 or out.shape[0] < 9:
        raise ValueError(f"expected a (>=9, T) angle sequence, received shape {out.shape}")
    for left, right in MIRROR_CHANNEL_PAIRS:
        out[[left, right]] = out[[right, left]]
    return out


def augment_sequence(
    sequence: np.ndarray,
    rng: np.random.Generator,
    *,
    shift_max_frames: int = 0,
    dropout_prob: float = 0.0,
    dropout_max_frames: int = 3,
    angle_noise_deg: float = 0.0,
) -> np.ndarray:
    """Return an augmented copy of a ``(angles + 1, T)`` sequence; invalid frames stay masked."""
    out = np.array(sequence, dtype=np.float32, copy=True)
    n_frames = out.shape[1]

    if shift_max_frames > 0:
        shift = int(rng.integers(-shift_max_frames, shift_max_frames + 1))
        if shift != 0:
            shifted = np.zeros_like(out)
            if shift > 0:
                shifted[:, shift:] = out[:, :-shift]
            else:
                shifted[:, :shift] = out[:, -shift:]
            out = shifted

    if dropout_prob > 0.0:
        for start in np.flatnonzero(rng.random(n_frames) < dropout_prob):
            stop = min(n_frames, int(start) + int(rng.integers(1, dropout_max_frames + 1)))
            out[:, start:stop] = 0.0

    if angle_noise_deg > 0.0:
        mask = out[-1]
        noise = rng.normal(0.0, angle_noise_deg, size=(out.shape[0] - 1, n_frames)).astype(np.float32)
        out[:-1] += noise * mask
    return out
