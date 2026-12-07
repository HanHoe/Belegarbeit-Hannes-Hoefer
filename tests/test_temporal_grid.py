from __future__ import annotations

import numpy as np
import pytest

from src.dataset.sequence_augmentation import augment_sequence
from src.dataset.temporal_grid import block_average_to_rate, interpolate_short_gaps


def test_interpolate_short_gaps_fills_only_short_interior_runs() -> None:
    values = np.array(
        [[np.nan], [1.0], [np.nan], [np.nan], [4.0], [np.nan], [np.nan], [np.nan], [8.0], [np.nan]],
        dtype=np.float32,
    )

    filled = interpolate_short_gaps(values, max_gap_frames=2)

    np.testing.assert_allclose(filled[:, 0], [np.nan, 1, 2, 3, 4, np.nan, np.nan, np.nan, 8, np.nan])


def test_block_average_requires_all_source_frames_valid() -> None:
    values = np.arange(8, dtype=np.float32).reshape(4, 2)
    valid = np.array([True, True, True, False])

    averaged, block_valid = block_average_to_rate(values, valid, source_fps=60.0, target_fps=30.0)

    np.testing.assert_array_equal(block_valid, [True, False])
    np.testing.assert_allclose(averaged[0], [1.0, 2.0])


def test_block_average_rejects_non_integer_ratio() -> None:
    with pytest.raises(ValueError):
        block_average_to_rate(np.zeros((6, 1), np.float32), np.ones(6, bool), source_fps=50.0, target_fps=30.0)


def test_augment_without_options_is_identity() -> None:
    sequence = np.zeros((10, 8), dtype=np.float32)
    sequence[:9, :5] = 3.0
    sequence[-1, :5] = 1.0

    np.testing.assert_array_equal(augment_sequence(sequence, np.random.default_rng(0)), sequence)


def test_augment_adds_noise_only_to_valid_frames() -> None:
    sequence = np.zeros((10, 8), dtype=np.float32)
    sequence[-1, :4] = 1.0

    out = augment_sequence(sequence, np.random.default_rng(1), angle_noise_deg=3.0)

    assert (out[:-1, 4:] == 0).all()
    assert (out[:-1, :4] != 0).any()


def test_augment_keeps_invalid_frames_zeroed_after_shift_and_dropout() -> None:
    rng = np.random.default_rng(0)
    sequence = np.zeros((10, 16), dtype=np.float32)
    sequence[:9, :10] = 5.0
    sequence[-1, :10] = 1.0

    for _ in range(20):
        out = augment_sequence(sequence, rng, shift_max_frames=2, dropout_prob=0.3, angle_noise_deg=2.0)
        assert np.all((out[:-1] == 0) | (out[-1] == 1))
        assert set(np.unique(out[-1])) <= {0.0, 1.0}


def test_mirror_sequence_swaps_left_right_channels_and_keeps_torso_and_mask() -> None:
    from src.dataset.sequence_augmentation import mirror_sequence

    sequence = np.arange(10 * 4, dtype=np.float32).reshape(10, 4)
    out = mirror_sequence(sequence)
    for left, right in ((0, 1), (2, 3), (4, 5), (6, 7)):
        np.testing.assert_array_equal(out[left], sequence[right])
        np.testing.assert_array_equal(out[right], sequence[left])
    np.testing.assert_array_equal(out[8:], sequence[8:])
    np.testing.assert_array_equal(mirror_sequence(out), sequence)


def test_stroke_dataset_mirror_appends_mirrored_copy(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import pandas as pd

    from src.dataset.sequence_augmentation import mirror_sequence
    from src.dataset.stroke_dataset import StrokeTemporalDataset

    pose = tmp_path / "pose.npy"
    pose.write_bytes(b"")
    frame = pd.DataFrame({"clip_id": ["c0", "c1"], "stroke_type": ["a", "b"], "pose_path": [str(pose), str(pose)]})
    sequences = {0: np.random.default_rng(0).normal(size=(10, 5)).astype(np.float32)}

    class _Loader:
        def load_sequence(self, path, source_fps=None):
            return sequences[0]

    plain = StrokeTemporalDataset(frame, loader=_Loader())
    mirrored = StrokeTemporalDataset(frame, loader=_Loader(), augmentation={"enabled": True, "mirror": True})
    assert len(plain) == 2
    assert len(mirrored) == 4
    np.testing.assert_array_equal(mirrored[0][0].numpy(), sequences[0])
    np.testing.assert_array_equal(mirrored[2][0].numpy(), mirror_sequence(sequences[0]))
    assert mirrored[2][1] == mirrored[0][1]
    assert mirrored[3][1] == mirrored[1][1]
