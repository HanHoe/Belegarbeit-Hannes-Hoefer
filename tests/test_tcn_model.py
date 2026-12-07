from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.dataset.sequence_loader import TemporalAngleSequenceLoader
from src.dataset.stroke_dataset import StrokeTemporalDataset
from src.models.tcn import StrokeClassifierTCN


@pytest.fixture
def pose_clip_path(tmp_path: Path) -> Path:
    pose_path = tmp_path / "demo_clip.npy"
    arr = np.zeros((18, 17, 3), dtype=np.float32)
    arr[:, :, 2] = 1.0

    for frame in range(arr.shape[0]):
        arr[frame, 5] = [0.0, 0.0, 1.0]
        arr[frame, 7] = [1.0, 0.0, 1.0]
        arr[frame, 9] = [1.0, 1.0, 1.0]
        arr[frame, 6] = [2.0, 0.0, 1.0]
        arr[frame, 8] = [3.0, 0.0, 1.0]
        arr[frame, 10] = [3.0, 1.0, 1.0]
        arr[frame, 11] = [0.5, 1.5, 1.0]
        arr[frame, 12] = [1.5, 1.5, 1.0]
        arr[frame, 13] = [0.5, 2.5, 1.0]
        arr[frame, 14] = [1.5, 2.5, 1.0]
        arr[frame, 15] = [0.5, 3.5, 1.0]
        arr[frame, 16] = [1.5, 3.5, 1.0]
        arr[frame, 1] = [0.0, -1.0, 1.0]
        arr[frame, 2] = [2.0, -1.0, 1.0]

    np.save(pose_path, arr)
    return pose_path


def test_sequence_loader_returns_fixed_shape_with_validity_row(pose_clip_path: Path) -> None:
    loader = TemporalAngleSequenceLoader(t_max=32)
    sequence = loader.load_sequence(pose_clip_path)

    assert sequence.shape == (10, 32)
    assert np.isfinite(sequence).all()
    assert sequence.dtype == np.float32
    assert (sequence[-1, :18] == 1).all()
    assert (sequence[-1, 18:] == 0).all()
    assert (sequence[:-1, 18:] == 0).all()


def test_loader_resamples_60_fps_clip_to_30_hz(pose_clip_path: Path) -> None:
    loader = TemporalAngleSequenceLoader(t_max=32, target_fps=30.0)
    sequence = loader.load_sequence(pose_clip_path, source_fps=60.0)

    assert (sequence[-1, :9] == 1).all()
    assert (sequence[-1, 9:] == 0).all()


def test_loader_forward_fills_missing_angles_before_resampling(pose_clip_path: Path) -> None:
    keypoints = np.load(pose_clip_path)
    keypoints[4, 9, 2] = 0.0
    loader = TemporalAngleSequenceLoader(
        t_max=32,
        target_fps=30.0,
        forward_fill_missing=True,
    )

    sequence = loader.load_sequence_from_array(keypoints, source_fps=60.0)

    assert (sequence[-1, :9] == 1).all()
    assert np.isfinite(sequence[:, :9]).all()


def test_loader_rejects_forward_fill_with_gap_interpolation() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        TemporalAngleSequenceLoader(forward_fill_missing=True, max_gap_ms=100.0)


def test_loader_fills_short_gaps_and_masks_long_gaps(pose_clip_path: Path) -> None:
    loader = TemporalAngleSequenceLoader(t_max=32, max_gap_ms=100.0)

    short_gap = np.load(pose_clip_path)
    short_gap[3:9, 9] = np.nan
    assert (loader.load_sequence_from_array(short_gap, source_fps=60.0)[-1, :18] == 1).all()

    long_gap = np.load(pose_clip_path)
    long_gap[3:12, 9] = np.nan
    sequence = loader.load_sequence_from_array(long_gap, source_fps=60.0)
    assert (sequence[-1, :3] == 1).all()
    assert (sequence[-1, 3:12] == 0).all()


def test_stroke_dataset_returns_sequence_and_label(tmp_path: Path, pose_clip_path: Path) -> None:
    clip_df = pd.DataFrame(
        [
            {
                "clip_id": "demo_clip",
                "stroke_type": "vh_counter",
                "pose_path": str(pose_clip_path),
            },
            {
                "clip_id": "demo_clip_2",
                "stroke_type": "bh_konter",
                "pose_path": str(pose_clip_path),
            },
        ]
    )

    dataset = StrokeTemporalDataset(
        clip_df,
        split_ids=["demo_clip", "demo_clip_2"],
        label_to_idx={"vh_counter": 0, "bh_konter": 1},
    )

    sequence, label = dataset[0]
    assert sequence.shape == (10, 32)
    assert isinstance(label, int)
    assert label in {0, 1}


def test_tcn_accepts_batch_and_produces_logits() -> None:
    model = StrokeClassifierTCN(n_classes=3, channels=8, num_blocks=3, dropout=0.1)
    batch = torch.randn(4, 10, 32)
    batch[:, -1] = 1.0

    logits = model(batch)

    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 1]))
    loss.backward()
    assert any(param.grad is not None for param in model.parameters())


def test_tcn_ignores_values_at_padded_frames() -> None:
    torch.manual_seed(0)
    model = StrokeClassifierTCN(n_classes=3, channels=8, num_blocks=3, dropout=0.0).eval()
    batch = torch.randn(2, 10, 32)
    batch[:, -1, :20] = 1.0
    batch[:, -1, 20:] = 0.0
    perturbed = batch.clone()
    perturbed[:, :-1, 20:] = torch.randn(2, 9, 12)

    with torch.no_grad():
        assert torch.allclose(model(batch), model(perturbed), atol=1e-6)


def test_tcn_padding_does_not_affect_training_batch_statistics() -> None:
    torch.manual_seed(0)
    model = StrokeClassifierTCN(n_classes=3, channels=8, num_blocks=3, dropout=0.0).train()
    batch = torch.randn(4, 10, 32)
    batch[:, -1, :20] = 1.0
    batch[:, -1, 20:] = 0.0
    perturbed = batch.clone()
    perturbed[:, :-1, 20:] = torch.randn(4, 9, 12)

    assert torch.allclose(model(batch), model(perturbed), atol=1e-6)
