"""PyTorch dataset for pose-angle temporal sequences."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.dataset.sequence_augmentation import augment_sequence, mirror_sequence
from src.dataset.sequence_loader import TemporalAngleSequenceLoader


def _optional_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    return float(text) if text else None


class StrokeTemporalDataset(Dataset):
    """Dataset returning ``(sequence, label)`` for a clip split."""

    def __init__(
        self,
        annotation_frame: pd.DataFrame,
        *,
        split_ids: Sequence[str] | None = None,
        label_to_idx: dict[str, int] | None = None,
        t_max: int = 32,
        loader: TemporalAngleSequenceLoader | None = None,
        sequence_config: dict[str, Any] | None = None,
        augmentation: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> None:
        if not isinstance(annotation_frame, pd.DataFrame):
            raise TypeError("annotation_frame must be a pandas DataFrame")
        if annotation_frame.empty:
            raise ValueError("annotation_frame cannot be empty")

        required_columns = {"clip_id", "stroke_type", "pose_path"}
        missing = sorted(required_columns - set(annotation_frame.columns))
        if missing:
            raise ValueError(f"annotation_frame missing required columns: {missing}")

        self.annotation_frame = annotation_frame.copy()
        self.split_ids = tuple(str(clip_id) for clip_id in (split_ids or []))
        if self.split_ids:
            mask = self.annotation_frame["clip_id"].astype(str).isin(self.split_ids)
            self.annotation_frame = self.annotation_frame.loc[mask].reset_index(drop=True)
        if self.annotation_frame.empty:
            raise ValueError("No annotation rows available for the requested split")

        labels = sorted({str(label) for label in self.annotation_frame["stroke_type"]})
        if label_to_idx is None:
            label_to_idx = {label: idx for idx, label in enumerate(labels)}
        self.label_to_idx = {str(key): int(value) for key, value in label_to_idx.items()}
        unknown_labels = sorted(set(labels) - set(self.label_to_idx))
        if unknown_labels:
            raise ValueError(f"Unknown labels in dataset mapping: {unknown_labels}")

        sequence_config = sequence_config or {}
        self.t_max = int(sequence_config.get("t_max", t_max))
        self.loader = loader or TemporalAngleSequenceLoader(
            t_max=self.t_max,
            min_confidence=float(sequence_config.get("min_confidence", 0.5)),
            target_fps=sequence_config.get("target_fps"),
            max_gap_ms=sequence_config.get("max_gap_ms"),
            forward_fill_missing=bool(sequence_config.get("forward_fill_missing", False)),
            include_validity_channel=bool(sequence_config.get("include_validity_channel", True)),
        )
        self.augmentation = None
        self.mirror = False
        if augmentation and augmentation.get("enabled"):
            self.augmentation = {key: value for key, value in augmentation.items() if key not in {"enabled", "mirror"}}
            self.mirror = bool(augmentation.get("mirror", False))
        self.rng = np.random.default_rng(seed)

    @property
    def clip_ids(self) -> list[str]:
        return [str(clip_id) for clip_id in self.annotation_frame["clip_id"].tolist()]

    def __len__(self) -> int:
        return len(self.annotation_frame) * (2 if self.mirror else 1)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        n_original = len(self.annotation_frame)
        mirrored = self.mirror and index >= n_original
        row = self.annotation_frame.iloc[index - n_original if mirrored else index]
        clip_id = str(row["clip_id"])
        label_name = str(row["stroke_type"])
        if label_name not in self.label_to_idx:
            raise ValueError(f"Unmapped label '{label_name}' for clip '{clip_id}'")

        pose_path = Path(str(row["pose_path"]))
        if not pose_path.exists():
            raise FileNotFoundError(f"Pose file for clip '{clip_id}' not found: {pose_path}")

        source_fps = _optional_float(row.get("source_fps"))
        sequence = self.loader.load_sequence(pose_path, source_fps=source_fps)
        if mirrored:
            sequence = mirror_sequence(sequence)
        if self.augmentation is not None:
            sequence = augment_sequence(sequence, self.rng, **self.augmentation)
        sequence_tensor = torch.from_numpy(np.asarray(sequence, dtype=np.float32))
        return sequence_tensor, int(self.label_to_idx[label_name])
