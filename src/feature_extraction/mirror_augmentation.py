"""Mirror augmentation utilities for the canonical 45-angle feature matrix."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline
from src.feature_extraction.temporal_aggregator import TemporalAggregator

_EXPECTED_ANGLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("left_elbow", "right_elbow"),
    ("left_knee", "right_knee"),
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
)


def _canonical_feature_names() -> list[str]:
    return list(PoseFeaturePipeline().feature_names)


def _canonical_stats() -> tuple[str, ...]:
    return tuple(TemporalAggregator.STAT_NAMES)


def _validate_feature_schema(feature_names: Sequence[str]) -> list[str]:
    names = [str(name) for name in feature_names]
    expected = _canonical_feature_names()
    if len(names) != len(expected):
        raise ValueError(
            "mirror augmentation requires the canonical 45-feature schema; "
            f"received {len(names)} columns, expected {len(expected)}"
        )
    if names != expected:
        raise ValueError(
            "feature schema mismatch: expected canonical 45 angle features "
            f"{expected}, received {names}"
        )
    return names


def _swap_paired_blocks(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32).copy()
    if out.ndim == 1:
        if out.shape[0] != 45:
            raise ValueError(f"expected 45-feature vector, received shape {out.shape}")
        out = out.reshape(1, -1)
        swapped = _swap_paired_blocks(out)
        return swapped[0]

    if out.ndim != 2 or out.shape[1] != 45:
        raise ValueError(f"expected a 2D array with 45 features, received shape {out.shape}")

    feature_names = _canonical_feature_names()
    index_by_name = {name: idx for idx, name in enumerate(feature_names)}
    for left_name, right_name in _EXPECTED_ANGLE_PAIRS:
        for stat in _canonical_stats():
            left_idx = index_by_name[f"{left_name}_{stat}"]
            right_idx = index_by_name[f"{right_name}_{stat}"]
            left_values = out[:, left_idx].copy()
            out[:, left_idx] = out[:, right_idx]
            out[:, right_idx] = left_values
    return out


def mirror_feature_matrix(matrix: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Return a mirror copy of a canonical 45-feature matrix.

    The transformation swaps anatomical left/right blocks while leaving the
    torso tilt feature unchanged. It never mutates the input object.
    """
    if isinstance(matrix, pd.DataFrame):
        _validate_feature_schema(matrix.columns)
        out = matrix.copy(deep=True)
        values = out.to_numpy(copy=True, dtype=np.float32)
        swapped = _swap_paired_blocks(values)
        out = pd.DataFrame(swapped, columns=out.columns, index=out.index)
        return out

    array = np.asarray(matrix)
    if array.ndim == 1:
        return _swap_paired_blocks(array)
    if array.ndim == 2:
        return _swap_paired_blocks(array)
    raise ValueError(f"expected a 1D or 2D feature matrix, received shape {array.shape}")


def apply_train_only_mirror_augmentation(
    X: pd.DataFrame | np.ndarray,
    y: Sequence[str] | np.ndarray,
    *,
    return_provenance: bool = False,
) -> tuple[pd.DataFrame | np.ndarray, np.ndarray] | tuple[pd.DataFrame | np.ndarray, np.ndarray, np.ndarray]:
    """Append a mirror copy of the training examples while keeping originals.

    The returned provenance array marks the original rows as ``original`` and the
    mirrored rows as ``mirrored``. This keeps augmentation train-only and does
    not mutate the source partitions.
    """
    is_dataframe = isinstance(X, pd.DataFrame)
    if is_dataframe:
        frame = X.copy(deep=True)
        output_X = frame.copy(deep=True)
        values = frame.to_numpy(copy=True, dtype=np.float32)
    else:
        values = np.asarray(X, dtype=np.float32)
        output_X = None

    labels = np.asarray(y, dtype=object)
    if values.ndim == 1:
        values = values.reshape(1, -1)
        labels = labels.reshape(1)
    if labels.ndim != 1 or len(labels) != values.shape[0]:
        raise ValueError("X and y must align row-wise for augmentation")

    mirrored_values = mirror_feature_matrix(values)
    augmented_values = np.vstack([values, mirrored_values])
    augmented_y = np.concatenate([labels, labels])
    provenance = np.array(["original"] * len(labels) + ["mirrored"] * len(labels), dtype=object)

    if is_dataframe:
        augmented_frame = pd.concat(
            [frame.reset_index(drop=True), pd.DataFrame(mirrored_values, columns=frame.columns).reset_index(drop=True)],
            ignore_index=True,
        )
        if return_provenance:
            return augmented_frame, augmented_y, provenance
        return augmented_frame, augmented_y

    if return_provenance:
        return augmented_values, augmented_y, provenance
    return augmented_values, augmented_y
