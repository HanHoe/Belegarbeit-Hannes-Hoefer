"""Stratified train/val/test split for the annotations dataset.

Produces reproducible splits keyed by clip_id.  The result is saved to
``data/metadata/splits.json`` so all downstream steps use the same partition.

Usage:
    python src/dataset/data_splitter.py
    python src/dataset/data_splitter.py --config config.yaml
    python src/dataset/data_splitter.py --output data/metadata/splits.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

try:  # Package import when used as ``src.dataset.data_splitter``.
    from .annotation_loader import (
        ACTIVE_LABELS,
        ANNOTATION_COLUMNS,
        AnnotationLoader,
        _validate_annotation_frame,
        _validate_video_paths,
        load_feature_dataset,
        validate_feature_matrix,
    )
except ImportError:  # Direct script execution: ``python data_splitter.py``.
    from annotation_loader import (  # type: ignore[no-redef]
        ACTIVE_LABELS,
        ANNOTATION_COLUMNS,
        AnnotationLoader,
        _validate_annotation_frame,
        _validate_video_paths,
        load_feature_dataset,
        validate_feature_matrix,
    )

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANNOTATIONS_PATH = Path("data/metadata/annotations.csv")
DEFAULT_OUTPUT_PATH = Path("data/metadata/splits.json")
SPLIT_NAMES = ("train", "val", "test")
_SOURCE_CLIP_NUMBER = re.compile(r"_schlag_(\d+)(?:_p\d+)?$", re.IGNORECASE)


def _blocked_source_location(video_path: str) -> tuple[str, int]:
    normalized_path = str(video_path).strip().replace("\\", "/")
    path = PurePosixPath(normalized_path)
    match = _SOURCE_CLIP_NUMBER.search(path.stem)
    if match is None:
        raise ValueError(
            f"blocked split requires a '_schlag_NNN' video filename: {video_path}"
        )
    return path.parent.as_posix().casefold(), int(match.group(1))


def blocked_split(
    df: pd.DataFrame,
    seed: int,
    gap: int = 0,
) -> dict[str, list[str]]:
    """Create deterministic, per-source-folder blocked splits.

    Requested boundary gaps are reduced only as needed to keep each partition
    nonempty and to preserve the minimum source clip-number distance.
    """
    _validate_split_input(df)
    if type(seed) is not int or seed not in range(5):
        raise ValueError("seed must be an integer from 0 through 4")
    if type(gap) is not int or gap < 0:
        raise ValueError("gap must be a non-negative integer")
    if "video_path" not in df.columns:
        raise ValueError("blocked split requires a 'video_path' column")
    if df["video_path"].isna().any() or (df["video_path"].astype(str).str.strip() == "").any():
        raise ValueError("blocked split requires a non-empty video_path for every clip")

    folders: dict[str, list[tuple[int, str, str]]] = {}
    for row in df.itertuples(index=False):
        folder, clip_number = _blocked_source_location(str(row.video_path))
        folders.setdefault(folder, []).append(
            (clip_number, str(row.clip_id), str(row.stroke_type))
        )

    result = {name: [] for name in SPLIT_NAMES}
    for folder, records in sorted(folders.items()):
        labels = {record[2] for record in records}
        if len(labels) != 1:
            raise ValueError(
                f"blocked split folder must contain one stroke_type: {folder}"
            )
        records.sort(key=lambda record: (record[0], record[1]))
        count = len(records)
        train_count = round(count * 0.70)
        val_count = round(count * 0.15)
        test_count = count - train_count - val_count
        block_sizes = (train_count, val_count, test_count)
        if min(block_sizes) < 1:
            raise ValueError(
                f"blocked split needs at least one clip per partition in {folder}; "
                f"got block sizes {block_sizes}"
            )

        offset = seed * count // 5
        rotated = records[offset:] + records[:offset]
        train_block = rotated[:train_count]
        val_block = rotated[train_count : train_count + val_count]
        test_block = rotated[train_count + val_count :]
        best: tuple[tuple[int, int, int, tuple[int, int, int]], tuple[int, int, int], tuple[list[tuple[int, str, str]], ...], int] | None = None

        for train_val_gap in range(gap + 1):
            for val_test_gap in range(gap + 1):
                for test_train_gap in range(gap + 1):
                    boundary_gaps = (train_val_gap, val_test_gap, test_train_gap)
                    if (
                        train_val_gap + test_train_gap > train_count - 1
                        or train_val_gap + val_test_gap > val_count - 1
                        or val_test_gap + test_train_gap > test_count - 1
                    ):
                        continue

                    retained = (
                        train_block[
                            test_train_gap : len(train_block) - train_val_gap
                            if train_val_gap
                            else None
                        ],
                        val_block[
                            train_val_gap : len(val_block) - val_test_gap
                            if val_test_gap
                            else None
                        ],
                        test_block[
                            val_test_gap : len(test_block) - test_train_gap
                            if test_train_gap
                            else None
                        ],
                    )
                    numbers_by_partition = [
                        [record[0] for record in partition] for partition in retained
                    ]
                    minimum_distance = min(
                        abs(first - second)
                        for left_index, left in enumerate(numbers_by_partition)
                        for right in numbers_by_partition[left_index + 1 :]
                        for first in left
                        for second in right
                    )
                    if minimum_distance < gap:
                        continue

                    score = (
                        sum(boundary_gaps),
                        min(boundary_gaps),
                        -sum(value * value for value in boundary_gaps),
                        boundary_gaps,
                    )
                    if best is None or score > best[0]:
                        best = (score, boundary_gaps, retained, minimum_distance)

        if best is None:
            raise ValueError(
                f"cannot satisfy nonempty partitions and numeric gap={gap} in {folder}"
            )

        _, boundary_gaps, retained, minimum_distance = best
        for split_name, records_in_split in zip(SPLIT_NAMES, retained):
            result[split_name].extend(record[1] for record in records_in_split)
        log.info(
            "blocked seed=%d folder=%s blocks=%s retained=%s boundary_gaps=%s min_distance=%d",
            seed,
            folder,
            block_sizes,
            tuple(len(partition) for partition in retained),
            boundary_gaps,
            minimum_distance,
        )

    for split_name in SPLIT_NAMES:
        result[split_name].sort()
    for index, first_name in enumerate(SPLIT_NAMES):
        for second_name in SPLIT_NAMES[index + 1 :]:
            overlap = set(result[first_name]) & set(result[second_name])
            if overlap:
                raise ValueError(
                    f"blocked split clip leakage between {first_name} and {second_name}: "
                    f"{sorted(overlap)}"
                )
    expected_labels = set(df["stroke_type"].astype(str))
    for split_name in SPLIT_NAMES:
        assigned_labels = set(
            df.loc[df["clip_id"].astype(str).isin(result[split_name]), "stroke_type"].astype(str)
        )
        if assigned_labels != expected_labels:
            raise ValueError(
                f"blocked split {split_name} is missing class(es): "
                f"{sorted(expected_labels - assigned_labels)}"
            )
    return result


FOLD_COUNT = 5


def blocked_fold_assignment(df: pd.DataFrame, n_folds: int = FOLD_COUNT) -> dict[str, int]:
    """Assign every clip to one of ``n_folds`` contiguous blocks of its source folder.

    Clips are grouped by source folder, ordered by their ``_schlag_NNN`` clip
    number, and cut into ``n_folds`` contiguous blocks whose sizes differ by at
    most one. Each source folder must contain exactly one stroke_type.
    """
    _validate_split_input(df)
    if type(n_folds) is not int or n_folds < 2:
        raise ValueError("n_folds must be an integer of at least 2")
    if "video_path" not in df.columns:
        raise ValueError("blocked fold assignment requires a 'video_path' column")
    if df["video_path"].isna().any() or (df["video_path"].astype(str).str.strip() == "").any():
        raise ValueError("blocked fold assignment requires a non-empty video_path for every clip")

    folders: dict[str, list[tuple[int, str, str]]] = {}
    for row in df.itertuples(index=False):
        folder, clip_number = _blocked_source_location(str(row.video_path))
        folders.setdefault(folder, []).append(
            (clip_number, str(row.clip_id), str(row.stroke_type))
        )

    assignment: dict[str, int] = {}
    for folder, records in sorted(folders.items()):
        labels = {record[2] for record in records}
        if len(labels) != 1:
            raise ValueError(
                f"blocked fold folder must contain one stroke_type: {folder}"
            )
        if len(records) < n_folds:
            raise ValueError(
                f"blocked fold folder needs at least {n_folds} clips: {folder} "
                f"has {len(records)}"
            )
        records.sort(key=lambda record: (record[0], record[1]))
        count = len(records)
        for position, (_, clip_id, _) in enumerate(records):
            assignment[clip_id] = position * n_folds // count
    return assignment


def blocked_outer_folds(
    df: pd.DataFrame,
    n_folds: int = FOLD_COUNT,
) -> list[dict[str, list[str]]]:
    """Return one ``train``/``test`` partition per fold.

    Fold ``k`` tests block ``k`` of every source folder; train is the remaining
    blocks. The test blocks of all folds partition ``df`` exactly once, and each
    train and test set must contain every stroke_type present in ``df``.
    """
    assignment = blocked_fold_assignment(df, n_folds=n_folds)
    stroke_by_id = dict(zip(df["clip_id"].astype(str), df["stroke_type"].astype(str)))
    expected_labels = set(stroke_by_id.values())

    folds: list[dict[str, list[str]]] = []
    for fold in range(n_folds):
        test_ids = sorted(clip_id for clip_id, index in assignment.items() if index == fold)
        train_ids = sorted(clip_id for clip_id, index in assignment.items() if index != fold)
        for partition_name, ids in (("train", train_ids), ("test", test_ids)):
            if not ids:
                raise ValueError(f"fold {fold} {partition_name} partition is empty")
            missing = expected_labels - {stroke_by_id[clip_id] for clip_id in ids}
            if missing:
                raise ValueError(
                    f"fold {fold} {partition_name} is missing class(es): {sorted(missing)}"
                )
        folds.append({"train": train_ids, "test": test_ids})

    all_test = [clip_id for fold in folds for clip_id in fold["test"]]
    if len(all_test) != len(set(all_test)) or set(all_test) != set(assignment):
        raise ValueError("fold test blocks must partition every clip exactly once")
    return folds


def blocked_index_folds(
    df: pd.DataFrame,
    n_folds: int = FOLD_COUNT,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return positional ``(train_idx, test_idx)`` pairs for the rows of ``df``.

    The positions index the rows of ``df`` in their current order, so they can
    be passed directly to sklearn as an explicit CV iterable for a feature
    matrix built from the same rows.
    """
    position_by_id = {clip_id: index for index, clip_id in enumerate(df["clip_id"].astype(str))}
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in blocked_outer_folds(df, n_folds=n_folds):
        train_idx = np.array(sorted(position_by_id[clip_id] for clip_id in fold["train"]), dtype=int)
        test_idx = np.array(sorted(position_by_id[clip_id] for clip_id in fold["test"]), dtype=int)
        pairs.append((train_idx, test_idx))
    return pairs


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_state: int = 42,
) -> dict[str, list[str]]:
    """Split clip_ids into train / val / test with stratification by stroke_type.

    The split is player-leak-free because we split on clip level, not frame
    level, and no de-duplication or grouping by player is required for a single-
    player dataset.

    Args:
        df: Annotations DataFrame with at least ``clip_id`` and ``stroke_type``.
        train_ratio: Fraction of data for training (default 0.70).
        val_ratio: Fraction of data for validation (default 0.15).
        random_state: Random seed for reproducibility.

    Returns:
        dict with keys ``"train"``, ``"val"``, ``"test"`` mapping to sorted
        lists of clip_ids.

    Raises:
        ValueError: If ratios don't sum to ≤ 1 or the DataFrame is empty.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    missing_columns = {"clip_id", "stroke_type"} - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Cannot split annotations: missing required columns {sorted(missing_columns)}"
        )
    if df["clip_id"].isna().any() or (df["clip_id"].astype(str).str.strip() == "").any():
        raise ValueError("Cannot split annotations: missing clip_id value")
    if df["stroke_type"].isna().any() or (df["stroke_type"].astype(str).str.strip() == "").any():
        raise ValueError("Cannot split annotations: missing stroke_type label")
    duplicate_ids = sorted(
        df.loc[df.duplicated("clip_id", keep=False), "clip_id"].astype(str).unique()
    )
    if duplicate_ids:
        raise ValueError(
            f"Cannot split annotations: duplicate clip_id(s) {duplicate_ids}"
        )

    test_ratio = round(1.0 - train_ratio - val_ratio, 10)
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("train_ratio, val_ratio, and test_ratio must be > 0")
    if test_ratio < 0:
        raise ValueError("train_ratio + val_ratio must be ≤ 1.0")

    clip_ids = df["clip_id"].values
    labels = df["stroke_type"].values

    # First split: separate test set
    sss_test = StratifiedShuffleSplit(
        n_splits=1, test_size=test_ratio, random_state=random_state
    )
    try:
        trainval_idx, test_idx = next(sss_test.split(clip_ids, labels))
    except ValueError as exc:
        raise ValueError(f"Unable to create stratified test split: {exc}") from exc

    trainval_ids = clip_ids[trainval_idx]
    trainval_labels = labels[trainval_idx]
    test_ids = clip_ids[test_idx]

    # Relative val size within trainval
    val_rel = val_ratio / (train_ratio + val_ratio)
    sss_val = StratifiedShuffleSplit(
        n_splits=1, test_size=val_rel, random_state=random_state
    )
    try:
        train_sub_idx, val_sub_idx = next(sss_val.split(trainval_ids, trainval_labels))
    except ValueError as exc:
        raise ValueError(f"Unable to create stratified validation split: {exc}") from exc

    train_ids = trainval_ids[train_sub_idx]
    val_ids = trainval_ids[val_sub_idx]

    splits = {
        "train": sorted(train_ids.tolist()),
        "val": sorted(val_ids.tolist()),
        "test": sorted(test_ids.tolist()),
    }

    log.info(
        "Split sizes — train: %d  val: %d  test: %d",
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
    )
    return splits


def _validate_split_input(df: pd.DataFrame, group_column: str | None = None) -> None:
    """Validate the common annotation invariants used by split strategies."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    missing_columns = {"clip_id", "stroke_type"} - set(df.columns)
    if group_column is not None and group_column not in df.columns:
        missing_columns.add(group_column)
    if missing_columns:
        raise ValueError(
            f"Cannot split annotations: missing required columns {sorted(missing_columns)}"
        )
    for column in ("clip_id", "stroke_type") + ((group_column,) if group_column else ()):
        if df[column].isna().any() or (df[column].astype(str).str.strip() == "").any():
            raise ValueError(f"Cannot split annotations: missing {column} value")
    duplicate_ids = sorted(
        df.loc[df.duplicated("clip_id", keep=False), "clip_id"].astype(str).unique()
    )
    if duplicate_ids:
        raise ValueError(f"Cannot split annotations: duplicate clip_id(s) {duplicate_ids}")


def _split_quality(
    indices: Sequence[int],
    labels: pd.Series,
    target_size: float,
    class_proportions: pd.Series,
    total_size: int,
) -> float:
    """Score a candidate group split; lower values are better."""
    selected = labels.iloc[list(indices)]
    size_error = abs(len(selected) / total_size - target_size)
    proportions = selected.value_counts(normalize=True).reindex(class_proportions.index, fill_value=0.0)
    class_error = float((proportions - class_proportions).abs().sum())
    return float(size_error + class_error)


def grouped_stratified_split(
    df: pd.DataFrame,
    group_column: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_state: int = 42,
    n_attempts: int = 128,
) -> dict[str, list[str]]:
    """Split clips without distributing one group across partitions.

    ``GroupShuffleSplit`` is sampled repeatedly and the valid candidate with
    the best class/size balance is selected. A grouped split is rejected when
    it cannot contain every active class in every partition.
    """
    _validate_split_input(df, group_column)
    test_ratio = round(1.0 - train_ratio - val_ratio, 10)
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("train_ratio, val_ratio, and test_ratio must be > 0")
    if n_attempts <= 0:
        raise ValueError("n_attempts must be > 0")

    labels = df["stroke_type"].astype(str).reset_index(drop=True)
    groups = df[group_column].astype(str).reset_index(drop=True)
    class_proportions = labels.value_counts(normalize=True).sort_index()
    if len(groups.unique()) < 3:
        raise ValueError("grouped split requires at least three distinct groups")

    best: tuple[float, set[int], set[int], set[int]] | None = None
    for attempt in range(n_attempts):
        trainval_indices, test_indices = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=test_ratio,
                random_state=random_state + attempt,
            ).split(df, labels, groups)
        )
        trainval = df.iloc[trainval_indices].reset_index(drop=True)
        trainval_labels = labels.iloc[trainval_indices].reset_index(drop=True)
        trainval_groups = groups.iloc[trainval_indices].reset_index(drop=True)
        val_rel = val_ratio / (train_ratio + val_ratio)
        train_local, val_local = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=val_rel,
                random_state=random_state + 1000 + attempt,
            ).split(trainval, trainval_labels, trainval_groups)
        )
        train_indices = {int(trainval_indices[index]) for index in train_local}
        val_indices = {int(trainval_indices[index]) for index in val_local}
        test_indices_set = {int(index) for index in test_indices}
        candidate_sets = (train_indices, val_indices, test_indices_set)
        if any(
            set(labels.iloc[list(index_set)]) != set(class_proportions.index)
            for index_set in candidate_sets
        ):
            continue
        score = sum(
            _split_quality(index_set, labels, target, class_proportions, len(df))
            for index_set, target in zip(
                candidate_sets, (train_ratio, val_ratio, test_ratio)
            )
        )
        if best is None or score < best[0]:
            best = (score, train_indices, val_indices, test_indices_set)

    if best is None:
        raise ValueError(
            "Unable to create a valid grouped split with every class in train, val, and test; "
            "provide more groups or adjust the grouping column"
        )

    _, train_indices, val_indices, test_indices = best
    return {
        "train": sorted(df.iloc[sorted(train_indices)]["clip_id"].astype(str).tolist()),
        "val": sorted(df.iloc[sorted(val_indices)]["clip_id"].astype(str).tolist()),
        "test": sorted(df.iloc[sorted(test_indices)]["clip_id"].astype(str).tolist()),
    }


def validate_group_disjointness(
    df: pd.DataFrame,
    splits: Mapping[str, Sequence[str]],
    group_column: str,
) -> None:
    """Reject any group appearing in more than one partition."""
    _validate_split_input(df, group_column)
    groups_by_split: dict[str, set[str]] = {}
    for split_name in SPLIT_NAMES:
        ids = set(str(value) for value in splits.get(split_name, []))
        subset = df[df["clip_id"].astype(str).isin(ids)]
        groups_by_split[split_name] = set(subset[group_column].astype(str))
    for index, first_name in enumerate(SPLIT_NAMES):
        for second_name in SPLIT_NAMES[index + 1 :]:
            overlap = sorted(groups_by_split[first_name] & groups_by_split[second_name])
            if overlap:
                raise ValueError(
                    f"group leakage detected between partitions '{first_name}' and "
                    f"'{second_name}' for {group_column}: {overlap}"
                )


def validate_video_path_disjointness(
    df: pd.DataFrame,
    splits: Mapping[str, Sequence[str]],
) -> None:
    """Assert clip and video paths belong to exactly one partition."""
    if "video_path" not in df.columns:
        raise ValueError("split contract violation: missing required 'video_path' column")

    split_id_sets = {name: set(str(value) for value in splits.get(name, [])) for name in SPLIT_NAMES}
    all_ids = set(str(value) for value in df["clip_id"])
    assigned_counts = {clip_id: 0 for clip_id in all_ids}
    for ids in split_id_sets.values():
        for clip_id in ids:
            if clip_id not in assigned_counts:
                raise ValueError(
                    f"split contract violation: unknown clip_id '{clip_id}'"
                )
            assigned_counts[clip_id] += 1

    not_assigned = sorted(clip_id for clip_id, count in assigned_counts.items() if count != 1)
    if not_assigned:
        raise ValueError(
            "split contract violation: every clip_id must occur in exactly one "
            f"partition; offending clip_id(s): {not_assigned}"
        )

    path_sets: dict[str, set[str]] = {}
    for split_name, ids in split_id_sets.items():
        subset = df[df["clip_id"].astype(str).isin(ids)]
        missing_paths = subset.loc[
            subset["video_path"].isna()
            | (subset["video_path"].astype(str).str.strip() == ""),
            "clip_id",
        ].astype(str).tolist()
        if missing_paths:
            raise ValueError(
                "split contract violation: missing video_path for clip_id(s) "
                f"{missing_paths}"
            )
        path_sets[split_name] = set(subset["video_path"].astype(str))

    for index, first_name in enumerate(SPLIT_NAMES):
        for second_name in SPLIT_NAMES[index + 1 :]:
            overlap = sorted(path_sets[first_name].intersection(path_sets[second_name]))
            if overlap:
                raise ValueError(
                    "video_path leakage detected between partitions "
                    f"'{first_name}' and '{second_name}': {overlap}"
                )


def validate_feature_column_order(
    partitions: Mapping[str, pd.DataFrame],
) -> list[str]:
    """Require identical feature-column order for all supplied partitions."""
    if not partitions:
        raise ValueError("feature partition metadata cannot be empty")
    missing_partitions = [name for name in SPLIT_NAMES if name not in partitions]
    if missing_partitions:
        raise ValueError(
            "feature partition metadata missing partition(s): "
            f"{missing_partitions}"
        )

    expected: list[str] | None = None
    for partition_name in SPLIT_NAMES:
        if partition_name not in partitions:
            continue
        frame = partitions[partition_name]
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"feature partition '{partition_name}' must be a DataFrame")
        if "clip_id" not in frame.columns:
            raise ValueError(
                f"feature partition '{partition_name}' must contain 'clip_id'"
            )
        columns = [column for column in frame.columns if column != "clip_id"]
        if expected is None:
            expected = columns
            continue
        if columns != expected:
            raise ValueError(
                "feature-column order mismatch across partitions: "
                f"'{partition_name}' has {columns}, expected {expected}"
            )

    if expected is None:
        raise ValueError("feature partition metadata has no recognized partitions")
    return expected


def save_splits(
    splits: dict[str, list[str]],
    output_path: Path,
    *,
    metadata: dict[str, Any] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> None:
    """Persist split assignment to a JSON file.

    Args:
        splits: Dict returned by :func:`stratified_split`.
        output_path: Destination path for the JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = dict(splits)
    if feature_columns is not None:
        payload["feature_columns"] = list(feature_columns)
    if metadata is not None:
        payload["metadata"] = metadata
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    log.info("Splits saved to %s", output_path)


def load_splits(splits_path: Path) -> dict[str, list[str]]:
    """Load previously saved splits from a JSON file.

    Args:
        splits_path: Path to ``splits.json``.

    Returns:
        Dict with keys ``"train"``, ``"val"``, ``"test"``.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found: {splits_path}")
    with splits_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_split_partitions(splits_path: Path) -> dict[str, list[str]]:
    """Load clip-ID partitions from either split layout.

    Accepts the legacy ``splits.json`` (``train``/``val``/``test``) and the
    fold files (``train``/``test`` only; ``val`` is absent). Raises if
    ``train`` or ``test`` is missing, a partition has duplicates, or two
    partitions overlap.
    """
    payload = load_splits(Path(splits_path))
    missing = sorted({"train", "test"} - set(payload))
    if missing:
        raise ValueError(f"{splits_path} is missing partition(s): {missing}")
    partitions: dict[str, list[str]] = {}
    for name in SPLIT_NAMES:
        if name not in payload:
            continue
        ids = [str(clip_id) for clip_id in payload[name]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{splits_path}: duplicate clip IDs in '{name}'")
        partitions[name] = ids
    names = list(partitions)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = set(partitions[left]) & set(partitions[right])
            if overlap:
                raise ValueError(f"{splits_path}: '{left}' and '{right}' overlap ({len(overlap)} IDs)")
    return partitions


def load_clip_id_list(ids_path: Path) -> list[str]:
    """Load a JSON list of clip IDs or a ``clip_ids``/``holdout`` mapping."""
    payload = json.loads(Path(ids_path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        ids = payload
    elif isinstance(payload, Mapping):
        ids = payload.get("clip_ids", payload.get("holdout"))
    else:
        ids = None
    if not isinstance(ids, list) or not all(isinstance(value, str) for value in ids):
        raise ValueError(f"Clip ID file must contain a string list: {ids_path}")
    normalized = [value.strip() for value in ids]
    if any(not value for value in normalized) or len(normalized) != len(set(normalized)):
        raise ValueError(f"Clip ID file contains blank or duplicate IDs: {ids_path}")
    return normalized


def _resolve_feature_columns(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None,
) -> list[str]:
    if feature_columns is not None:
        columns = [str(column) for column in feature_columns]
    else:
        stored_columns = df.attrs.get("feature_columns")
        if stored_columns is not None:
            columns = [str(column) for column in stored_columns]
        else:
            columns = [
                column
                for column in df.columns
                if column not in ANNOTATION_COLUMNS
            ]

    if len(set(columns)) != len(columns):
        raise ValueError(f"feature-column order contains duplicates: {columns}")
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"feature-column order references missing column(s): {missing}"
        )
    return columns


def _load_active_annotations(
    annotations: pd.DataFrame | Path,
    *,
    project_root: Path | None,
    poses_dir: Path | None,
    active_labels: Sequence[str],
) -> pd.DataFrame:
    if isinstance(annotations, (str, Path)):
        return AnnotationLoader(
            Path(annotations),
            project_root=project_root,
            poses_dir=poses_dir,
            active_labels=active_labels,
        ).load()
    if not isinstance(annotations, pd.DataFrame):
        raise TypeError("annotations must be a pandas DataFrame or CSV path")

    frame = _validate_annotation_frame(annotations)
    frame = frame[frame["stroke_type"].isin(active_labels)].reset_index(drop=True)
    _validate_video_paths(frame)
    return frame


def regenerate_splits(
    annotations: pd.DataFrame | Path,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    features: pd.DataFrame | Path | None = None,
    project_root: Path | None = None,
    poses_dir: Path | None = None,
    active_labels: Sequence[str] = ACTIVE_LABELS,
    feature_columns: Sequence[str] | None = None,
    expected_feature_count: int | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_state: int = 42,
    split_strategy: str = "clip",
    group_column: str | None = None,
) -> dict[str, Any]:
    """Filter, validate, split, and persist the dataset contract."""
    if features is not None:
        frame = load_feature_dataset(
            annotations,
            features,
            project_root=project_root,
            poses_dir=poses_dir,
            active_labels=active_labels,
            feature_columns=feature_columns,
            expected_feature_count=expected_feature_count,
        )
        # The join records the canonical order; explicit input still wins.
        feature_columns = list(frame.attrs.get("feature_columns", feature_columns or []))
    else:
        frame = _load_active_annotations(
            annotations,
            project_root=project_root,
            poses_dir=poses_dir,
            active_labels=active_labels,
        )

    if split_strategy == "clip":
        splits = stratified_split(
            frame,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            random_state=random_state,
        )
    elif split_strategy == "grouped":
        if not group_column:
            raise ValueError("group_column is required for split_strategy='grouped'")
        splits = grouped_stratified_split(
            frame,
            group_column=group_column,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            random_state=random_state,
        )
    else:
        raise ValueError("split_strategy must be 'clip' or 'grouped'")
    validate_video_path_disjointness(frame, splits)
    if split_strategy == "grouped":
        validate_group_disjointness(frame, splits, group_column or "")

    ordered_feature_columns = _resolve_feature_columns(frame, feature_columns)
    if ordered_feature_columns:
        validate_feature_matrix(
            frame.loc[:, ["clip_id", *ordered_feature_columns]],
            feature_columns=ordered_feature_columns,
            expected_feature_count=expected_feature_count,
        )
        partition_frames = {
            split_name: frame.loc[
                frame["clip_id"].isin(splits[split_name]),
                ["clip_id", *ordered_feature_columns],
            ]
            for split_name in SPLIT_NAMES
        }
        validate_feature_column_order(partition_frames)

    partition_metadata: dict[str, dict[str, Any]] = {}
    for split_name in SPLIT_NAMES:
        subset = frame[frame["clip_id"].isin(splits[split_name])]
        partition_metadata[split_name] = {
            "clip_ids": list(splits[split_name]),
            "video_paths": sorted(set(subset["video_path"].astype(str))),
            "feature_columns": list(ordered_feature_columns),
        }
        if group_column:
            partition_metadata[split_name]["groups"] = sorted(
                set(subset[group_column].astype(str))
            )

    metadata: dict[str, Any] = {
        "active_labels": sorted(set(str(label) for label in active_labels)),
        "ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": round(1.0 - train_ratio - val_ratio, 10),
        },
        "random_state": random_state,
        "split_strategy": split_strategy,
        "group_column": group_column,
        "feature_columns": list(ordered_feature_columns),
        "partitions": partition_metadata,
    }
    save_splits(
        splits,
        Path(output_path),
        metadata=metadata,
        feature_columns=ordered_feature_columns,
    )

    payload: dict[str, Any] = dict(splits)
    payload["feature_columns"] = list(ordered_feature_columns)
    payload["metadata"] = metadata
    return payload


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Compute and save stratified train/val/test splits"
    )
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--split-strategy",
        choices=("clip", "grouped"),
        default="clip",
        help="Split by individual clips or by a metadata group column",
    )
    parser.add_argument(
        "--group-column",
        type=str,
        default=None,
        help="Annotation column used with --split-strategy grouped",
    )
    args = parser.parse_args()

    annotations_path = (
        PROJECT_ROOT / args.annotations
        if not args.annotations.is_absolute()
        else args.annotations
    )
    output_path = (
        PROJECT_ROOT / args.output if not args.output.is_absolute() else args.output
    )

    df = AnnotationLoader(
        annotations_path=annotations_path,
        project_root=PROJECT_ROOT,
    ).load()
    payload = regenerate_splits(
        df,
        output_path=output_path,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        random_state=args.random_state,
        split_strategy=args.split_strategy,
        group_column=args.group_column,
    )
    splits = {name: payload[name] for name in SPLIT_NAMES}

    # Print summary
    print("\nClass distribution per split:")
    for split_name, ids in splits.items():
        subset = df[df["clip_id"].isin(ids)]
        counts = subset.groupby("stroke_type").size().sort_index()
        print(f"  {split_name} ({len(ids)} clips): {counts.to_dict()}")

    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
