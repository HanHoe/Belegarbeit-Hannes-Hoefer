"""Tests for dataset loading and splitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataset.annotation_loader import AnnotationLoader, load_feature_dataset
from src.dataset.data_splitter import (
    grouped_stratified_split,
    regenerate_splits,
    validate_feature_column_order,
    validate_group_disjointness,
    validate_feature_matrix,
    validate_video_path_disjointness,
)


ACTIVE_LABELS = ("vh_counter", "bh_konter", "vh_topspin", "bh_topspin")


def _write_annotations(root: Path, rows: list[dict[str, str]]) -> Path:
    path = root / "data" / "metadata" / "annotations.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _add_pose(root: Path, clip_id: str) -> None:
    path = root / "data" / "poses" / f"{clip_id}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.zeros((2, 17, 3), dtype=np.float32))


def test_loader_filters_to_active_labels_and_requires_pose_files(tmp_path: Path) -> None:
    rows = [
        {
            "clip_id": "vh_counter_001",
            "stroke_type": "vh_counter",
            "player": "unknown",
            "video_path": "videos/vh_counter_001.mp4",
            "status": "extracted",
        },
        {
            "clip_id": "bh_konter_001",
            "stroke_type": "bh_konter",
            "player": "unknown",
            "video_path": "videos/bh_konter_001.mp4",
            "status": "extracted",
        },
        {
            "clip_id": "vh_topspin_001",
            "stroke_type": "vh_topspin",
            "player": "unknown",
            "video_path": "videos/vh_topspin_001.mp4",
            "status": "extracted",
        },
        {
            "clip_id": "bh_topspin_001",
            "stroke_type": "bh_topspin",
            "player": "unknown",
            "video_path": "videos/bh_topspin_001.mp4",
            "status": "extracted",
        },
        {
            "clip_id": "vh_push_001",
            "stroke_type": "vh_push",
            "player": "unknown",
            "video_path": "",
            "status": "extracted",
        },
    ]
    annotations_path = _write_annotations(tmp_path, rows)
    _add_pose(tmp_path, "vh_counter_001")
    _add_pose(tmp_path, "bh_konter_001")
    _add_pose(tmp_path, "vh_topspin_001")
    _add_pose(tmp_path, "bh_topspin_001")

    loaded = AnnotationLoader(annotations_path, project_root=tmp_path).load()

    assert set(loaded["stroke_type"]) == set(ACTIVE_LABELS)


@pytest.mark.parametrize(
    ("bad_row", "clip_id", "message"),
    [
        (
            {
                "clip_id": "duplicate_001",
                "stroke_type": "vh_counter",
                "player": "unknown",
                "video_path": "videos/duplicate_001.mp4",
                "status": "extracted",
            },
            "duplicate_001",
            "duplicate",
        ),
        (
            {
                "clip_id": "missing_label_001",
                "stroke_type": "",
                "player": "unknown",
                "video_path": "videos/missing_label_001.mp4",
                "status": "extracted",
            },
            "missing_label_001",
            "label",
        ),
        (
            {
                "clip_id": "missing_pose_001",
                "stroke_type": "bh_konter",
                "player": "unknown",
                "video_path": "videos/missing_pose_001.mp4",
                "status": "extracted",
            },
            "missing_pose_001",
            "pose",
        ),
    ],
)
def test_loader_reports_contract_violations(
    tmp_path: Path,
    bad_row: dict[str, str],
    clip_id: str,
    message: str,
) -> None:
    rows = [bad_row]
    if message == "duplicate":
        rows.append(dict(bad_row))
    annotations_path = _write_annotations(tmp_path, rows)
    if message != "pose":
        # The duplicate and missing-label cases must fail before filesystem checks.
        _add_pose(tmp_path, clip_id)

    with pytest.raises(ValueError, match=rf"{message}.*{clip_id}|{clip_id}.*{message}"):
        AnnotationLoader(annotations_path, project_root=tmp_path).load()


def test_feature_join_requires_one_row_per_clip_and_preserves_column_order(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "clip_id": f"vh_counter_{index:03d}",
            "stroke_type": "vh_counter",
            "player": "unknown",
            "video_path": f"videos/vh_counter_{index:03d}.mp4",
            "status": "extracted",
        }
        for index in range(1, 3)
    ]
    rows.extend(
        {
            "clip_id": f"bh_konter_{index:03d}",
            "stroke_type": "bh_konter",
            "player": "unknown",
            "video_path": f"videos/bh_konter_{index:03d}.mp4",
            "status": "extracted",
        }
        for index in range(1, 3)
    )
    annotations_path = _write_annotations(tmp_path, rows)
    for row in rows:
        _add_pose(tmp_path, row["clip_id"])

    features = pd.DataFrame(
        {
            "clip_id": [row["clip_id"] for row in rows],
            "angle_b": [1.0, 2.0, 3.0, 4.0],
            "angle_a": [4.0, 3.0, 2.0, 1.0],
        }
    )
    loaded = AnnotationLoader(annotations_path, project_root=tmp_path).load()
    joined = load_feature_dataset(loaded, features)

    assert len(joined) == len(rows)
    assert list(joined.columns[-2:]) == ["angle_b", "angle_a"]
    assert joined["clip_id"].is_unique


def test_angle_metadata_is_not_treated_as_a_model_feature() -> None:
    annotations = pd.DataFrame(
        [
            {
                "clip_id": "vh_counter_001",
                "stroke_type": "vh_counter",
                "player": "known",
                "video_path": "angle_1/vh_counter_001.mp4",
                "status": "extracted",
                "angle": "angle_1",
            }
        ]
    )
    features = pd.DataFrame(
        {
            "clip_id": ["vh_counter_001"],
            "angle": ["angle_1"],
            "angle_feature": [1.25],
        }
    )

    joined = load_feature_dataset(annotations, features)

    assert joined.loc[0, "angle"] == "angle_1"
    assert joined.loc[0, "angle_feature"] == 1.25
    assert joined.attrs["feature_columns"] == ["angle_feature"]


def test_regenerate_splits_is_stratified_disjoint_and_byte_deterministic(
    tmp_path: Path,
) -> None:
    rows: list[dict[str, str]] = []
    for label in ACTIVE_LABELS:
        for index in range(20):
            clip_id = f"{label}_{index:03d}"
            rows.append(
                {
                    "clip_id": clip_id,
                    "stroke_type": label,
                    "player": "unknown",
                    "video_path": f"videos/{clip_id}.mp4",
                    "status": "extracted",
                    "angle_b": str(index),
                    "angle_a": str(index + 1),
                }
            )
    frame = pd.DataFrame(rows)
    output_path = tmp_path / "data" / "metadata" / "splits.json"

    first = regenerate_splits(
        frame,
        output_path=output_path,
        feature_columns=["angle_b", "angle_a"],
    )
    first_bytes = output_path.read_bytes()
    second = regenerate_splits(
        frame,
        output_path=output_path,
        feature_columns=["angle_b", "angle_a"],
    )

    assert first == second
    assert first_bytes == output_path.read_bytes()
    assert {len(first[name]) for name in ("train", "val", "test")} == {56, 12}
    assert set(first["train"]).isdisjoint(first["val"])
    assert set(first["train"]).isdisjoint(first["test"])
    assert set(first["val"]).isdisjoint(first["test"])

    metadata = first["metadata"]
    assert metadata["feature_columns"] == ["angle_b", "angle_a"]
    for partition in metadata["partitions"].values():
        assert partition["feature_columns"] == ["angle_b", "angle_a"]
    assert set(metadata["active_labels"]) == set(ACTIVE_LABELS)

    # JSON itself stays valid and deterministic, not only the in-memory object.
    assert json.loads(output_path.read_text(encoding="utf-8")) == first


def test_feature_matrix_and_partition_contracts_fail_actionably() -> None:
    partitions = {
        "train": pd.DataFrame({"clip_id": ["a"], "angle_a": [1.0], "angle_b": [2.0]}),
        "val": pd.DataFrame({"clip_id": ["b"], "angle_b": [2.0], "angle_a": [1.0]}),
        "test": pd.DataFrame({"clip_id": ["c"], "angle_a": [1.0], "angle_b": [2.0]}),
    }
    with pytest.raises(ValueError, match="feature-column order mismatch"):
        validate_feature_column_order(partitions)

    with pytest.raises(ValueError, match="non-numeric"):
        validate_feature_matrix(
            pd.DataFrame({"clip_id": ["a"], "angle_a": ["not-a-number"]})
        )


def test_video_path_leakage_is_rejected() -> None:
    annotations = pd.DataFrame(
        [
            {"clip_id": "a", "video_path": "same.mp4"},
            {"clip_id": "b", "video_path": "same.mp4"},
            {"clip_id": "c", "video_path": "other.mp4"},
        ]
    )
    splits = {"train": ["a"], "val": ["b"], "test": ["c"]}

    with pytest.raises(ValueError, match="video_path leakage"):
        validate_video_path_disjointness(annotations, splits)


def test_grouped_split_is_deterministic_and_keeps_groups_together() -> None:
    rows: list[dict[str, str]] = []
    for group_index in range(12):
        for label in ACTIVE_LABELS:
            clip_id = f"{label}_{group_index:02d}"
            rows.append(
                {
                    "clip_id": clip_id,
                    "stroke_type": label,
                    "recording_id": f"recording_{group_index:02d}",
                    "player": "unknown",
                    "video_path": f"videos/{clip_id}.mp4",
                }
            )
    frame = pd.DataFrame(rows)

    first = grouped_stratified_split(frame, "recording_id")
    second = grouped_stratified_split(frame, "recording_id")

    assert first == second
    validate_group_disjointness(frame, first, "recording_id")
    assigned = set(first["train"]) | set(first["val"]) | set(first["test"])
    assert assigned == set(frame["clip_id"])
    for split_ids in first.values():
        assert set(frame.loc[frame["clip_id"].isin(split_ids), "stroke_type"]) == set(ACTIVE_LABELS)


def test_grouped_regeneration_persists_strategy_and_group_metadata(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    for group_index in range(12):
        for label in ACTIVE_LABELS:
            clip_id = f"{label}_{group_index:02d}"
            rows.append(
                {
                    "clip_id": clip_id,
                    "stroke_type": label,
                    "recording_id": f"recording_{group_index:02d}",
                    "player": "unknown",
                    "video_path": f"videos/{clip_id}.mp4",
                    "status": "extracted",
                    "angle_a": str(group_index),
                }
            )
    frame = pd.DataFrame(rows)
    output_path = tmp_path / "splits.json"

    payload = regenerate_splits(
        frame,
        output_path=output_path,
        feature_columns=["angle_a"],
        split_strategy="grouped",
        group_column="recording_id",
    )

    assert payload["metadata"]["split_strategy"] == "grouped"
    assert payload["metadata"]["group_column"] == "recording_id"
    assert all("groups" in partition for partition in payload["metadata"]["partitions"].values())
    assert json.loads(output_path.read_text(encoding="utf-8")) == payload


def test_grouped_split_requires_group_column() -> None:
    frame = pd.DataFrame(
        [
            {
                "clip_id": "a",
                "stroke_type": "vh_counter",
                "player": "unknown",
                "status": "extracted",
                "video_path": "a.mp4",
            },
            {
                "clip_id": "b",
                "stroke_type": "bh_konter",
                "player": "unknown",
                "status": "extracted",
                "video_path": "b.mp4",
            },
        ]
    )
    with pytest.raises(ValueError, match="group_column"):
        regenerate_splits(frame, split_strategy="grouped")
