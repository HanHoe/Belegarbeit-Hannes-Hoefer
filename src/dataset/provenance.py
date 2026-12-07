"""Explicit provenance helpers for leakage audits and source-shift tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

SOURCE_GROUP_COLUMN = "source_group"
SOURCE_GROUP_SEMANTICS = "source_folder"


def derive_source_group(video_path: str | Path) -> str:
    """Return a stable source-folder identifier from a relative video path.

    This identifier describes the processed source directory only. It is not a
    recording, session, player, or camera identifier and must not be used to
    claim session-level generalisation.
    """
    normalized = str(video_path).replace("\\", "/").strip().strip("/")
    if not normalized:
        raise ValueError("video_path must not be empty")
    path = Path(normalized)
    parent = path.parent.as_posix()
    if parent in ("", "."):
        raise ValueError(f"video_path has no source folder: {video_path!r}")
    return f"source_folder:{parent}"


def add_source_group(
    annotations: pd.DataFrame,
    *,
    path_column: str = "video_path",
    output_column: str = SOURCE_GROUP_COLUMN,
) -> pd.DataFrame:
    """Copy annotations and add a derived, explicitly named source group."""
    if not isinstance(annotations, pd.DataFrame):
        raise TypeError("annotations must be a pandas DataFrame")
    if path_column not in annotations.columns:
        raise ValueError(f"annotations are missing path column: {path_column}")
    paths = annotations[path_column].fillna("").astype(str).str.strip()
    if paths.eq("").any():
        missing = annotations.loc[paths.eq(""), "clip_id"].astype(str).tolist()
        raise ValueError(f"cannot derive source groups for clips without video_path: {missing}")
    result = annotations.copy()
    result[output_column] = paths.map(derive_source_group)
    return result


def summarize_source_groups(
    annotations: pd.DataFrame,
    *,
    group_column: str = SOURCE_GROUP_COLUMN,
    label_column: str = "stroke_type",
) -> dict[str, Any]:
    """Summarize source groups and detect class-confounded source folders."""
    if not isinstance(annotations, pd.DataFrame):
        raise TypeError("annotations must be a pandas DataFrame")
    missing = {group_column, label_column} - set(annotations.columns)
    if missing:
        raise ValueError(f"annotations are missing required columns: {sorted(missing)}")

    groups: dict[str, Any] = {}
    confounded: list[str] = []
    for group, subset in annotations.groupby(group_column, sort=True):
        labels = subset[label_column].astype(str).value_counts().sort_index()
        label_counts = {str(label): int(count) for label, count in labels.items()}
        is_confounded = len(label_counts) <= 1
        if is_confounded:
            confounded.append(str(group))
        groups[str(group)] = {
            "clips": int(len(subset)),
            "labels": label_counts,
            "class_confounded": is_confounded,
            "clip_ids": sorted(subset["clip_id"].astype(str).tolist())
            if "clip_id" in subset.columns
            else [],
        }

    class_count = int(annotations[label_column].astype(str).nunique())
    return {
        "group_column": group_column,
        "group_semantics": SOURCE_GROUP_SEMANTICS,
        "session_generalisation_claim_allowed": False,
        "grouped_split_eligible": not confounded and len(groups) >= 3 and class_count >= 2,
        "class_confounded_groups": confounded,
        "groups": groups,
        "n_groups": len(groups),
        "n_classes": class_count,
        "warning": (
            "Source folders are class-confounded; use this only as a source/domain-shift "
            "stress-test descriptor, not as a session-generalisation evaluation."
            if confounded
            else "Source groups are not class-confounded, but their recording/session semantics remain unverified."
        ),
    }


def write_source_group_report(report: dict[str, Any], output_path: Path) -> None:
    """Persist source-group metadata without changing canonical annotations."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
