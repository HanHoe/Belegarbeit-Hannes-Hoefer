"""Data-quality and missingness audits for feature datasets."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


KNOWN_PROVENANCE_COLUMNS = (
    "player",
    "recording_id",
    "session_id",
    "camera_id",
    "side",
    "source_video_id",
    "source_group",
    "video_path",
)
_METADATA_COLUMNS = {
    "clip_id",
    "stroke_type",
    "status",
    "player",
    "recording_id",
    "session_id",
    "camera_id",
    "side",
    "source_video_id",
    "source_group",
    "video_path",
    "clip_path",
    "preprocessed_path",
    "pose_path",
    "n_frames",
    "pose_quality",
    "feature_status",
    "feature_error",
}


def _require_columns(frame: pd.DataFrame, required: Sequence[str]) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"quality audit is missing required columns: {missing}")


def _resolve_feature_columns(
    frame: pd.DataFrame, feature_columns: Sequence[str] | None
) -> list[str]:
    if feature_columns is not None:
        columns = [str(column) for column in feature_columns]
        _require_columns(frame, columns)
        if not columns:
            raise ValueError("feature_columns must not be empty")
        return columns

    columns: list[str] = []
    for column in frame.columns:
        if column in _METADATA_COLUMNS:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.notna().any():
            columns.append(str(column))
    if not columns:
        raise ValueError("quality audit could not infer any numeric feature columns")
    return columns


def _numeric_features(frame: pd.DataFrame, feature_columns: Sequence[str]) -> pd.DataFrame:
    numeric = frame.loc[:, list(feature_columns)].apply(pd.to_numeric, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan)


def _missingness_summary(mask: pd.DataFrame) -> dict[str, Any]:
    n_rows, n_features = mask.shape
    total_cells = n_rows * n_features
    missing_cells = int(mask.to_numpy(dtype=bool).sum())
    rows_with_any = int(mask.any(axis=1).sum()) if n_rows else 0
    rows_all = int(mask.all(axis=1).sum()) if n_rows else 0
    return {
        "rows": int(n_rows),
        "features": int(n_features),
        "missing_cells": missing_cells,
        "total_cells": int(total_cells),
        "missing_rate": float(missing_cells / total_cells) if total_cells else 0.0,
        "rows_with_any_missing": rows_with_any,
        "rows_all_features_missing": rows_all,
    }


def _grouped_missingness(
    frame: pd.DataFrame,
    missing_mask: pd.DataFrame,
    group_column: str,
) -> dict[str, dict[str, Any]]:
    values = frame[group_column].astype(str)
    result: dict[str, dict[str, Any]] = {}
    for group_value in sorted(values.unique()):
        indices = values == group_value
        result[group_value] = _missingness_summary(missing_mask.loc[indices])
    return result


def _partition_frame(
    frame: pd.DataFrame, split_ids: Mapping[str, Sequence[str]] | None
) -> dict[str, pd.DataFrame]:
    if split_ids is None:
        return {"all": frame}

    clip_ids = frame["clip_id"].astype(str)
    partitions: dict[str, pd.DataFrame] = {}
    assigned: set[str] = set()
    duplicate_assignments: set[str] = set()
    for name in ("train", "val", "test"):
        ids = [str(value) for value in split_ids.get(name, [])]
        if len(ids) != len(set(ids)):
            raise ValueError(f"split '{name}' contains duplicate clip IDs")
        duplicate_assignments.update(assigned.intersection(ids))
        partitions[name] = frame.loc[clip_ids.isin(ids)].copy()
        assigned.update(ids)

    if duplicate_assignments:
        raise ValueError(
            f"split IDs are assigned to multiple partitions: {sorted(duplicate_assignments)}"
        )
    known = set(clip_ids)
    unknown = sorted(assigned - known)
    if unknown:
        raise ValueError(f"split IDs are not present in the audit frame: {unknown}")
    unassigned = known - assigned
    if unassigned:
        partitions["unassigned"] = frame.loc[clip_ids.isin(unassigned)].copy()
    return partitions


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = numeric.dropna()
    return {
        "count": int(len(numeric)),
        "missing": int(numeric.isna().sum()),
        "mean": float(valid.mean()) if not valid.empty else None,
        "median": float(valid.median()) if not valid.empty else None,
        "min": float(valid.min()) if not valid.empty else None,
        "max": float(valid.max()) if not valid.empty else None,
    }


def _provenance_report(frame: pd.DataFrame) -> dict[str, Any]:
    columns: dict[str, Any] = {}
    candidates: list[str] = []
    source_group_candidates: list[str] = []
    n_rows = len(frame)
    for column in KNOWN_PROVENANCE_COLUMNS:
        if column not in frame.columns:
            continue
        values = frame[column].fillna("").astype(str).str.strip()
        nonempty = values[values != ""]
        unique_count = int(nonempty.nunique())
        group_sizes = nonempty.value_counts()
        has_multiple_rows = bool((group_sizes > 1).any())
        usable = (
            n_rows > 0
            and len(nonempty) == n_rows
            and unique_count >= 3
            and has_multiple_rows
            and column != "source_group"
        )
        source_group_usable = (
            n_rows > 0
            and len(nonempty) == n_rows
            and unique_count >= 3
            and has_multiple_rows
            and column == "source_group"
        )
        columns[column] = {
            "present": True,
            "missing": int((values == "").sum()),
            "unique_nonempty": unique_count,
            "usable_as_group_candidate": usable,
            "usable_as_source_group": source_group_usable,
        }
        if usable:
            candidates.append(column)
        if source_group_usable:
            source_group_candidates.append(column)

    return {
        "columns": columns,
        "group_candidates": candidates,
        "source_group_candidates": source_group_candidates,
        "grouping_ready": bool(candidates),
        "warning": (
            "No authoritative multi-clip provenance column is available; grouped evaluation "
            "must not be claimed from the current metadata."
            if not candidates
            else "At least one multi-clip provenance column is available; semantics still require review."
        ),
    }


def audit_feature_quality(
    frame: pd.DataFrame,
    *,
    feature_columns: Sequence[str] | None = None,
    split_ids: Mapping[str, Sequence[str]] | None = None,
    quality_columns: Sequence[str] = ("n_frames", "pose_quality"),
) -> dict[str, Any]:
    """Return a JSON-serializable missingness, quality, and provenance report.

    The audit never imputes values and never drops rows. It intentionally keeps
    extraction failures visible so that downstream experiments can choose an
    explicit policy (imputation, indicators, or exclusion).
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    _require_columns(frame, ("clip_id", "stroke_type"))
    if frame["clip_id"].astype(str).duplicated().any():
        raise ValueError("quality audit requires one row per clip_id")

    columns = _resolve_feature_columns(frame, feature_columns)
    numeric = _numeric_features(frame, columns)
    missing_mask = numeric.isna()
    partitions = _partition_frame(frame, split_ids)

    missingness: dict[str, Any] = {
        "overall": _missingness_summary(missing_mask),
        "by_feature": {
            column: {
                "missing": int(missing_mask[column].sum()),
                "rows": int(len(frame)),
                "missing_rate": float(missing_mask[column].mean()) if len(frame) else 0.0,
            }
            for column in columns
        },
        "by_class": _grouped_missingness(frame, missing_mask, "stroke_type"),
        "by_partition": {},
        "by_class_and_partition": {},
    }

    quality: dict[str, Any] = {"by_partition": {}, "by_class": {}}
    for partition_name, partition in partitions.items():
        indices = partition.index
        partition_mask = missing_mask.loc[indices]
        missingness["by_partition"][partition_name] = _missingness_summary(partition_mask)
        missingness["by_class_and_partition"][partition_name] = (
            _grouped_missingness(partition, partition_mask, "stroke_type")
            if not partition.empty
            else {}
        )
        for column in quality_columns:
            if column in partition.columns:
                quality["by_partition"].setdefault(partition_name, {})[column] = _numeric_summary(
                    partition[column]
                )

    for class_name, partition in frame.groupby("stroke_type", sort=True):
        quality["by_class"][str(class_name)] = {
            column: _numeric_summary(partition[column])
            for column in quality_columns
            if column in partition.columns
        }

    report: dict[str, Any] = {
        "rows": int(len(frame)),
        "classes": {
            str(label): int(count)
            for label, count in frame["stroke_type"].astype(str).value_counts().sort_index().items()
        },
        "feature_columns": columns,
        "missingness": missingness,
        "quality": quality,
        "provenance": _provenance_report(frame),
    }
    if "feature_status" in frame.columns:
        report["feature_status"] = {
            str(status): int(count)
            for status, count in frame["feature_status"].fillna("unknown").astype(str).value_counts().sort_index().items()
        }
    return report


def write_quality_audit(report: Mapping[str, Any], output_path: Path) -> None:
    """Write an audit report with stable, human-readable JSON formatting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(dict(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Epic 5 feature missingness and provenance")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-column", action="append", dest="feature_columns")
    args = parser.parse_args()

    annotations = pd.read_csv(args.annotations, dtype=str).fillna("")
    features = pd.read_csv(args.features)
    if "clip_id" not in annotations.columns or "clip_id" not in features.columns:
        raise ValueError("annotations and features must both contain clip_id")
    frame = annotations.merge(features, on="clip_id", how="inner", validate="one_to_one")
    report = audit_feature_quality(frame, feature_columns=args.feature_columns)
    write_quality_audit(report, args.output)
    print(f"Audited {report['rows']} clips and {len(report['feature_columns'])} features")
    print(report["provenance"]["warning"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
