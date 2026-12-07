"""Load and validate annotations from annotations.csv.

Provides a simple, validated interface to the dataset metadata. Downstream
components (data_splitter, pose_extractor, feature pipeline) all consume the
DataFrame returned by this module.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

ACTIVE_LABELS: tuple[str, ...] = ("vh_counter", "bh_konter", "vh_topspin", "bh_topspin")
REQUIRED_COLUMNS = {"clip_id", "stroke_type", "player", "status"}
OPTIONAL_COLUMNS = {"preprocessed_path", "pose_path", "n_frames", "pose_quality", "angle"}
FEATURE_METADATA_COLUMNS = {"angle"}
ANNOTATION_COLUMNS = {
    "clip_id",
    "stroke_type",
    "player",
    "video_path",
    "clip_path",
    "status",
    *OPTIONAL_COLUMNS,
}


class AnnotationLoader:
    """Load and validate the annotations CSV file.

    Args:
        annotations_path: Path to ``annotations.csv``.
        project_root: Repository root used to validate ``video_path`` values.
    """

    def __init__(
        self,
        annotations_path: Path,
        project_root: Optional[Path] = None,
        poses_dir: Optional[Path] = None,
        active_labels: Sequence[str] = ACTIVE_LABELS,
    ) -> None:
        self._annotations_path = Path(annotations_path)
        self._project_root = Path(project_root) if project_root else None
        self._poses_dir = Path(poses_dir) if poses_dir else None
        self._active_labels = tuple(str(label) for label in active_labels)

    def load(
        self,
        stroke_types: Optional[list[str]] = None,
        statuses: Optional[list[str]] = None,
        *,
        active_only: bool = True,
    ) -> pd.DataFrame:
        """Load, validate, and optionally filter the annotations DataFrame.

        Args:
            stroke_types: If given, keep only rows whose ``stroke_type`` is in
                this list.
            statuses: If given, keep only rows whose ``status`` is in this list.
            active_only: If ``True`` and ``stroke_types`` is omitted, restrict
                the result to the active labels. Pass ``False`` to load
                every label from the source CSV.

        Returns:
            Filtered DataFrame with guaranteed required columns.

        Raises:
            FileNotFoundError: If the annotations CSV does not exist.
            ValueError: If required columns are missing.
        """
        if not self._annotations_path.exists():
            raise FileNotFoundError(
                f"Annotations file not found: {self._annotations_path}"
            )

        df = pd.read_csv(self._annotations_path, dtype=str)
        df = df.fillna("")

        df = _validate_annotation_frame(df)

        effective_stroke_types = stroke_types
        if effective_stroke_types is None and active_only:
            effective_stroke_types = list(self._active_labels)

        if effective_stroke_types is not None:
            df = df[df["stroke_type"].isin(effective_stroke_types)].reset_index(
                drop=True
            )
            log.info(
                "Filtered to stroke_types=%s → %d rows",
                effective_stroke_types,
                len(df),
            )

        if statuses is not None:
            df = df[df["status"].isin(statuses)].reset_index(drop=True)
            log.info("Filtered to statuses=%s → %d rows", statuses, len(df))

        _validate_video_paths(df)
        self.validate_pose_files(df)

        log.info(
            "Loaded %d annotations from %s", len(df), self._annotations_path
        )
        return df

    @property
    def active_labels(self) -> tuple[str, ...]:
        """Return labels enabled for the current dataset."""
        return self._active_labels

    def validate_pose_files(self, df: pd.DataFrame) -> None:
        """Assert exactly one pose file exists for every annotation row.

        Relative ``pose_path`` values from the annotation file are honoured.
        If no such column/value exists, the conventional
        ``<project_root>/data/poses/<clip_id>.npy`` location is checked.
        """
        if df.empty:
            return

        project_root = self._resolve_project_root()
        poses_dir = self._resolve_poses_dir(project_root)

        for row in df.itertuples(index=False):
            clip_id = str(getattr(row, "clip_id", "")).strip()
            declared_pose_path = str(getattr(row, "pose_path", "")).strip()

            if declared_pose_path:
                pose_path = Path(declared_pose_path)
                if not pose_path.is_absolute():
                    pose_path = project_root / pose_path
                matches = [pose_path] if pose_path.is_file() else []
            else:
                if not poses_dir.exists():
                    matches = []
                else:
                    matches = sorted(poses_dir.rglob(f"{clip_id}.npy"))

            expected_name = f"{clip_id}.npy"
            if any(path.name != expected_name for path in matches):
                raise ValueError(
                    f"pose file contract violation for clip_id '{clip_id}': "
                    f"expected filename '{expected_name}'"
                )
            if len(matches) != 1:
                if not matches:
                    raise ValueError(
                        f"pose file missing for clip_id '{clip_id}': "
                        f"expected {poses_dir / expected_name}"
                    )
                raise ValueError(
                    f"multiple pose files found for clip_id '{clip_id}': "
                    f"{[str(path) for path in matches]}"
                )

    def load_feature_dataset(
        self,
        features: pd.DataFrame | Path,
        *,
        feature_columns: Sequence[str] | None = None,
        expected_feature_count: int | None = None,
    ) -> pd.DataFrame:
        """Load active annotations and join them to one feature row per clip."""
        return load_feature_dataset(
            self.load(),
            features,
            active_labels=self._active_labels,
            feature_columns=feature_columns,
            expected_feature_count=expected_feature_count,
        )

    def class_distribution(
        self, stroke_types: Optional[list[str]] = None
    ) -> pd.Series:
        """Return clip counts per stroke_type.

        Args:
            stroke_types: Optionally restrict to these classes.

        Returns:
            pd.Series indexed by stroke_type, sorted alphabetically.
        """
        df = self.load(stroke_types=stroke_types)
        return df.groupby("stroke_type").size().sort_index()

    def _resolve_project_root(self) -> Path:
        if self._project_root is not None:
            return self._project_root

        # Canonical layout: <root>/data/metadata/annotations.csv.
        if self._annotations_path.parent.name == "metadata":
            return self._annotations_path.parent.parent.parent
        return self._annotations_path.parent

    def _resolve_poses_dir(self, project_root: Path) -> Path:
        if self._poses_dir is not None:
            return (
                self._poses_dir
                if self._poses_dir.is_absolute()
                else project_root / self._poses_dir
            )
        return project_root / "data" / "poses"


def _validate_annotation_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate annotation invariants shared by file and DataFrame loaders."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("annotations must be provided as a pandas DataFrame")

    if df.columns.duplicated().any():
        duplicate_columns = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(
            f"annotations contain duplicate columns: {duplicate_columns}"
        )

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"annotations.csv is missing required columns: {sorted(missing)}"
        )

    validated = df.copy().fillna("")
    if "clip_path" not in validated.columns and "video_path" not in validated.columns:
        raise ValueError(
            "annotations.csv must contain either 'clip_path' or 'video_path'"
        )

    # Keep both aliases available for downstream modules during migration.
    if "clip_path" not in validated.columns and "video_path" in validated.columns:
        validated["clip_path"] = validated["video_path"]
    if "video_path" not in validated.columns and "clip_path" in validated.columns:
        validated["video_path"] = validated["clip_path"]

    for column in ("clip_id", "stroke_type", "video_path", "clip_path"):
        validated[column] = validated[column].astype(str).str.strip()

    missing_clip_ids = sorted(
        validated.loc[validated["clip_id"] == "", "clip_id"].index.tolist()
    )
    if missing_clip_ids:
        raise ValueError(
            f"missing clip_id at annotation row(s): {missing_clip_ids}"
        )

    missing_labels = validated[validated["stroke_type"] == ""]
    if not missing_labels.empty:
        offending = missing_labels["clip_id"].tolist()
        raise ValueError(f"missing label for clip_id(s): {offending}")

    duplicate_ids = sorted(
        validated.loc[
            validated.duplicated("clip_id", keep=False), "clip_id"
        ].unique()
    )
    if duplicate_ids:
        raise ValueError(
            f"duplicate clip_id(s) found: {duplicate_ids}; "
            "expected exactly one row per clip_id"
        )

    return validated.reset_index(drop=True)


def _validate_video_paths(df: pd.DataFrame) -> None:
    """Reject missing video paths for rows that remain in the active set."""
    missing_video = df[
        df["video_path"].isna()
        | (df["video_path"].astype(str).str.strip() == "")
    ]
    if not missing_video.empty:
        offending = missing_video["clip_id"].tolist()
        raise ValueError(f"missing video_path for clip_id(s): {offending}")


def _load_feature_frame(features: pd.DataFrame | Path) -> pd.DataFrame:
    if isinstance(features, (str, Path)):
        feature_path = Path(features)
        if not feature_path.exists():
            raise FileNotFoundError(f"Feature matrix not found: {feature_path}")
        feature_frame = pd.read_csv(feature_path)
    elif isinstance(features, pd.DataFrame):
        feature_frame = features.copy()
    else:
        raise TypeError("features must be a pandas DataFrame or CSV path")

    if feature_frame.columns.duplicated().any():
        duplicate_columns = feature_frame.columns[
            feature_frame.columns.duplicated()
        ].tolist()
        raise ValueError(
            f"feature matrix contains duplicate columns: {duplicate_columns}"
        )
    if "clip_id" not in feature_frame.columns:
        raise ValueError("feature matrix must contain a 'clip_id' column")

    feature_frame["clip_id"] = feature_frame["clip_id"].astype(str).str.strip()
    if (feature_frame["clip_id"] == "").any():
        raise ValueError("feature matrix contains a row with missing clip_id")

    duplicate_ids = sorted(
        feature_frame.loc[
            feature_frame.duplicated("clip_id", keep=False), "clip_id"
        ].unique()
    )
    if duplicate_ids:
        raise ValueError(
            f"feature matrix contains duplicate clip_id(s): {duplicate_ids}; "
            "expected exactly one row per clip_id"
        )
    return feature_frame


def validate_feature_matrix(
    features: pd.DataFrame | Path,
    *,
    feature_columns: Sequence[str] | None = None,
    expected_feature_count: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate feature IDs, order, numeric values, and matrix shape.

    NaN values are allowed because later model pipelines impute them. Infinite
    values and non-numeric values are rejected with the offending columns.
    """
    feature_frame = _load_feature_frame(features)
    if feature_columns is None:
        ordered_columns = [
            column
            for column in feature_frame.columns
            if column != "clip_id" and column not in FEATURE_METADATA_COLUMNS
        ]
    else:
        ordered_columns = [str(column) for column in feature_columns]
        missing = [
            column for column in ordered_columns if column not in feature_frame.columns
        ]
        if missing:
            raise ValueError(
                f"feature matrix missing requested feature column(s): {missing}"
            )

    if len(set(ordered_columns)) != len(ordered_columns):
        raise ValueError(
            f"feature column order contains duplicates: {ordered_columns}"
        )
    if not ordered_columns:
        raise ValueError("feature matrix must contain at least one feature column")
    if expected_feature_count is not None and len(ordered_columns) != expected_feature_count:
        raise ValueError(
            f"invalid feature matrix: expected {expected_feature_count} feature columns, "
            f"found {len(ordered_columns)}"
        )

    invalid_columns: list[str] = []
    infinite_columns: list[str] = []
    for column in ordered_columns:
        values = feature_frame[column]
        numeric = pd.to_numeric(values, errors="coerce")
        non_numeric = values.notna() & (values.astype(str).str.strip() != "") & numeric.isna()
        if bool(non_numeric.any()):
            invalid_columns.append(column)
            continue
        if bool(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any()):
            infinite_columns.append(column)

    if invalid_columns:
        raise ValueError(
            f"invalid feature matrix: non-numeric value(s) in column(s) "
            f"{invalid_columns}"
        )
    if infinite_columns:
        raise ValueError(
            f"invalid feature matrix: infinite value(s) in column(s) "
            f"{infinite_columns}"
        )

    return feature_frame, ordered_columns


def load_feature_dataset(
    annotations: AnnotationLoader | pd.DataFrame | Path,
    features: pd.DataFrame | Path,
    *,
    project_root: Optional[Path] = None,
    poses_dir: Optional[Path] = None,
    active_labels: Sequence[str] = ACTIVE_LABELS,
    feature_columns: Sequence[str] | None = None,
    expected_feature_count: int | None = None,
) -> pd.DataFrame:
    """Filter annotations and join one validated feature row per clip.

    ``clip_id`` is the sole join key. The function rejects missing or extra
    feature rows instead of silently dropping data.
    """
    if isinstance(annotations, AnnotationLoader):
        annotation_frame = annotations.load()
    elif isinstance(annotations, (str, Path)):
        annotation_frame = AnnotationLoader(
            Path(annotations), project_root=project_root, poses_dir=poses_dir
        ).load()
    elif isinstance(annotations, pd.DataFrame):
        annotation_frame = _validate_annotation_frame(annotations)
        annotation_frame = annotation_frame[
            annotation_frame["stroke_type"].isin(active_labels)
        ].reset_index(drop=True)
    else:
        raise TypeError(
            "annotations must be an AnnotationLoader, pandas DataFrame, or CSV path"
        )

    _validate_video_paths(annotation_frame)

    feature_frame, ordered_columns = validate_feature_matrix(
        features,
        feature_columns=feature_columns,
        expected_feature_count=expected_feature_count,
    )

    annotation_ids = set(annotation_frame["clip_id"])
    feature_ids = set(feature_frame["clip_id"])
    missing_features = sorted(annotation_ids - feature_ids)
    extra_features = sorted(feature_ids - annotation_ids)
    if missing_features or extra_features:
        problems: list[str] = []
        if missing_features:
            problems.append(f"missing feature row(s) for clip_id(s) {missing_features}")
        if extra_features:
            problems.append(f"feature row(s) without annotation {extra_features}")
        raise ValueError("feature/annotation join contract violation: " + "; ".join(problems))

    annotation_columns = set(annotation_frame.columns)
    collisions = sorted(annotation_columns.intersection(ordered_columns))
    if collisions:
        raise ValueError(
            f"feature column(s) collide with annotation columns: {collisions}"
        )

    feature_subset = feature_frame.loc[:, ["clip_id", *ordered_columns]]
    joined = annotation_frame.merge(
        feature_subset,
        on="clip_id",
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if len(joined) != len(annotation_frame) or not joined["clip_id"].is_unique:
        raise ValueError(
            "feature/annotation join produced an invalid row count; "
            "expected exactly one row per clip_id"
        )

    joined.attrs["feature_columns"] = list(ordered_columns)
    joined.attrs["active_labels"] = list(active_labels)
    return joined


# Explicit alias used by dataset-construction callers.
load_dataset = load_feature_dataset
