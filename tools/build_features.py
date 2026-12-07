"""Build the angle-feature CSV from pose arrays and annotation metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POSES = ROOT / "data" / "poses"
DEFAULT_ANNOTATIONS = ROOT / "data" / "metadata" / "annotations.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "features_140.csv"
ANGLES = {"angle_1", "angle_2", "unknown"}


def build_features(
    poses_dir: Path,
    annotations_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Extract 45 angle features and attach each clip's source angle."""
    from src.feature_extraction.pose_feature_pipeline import PoseFeaturePipeline

    annotations = pd.read_csv(annotations_path, dtype=str).fillna("")
    required = {"clip_id", "stroke_type", "angle"}
    missing = required - set(annotations.columns)
    if missing:
        raise ValueError(f"Annotations are missing required columns: {sorted(missing)}")
    if annotations["clip_id"].duplicated().any():
        raise ValueError("Annotations contain duplicate clip_id values")
    invalid_angles = sorted(set(annotations["angle"]) - ANGLES)
    if invalid_angles:
        raise ValueError(f"Annotations contain unsupported angle values: {invalid_angles}")

    pipeline = PoseFeaturePipeline()
    extracted = pipeline.extract_features_for_dataset(
        poses_dir,
        include_status=True,
    )
    annotation_ids = set(annotations["clip_id"])
    feature_ids = set(extracted["clip_id"])
    missing_features = sorted(annotation_ids - feature_ids)
    extra_features = sorted(feature_ids - annotation_ids)
    if missing_features or extra_features:
        raise ValueError(
            "Pose/annotation ID mismatch: "
            f"missing_features={missing_features}, extra_features={extra_features}"
        )

    joined = annotations[["clip_id", "stroke_type", "angle"]].merge(
        extracted,
        on="clip_id",
        how="inner",
        validate="one_to_one",
    )
    feature_columns = pipeline.feature_names
    for (angle, label), count in joined.groupby(["angle", "stroke_type"], sort=True).size().items():
        print(f"{angle}/{label}: {count}")
    failed = int((joined["feature_status"] != "ok").sum())
    nan_rows = int(joined[feature_columns].isna().any(axis=1).sum())
    print(f"Feature extraction failures: {failed}; rows with NaN features: {nan_rows}")

    result = joined[["clip_id", "angle", *feature_columns]]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"Wrote {len(result)} feature rows to {output_path}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, default=DEFAULT_POSES)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    build_features(
        args.poses if args.poses.is_absolute() else ROOT / args.poses,
        args.annotations if args.annotations.is_absolute() else ROOT / args.annotations,
        args.output if args.output.is_absolute() else ROOT / args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())