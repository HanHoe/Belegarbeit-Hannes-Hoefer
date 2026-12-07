"""Batch pose extraction for all clips in annotations.csv.

For each clip:
    1. Reads ``preprocessed_path`` (falls back to ``clip_path`` / ``video_path``) from annotations.csv
  2. Runs PoseExtractor.extract() → (n_frames, 17, 3) float32 array
  3. Saves the array to  data/poses/<clip_id>.npy
    4. Applies keypoint confidence filtering (low-confidence x/y → NaN)
    5. Writes ``pose_path``, ``n_frames``, ``pose_quality``, and updated ``status``
     back to annotations.csv

Clips with pose_quality < quality_threshold get status = ``low_quality``;
otherwise status advances to ``extracted``. ``pose_quality`` is the valid
keypoint ratio after applying ``min_keypoint_confidence``.

Usage:
    python src/data_preparation/extract_poses.py
    python src/data_preparation/extract_poses.py --skip-existing
    python src/data_preparation/extract_poses.py --quality-threshold 0.5
    python src/data_preparation/extract_poses.py --output-dir data/poses
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Ensure project root is on sys.path so `src.*` absolute imports work when the
# script is executed directly (python runs with only the script directory on the path).
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_ANNOTATIONS_PATH = Path("data/metadata/annotations.csv")
DEFAULT_POSES_DIR = Path("data/poses")
DEFAULT_QUALITY_THRESHOLD = 0.5
DEFAULT_MIN_CLIPS_PER_CLASS = 50


def _load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file) or {}


def _print_class_distribution_report(
    df: pd.DataFrame,
    stroke_types: list[str] | None = None,
    min_clips_per_class: int = DEFAULT_MIN_CLIPS_PER_CLASS,
) -> None:
    """Print extracted-class counts and blocker warnings against minimum targets."""
    valid = df[df["status"] == "extracted"]
    counts = valid.groupby("stroke_type").size().to_dict() if not valid.empty else {}

    target_classes = stroke_types or sorted(df["stroke_type"].unique().tolist())
    if not target_classes:
        print("\nValid clips per class: (no classes found)")
        return

    print("\nValid clips per class:")
    for stroke_type in target_classes:
        count = int(counts.get(stroke_type, 0))
        print(f"  {stroke_type}: {count}")
        if count < min_clips_per_class:
            print(
                f"  BLOCKER: class '{stroke_type}' below target "
                f"({count}/{min_clips_per_class})"
            )


def extract_all_poses(
    annotations_path: Path,
    poses_dir: Path,
    estimator: str = "mediapipe",
    quality_threshold: float = DEFAULT_QUALITY_THRESHOLD,
    min_keypoint_confidence: float = 0.5,
    skip_existing: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> pd.DataFrame:
    """Run pose extraction for every row in annotations.csv.

    Args:
        annotations_path: Path to the annotations CSV.
        poses_dir: Directory for output ``.npy`` files.
        estimator: Backend estimator id (mediapipe, yolov8n, yolov8l, ...).
        quality_threshold: Minimum valid keypoint ratio for status=``extracted``.
        min_keypoint_confidence: Minimum keypoint confidence to keep x/y value.
        skip_existing: If True, skip clips that already have a ``.npy`` file.
        project_root: Repository root for resolving relative paths.

    Returns:
        Updated annotations DataFrame.
    """
    import numpy as np
    from src.feature_extraction.pose_extractor import PoseExtractor  # noqa: PLC0415

    df = pd.read_csv(annotations_path, dtype=str).fillna("")

    # Ensure columns exist
    for col in ("pose_path", "n_frames", "pose_quality"):
        if col not in df.columns:
            df[col] = ""

    poses_abs = project_root / poses_dir if not poses_dir.is_absolute() else poses_dir
    poses_abs.mkdir(parents=True, exist_ok=True)

    extractor = PoseExtractor(project_root=project_root, estimator=estimator)

    total = len(df)
    processed = skipped = failed = low_quality = 0

    for idx, row in df.iterrows():
        clip_id = row["clip_id"]
        npy_path = poses_abs / f"{clip_id}.npy"
        npy_rel = npy_path.relative_to(project_root).as_posix()

        if skip_existing and npy_path.exists():
            log.info("[%d/%d] skip: %s", idx + 1, total, clip_id)
            df.at[idx, "pose_path"] = npy_rel
            skipped += 1
            continue

        # Prefer preprocessed_path, fall back to clip_path/video_path
        video_rel = (
            row.get("preprocessed_path")
            or row.get("clip_path")
            or row.get("video_path", "")
        )
        if not video_rel:
            log.warning("[%d/%d] no clip/video path for clip %s — skipping", idx + 1, total, clip_id)
            failed += 1
            continue

        video_path = project_root / video_rel if not Path(video_rel).is_absolute() else Path(video_rel)

        log.info("[%d/%d] extracting: %s", idx + 1, total, clip_id)
        keypoints = extractor.extract(video_path)  # (n_frames, 17, 3)

        if keypoints.shape[0] == 0:
            log.warning("  → No frames extracted: %s", clip_id)
            failed += 1
            continue

        confidence = keypoints[:, :, 2]
        valid_mask = confidence >= min_keypoint_confidence
        keypoints[~valid_mask, :2] = np.nan

        valid_kp_ratio = float(valid_mask.sum()) / float(valid_mask.size)

        np.save(str(npy_path), keypoints)

        df.at[idx, "pose_path"] = npy_rel
        df.at[idx, "n_frames"] = str(keypoints.shape[0])
        df.at[idx, "pose_quality"] = f"{valid_kp_ratio:.4f}"
        df.at[idx, "status"] = "extracted" if valid_kp_ratio >= quality_threshold else "low_quality"

        if valid_kp_ratio < quality_threshold:
            log.warning("  → Low quality (%.2f): %s", valid_kp_ratio, clip_id)
            low_quality += 1
        else:
            processed += 1

    df.to_csv(annotations_path, index=False, encoding="utf-8")
    log.info(
        "Done — extracted: %d  skipped: %d  low_quality: %d  failed: %d",
        processed, skipped, low_quality, failed,
    )

    return df


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch pose extraction for all clips in annotations.csv"
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_POSES_DIR)
    parser.add_argument(
        "--estimator",
        type=str,
        default="mediapipe",
        help="Pose estimator backend (e.g. mediapipe, yolov8n, yolov8l)",
    )
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=None,
        help="Min valid keypoint ratio for extracted status (CLI overrides config/default 0.7)",
    )
    parser.add_argument(
        "--min-keypoint-confidence",
        type=float,
        default=None,
        help="Min confidence required to keep x/y keypoint coordinates",
    )
    parser.add_argument(
        "--min-clips-per-class",
        type=int,
        default=None,
        help="Minimum extracted clips per class before reporting blocker",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip clips that already have a .npy file",
    )
    args = parser.parse_args()

    config_path = (
        PROJECT_ROOT / args.config
        if not args.config.is_absolute()
        else args.config
    )
    config = _load_config(config_path)

    validation_cfg = config.get("pose_estimation", {}).get("validation", {})
    data_cfg = config.get("data", {})
    stroke_types = config.get("data", {}).get("stroke_types") or []
    min_clips_per_class = (
        int(args.min_clips_per_class)
        if args.min_clips_per_class is not None
        else int(data_cfg.get("min_clips_per_class", DEFAULT_MIN_CLIPS_PER_CLASS))
    )

    if not isinstance(stroke_types, list):
        stroke_types = []

    annotations_path = (
        PROJECT_ROOT / args.annotations
        if not args.annotations.is_absolute()
        else args.annotations
    )
    output_dir = (
        PROJECT_ROOT / args.output_dir
        if not args.output_dir.is_absolute()
        else args.output_dir
    )

    quality_threshold = (
        float(args.quality_threshold)
        if args.quality_threshold is not None
        else float(validation_cfg.get("quality_threshold", 0.7))
    )
    min_keypoint_confidence = float(
        args.min_keypoint_confidence
        if args.min_keypoint_confidence is not None
        else validation_cfg.get("confidence_threshold", DEFAULT_QUALITY_THRESHOLD)
    )

    df = extract_all_poses(
        annotations_path=annotations_path,
        poses_dir=output_dir,
        estimator=args.estimator,
        quality_threshold=quality_threshold,
        min_keypoint_confidence=min_keypoint_confidence,
        skip_existing=args.skip_existing,
        project_root=PROJECT_ROOT,
    )
    _print_class_distribution_report(
        df,
        stroke_types=stroke_types,
        min_clips_per_class=min_clips_per_class,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
