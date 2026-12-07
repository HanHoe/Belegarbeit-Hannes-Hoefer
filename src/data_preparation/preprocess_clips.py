"""Resize all video clips to target resolution/FPS and write to output directory.

Reads annotations from annotations.csv, resizes each clip to target_width x
target_height and normalises to target_fps (read from config.yaml), writes
normalized clips to output_dir/<clip_id>.mp4, and adds a 'preprocessed_path'
column to annotations.csv.

Usage:
    python src/data_preparation/preprocess_clips.py
    python src/data_preparation/preprocess_clips.py --config config.yaml
    python src/data_preparation/preprocess_clips.py --output-dir data/processed/clips_normalized
    python src/data_preparation/preprocess_clips.py --skip-existing
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_ANNOTATIONS_PATH = Path("data/metadata/annotations.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed/clips_normalized")
PREPROCESS_FAILED_STATUS = "preprocess_failed"


def _load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resize_clip(
    src_path: Path,
    dst_path: Path,
    width: int,
    height: int,
    target_fps: float | None = None,
    codec: str = "mp4v",
) -> bool:
    """Resize a single video clip to (width, height), optionally normalising FPS.

    Args:
        src_path: Source video file.
        dst_path: Destination video file.
        width: Target frame width in pixels.
        height: Target frame height in pixels.
        target_fps: Target FPS. If None, source FPS is used.
        codec: FourCC codec string (default 'mp4v').

    Returns:
        True on success, False if src_path could not be opened.
    """
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        log.warning("Cannot open video: %s — skipping", src_path)
        return False

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = float(target_fps) if target_fps and target_fps > 0 else float(source_fps)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst_path), fourcc, fps, (width, height))

    # Temporal subsampling/upsampling in time domain to enforce target FPS.
    sampling_step = float(source_fps) / float(fps) if fps > 0 else 1.0
    if sampling_step <= 0:
        sampling_step = 1.0
    next_sample_at = 0.0
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            while frame_idx + 1e-9 >= next_sample_at:
                writer.write(resized)
                next_sample_at += sampling_step
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    return True


def preprocess_clips(
    annotations_path: Path,
    output_dir: Path,
    width: int,
    height: int,
    target_fps: float,
    codec: str = "mp4v",
    skip_existing: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> pd.DataFrame:
    """Resize all clips listed in annotations.csv and update preprocessed_path.

    Args:
        annotations_path: Path to the annotations CSV file.
        output_dir: Directory where normalized clips are written.
        width: Target frame width.
        height: Target frame height.
        target_fps: Target output FPS.
        codec: FourCC codec string.
        skip_existing: If True, skip clips whose dst already exists.
        project_root: Repository root for resolving relative paths.

    Returns:
        Updated annotations DataFrame with 'preprocessed_path' column.
    """
    df = pd.read_csv(annotations_path)

    if "preprocessed_path" not in df.columns:
        df["preprocessed_path"] = ""
    if "status" not in df.columns:
        df["status"] = ""

    output_dir = project_root / output_dir if not output_dir.is_absolute() else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(df)
    processed = skipped = failed = 0

    for idx, row in df.iterrows():
        clip_id = row["clip_id"]
        source_rel = row.get("clip_path") or row.get("video_path", "")
        src_path = project_root / source_rel
        dst_path = output_dir / f"{clip_id}.mp4"
        dst_rel = dst_path.relative_to(project_root).as_posix()

        if skip_existing and dst_path.exists():
            log.info("[%d/%d] skip (exists): %s", idx + 1, total, clip_id)
            df.at[idx, "preprocessed_path"] = dst_rel
            skipped += 1
            continue

        log.info("[%d/%d] processing: %s", idx + 1, total, clip_id)
        success = resize_clip(src_path, dst_path, width, height, target_fps=target_fps, codec=codec)
        if success:
            df.at[idx, "preprocessed_path"] = dst_rel
            processed += 1
        else:
            df.at[idx, "status"] = PREPROCESS_FAILED_STATUS
            failed += 1

    df.to_csv(annotations_path, index=False, encoding="utf-8")
    log.info("Done — processed: %d  skipped: %d  failed: %d", processed, skipped, failed)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Resize video clips and update annotations.csv")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip clips that already exist in output-dir",
    )
    args = parser.parse_args()

    config_path = (PROJECT_ROOT / args.config) if not args.config.is_absolute() else args.config
    config = _load_config(config_path)

    video_cfg = config.get("data", {}).get("video", {})
    width = int(video_cfg.get("target_width", 640))
    height = int(video_cfg.get("target_height", 480))
    target_fps = float(video_cfg.get("target_fps", 30))
    codec = str(video_cfg.get("codec", "mp4v"))

    annotations_path = (
        PROJECT_ROOT / args.annotations if not args.annotations.is_absolute() else args.annotations
    )
    output_dir = (
        PROJECT_ROOT / args.output_dir if not args.output_dir.is_absolute() else args.output_dir
    )

    log.info("Target resolution/FPS: %dx%d @ %.2f", width, height, target_fps)
    log.info("Output dir: %s", output_dir)

    preprocess_clips(
        annotations_path=annotations_path,
        output_dir=output_dir,
        width=width,
        height=height,
        target_fps=target_fps,
        codec=codec,
        skip_existing=args.skip_existing,
        project_root=PROJECT_ROOT,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
