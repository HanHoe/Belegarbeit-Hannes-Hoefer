"""Test harness for live video pose estimation.

Purpose:
    Interactive test tool that processes a video file frame-by-frame, runs pose
    estimation on each frame, renders visualization overlays, and displays the
    result in an OpenCV window.

Usage:
    python src/pose_estimation/test_video.py [OPTIONS]

    Options:
        --video     Path to input video file
                    (default: data/processed/clips/BH_push/VH_BH_push_schlag_039.mp4)
        --backend   Pose estimation backend: 'mmpose' or 'mediapipe'
                    (default: mmpose)
        --model     Model name: 'hrnet', 'resnet', 'mobilenet', 'wholebody'
                    (default: hrnet)
        --device    Inference device: 'cpu' or 'cuda:0'
                    (default: cpu)
        --output-fps Display speed in frames per second
                    (default: 30)
        --verbose   Enable debug logging (-v flag)

    Interactive keys (while window is open):
        q   Quit
        p   Pause / resume
        s   Save current frame as PNG

Dependencies:
    - src.pose_estimation.factory.create_pose_estimator
    - src.pose_estimation.visualizer.PoseVisualizer
    - opencv-python (cv2)

Notes:
    This is a development/testing tool and is NOT part of the production pipeline.
    Performance expectations on CPU: MediaPipe ~20-30 FPS, MMPose HRNet ~5-15 FPS.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is on sys.path so that 'src' package is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.pose_estimation.factory import create_pose_estimator
from src.pose_estimation.visualizer import PoseVisualizer

# ---------------------------------------------------------------------------
# Default values
# ---------------------------------------------------------------------------

DEFAULT_VIDEO = str(
    _REPO_ROOT / "data" / "processed" / "clips" / "BH_push" / "VH_BH_push_schlag_039.mp4"
)
DEFAULT_BACKEND = "mmpose"
DEFAULT_MODEL = "hrnet"
DEFAULT_DEVICE = "cpu"
DEFAULT_OUTPUT_FPS = 30

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    """Configure logging level and format."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_arguments(argv: list = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (uses sys.argv if None).

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Test harness for MMPose / MediaPipe live video pose estimation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--video",
        default=DEFAULT_VIDEO,
        help="Path to input video file.",
    )
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        choices=["mmpose", "mediapipe"],
        help="Pose estimation backend.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name (e.g. hrnet, resnet, mobilenet, wholebody).",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="Inference device ('cpu' or 'cuda:0').",
    )
    parser.add_argument(
        "--output-fps",
        type=int,
        default=DEFAULT_OUTPUT_FPS,
        dest="output_fps",
        help="Target display frame rate (controls waitKey delay).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose/debug logging.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        dest="no_display",
        help="Run headless without opening a display window (useful for benchmarking/CI).",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Video loading
# ---------------------------------------------------------------------------

def load_video(video_path: str) -> cv2.VideoCapture:
    """Open a video file and return a VideoCapture object.

    Args:
        video_path: Path to the video file.

    Returns:
        Opened cv2.VideoCapture object.

    Raises:
        FileNotFoundError: If the video file does not exist.
        RuntimeError: If OpenCV cannot open the video.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"Video file not found: {video_path}\n"
            f"Available clips are in: data/processed/clips/"
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(
            f"OpenCV could not open video file: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logger.info(
        "Loaded video: %s — %.1f FPS, %d frames, %dx%d",
        video_path, fps, frame_count, width, height,
    )

    return cap


# ---------------------------------------------------------------------------
# FPS overlay helper
# ---------------------------------------------------------------------------

def _draw_overlay_text(frame: np.ndarray, current_fps: float, inference_ms: float) -> np.ndarray:
    """Draw FPS and inference-time text onto the top-left corner of the frame.

    Args:
        frame: Input frame (modified in-place and returned).
        current_fps: End-to-end FPS for the current frame.
        inference_ms: Inference time in milliseconds.

    Returns:
        Frame with text overlay.
    """
    text = f"FPS: {current_fps:.1f}  (inf: {inference_ms:.0f}ms)"
    # Semi-transparent background rectangle
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (8, 8), (16 + tw, 28 + th), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return frame


# ---------------------------------------------------------------------------
# Main processing loop
# ---------------------------------------------------------------------------

def run_pipeline(
    cap: cv2.VideoCapture,
    estimator,
    visualizer: PoseVisualizer,
    output_fps: int = DEFAULT_OUTPUT_FPS,
    verbose: bool = False,
    no_display: bool = False,
) -> dict:
    """Process all frames in the video capture and display pose estimation results.

    Args:
        cap: Opened cv2.VideoCapture object.
        estimator: Configured PoseEstimator instance.
        visualizer: PoseVisualizer instance.
        output_fps: Target display FPS (controls cv2.waitKey delay).
        verbose: Whether to log per-frame details.
        no_display: If True, skip cv2.imshow (headless/benchmarking mode).

    Returns:
        Dictionary with summary metrics:
            {
                'total_frames': int,
                'processed_frames': int,
                'skipped_frames': int,
                'total_time_s': float,
                'avg_fps': float,
                'avg_inference_ms': float,
                'avg_read_ms': float,
                'avg_viz_ms': float,
                'avg_display_ms': float,
                'min_inference_ms': float,
                'max_inference_ms': float,
            }
    """
    wait_ms = max(1, int(1000 / output_fps))  # ms between frames for display

    frame_idx = 0
    processed = 0
    skipped = 0
    inference_times_ms = []
    read_times_ms = []
    viz_times_ms = []
    display_times_ms = []
    paused = False

    pipeline_start = time.time()
    window_title = "MMPose Test - Pose Estimation"

    while cap.isOpened():
        # --- Handle pause state ---
        if paused:
            key = cv2.waitKey(50) & 0xFF
            if key == ord("p"):
                paused = False
                logger.debug("Resumed.")
            elif key == ord("q"):
                logger.info("Quit requested by user.")
                break
            continue

        frame_time_start = time.time()

        # --- Read frame ---
        t_read_start = time.time()
        ret, frame = cap.read()
        read_times_ms.append((time.time() - t_read_start) * 1000)
        if not ret:
            logger.info("End of video reached after %d frames.", frame_idx)
            break

        frame_idx += 1

        # --- Pose estimation ---
        try:
            t0 = time.time()
            result = estimator.estimate(frame)
            inference_ms = (time.time() - t0) * 1000
            # pop the failed read time placeholder that was added before this block
            # (read_times_ms already has it recorded; just keep it)

            keypoints = result.get("keypoints")
            if keypoints is None:
                logger.warning("Frame %d: estimator returned no keypoints; skipping.", frame_idx)
                skipped += 1
                continue

            inference_times_ms.append(inference_ms)

            if verbose:
                logger.debug("Frame %d: inference=%.0fms", frame_idx, inference_ms)

        except Exception as exc:
            logger.warning("Frame %d: estimation failed (%s); skipping.", frame_idx, exc)
            skipped += 1
            continue

        # --- Visualization ---
        t_viz_start = time.time()
        try:
            frame = visualizer.render_keypoints(frame, keypoints)
            frame = visualizer.render_skeleton(frame, keypoints)
            frame = visualizer.render_confidence(frame, keypoints)
            frame = visualizer.render_joint_angles(frame, keypoints)
        except Exception as exc:
            logger.warning("Frame %d: visualization error (%s); showing raw frame.", frame_idx, exc)
        viz_times_ms.append((time.time() - t_viz_start) * 1000)

        # --- FPS overlay ---
        elapsed_frame = time.time() - frame_time_start
        current_fps = 1.0 / elapsed_frame if elapsed_frame > 0 else 0.0
        frame = _draw_overlay_text(frame, current_fps, inference_ms)

        processed += 1

        # --- Display ---
        t_display_start = time.time()
        if not no_display:
            cv2.imshow(window_title, frame)
        display_times_ms.append((time.time() - t_display_start) * 1000)

        # --- Key handling ---
        key = cv2.waitKey(wait_ms) & 0xFF if not no_display else ord(" ")
        if key == ord("q"):
            logger.info("Quit requested by user.")
            break
        elif key == ord("p"):
            paused = True
            logger.info("Paused. Press 'p' again to resume or 'q' to quit.")
        elif key == ord("s"):
            save_path = f"frame_{frame_idx:05d}.png"
            cv2.imwrite(save_path, frame)
            logger.info("Saved frame to: %s", save_path)

    total_time = time.time() - pipeline_start
    avg_fps = processed / total_time if total_time > 0 else 0.0
    avg_inf = float(np.mean(inference_times_ms)) if inference_times_ms else 0.0
    min_inf = float(np.min(inference_times_ms)) if inference_times_ms else 0.0
    max_inf = float(np.max(inference_times_ms)) if inference_times_ms else 0.0
    avg_read = float(np.mean(read_times_ms)) if read_times_ms else 0.0
    avg_viz = float(np.mean(viz_times_ms)) if viz_times_ms else 0.0
    avg_display = float(np.mean(display_times_ms)) if display_times_ms else 0.0

    # Log detailed performance breakdown
    logger.info("--- Performance Breakdown ---")
    logger.info("  Frame read:    avg %.1f ms", avg_read)
    logger.info("  Inference:     avg %.1f ms  (min %.1f / max %.1f)", avg_inf, min_inf, max_inf)
    logger.info("  Visualization: avg %.1f ms", avg_viz)
    logger.info("  Display:       avg %.1f ms", avg_display)
    logger.info("  Total FPS:     %.1f", avg_fps)

    return {
        "total_frames": frame_idx,
        "processed_frames": processed,
        "skipped_frames": skipped,
        "total_time_s": total_time,
        "avg_fps": avg_fps,
        "avg_inference_ms": avg_inf,
        "min_inference_ms": min_inf,
        "max_inference_ms": max_inf,
        "avg_read_ms": avg_read,
        "avg_viz_ms": avg_viz,
        "avg_display_ms": avg_display,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list = None) -> None:
    """Main entry point for the test harness.

    Args:
        argv: Command-line arguments (uses sys.argv if None).
    """
    args = parse_arguments(argv)
    _setup_logging(args.verbose)

    logger.info("=== MMPose Test Harness ===")
    logger.info("Video:   %s", args.video)
    logger.info("Backend: %s | Model: %s | Device: %s", args.backend, args.model, args.device)

    # --- Load video ---
    try:
        cap = load_video(args.video)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Could not load video: %s", exc)
        sys.exit(1)

    # --- Initialize estimator ---
    logger.info("Creating %s estimator on %s …", args.backend, args.device)
    try:
        estimator = create_pose_estimator(
            backend=args.backend,
            model=args.model,
            device=args.device,
        )
        logger.info("Estimator ready: %s", estimator)
    except (ImportError, ValueError, RuntimeError) as exc:
        logger.error("Could not create estimator: %s", exc)
        cap.release()
        sys.exit(1)

    # --- Initialize visualizer ---
    visualizer = PoseVisualizer()
    logger.info("Visualizer ready. Processing frames … (press 'q' to quit)")

    # --- Run pipeline ---
    try:
        summary = run_pipeline(
            cap=cap,
            estimator=estimator,
            visualizer=visualizer,
            output_fps=args.output_fps,
            verbose=args.verbose,
            no_display=args.no_display,
        )
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # --- Print summary ---
    logger.info(
        "Done. Processed %d/%d frames in %.1fs — avg %.1f FPS",
        summary["processed_frames"],
        summary["total_frames"],
        summary["total_time_s"],
        summary["avg_fps"],
    )
    logger.info(
        "Timing: read=%.1fms  inference=%.1fms (min=%.1f/max=%.1f)  viz=%.1fms  display=%.1fms",
        summary["avg_read_ms"],
        summary["avg_inference_ms"],
        summary["min_inference_ms"],
        summary["max_inference_ms"],
        summary["avg_viz_ms"],
        summary["avg_display_ms"],
    )
    if summary["skipped_frames"]:
        logger.warning("Skipped %d frames due to errors.", summary["skipped_frames"])


if __name__ == "__main__":
    main()
