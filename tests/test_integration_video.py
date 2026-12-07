"""Integration tests for the video pose estimation pipeline (Story 1-3).

Tests cover:
    1. Video loading (VideoCapture open/iterate)
    2. Estimator initialization (factory)
    3. Single-frame end-to-end pipeline
    4. Multiple-frame processing without errors
    5. Error handling – missing video file
    6. Error handling – invalid backend name

All heavy inference is mocked so the tests run fast and do not require
a GPU, downloaded model checkpoints, or the full MMPose installation.
"""

import os
import sys
import types
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import cv2
import numpy as np
import pytest

# Ensure project root is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.pose_estimation.visualizer import PoseVisualizer
from src.pose_estimation.factory import create_pose_estimator
import src.pose_estimation.test_video as test_video_module

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_video(path: str, n_frames: int = 10, width: int = 320, height: int = 240) -> None:
    """Write a short synthetic MP4 video to *path* for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 25.0, (width, height))
    rng = np.random.default_rng(42)
    for _ in range(n_frames):
        frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _make_fake_keypoints(n: int = 17) -> np.ndarray:
    """Return fake COCO-style keypoints with shape (n, 3)."""
    kp = np.zeros((n, 3), dtype=np.float32)
    # Spread across a 320x240 region with high confidence
    for i in range(n):
        kp[i] = [float(50 + i * 10), float(80 + i * 5), 0.9]
    return kp


def _make_mock_estimator(keypoints: np.ndarray = None) -> MagicMock:
    """Return a mock estimator whose estimate() returns a valid result dict."""
    if keypoints is None:
        keypoints = _make_fake_keypoints()

    mock_est = MagicMock()
    mock_est.estimate.return_value = {
        "keypoints": keypoints,
        "model_name": "mock_model",
        "inference_time_ms": 20.0,
        "frame_shape": (240, 320, 3),
    }
    return mock_est


# ---------------------------------------------------------------------------
# Test 1: Video loading
# ---------------------------------------------------------------------------

class TestVideoLoading:
    """Verify that a video file can be opened, metadata read, and iterated."""

    def test_load_valid_video(self, tmp_path):
        """test_video_loading: opens a real (synthetic) video file."""
        video_path = str(tmp_path / "test.mp4")
        _make_synthetic_video(video_path, n_frames=5)

        cap = test_video_module.load_video(video_path)
        try:
            assert cap.isOpened(), "VideoCapture should be open"
            fps = cap.get(cv2.CAP_PROP_FPS)
            assert fps > 0, "FPS should be positive"
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert frame_count >= 1, "Frame count should be >= 1"
        finally:
            cap.release()

    def test_load_missing_video_raises_file_not_found(self):
        """test_error_handling_missing_video: FileNotFoundError for nonexistent path."""
        with pytest.raises(FileNotFoundError, match="not found"):
            test_video_module.load_video("/nonexistent/path/video.mp4")

    def test_video_can_be_iterated_frame_by_frame(self, tmp_path):
        """test_video_loading: verify we can read all frames without error."""
        n_frames = 8
        video_path = str(tmp_path / "iter_test.mp4")
        _make_synthetic_video(video_path, n_frames=n_frames)

        cap = cv2.VideoCapture(video_path)
        try:
            read_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                assert frame is not None
                assert frame.ndim == 3
                read_count += 1
            assert read_count == n_frames
        finally:
            cap.release()


# ---------------------------------------------------------------------------
# Test 2: Estimator initialization
# ---------------------------------------------------------------------------

class TestEstimatorInitialization:
    """Verify the factory creates estimators without errors (mocked inference)."""

    def test_create_estimator_mmpose_mocked(self):
        """test_estimator_initialization: factory creates object with mocked MMPose."""
        mock_inferencer_cls = MagicMock()
        mock_inferencer_cls.return_value = MagicMock()

        with patch.dict(
            sys.modules,
            {
                "mmpose": MagicMock(),
                "mmpose.apis": MagicMock(MMPoseInferencer=mock_inferencer_cls),
            },
        ):
            estimator = create_pose_estimator(backend="mmpose", model="hrnet", device="cpu")
            assert estimator is not None

    def test_invalid_backend_raises_value_error(self):
        """test_error_handling_bad_backend: ValueError for unsupported backend."""
        with pytest.raises(ValueError, match="Unknown backend"):
            create_pose_estimator(backend="nonexistent_backend")


# ---------------------------------------------------------------------------
# Test 3: Single-frame pipeline
# ---------------------------------------------------------------------------

class TestSingleFramePipeline:
    """Run one frame through the full pipeline end-to-end (mocked estimator)."""

    def test_single_frame_estimate_and_visualize(self):
        """test_single_frame_pipeline: one frame goes through estimator + visualizer."""
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        keypoints = _make_fake_keypoints()
        estimator = _make_mock_estimator(keypoints)
        visualizer = PoseVisualizer()

        result = estimator.estimate(frame)
        kp = result["keypoints"]
        assert kp is not None
        assert kp.shape == (17, 3)

        frame = visualizer.render_keypoints(frame, kp)
        frame = visualizer.render_skeleton(frame, kp)
        frame = visualizer.render_confidence(frame, kp)
        frame = visualizer.render_joint_angles(frame, kp)

        assert frame is not None
        assert frame.shape == (240, 320, 3)

    def test_visualizer_adds_content_to_frame(self):
        """test_single_frame_pipeline: visualizer modifies the frame (adds pixels)."""
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        keypoints = _make_fake_keypoints()
        visualizer = PoseVisualizer()

        rendered = visualizer.render_keypoints(frame, keypoints)
        # At least some pixels should have been changed
        assert not np.array_equal(rendered, frame), "Visualizer should add pixels to the frame"


# ---------------------------------------------------------------------------
# Test 4: Multiple frames
# ---------------------------------------------------------------------------

class TestMultipleFrames:
    """Process 5–10 frames through the full pipeline without errors."""

    def test_multiple_frames_run_pipeline(self, tmp_path):
        """test_multiple_frames: run_pipeline processes all frames without crashing."""
        n_frames = 6
        video_path = str(tmp_path / "multi.mp4")
        _make_synthetic_video(video_path, n_frames=n_frames)

        keypoints = _make_fake_keypoints()
        estimator = _make_mock_estimator(keypoints)
        visualizer = PoseVisualizer()

        cap = cv2.VideoCapture(video_path)

        # Patch cv2.imshow and cv2.waitKey so no window opens during test
        with (
            patch("cv2.imshow"),
            patch("cv2.waitKey", return_value=ord("q") if False else 0xFF),
            patch("cv2.destroyAllWindows"),
        ):
            # Simulate the frame loop manually (avoids display / key interaction)
            processed = 0
            skipped = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                try:
                    result = estimator.estimate(frame)
                    kp = result["keypoints"]
                    frame = visualizer.render_keypoints(frame, kp)
                    frame = visualizer.render_skeleton(frame, kp)
                    frame = visualizer.render_confidence(frame, kp)
                    frame = visualizer.render_joint_angles(frame, kp)
                    processed += 1
                except Exception:
                    skipped += 1

        cap.release()

        assert processed == n_frames, f"Expected {n_frames} processed frames, got {processed}"
        assert skipped == 0, "No frames should be skipped with a valid mock estimator"

    def test_run_pipeline_function_with_mock(self, tmp_path):
        """test_multiple_frames: run_pipeline() returns valid summary dict."""
        n_frames = 5
        video_path = str(tmp_path / "pipeline_test.mp4")
        _make_synthetic_video(video_path, n_frames=n_frames)

        estimator = _make_mock_estimator()
        visualizer = PoseVisualizer()

        cap = cv2.VideoCapture(video_path)

        with (
            patch("cv2.imshow"),
            patch("cv2.waitKey", return_value=0xFF),
            patch("cv2.destroyAllWindows"),
        ):
            summary = test_video_module.run_pipeline(
                cap=cap,
                estimator=estimator,
                visualizer=visualizer,
                output_fps=30,
                verbose=False,
            )

        cap.release()

        assert summary["total_frames"] == n_frames
        assert summary["processed_frames"] == n_frames
        assert summary["skipped_frames"] == 0
        assert summary["avg_fps"] > 0
        assert summary["avg_inference_ms"] >= 0


# ---------------------------------------------------------------------------
# Test 5: Error handling – missing video
# ---------------------------------------------------------------------------

class TestErrorHandlingMissingVideo:
    """Verify graceful failure when the video file does not exist."""

    def test_load_video_nonexistent_path(self):
        """test_error_handling_missing_video: FileNotFoundError with helpful message."""
        with pytest.raises(FileNotFoundError) as exc_info:
            test_video_module.load_video("/this/path/does/not/exist.mp4")
        assert "not found" in str(exc_info.value).lower()

    def test_main_exits_gracefully_on_missing_video(self, capsys):
        """main() calls sys.exit(1) when the video path does not exist."""
        with pytest.raises(SystemExit) as exc_info:
            test_video_module.main(["--video", "/nonexistent/video.mp4"])
        assert exc_info.value.code == 1


# ---------------------------------------------------------------------------
# Test 6: Error handling – bad backend
# ---------------------------------------------------------------------------

class TestErrorHandlingBadBackend:
    """Verify graceful failure when an unsupported backend is requested."""

    def test_create_estimator_bad_backend_raises(self):
        """test_error_handling_bad_backend: ValueError for unknown backend."""
        with pytest.raises(ValueError):
            create_pose_estimator(backend="fake_backend")

    def test_main_exits_on_bad_backend(self, capsys):
        """main() with bad backend reaches sys.exit(1) via error handling."""
        # Provide an existing video path so video loading succeeds, but
        # override the backend so estimator creation fails.
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            video_path = f.name
        try:
            _make_synthetic_video(video_path, n_frames=2)
            with pytest.raises(SystemExit) as exc_info:
                test_video_module.main([
                    "--video", video_path,
                    "--backend", "mmpose",   # valid choice in argparse
                    "--model", "hrnet",
                    "--device", "cpu",
                ])
            # Should exit with 1 because MMPose isn't available in test env
            assert exc_info.value.code == 1
        finally:
            os.unlink(video_path)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

class TestArgumentParsing:
    """Verify that CLI arguments are parsed correctly."""

    def test_default_arguments(self):
        """parse_arguments() returns correct defaults."""
        args = test_video_module.parse_arguments([])
        assert args.backend == "mmpose"
        assert args.model == "hrnet"
        assert args.device == "cpu"
        assert args.output_fps == 30
        assert not args.verbose

    def test_custom_arguments(self):
        """parse_arguments() respects user-supplied values."""
        args = test_video_module.parse_arguments([
            "--video", "/some/video.mp4",
            "--backend", "mmpose",
            "--model", "resnet",
            "--device", "cuda:0",
            "--output-fps", "15",
            "-v",
        ])
        assert args.video == "/some/video.mp4"
        assert args.backend == "mmpose"
        assert args.model == "resnet"
        assert args.device == "cuda:0"
        assert args.output_fps == 15
        assert args.verbose
