"""PoseExtractor: batch pose extraction from video clips.

Supports MediaPipe and registry-backed estimators (YOLOv8n/YOLOv8l/holistic)
to extract COCO-17 keypoints from every frame of a video and returns a
``(n_frames, 17, 3)`` numpy array.

Each row in the output is [x, y, confidence] for each of the 17 COCO keypoints.
Frames where MediaPipe detects no pose are returned as all-zeros.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

_MODEL_PATH = "models/pose_landmarker_lite.task"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PoseExtractor:
    """Extract COCO-17 keypoints from all frames of a video clip.

    Args:
        model_path: Path to the MediaPipe ``.task`` model file. Resolved
            relative to project root if not absolute.
        project_root: Repository root (used for model path resolution).
    """

    def __init__(
        self,
        model_path: str = _MODEL_PATH,
        project_root: Path = PROJECT_ROOT,
        estimator: str = "mediapipe",
    ) -> None:
        self._estimator_name = estimator

        if estimator in {"yolov8n", "yolov8l", "mediapipe-holistic"}:
            from src.pose_estimation.estimator_registry import get_estimator

            self._estimator = get_estimator(estimator)
            log.debug("PoseExtractor initialised with registry estimator: %s", estimator)
            return

        if estimator != "mediapipe":
            raise ValueError(
                "Unknown estimator: "
                f"{estimator}. Supported: mediapipe, yolov8n, yolov8l, mediapipe-holistic"
            )

        resolved = Path(model_path)
        if not resolved.is_absolute():
            resolved = project_root / model_path

        from src.pose_estimation.mediapipe_impl import MediaPipePoseEstimator

        self._estimator = MediaPipePoseEstimator(
            model_path=str(resolved), device="cpu"
        )
        log.debug("PoseExtractor initialised with MediaPipe model: %s", resolved)

    def _estimate_frame(self, frame: np.ndarray) -> np.ndarray:
        result = self._estimator.estimate(frame)
        if isinstance(result, dict):
            keypoints = result.get("keypoints")
        else:
            keypoints = result

        if keypoints is None:
            return np.zeros((17, 3), dtype=np.float32)

        arr = np.asarray(keypoints, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 3:
            return np.zeros((17, 3), dtype=np.float32)

        out = np.zeros((17, 3), dtype=np.float32)
        limit = min(17, arr.shape[0])
        out[:limit] = arr[:limit, :3]
        return out

    def extract(self, clip_path: Path) -> np.ndarray:
        """Run pose estimation on every frame of a video clip.

        Args:
            clip_path: Path to the video file (.mp4 or any OpenCV-readable format).

        Returns:
            numpy array of shape ``(n_frames, 17, 3)`` with dtype ``float32``.
            Each row holds ``[x_pixel, y_pixel, confidence]`` per keypoint.
            Returns an empty array with shape ``(0, 17, 3)`` if the video
            cannot be opened.
        """
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            log.warning("Cannot open video: %s", clip_path)
            return np.zeros((0, 17, 3), dtype=np.float32)

        frames_kp: list[np.ndarray] = []
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames_kp.append(self._estimate_frame(frame))
        finally:
            cap.release()

        if not frames_kp:
            log.warning("No frames extracted from: %s", clip_path)
            return np.zeros((0, 17, 3), dtype=np.float32)

        return np.stack(frames_kp, axis=0).astype(np.float32)

    def pose_quality(self, keypoints: np.ndarray, threshold: float = 0.5) -> float:
        """Compute the fraction of frames with mean keypoint confidence ≥ threshold.

        Args:
            keypoints: Array of shape ``(n_frames, 17, 3)``.
            threshold: Minimum mean confidence for a frame to be considered valid.

        Returns:
            Float in ``[0, 1]`` — fraction of valid frames. Returns ``0.0``
            for empty arrays.
        """
        if keypoints.shape[0] == 0:
            return 0.0
        mean_conf_per_frame = keypoints[:, :, 2].mean(axis=1)  # (n_frames,)
        valid = (mean_conf_per_frame >= threshold).sum()
        return float(valid) / keypoints.shape[0]
