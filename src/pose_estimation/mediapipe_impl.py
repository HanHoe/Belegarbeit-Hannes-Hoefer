"""MediaPipe Pose Landmarker backend implementation for pose estimation.

Wraps the MediaPipe Tasks Vision API (PoseLandmarker) and maps BlazePose-33
keypoints to COCO-17 format so the output is compatible with PoseVisualizer.

COCO-17 keypoint order:
    0:  nose
    1:  left_eye
    2:  right_eye
    3:  left_ear
    4:  right_ear
    5:  left_shoulder
    6:  right_shoulder
    7:  left_elbow
    8:  right_elbow
    9:  left_wrist
    10: right_wrist
    11: left_hip
    12: right_hip
    13: left_knee
    14: right_knee
    15: left_ankle
    16: right_ankle

BlazePose-33 indices used for COCO-17 mapping (MediaPipe PoseLandmark enum):
    NOSE=0, LEFT_EYE=2, RIGHT_EYE=5, LEFT_EAR=7, RIGHT_EAR=8,
    LEFT_SHOULDER=11, RIGHT_SHOULDER=12, LEFT_ELBOW=13, RIGHT_ELBOW=14,
    LEFT_WRIST=15, RIGHT_WRIST=16, LEFT_HIP=23, RIGHT_HIP=24,
    LEFT_KNEE=25, RIGHT_KNEE=26, LEFT_ANKLE=27, RIGHT_ANKLE=28
"""

import time
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from .pose_estimator import PoseEstimator

# Mapping from COCO-17 index → BlazePose-33 index
_COCO_TO_BLAZEPOSE = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

# Default model path (relative to repo root)
_DEFAULT_MODEL = "models/pose_landmarker_lite.task"


class MediaPipePoseEstimator(PoseEstimator):
    """Pose estimation using MediaPipe PoseLandmarker (Tasks API).

    Outputs COCO-17 keypoints with pixel-space coordinates and confidence
    values in [0, 1], matching the PoseEstimator contract.

    Args:
        model_path: Path to the ``.task`` model file.
        device: Ignored (MediaPipe always runs on CPU on this platform).
    """

    def __init__(self, model_path: str = _DEFAULT_MODEL, device: str = "cpu") -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = str(Path(model_path).resolve())
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {model_path}\n"
                "Download with:\n"
                "  python -c \"import urllib.request; urllib.request.urlretrieve("
                "'https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_lite/float16/1/pose_landmarker_lite.task', "
                "'models/pose_landmarker_lite.task')\""
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self._mp = mp
        self.model_name = "mediapipe_pose_lite"
        self.device = "cpu"  # MediaPipe CPU-only on this platform

    def estimate(self, frame: np.ndarray) -> Dict[str, Any]:
        """Estimate COCO-17 keypoints from a BGR frame.

        Args:
            frame: Input image as (H, W, 3) BGR numpy array.

        Returns:
            Dict with keys: ``keypoints`` (np.ndarray shape (17, 3)),
            ``model_name``, ``inference_time_ms``, ``frame_shape``.

        Raises:
            ValueError: If frame is invalid.
            RuntimeError: If MediaPipe inference fails.
        """
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Invalid frame shape: {getattr(frame, 'shape', None)}")

        h, w = frame.shape[:2]

        # Convert BGR → RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=rgb,
        )

        t0 = time.time()
        result = self._landmarker.detect(mp_image)
        inference_ms = (time.time() - t0) * 1000

        keypoints = self._extract_coco_keypoints(result, w, h)

        return {
            "keypoints": keypoints,
            "model_name": self.model_name,
            "inference_time_ms": inference_ms,
            "frame_shape": frame.shape,
        }

    def _extract_coco_keypoints(self, result, width: int, height: int) -> np.ndarray:
        """Convert MediaPipe result to COCO-17 keypoint array.

        Args:
            result: PoseLandmarkerResult from MediaPipe.
            width: Frame width in pixels.
            height: Frame height in pixels.

        Returns:
            numpy array of shape (17, 3) with [x, y, confidence].
            Returns zeros if no pose detected.
        """
        kp = np.zeros((17, 3), dtype=np.float32)

        if not result.pose_landmarks:
            return kp

        landmarks = result.pose_landmarks[0]  # first detected person

        for coco_idx, blazepose_idx in enumerate(_COCO_TO_BLAZEPOSE):
            if blazepose_idx >= len(landmarks):
                continue
            lm = landmarks[blazepose_idx]
            # MediaPipe normalized coords [0,1] → pixel coords
            x = float(lm.x) * width
            y = float(lm.y) * height
            # visibility is the confidence proxy in PoseLandmarker
            conf = float(lm.visibility) if hasattr(lm, "visibility") else 1.0
            conf = max(0.0, min(1.0, conf))
            kp[coco_idx] = [x, y, conf]

        return kp

    def __repr__(self) -> str:
        return f"MediaPipePoseEstimator(model={self.model_name})"
