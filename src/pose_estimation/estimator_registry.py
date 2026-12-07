"""
Estimator Registry — wraps all available pose estimation backends.

Exports:
    AVAILABLE_MODELS : list[dict]  — model metadata for the API
    get_estimator(id)              — returns a freshly configured estimator instance

Each estimator exposes:
    estimate(frame: np.ndarray) -> np.ndarray  shape (17, 3)  [x_px, y_px, confidence]
    model_display_name : str
"""

import os
import sys
import logging
from typing import Any, Callable, Dict, List

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path setup — resolve project root so src.* imports work from anywhere
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# ===========================================================================
# YOLOv8 Estimator
# ===========================================================================

class YOLOv8PoseEstimator:
    """Pose estimator using YOLOv8-pose (ultralytics).

    Falls back to synthetic dummy keypoints if ultralytics is not installed
    or the .pt file is missing.
    """

    def __init__(self, model_name: str = 'yolov8n-pose') -> None:
        self.model_display_name = model_name
        self._model_name = model_name
        self.model = None

        try:
            from ultralytics import YOLO  # type: ignore[import]

            model_path = os.path.join(_REPO_ROOT, 'models', f'{model_name}.pt')
            if not os.path.exists(model_path):
                logger.warning(
                    "YOLOv8 model file not found: %s — falling back to dummy keypoints",
                    model_path,
                )
                return

            logger.info("Loading YOLOv8 Pose model (%s)...", model_name)
            self.model = YOLO(model_path)
            logger.info("YOLOv8 Pose model loaded (%s)", model_name)

        except ImportError:
            logger.warning(
                "ultralytics not installed — YOLOv8 will return dummy keypoints. "
                "Install with: pip install ultralytics"
            )
        except Exception as exc:
            logger.warning("Could not load YOLOv8 model (%s): %s", model_name, exc)

    # ------------------------------------------------------------------

    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """Return COCO-17 keypoints as (17, 3) array [x_px, y_px, confidence]."""
        if self.model is None:
            return self._dummy_keypoints(frame.shape[0], frame.shape[1])

        try:
            results = self.model(frame, conf=0.4, verbose=False, device='cpu')
            if results and results[0].keypoints is not None:
                kp_data = results[0].keypoints.data[0]
                if hasattr(kp_data, 'cpu'):
                    kp_data = kp_data.cpu().numpy()
                else:
                    kp_data = np.asarray(kp_data)

                if kp_data.shape[0] >= 17:
                    return kp_data[:17, :3].astype(np.float32)

        except Exception as exc:
            logger.warning("YOLOv8 inference failed: %s", exc)

        return self._dummy_keypoints(frame.shape[0], frame.shape[1])

    # ------------------------------------------------------------------

    @staticmethod
    def _dummy_keypoints(height: int, width: int) -> np.ndarray:
        """Return a plausible standing-pose skeleton as dummy output."""
        kp = np.zeros((17, 3), dtype=np.float32)
        cx, cy = width / 2.0, height / 2.0
        # (dx, dy) offsets from image centre per COCO-17 index
        offsets = [
            (0, 0),      # 0 nose
            (-20, -50),  # 1 left_eye
            (20, -50),   # 2 right_eye
            (-40, -60),  # 3 left_ear
            (40, -60),   # 4 right_ear
            (-50, 50),   # 5 left_shoulder
            (50, 50),    # 6 right_shoulder
            (-60, 120),  # 7 left_elbow
            (60, 120),   # 8 right_elbow
            (-60, 180),  # 9 left_wrist
            (60, 180),   # 10 right_wrist
            (-40, 200),  # 11 left_hip
            (40, 200),   # 12 right_hip
            (-40, 280),  # 13 left_knee
            (40, 280),   # 14 right_knee
            (-35, 360),  # 15 left_ankle
            (45, 360),   # 16 right_ankle
        ]
        for i, (dx, dy) in enumerate(offsets):
            kp[i] = [
                float(max(0, min(width - 1, cx + dx))),
                float(max(0, min(height - 1, cy + dy))),
                0.5,
            ]
        return kp


# ===========================================================================
# MediaPipe Holistic Estimator
# ===========================================================================

class MediaPipeHolisticEstimator:
    """Wholebody estimator using MediaPipe HolisticLandmarker (Tasks API ≥0.10).

    Returns 17 COCO keypoints — body landmarks only — for compatibility with
    PoseVisualizer.  The holistic model's hand and foot landmarks are discarded
    here so the output shape is uniform across all registry estimators.

    The .task model file (~25 MB) is downloaded automatically to
    ``models/holistic_landmarker.task`` on first use.
    """

    _MODEL_URL = (
        'https://storage.googleapis.com/mediapipe-models/'
        'holistic_landmarker/holistic_landmarker/float16/latest/'
        'holistic_landmarker.task'
    )
    _MODEL_PATH = os.path.join(_REPO_ROOT, 'models', 'holistic_landmarker.task')

    # MediaPipe pose-landmark indices → COCO-17 indices
    _COCO_TO_MP: List[int] = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

    def __init__(self) -> None:
        self.model_display_name = 'MediaPipe Holistic'
        self.landmarker = None
        self._frame_ts_ms: int = 0

        try:
            self._ensure_model()
            from mediapipe.tasks import python as mp_python  # type: ignore[import]
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore[import]

            base_opts = mp_python.BaseOptions(model_asset_path=self._MODEL_PATH)
            opts = mp_vision.HolisticLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.VIDEO,
                min_face_detection_confidence=0.5,
                min_pose_detection_confidence=0.5,
                min_hand_landmarks_confidence=0.5,
            )
            self.landmarker = mp_vision.HolisticLandmarker.create_from_options(opts)
            logger.info("MediaPipe Holistic loaded")

        except Exception as exc:
            logger.warning("Could not load MediaPipe Holistic: %s", exc)

    # ------------------------------------------------------------------

    def _ensure_model(self) -> None:
        """Download the .task model file if it does not already exist.

        Uses an atomic write (download to .part file, then rename) so a
        partial download due to network failure never leaves a corrupt model.
        """
        if os.path.exists(self._MODEL_PATH):
            return
        import socket
        import urllib.request
        dest_dir = os.path.dirname(self._MODEL_PATH)
        os.makedirs(dest_dir, exist_ok=True)
        part_path = self._MODEL_PATH + '.part'
        # Apply a sensible timeout so a dead connection does not hang the thread
        prev_timeout = socket.getdefaulttimeout()
        try:
            socket.setdefaulttimeout(60)
            logger.info("Downloading holistic_landmarker.task (~25 MB)...")
            urllib.request.urlretrieve(self._MODEL_URL, part_path)
            os.replace(part_path, self._MODEL_PATH)
            logger.info("Saved to %s", self._MODEL_PATH)
        except Exception:
            if os.path.exists(part_path):
                os.remove(part_path)
            raise
        finally:
            socket.setdefaulttimeout(prev_timeout)

    # ------------------------------------------------------------------

    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """Return COCO-17 keypoints as (17, 3) array [x_px, y_px, confidence]."""
        if self.landmarker is None:
            return np.zeros((17, 3), dtype=np.float32)

        # Guard against None/invalid frames (e.g. cap.read() edge case)
        if frame is None or frame.ndim < 2:
            return np.zeros((17, 3), dtype=np.float32)

        try:
            import mediapipe as mp  # type: ignore[import]

            h, w = frame.shape[:2]

            # Handle non-BGR channel counts gracefully
            if frame.ndim == 2:
                rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            elif frame.shape[2] == 4:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            self._frame_ts_ms += 33  # synthetic ~30 fps timestamp
            result = self.landmarker.detect_for_video(mp_image, self._frame_ts_ms)

            kp = np.zeros((17, 3), dtype=np.float32)
            if result.pose_landmarks:
                lms = result.pose_landmarks
                for coco_i, mp_i in enumerate(self._COCO_TO_MP):
                    if mp_i >= len(lms):
                        continue
                    lm = lms[mp_i]
                    # Fix falsy-zero bug: `float(0.0) or 0.9` evaluates to 0.9,
                    # incorrectly promoting fully-occluded joints to high confidence.
                    vis_raw = getattr(lm, 'visibility', None)
                    vis = float(vis_raw) if vis_raw is not None else 0.9
                    kp[coco_i] = [lm.x * w, lm.y * h, vis]

            return kp

        except Exception as exc:
            logger.warning("MediaPipe Holistic inference failed: %s", exc)
            return np.zeros((17, 3), dtype=np.float32)


# ===========================================================================
# MMPose Adapter — wraps src.pose_estimation.factory (optional)
# ===========================================================================

class _MMPoseEstimatorAdapter:
    """Adapts a src PoseEstimator (estimate → dict) to the registry interface
    (estimate → np.ndarray of shape (17, 3)).
    """

    def __init__(self, backend_estimator: Any, display_name: str) -> None:
        self._estimator = backend_estimator
        self.model_display_name = display_name

    def estimate(self, frame: np.ndarray) -> np.ndarray:
        result = self._estimator.estimate(frame)
        if isinstance(result, dict):
            kps = result.get('keypoints')
            if kps is None:
                logger.warning(
                    "MMPose result missing 'keypoints' key; got keys: %s",
                    list(result.keys()),
                )
                return np.zeros((17, 3), dtype=np.float32)
        else:
            kps = result

        arr = np.asarray(kps, dtype=np.float32)
        # Validate and normalise to (17, 3)
        if arr.ndim != 2 or arr.shape[1] < 3:
            logger.warning(
                "MMPose unexpected keypoint shape %s — returning zeros", arr.shape
            )
            return np.zeros((17, 3), dtype=np.float32)
        return arr[:17, :3]


# ===========================================================================
# Model definitions
# ===========================================================================

# Base models — always available
_BASE_MODELS: List[Dict[str, Any]] = [
    {
        'id': 'yolov8n',
        'label': 'Fast (YOLOv8n)',
        'description': 'YOLOv8 nano-pose — 17 COCO keypoints, ~30ms/frame',
        'factory': lambda: YOLOv8PoseEstimator('yolov8n-pose'),
    },
    {
        'id': 'yolov8l',
        'label': 'Accurate (YOLOv8l)',
        'description': 'YOLOv8 large-pose — 17 COCO keypoints, ~80ms/frame',
        'factory': lambda: YOLOv8PoseEstimator('yolov8l-pose'),
    },
    {
        'id': 'mediapipe-holistic',
        'label': 'Wholebody (MediaPipe)',
        'description': 'MediaPipe Holistic — 17 COCO keypoints from wholebody model',
        'factory': lambda: MediaPipeHolisticEstimator(),
    },
]

# MMPose models — included only when the dependency is resolvable
_MMPOSE_MODELS: List[Dict[str, Any]] = []
try:
    from src.pose_estimation.factory import create_pose_estimator as _mmpose_factory  # type: ignore[import]

    _MMPOSE_VARIANTS = [
        ('mmpose-hrnet',     'MMPose HRNet',     'MMPose HRNet-W48, COCO 256×192',  'hrnet'),
        ('mmpose-resnet',    'MMPose ResNet',     'MMPose ResNet-50, COCO 256×192',  'resnet'),
        ('mmpose-mobilenet', 'MMPose MobileNet',  'MMPose MobileNetV2, COCO 256×192', 'mobilenet'),
        ('mmpose-wholebody', 'MMPose Wholebody',  'MMPose RTMPose-L Wholebody',       'wholebody'),
    ]

    def _make_mmpose_factory(model_key: str, display_name: str) -> Callable:
        def factory() -> _MMPoseEstimatorAdapter:
            estimator = _mmpose_factory(backend='mmpose', model=model_key, device='cpu')
            return _MMPoseEstimatorAdapter(estimator, display_name)
        return factory

    for _mid, _label, _desc, _key in _MMPOSE_VARIANTS:
        _MMPOSE_MODELS.append({
            'id': _mid,
            'label': _label,
            'description': _desc,
            'factory': _make_mmpose_factory(_key, _label),
        })

    logger.info("MMPose available — %d models loaded", len(_MMPOSE_MODELS))

except Exception:
    logger.warning("MMPose not available — MMPose models excluded from registry", exc_info=True)


# ===========================================================================
# Public API
# ===========================================================================

_ALL_MODELS: List[Dict[str, Any]] = _BASE_MODELS + _MMPOSE_MODELS

AVAILABLE_MODELS: List[Dict[str, str]] = [
    {'id': m['id'], 'label': m['label'], 'description': m['description']}
    for m in _ALL_MODELS
]

_FACTORY_MAP: Dict[str, Callable] = {m['id']: m['factory'] for m in _ALL_MODELS}


def get_estimator(model_id: str) -> Any:
    """Return a freshly initialised estimator for *model_id*.

    Args:
        model_id: One of the ``id`` values in :data:`AVAILABLE_MODELS`.

    Raises:
        ValueError: If *model_id* is unknown.
    """
    factory = _FACTORY_MAP.get(model_id)
    if factory is None:
        available = ', '.join(_FACTORY_MAP.keys())
        raise ValueError(
            f"Unknown model_id: {model_id!r}. Available: {available}"
        )
    return factory()


__all__ = ['AVAILABLE_MODELS', 'get_estimator']
