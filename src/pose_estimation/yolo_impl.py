"""YOLOv8 implementation for pose estimation."""

import os
import logging
import numpy as np

from .pose_estimator import PoseEstimator

logger = logging.getLogger(__name__)

class YOLOv8PoseEstimator(PoseEstimator):
    """Pose estimator using YOLOv8-pose (ultralytics)."""

    def __init__(self, model_name: str = 'yolov8n-pose', device: str = 'cpu') -> None:
        self.model_name = model_name
        self.device = device
        self.model = None

        try:
            from ultralytics import YOLO  # type: ignore[import]

            # In typical usage, the run script is at the root. We'll search for the .pt file
            # either in the current directory or a standard models/ directory.
            # Assuming model_name contains the .pt extension or not.
            if not model_name.endswith('.pt'):
                model_name += '.pt'
                
            model_path = os.path.abspath(model_name)
            
            # If not in current dir, check models/
            if not os.path.exists(model_path):
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                model_path = os.path.join(project_root, 'models', model_name)
                
            if not os.path.exists(model_path):
                # Try letting Ultralytics auto-download
                model_path = model_name

            logger.info("Loading YOLOv8 Pose model (%s)...", model_path)
            self.model = YOLO(model_path)
            logger.info("YOLOv8 Pose model loaded (%s)", model_path)

        except ImportError as e:
            raise ImportError(
                "ultralytics not installed — YOLOv8 backend unavailable. "
                "Install with: pip install ultralytics"
            ) from e
        except Exception as exc:
            raise RuntimeError(f"Could not load YOLOv8 model ({model_name}): {exc}")

    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """Return COCO-17 keypoints as (17, 3) array [x_px, y_px, confidence]."""
        if self.model is None:
            return np.zeros((17, 3), dtype=np.float32)

        try:
            results = self.model(frame, conf=0.4, verbose=False, device=self.device)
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

        return np.zeros((17, 3), dtype=np.float32)
