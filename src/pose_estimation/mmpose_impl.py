"""MMPose backend implementation for pose estimation."""

import time
from typing import Dict, Any, Optional
import numpy as np
from .pose_estimator import PoseEstimator


class MMPosePoseEstimator(PoseEstimator):
    """Pose estimation using MMPose framework.
    
    Wraps the MMPose library to provide a consistent interface for pose estimation.
    Supports multiple models (HRNet, ResNet, etc.) and automatic model downloading.
    
    Args:
        config_file: Path to MMPose model config file (e.g., 'configs/body_2d_keypoint/...')
        checkpoint_file: Path to model checkpoint file or model name for auto-download
        device: Device to run inference on ('cpu' or 'cuda')
    """

    def __init__(
        self,
        config_file: str,
        checkpoint_file: str,
        device: str = 'cpu'
    ):
        """Initialize MMPose pose estimator.
        
        Args:
            config_file: Model configuration file path
            checkpoint_file: Model checkpoint file path or model name
            device: Computation device ('cpu' or 'cuda')
        
        Raises:
            ImportError: If mmpose is not installed
            FileNotFoundError: If config file doesn't exist
            RuntimeError: If model initialization fails
        """
        self.config_file = config_file
        self.checkpoint_file = checkpoint_file
        self.device = device
        
        # Validate device
        if not (device.startswith('cpu') or device.startswith('cuda')):
            raise ValueError(f"Invalid device: {device}. Must be 'cpu' or start with 'cuda'")
        
        # Import MMPose
        try:
            from mmpose.apis import MMPoseInferencer
            self.MMPoseInferencer = MMPoseInferencer
        except ImportError as e:
            raise ImportError(
                "MMPose is not installed. Install it with: "
                "pip install -e external/mmpose/"
            ) from e
        
        # Initialize MMPose inferencer
        try:
            self.inferencer = self.MMPoseInferencer(
                model=checkpoint_file,
                cfg_path=config_file,
                device=device
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize MMPose inferencer with "
                f"config={config_file}, checkpoint={checkpoint_file}: {e}"
            ) from e
        
        # Extract model name from checkpoint
        self.model_name = self._extract_model_name(checkpoint_file)

    def estimate(self, frame: np.ndarray) -> Dict[str, Any]:
        """Estimate pose keypoints from an image frame using MMPose.
        
        Args:
            frame: Input image as numpy array with shape (H, W, 3) in BGR format
        
        Returns:
            Dictionary with keypoints, model name, and inference time
        
        Raises:
            ValueError: If frame is invalid
            RuntimeError: If inference fails
        """
        # Validate input
        if not isinstance(frame, np.ndarray):
            raise ValueError(f"Frame must be numpy array, got {type(frame)}")
        
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"Frame must have shape (H, W, 3), got {frame.shape}"
            )
        
        if frame.dtype not in (np.uint8, np.float32):
            raise ValueError(
                f"Frame dtype must be uint8 or float32, got {frame.dtype}"
            )
        
        # Run inference with timing
        start_time = time.time()
        try:
            # MMPose returns results with keypoints
            # Call inferencer with the frame
            pred_instances = self.inferencer(frame, pred_score_thr=0.0)
        except Exception as e:
            raise RuntimeError(f"MMPose inference failed: {e}") from e
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        # Extract and normalize keypoints
        keypoints = self._extract_keypoints(pred_instances, frame.shape)
        
        return {
            'keypoints': keypoints,
            'model_name': self.model_name,
            'inference_time_ms': float(inference_time_ms)
        }

    def _extract_keypoints(
        self,
        pred_instances: Any,
        frame_shape: tuple
    ) -> np.ndarray:
        """Extract and normalize keypoints from MMPose predictions.
        
        MMPose returns predictions in various formats depending on the model.
        This method normalizes them to the standard format: (n, 3) array with
        [x, y, confidence] for each keypoint.
        
        Args:
            pred_instances: Predictions from MMPose inferencer
            frame_shape: Shape of the input frame (H, W, C)
        
        Returns:
            Normalized keypoints array of shape (n, 3)
        """
        # Handle different prediction formats from MMPose
        if hasattr(pred_instances, 'keypoints'):
            keypoints = pred_instances.keypoints
        elif isinstance(pred_instances, dict) and 'keypoints' in pred_instances:
            keypoints = pred_instances['keypoints']
        else:
            # Default: return empty keypoints if format is unknown
            keypoints = np.zeros((0, 3), dtype=np.float32)
            return keypoints
        
        # Ensure keypoints is numpy array
        if not isinstance(keypoints, np.ndarray):
            keypoints = np.array(keypoints, dtype=np.float32)
        
        # Handle different shapes: (n, 2), (n, 3), or (1, n, 2/3)
        if keypoints.ndim == 3:
            keypoints = keypoints[0]  # Take first batch
        
        if keypoints.ndim != 2:
            return np.zeros((0, 3), dtype=np.float32)
        
        # Ensure we have (n, 3) format with confidence scores
        if keypoints.shape[1] == 2:
            # Add confidence column if missing
            confidence = np.ones((keypoints.shape[0], 1), dtype=np.float32)
            keypoints = np.hstack([keypoints, confidence])
        elif keypoints.shape[1] > 3:
            # Truncate to first 3 columns if more than (x, y, confidence)
            keypoints = keypoints[:, :3]
        
        # Normalize confidence to [0, 1] range if needed
        if keypoints.shape[1] >= 3:
            conf_col = keypoints[:, 2]
            max_conf = np.max(conf_col)
            if max_conf > 1.0:
                keypoints[:, 2] = conf_col / max_conf
                
        # Ensure we have precisely 17 keypoints for COCO format
        if keypoints.shape[0] > 17:
            keypoints = keypoints[:17]
        elif keypoints.shape[0] < 17:
            padding = np.zeros((17 - keypoints.shape[0], keypoints.shape[1]), dtype=np.float32)
            keypoints = np.vstack([keypoints, padding])
        
        return keypoints.astype(np.float32)

    def _extract_model_name(self, checkpoint_file: str) -> str:
        """Extract model name from checkpoint file path.
        
        Args:
            checkpoint_file: Model checkpoint file or model name
        
        Returns:
            Model name string
        """
        # If it's a path, extract filename
        if '/' in checkpoint_file or '\\' in checkpoint_file:
            import os
            name = os.path.splitext(os.path.basename(checkpoint_file))[0]
            return name
        
        # Otherwise, use it as-is (e.g., 'hrnet', 'resnet')
        return checkpoint_file

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"MMPosePoseEstimator(model={self.model_name}, device={self.device})"
        )
