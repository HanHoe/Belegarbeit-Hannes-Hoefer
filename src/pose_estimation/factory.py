"""Factory pattern for creating pose estimators."""

import os
import yaml
from typing import Optional, Dict, Any
from .pose_estimator import PoseEstimator

def create_from_config(config_yaml_path: str = 'configs/pose_config.yaml') -> PoseEstimator:
    """Create a pose estimator from a YAML configuration file."""
    if not os.path.exists(config_yaml_path):
        raise FileNotFoundError(f"Configuration file not found: {config_yaml_path}")
        
    with open(config_yaml_path, 'r') as f:
        config = yaml.safe_load(f)
        
    backend_config = config.get('pose_backend', {})
    
    return create_pose_estimator(
        backend=backend_config.get('type', 'mmpose'),
        model=backend_config.get('model', 'hrnet'),
        device=backend_config.get('device', 'cpu'),
        config_path=backend_config.get('config_path'),
        checkpoint_path=backend_config.get('checkpoint')
    )


def create_pose_estimator(
    backend: str = 'mmpose',
    model: str = 'hrnet',
    device: str = 'cuda',
    config_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    **kwargs
) -> PoseEstimator:
    """Create and configure a pose estimator backend.
    
    Factory function that creates pose estimator instances with the specified
    backend and configuration. Supports multiple backends for research flexibility.
    
    Args:
        backend: Backend to use ('mmpose', 'mediapipe', 'yolov8')
        model: Model name or checkpoint file (e.g., 'hrnet', 'resnet', 'yolov8n-pose')
        device: Device for inference ('cpu' or 'cuda')
        config_path: Optional path to model config file. If None, uses default.
        checkpoint_path: Optional path to model checkpoint. If None, auto-downloads.
        **kwargs: Additional backend-specific arguments
    
    Returns:
        Configured PoseEstimator instance
    
    Raises:
        ValueError: If backend or model is invalid/unsupported
        ImportError: If required backend dependencies are not installed
        RuntimeError: If model initialization fails
    """
    
    if backend.lower() == 'mmpose':
        return _create_mmpose_estimator(
            model=model,
            device=device,
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            **kwargs
        )
    elif backend.lower() == 'mediapipe':
        return _create_mediapipe_estimator(device=device, **kwargs)
    elif backend.lower() == 'yolov8':
        return _create_yolov8_estimator(model=model, device=device, **kwargs)
    else:
        raise ValueError(
            f"Unknown backend: {backend}. Supported backends: 'mmpose', 'mediapipe', 'yolov8'"
        )


def _create_mmpose_estimator(
    model: str = 'hrnet',
    device: str = 'cpu',
    config_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    **kwargs
) -> 'PoseEstimator':
    """Create MMPose-based pose estimator.
    
    Args:
        model: Model name (used if config/checkpoint paths not provided)
        device: Device for inference
        config_path: Optional model config file path
        checkpoint_path: Optional model checkpoint path
        **kwargs: Additional MMPose-specific arguments
    
    Returns:
        Configured MMPosePoseEstimator instance
    
    Raises:
        ImportError: If MMPose is not installed
        ValueError: If model or paths are invalid
        RuntimeError: If model loading fails
    """
    from .mmpose_impl import MMPosePoseEstimator
    
    # Use provided paths or defaults
    if config_path is None:
        config_path = _get_default_config(model)
    
    if checkpoint_path is None:
        checkpoint_path = _get_default_checkpoint(model)
    
    # Validate device
    if not (device.startswith('cpu') or device.startswith('cuda')):
        raise ValueError(f"Invalid device: {device}. Must be 'cpu' or start with 'cuda'")
    
    # Create and return estimator
    try:
        estimator = MMPosePoseEstimator(
            config_file=config_path,
            checkpoint_file=checkpoint_path,
            device=device
        )
        return estimator
    except Exception as e:
        raise RuntimeError(
            f"Failed to create MMPose estimator with model={model}, "
            f"config={config_path}, checkpoint={checkpoint_path}: {e}"
        ) from e


def _get_default_config(model: str) -> str:
    """Get default config path for a model.
    
    Args:
        model: Model name (e.g., 'hrnet', 'resnet')
    
    Returns:
        Path to model config file
    
    Raises:
        ValueError: If model is unknown
    """
    configs = {
        'hrnet': 'configs/body_2d_keypoint/topdown_heatmap/coco/hrnet_w48_coco_256x192.py',
        'resnet': 'configs/body_2d_keypoint/topdown_heatmap/coco/resnet_coco_256x192.py',
        'mobilenet': 'configs/body_2d_keypoint/topdown_heatmap/coco/mobilenetv2_coco_256x192.py',
        # wholebody: RTMPose-l trained on COCO-WholeBody (133 keypoints: body + hands + face)
        'wholebody': 'configs/wholebody_2d_keypoint/rtmpose/coco-wholebody/rtmpose-l_8xb32-270e_coco-wholebody-256x192.py',
    }
    
    if model not in configs:
        raise ValueError(
            f"Unknown model: {model}. "
            f"Supported models: {list(configs.keys())}"
        )
    
    return configs[model]


def _get_default_checkpoint(model: str) -> str:
    """Get default checkpoint path for a model.
    
    Args:
        model: Model name (e.g., 'hrnet', 'resnet')
    
    Returns:
        Model name or checkpoint file (MMPose will auto-download if needed)
    
    Raises:
        ValueError: If model is unknown
    """
    checkpoints = {
        'hrnet': 'hrnet_w48',
        'resnet': 'resnet50',
        'mobilenet': 'mobilenetv2',
        'wholebody': 'wholebody',  # MMPose shorthand — auto-downloads RTMPose-l weights
    }
    
    if model not in checkpoints:
        raise ValueError(
            f"Unknown model: {model}. "
            f"Supported models: {list(checkpoints.keys())}"
        )
    
    return checkpoints[model]


def _create_mediapipe_estimator(
    device: str = 'cpu',
    model_path: str = 'models/pose_landmarker_lite.task',
    **kwargs
) -> 'PoseEstimator':
    """Create a MediaPipe-based pose estimator.

    Args:
        device: Inference device (MediaPipe runs CPU-only; parameter accepted for API
            consistency but ignored).
        model_path: Path to the ``.task`` model file (pose_landmarker_lite.task).
        **kwargs: Additional arguments (ignored for forward-compatibility).

    Returns:
        Configured MediaPipePoseEstimator instance.

    Raises:
        ImportError: If mediapipe is not installed.
        FileNotFoundError: If the model file is missing.
        RuntimeError: If model loading fails.
    """
    try:
        from .mediapipe_impl import MediaPipePoseEstimator
    except ImportError as e:
        raise ImportError(
            "MediaPipe is not installed. Install it with: pip install mediapipe"
        ) from e

    try:
        return MediaPipePoseEstimator(model_path=model_path, device=device)
    except FileNotFoundError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to create MediaPipe estimator: {e}") from e


def _create_yolov8_estimator(
    model: str = 'yolov8n-pose',
    device: str = 'cpu',
    **kwargs
) -> 'PoseEstimator':
    """Create a YOLOv8-based pose estimator.

    Args:
        model: Model name or path (e.g., 'yolov8n-pose', 'yolov8l-pose').
        device: Device for inference ('cpu', 'cuda').
        **kwargs: Additional args.
        
    Returns:
        Configured YOLOv8PoseEstimator instance.
    """
    try:
        from .yolo_impl import YOLOv8PoseEstimator
        return YOLOv8PoseEstimator(model_name=model, device=device)
    except Exception as e:
        raise RuntimeError(f"Failed to create YOLOv8 estimator: {e}") from e

