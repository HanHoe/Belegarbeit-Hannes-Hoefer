"""Abstract base class for pose estimation backends."""

from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np


class PoseEstimator(ABC):
    """Abstract interface for pose estimation backends.
    
    Defines the contract that all pose estimation implementations must follow.
    This allows for interchangeable backends (MMPose, MediaPipe, etc.) while
    maintaining consistent output format across the application.
    """

    @abstractmethod
    def estimate(self, frame: np.ndarray) -> Dict[str, Any]:
        """Estimate pose keypoints from an image frame.
        
        Args:
            frame: Input image as numpy array with shape (H, W, 3) in BGR format
        
        Returns:
            Dictionary with the following structure:
            {
                'keypoints': np.ndarray,        # Shape (n, 3) where n is number of keypoints
                                                 # Each row: [x, y, confidence]
                                                 # Coordinates in pixel space (relative to input frame)
                                                 # Confidence in range [0.0, 1.0]
                'model_name': str,               # Name of the model used (e.g., 'hrnet', 'resnet')
                'inference_time_ms': float,      # Time taken for inference in milliseconds
                'frame_shape': tuple             # Original frame shape (H, W, 3)
            }
        
        Raises:
            ValueError: If frame is invalid (wrong shape, wrong dtype, etc.)
            RuntimeError: If model inference fails
        """
        pass

    def __repr__(self) -> str:
        """Return string representation of the pose estimator."""
        return f"{self.__class__.__name__}()"
