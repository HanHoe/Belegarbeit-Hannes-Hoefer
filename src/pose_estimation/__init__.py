"""Pose estimation module with adapter pattern for pluggable backends."""

from .pose_estimator import PoseEstimator
from .factory import create_pose_estimator
from .mmpose_impl import MMPosePoseEstimator
from .visualizer import PoseVisualizer

__all__ = ['PoseEstimator', 'create_pose_estimator', 'MMPosePoseEstimator', 'PoseVisualizer']
