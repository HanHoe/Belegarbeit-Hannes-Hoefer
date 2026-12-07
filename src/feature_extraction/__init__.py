"""Feature extraction modules for pose-based stroke classification."""

from .angle_calculator import AngleFeatureExtractor
from .angle_smoother import AngleSmoother
from .mirror_augmentation import apply_train_only_mirror_augmentation, mirror_feature_matrix
from .pose_feature_pipeline import PoseFeaturePipeline
from .temporal_aggregator import TemporalAggregator
from .trajectory_analyzer import TrajectoryFeatureExtractor
from .velocity_calculator import VelocityFeatureExtractor

__all__ = [
	"AngleFeatureExtractor",
	"AngleSmoother",
	"TemporalAggregator",
	"TrajectoryFeatureExtractor",
	"VelocityFeatureExtractor",
	"PoseFeaturePipeline",
	"mirror_feature_matrix",
	"apply_train_only_mirror_augmentation",
]
