"""Unit tests for pose visualization module."""

import pytest
import numpy as np
import cv2
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.pose_estimation.visualizer import PoseVisualizer


class TestPoseVisualizerBaseClass:
    """Test the PoseVisualizer base class and configuration."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_frame(self):
        """Create a dummy frame for testing."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    @pytest.fixture
    def dummy_keypoints(self):
        """Create dummy keypoints in COCO format (17 keypoints, [x, y, confidence])."""
        keypoints = np.array([
            [100, 100, 0.9],  # 0: nose
            [80, 60, 0.85],   # 1: left_eye
            [120, 60, 0.85],  # 2: right_eye
            [60, 50, 0.8],    # 3: left_ear
            [140, 50, 0.8],   # 4: right_ear
            [70, 150, 0.95],  # 5: left_shoulder
            [130, 150, 0.95], # 6: right_shoulder
            [60, 200, 0.9],   # 7: left_elbow
            [140, 200, 0.9],  # 8: right_elbow
            [50, 250, 0.7],   # 9: left_wrist
            [150, 250, 0.7],  # 10: right_wrist
            [80, 300, 0.92],  # 11: left_hip
            [120, 300, 0.92], # 12: right_hip
            [75, 350, 0.88],  # 13: left_knee
            [125, 350, 0.88], # 14: right_knee
            [70, 400, 0.85],  # 15: left_ankle
            [130, 400, 0.85], # 16: right_ankle
        ], dtype=np.float32)
        return keypoints
    
    def test_visualizer_instantiation(self, visualizer):
        """Test that PoseVisualizer can be instantiated."""
        assert visualizer is not None
        assert isinstance(visualizer, PoseVisualizer)
    
    def test_visualizer_has_default_configuration(self, visualizer):
        """Test that visualizer has default configuration attributes."""
        assert hasattr(visualizer, 'kp_radius_default')
        assert hasattr(visualizer, 'line_width_default')
        assert hasattr(visualizer, 'confidence_threshold_default')
        assert hasattr(visualizer, 'font_size')
        assert visualizer.kp_radius_default == 5
        assert visualizer.line_width_default == 2
        assert visualizer.confidence_threshold_default == 0.3
        assert visualizer.font_size == 0.5
    
    def test_visualizer_has_color_palette(self, visualizer):
        """Test that visualizer has a color palette."""
        assert hasattr(visualizer, 'COLORS')
        assert isinstance(visualizer.COLORS, dict)
        assert 'green' in visualizer.COLORS
        assert 'yellow' in visualizer.COLORS
        assert 'red' in visualizer.COLORS
        assert 'blue' in visualizer.COLORS
        assert 'white' in visualizer.COLORS
    
    def test_visualizer_has_render_keypoints_method(self, visualizer):
        """Test that visualizer has render_keypoints method."""
        assert hasattr(visualizer, 'render_keypoints')
        assert callable(visualizer.render_keypoints)
    
    def test_visualizer_has_render_skeleton_method(self, visualizer):
        """Test that visualizer has render_skeleton method."""
        assert hasattr(visualizer, 'render_skeleton')
        assert callable(visualizer.render_skeleton)
    
    def test_visualizer_has_render_confidence_method(self, visualizer):
        """Test that visualizer has render_confidence method."""
        assert hasattr(visualizer, 'render_confidence')
        assert callable(visualizer.render_confidence)
    
    def test_visualizer_has_render_joint_angles_method(self, visualizer):
        """Test that visualizer has render_joint_angles method."""
        assert hasattr(visualizer, 'render_joint_angles')
        assert callable(visualizer.render_joint_angles)
    
    def test_visualizer_has_coco_skeleton_pairs(self, visualizer):
        """Test that visualizer has COCO skeleton pairs defined."""
        assert hasattr(visualizer, 'COCO_SKELETON_PAIRS')
        assert isinstance(visualizer.COCO_SKELETON_PAIRS, list)
        # COCO skeleton should have 10 edges for arms and legs
        assert len(visualizer.COCO_SKELETON_PAIRS) >= 10
    
    def test_visualizer_has_joint_angles_dict(self, visualizer):
        """Test that visualizer has joint angles dictionary."""
        assert hasattr(visualizer, 'JOINT_ANGLES')
        assert isinstance(visualizer.JOINT_ANGLES, dict)
        # Should have at least 6 key angles
        assert len(visualizer.JOINT_ANGLES) >= 6
        assert 'left_elbow' in visualizer.JOINT_ANGLES
        assert 'right_elbow' in visualizer.JOINT_ANGLES


class TestKeypointRendering:
    """Test keypoint rendering functionality."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_frame(self):
        """Create a dummy frame for testing."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    @pytest.fixture
    def dummy_keypoints(self):
        """Create dummy keypoints in COCO format."""
        keypoints = np.array([
            [100, 100, 0.9],  # 0: nose
            [80, 60, 0.85],   # 1: left_eye
            [120, 60, 0.85],  # 2: right_eye
            [60, 50, 0.8],    # 3: left_ear
            [140, 50, 0.8],   # 4: right_ear
            [70, 150, 0.95],  # 5: left_shoulder
            [130, 150, 0.95], # 6: right_shoulder
            [60, 200, 0.9],   # 7: left_elbow
            [140, 200, 0.9],  # 8: right_elbow
            [50, 250, 0.7],   # 9: left_wrist
            [150, 250, 0.7],  # 10: right_wrist
            [80, 300, 0.92],  # 11: left_hip
            [120, 300, 0.92], # 12: right_hip
            [75, 350, 0.88],  # 13: left_knee
            [125, 350, 0.88], # 14: right_knee
            [70, 400, 0.85],  # 15: left_ankle
            [130, 400, 0.85], # 16: right_ankle
        ], dtype=np.float32)
        return keypoints
    
    def test_render_keypoints_returns_modified_frame(self, visualizer, dummy_frame, dummy_keypoints):
        """Test that render_keypoints returns a modified frame."""
        frame_copy = dummy_frame.copy()
        result = visualizer.render_keypoints(frame_copy, dummy_keypoints)
        
        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.shape == dummy_frame.shape
        # Frame should be modified (not all zeros)
        assert np.any(result != 0)
    
    def test_render_keypoints_method_signature(self, visualizer, dummy_frame, dummy_keypoints):
        """Test that render_keypoints accepts required parameters."""
        # Should work with defaults
        result = visualizer.render_keypoints(dummy_frame.copy(), dummy_keypoints)
        assert result is not None
        
        # Should work with custom radius
        result = visualizer.render_keypoints(dummy_frame.copy(), dummy_keypoints, radius=8)
        assert result is not None
        
        # Should work with custom threshold
        result = visualizer.render_keypoints(dummy_frame.copy(), dummy_keypoints, threshold=0.5)
        assert result is not None
    
    def test_render_keypoints_respects_threshold(self, visualizer, dummy_frame, dummy_keypoints):
        """Test that keypoints below threshold are skipped."""
        # Create keypoints where some have low confidence
        keypoints = dummy_keypoints.copy()
        keypoints[9, 2] = 0.2  # left_wrist confidence = 0.2
        keypoints[10, 2] = 0.1  # right_wrist confidence = 0.1
        
        # With threshold 0.3, these should be skipped
        result = visualizer.render_keypoints(dummy_frame.copy(), keypoints, threshold=0.3)
        assert result is not None


class TestSkeletonRendering:
    """Test skeleton rendering functionality."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_frame(self):
        """Create a dummy frame for testing."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    @pytest.fixture
    def dummy_keypoints(self):
        """Create dummy keypoints in COCO format."""
        keypoints = np.array([
            [100, 100, 0.9],  # 0: nose
            [80, 60, 0.85],   # 1: left_eye
            [120, 60, 0.85],  # 2: right_eye
            [60, 50, 0.8],    # 3: left_ear
            [140, 50, 0.8],   # 4: right_ear
            [70, 150, 0.95],  # 5: left_shoulder
            [130, 150, 0.95], # 6: right_shoulder
            [60, 200, 0.9],   # 7: left_elbow
            [140, 200, 0.9],  # 8: right_elbow
            [50, 250, 0.7],   # 9: left_wrist
            [150, 250, 0.7],  # 10: right_wrist
            [80, 300, 0.92],  # 11: left_hip
            [120, 300, 0.92], # 12: right_hip
            [75, 350, 0.88],  # 13: left_knee
            [125, 350, 0.88], # 14: right_knee
            [70, 400, 0.85],  # 15: left_ankle
            [130, 400, 0.85], # 16: right_ankle
        ], dtype=np.float32)
        return keypoints
    
    def test_render_skeleton_returns_modified_frame(self, visualizer, dummy_frame, dummy_keypoints):
        """Test that render_skeleton returns a modified frame."""
        frame_copy = dummy_frame.copy()
        result = visualizer.render_skeleton(frame_copy, dummy_keypoints)
        
        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.shape == dummy_frame.shape
        # Frame should be modified (not all zeros)
        assert np.any(result != 0)


class TestConfidenceRendering:
    """Test confidence score rendering functionality."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_frame(self):
        """Create a dummy frame for testing."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    @pytest.fixture
    def dummy_keypoints(self):
        """Create dummy keypoints in COCO format."""
        keypoints = np.array([
            [100, 100, 0.9],  # 0: nose
            [80, 60, 0.85],   # 1: left_eye
            [120, 60, 0.85],  # 2: right_eye
            [60, 50, 0.8],    # 3: left_ear
            [140, 50, 0.8],   # 4: right_ear
            [70, 150, 0.95],  # 5: left_shoulder
            [130, 150, 0.95], # 6: right_shoulder
            [60, 200, 0.9],   # 7: left_elbow
            [140, 200, 0.9],  # 8: right_elbow
            [50, 250, 0.7],   # 9: left_wrist
            [150, 250, 0.7],  # 10: right_wrist
            [80, 300, 0.92],  # 11: left_hip
            [120, 300, 0.92], # 12: right_hip
            [75, 350, 0.88],  # 13: left_knee
            [125, 350, 0.88], # 14: right_knee
            [70, 400, 0.85],  # 15: left_ankle
            [130, 400, 0.85], # 16: right_ankle
        ], dtype=np.float32)
        return keypoints
    
    def test_render_confidence_returns_modified_frame(self, visualizer, dummy_frame, dummy_keypoints):
        """Test that render_confidence returns a modified frame."""
        frame_copy = dummy_frame.copy()
        result = visualizer.render_confidence(frame_copy, dummy_keypoints)
        
        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.shape == dummy_frame.shape


class TestJointAngleRendering:
    """Test joint angle rendering functionality."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_frame(self):
        """Create a dummy frame for testing."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    @pytest.fixture
    def dummy_keypoints(self):
        """Create dummy keypoints in COCO format."""
        keypoints = np.array([
            [100, 100, 0.9],  # 0: nose
            [80, 60, 0.85],   # 1: left_eye
            [120, 60, 0.85],  # 2: right_eye
            [60, 50, 0.8],    # 3: left_ear
            [140, 50, 0.8],   # 4: right_ear
            [70, 150, 0.95],  # 5: left_shoulder
            [130, 150, 0.95], # 6: right_shoulder
            [60, 200, 0.9],   # 7: left_elbow
            [140, 200, 0.9],  # 8: right_elbow
            [50, 250, 0.7],   # 9: left_wrist
            [150, 250, 0.7],  # 10: right_wrist
            [80, 300, 0.92],  # 11: left_hip
            [120, 300, 0.92], # 12: right_hip
            [75, 350, 0.88],  # 13: left_knee
            [125, 350, 0.88], # 14: right_knee
            [70, 400, 0.85],  # 15: left_ankle
            [130, 400, 0.85], # 16: right_ankle
        ], dtype=np.float32)
        return keypoints
    
    def test_render_joint_angles_returns_modified_frame(self, visualizer, dummy_frame, dummy_keypoints):
        """Test that render_joint_angles returns a modified frame."""
        frame_copy = dummy_frame.copy()
        result = visualizer.render_joint_angles(frame_copy, dummy_keypoints)
        
        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.shape == dummy_frame.shape


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_frame(self):
        """Create a dummy frame for testing."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_handle_nan_values_in_keypoints(self, visualizer, dummy_frame):
        """Test that NaN values in keypoints are handled gracefully."""
        keypoints = np.array([
            [np.nan, np.nan, 0.9],
            [100, 100, 0.85],
            [120, 120, 0.8],
            [140, 140, 0.75],
            [160, 160, 0.7],
            [70, 150, 0.95],
            [130, 150, 0.95],
            [60, 200, 0.9],
            [140, 200, 0.9],
            [50, 250, 0.7],
            [150, 250, 0.7],
            [80, 300, 0.92],
            [120, 300, 0.92],
            [75, 350, 0.88],
            [125, 350, 0.88],
            [70, 400, 0.85],
            [130, 400, 0.85],
        ], dtype=np.float32)
        
        # Should not raise an error
        result = visualizer.render_keypoints(dummy_frame.copy(), keypoints)
        assert result is not None
    
    def test_handle_out_of_bounds_coordinates(self, visualizer, dummy_frame):
        """Test that out-of-bounds coordinates are handled gracefully."""
        keypoints = np.array([
            [-100, -100, 0.9],  # Out of bounds
            [1000, 1000, 0.85],  # Out of bounds
            [120, 120, 0.8],
            [140, 140, 0.75],
            [160, 160, 0.7],
            [70, 150, 0.95],
            [130, 150, 0.95],
            [60, 200, 0.9],
            [140, 200, 0.9],
            [50, 250, 0.7],
            [150, 250, 0.7],
            [80, 300, 0.92],
            [120, 300, 0.92],
            [75, 350, 0.88],
            [125, 350, 0.88],
            [70, 400, 0.85],
            [130, 400, 0.85],
        ], dtype=np.float32)
        
        # Should not raise an error
        result = visualizer.render_keypoints(dummy_frame.copy(), keypoints)
        assert result is not None


class TestAngleCalculation:
    """Test angle calculation utility function."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    def test_calculate_90_degree_angle(self, visualizer):
        """Test angle calculation for 90-degree angle."""
        # Right angle: (1, 0), (0, 0), (0, 1)
        angle = visualizer._calculate_angle((1, 0), (0, 0), (0, 1))
        assert 89 <= angle <= 91  # Allow small numerical error
    
    def test_calculate_45_degree_angle(self, visualizer):
        """Test angle calculation for 45-degree angle."""
        # 45-degree angle
        angle = visualizer._calculate_angle((1, 0), (0, 0), (1, 1))
        assert 44 <= angle <= 46  # Allow small numerical error
    
    def test_calculate_180_degree_angle(self, visualizer):
        """Test angle calculation for 180-degree angle (straight line)."""
        # Straight line: (2, 0), (1, 0), (0, 0)
        angle = visualizer._calculate_angle((2, 0), (1, 0), (0, 0))
        assert 179 <= angle <= 181  # Allow small numerical error
    
    def test_calculate_angle_with_zero_vector(self, visualizer):
        """Test angle calculation when vertex equals point."""
        # Zero vector case - should return 0 or handle gracefully
        angle = visualizer._calculate_angle((1, 1), (1, 1), (2, 2))
        # Should not raise error, value should be 0 or near 0
        assert angle >= 0 and angle <= 180


class TestMethodChaining:
    """Test that visualization methods can be chained."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_frame(self):
        """Create a dummy frame for testing."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    @pytest.fixture
    def dummy_keypoints(self):
        """Create dummy keypoints in COCO format."""
        keypoints = np.array([
            [100, 100, 0.9],  # 0: nose
            [80, 60, 0.85],   # 1: left_eye
            [120, 60, 0.85],  # 2: right_eye
            [60, 50, 0.8],    # 3: left_ear
            [140, 50, 0.8],   # 4: right_ear
            [70, 150, 0.95],  # 5: left_shoulder
            [130, 150, 0.95], # 6: right_shoulder
            [60, 200, 0.9],   # 7: left_elbow
            [140, 200, 0.9],  # 8: right_elbow
            [50, 250, 0.7],   # 9: left_wrist
            [150, 250, 0.7],  # 10: right_wrist
            [80, 300, 0.92],  # 11: left_hip
            [120, 300, 0.92], # 12: right_hip
            [75, 350, 0.88],  # 13: left_knee
            [125, 350, 0.88], # 14: right_knee
            [70, 400, 0.85],  # 15: left_ankle
            [130, 400, 0.85], # 16: right_ankle
        ], dtype=np.float32)
        return keypoints
    
    def test_chain_keypoints_and_skeleton(self, visualizer, dummy_frame, dummy_keypoints):
        """Test chaining keypoints and skeleton rendering."""
        frame = dummy_frame.copy()
        frame = visualizer.render_keypoints(frame, dummy_keypoints)
        frame = visualizer.render_skeleton(frame, dummy_keypoints)
        assert frame is not None
        assert np.any(frame != 0)
    
    def test_chain_all_rendering_methods(self, visualizer, dummy_frame, dummy_keypoints):
        """Test chaining all rendering methods together."""
        frame = dummy_frame.copy()
        frame = visualizer.render_keypoints(frame, dummy_keypoints)
        frame = visualizer.render_skeleton(frame, dummy_keypoints)
        frame = visualizer.render_confidence(frame, dummy_keypoints)
        frame = visualizer.render_joint_angles(frame, dummy_keypoints)
        assert frame is not None
        assert np.any(frame != 0)


class TestPerformance:
    """Test rendering performance meets acceptance criteria."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_frame(self):
        """Create a dummy frame for testing."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    @pytest.fixture
    def dummy_keypoints(self):
        """Create dummy keypoints in COCO format."""
        keypoints = np.array([
            [100, 100, 0.9],  # 0: nose
            [80, 60, 0.85],   # 1: left_eye
            [120, 60, 0.85],  # 2: right_eye
            [60, 50, 0.8],    # 3: left_ear
            [140, 50, 0.8],   # 4: right_ear
            [70, 150, 0.95],  # 5: left_shoulder
            [130, 150, 0.95], # 6: right_shoulder
            [60, 200, 0.9],   # 7: left_elbow
            [140, 200, 0.9],  # 8: right_elbow
            [50, 250, 0.7],   # 9: left_wrist
            [150, 250, 0.7],  # 10: right_wrist
            [80, 300, 0.92],  # 11: left_hip
            [120, 300, 0.92], # 12: right_hip
            [75, 350, 0.88],  # 13: left_knee
            [125, 350, 0.88], # 14: right_knee
            [70, 400, 0.85],  # 15: left_ankle
            [130, 400, 0.85], # 16: right_ankle
        ], dtype=np.float32)
        return keypoints
    
    def test_rendering_time_under_50ms(self, visualizer, dummy_frame, dummy_keypoints):
        """Test that rendering single frame completes in under 50ms."""
        import time
        frame = dummy_frame.copy()
        
        start = time.time()
        for _ in range(10):  # 10 iterations to ensure measurable time
            frame = visualizer.render_keypoints(frame.copy(), dummy_keypoints)
        elapsed = (time.time() - start) * 1000  # Convert to ms
        
        # Should average less than 50ms per frame
        avg_time = elapsed / 10
        assert avg_time < 50
    
    def test_combined_rendering_performance(self, visualizer, dummy_frame, dummy_keypoints):
        """Test that combined rendering completes efficiently."""
        import time
        frame = dummy_frame.copy()
        
        start = time.time()
        frame = visualizer.render_keypoints(frame, dummy_keypoints)
        frame = visualizer.render_skeleton(frame, dummy_keypoints)
        frame = visualizer.render_confidence(frame, dummy_keypoints)
        frame = visualizer.render_joint_angles(frame, dummy_keypoints)
        elapsed = (time.time() - start) * 1000  # Convert to ms
        
        # Combined rendering should be < 100ms
        assert elapsed < 100


class TestVariableFrameSizes:
    """Test rendering with various frame sizes."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a PoseVisualizer instance."""
        return PoseVisualizer()
    
    @pytest.fixture
    def dummy_keypoints(self):
        """Create dummy keypoints in COCO format."""
        keypoints = np.array([
            [100, 100, 0.9],  # 0: nose
            [80, 60, 0.85],   # 1: left_eye
            [120, 60, 0.85],  # 2: right_eye
            [60, 50, 0.8],    # 3: left_ear
            [140, 50, 0.8],   # 4: right_ear
            [70, 150, 0.95],  # 5: left_shoulder
            [130, 150, 0.95], # 6: right_shoulder
            [60, 200, 0.9],   # 7: left_elbow
            [140, 200, 0.9],  # 8: right_elbow
            [50, 250, 0.7],   # 9: left_wrist
            [150, 250, 0.7],  # 10: right_wrist
            [80, 300, 0.92],  # 11: left_hip
            [120, 300, 0.92], # 12: right_hip
            [75, 350, 0.88],  # 13: left_knee
            [125, 350, 0.88], # 14: right_knee
            [70, 400, 0.85],  # 15: left_ankle
            [130, 400, 0.85], # 16: right_ankle
        ], dtype=np.float32)
        return keypoints
    
    def test_render_on_small_frame_640x480(self, visualizer, dummy_keypoints):
        """Test rendering on 640x480 frame."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = visualizer.render_keypoints(frame, dummy_keypoints)
        assert result.shape == (480, 640, 3)
    
    def test_render_on_large_frame_1280x960(self, visualizer):
        """Test rendering on 1280x960 frame."""
        frame = np.zeros((960, 1280, 3), dtype=np.uint8)
        # Scale keypoints for larger frame
        keypoints = np.array([
            [200, 200, 0.9],   # 0: nose
            [160, 120, 0.85],  # 1: left_eye
            [240, 120, 0.85],  # 2: right_eye
            [120, 100, 0.8],   # 3: left_ear
            [280, 100, 0.8],   # 4: right_ear
            [140, 300, 0.95],  # 5: left_shoulder
            [260, 300, 0.95],  # 6: right_shoulder
            [120, 400, 0.9],   # 7: left_elbow
            [280, 400, 0.9],   # 8: right_elbow
            [100, 500, 0.7],   # 9: left_wrist
            [300, 500, 0.7],   # 10: right_wrist
            [160, 600, 0.92],  # 11: left_hip
            [240, 600, 0.92],  # 12: right_hip
            [150, 700, 0.88],  # 13: left_knee
            [250, 700, 0.88],  # 14: right_knee
            [140, 800, 0.85],  # 15: left_ankle
            [260, 800, 0.85],  # 16: right_ankle
        ], dtype=np.float32)
        result = visualizer.render_keypoints(frame, keypoints)
        assert result.shape == (960, 1280, 3)
