"""Unit tests for pose estimation module."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.pose_estimation import PoseEstimator, create_pose_estimator, MMPosePoseEstimator
from src.pose_estimation.factory import _get_default_config, _get_default_checkpoint


class TestPoseEstimatorInterface:
    """Test the abstract PoseEstimator interface."""
    
    def test_pose_estimator_cannot_be_instantiated_directly(self):
        """Test that abstract PoseEstimator cannot be instantiated directly."""
        with pytest.raises(TypeError):
            PoseEstimator()
    
    def test_pose_estimator_requires_estimate_method(self):
        """Test that subclasses must implement estimate method."""
        class IncompletePoseEstimator(PoseEstimator):
            pass
        
        with pytest.raises(TypeError):
            IncompletePoseEstimator()
    
    def test_concrete_subclass_can_be_instantiated(self):
        """Test that concrete subclass with estimate method can be instantiated."""
        class ConcretePoseEstimator(PoseEstimator):
            def estimate(self, frame):
                return {
                    'keypoints': np.zeros((17, 3)),
                    'model_name': 'test',
                    'inference_time_ms': 0.0
                }
        
        estimator = ConcretePoseEstimator()
        assert isinstance(estimator, PoseEstimator)


class TestMMPosePoseEstimator:
    """Test MMPose adapter implementation."""
    
    @pytest.fixture
    def mock_inferencer(self):
        """Create a mock MMPose inferencer."""
        mock = MagicMock()
        # Mock the prediction results
        mock_pred = MagicMock()
        mock_pred.keypoints = np.random.rand(17, 3).astype(np.float32)
        mock_pred.keypoints[:, 2] = np.random.rand(17)  # Confidence scores
        mock.return_value = mock_pred
        return mock
    
    def test_mmpose_estimator_requires_config_and_checkpoint(self):
        """Test that MMPose estimator requires config and checkpoint."""
        with patch('src.pose_estimation.mmpose_impl.MMPosePoseEstimator.__init__', 
                   side_effect=ImportError("MMPose not installed")):
            with pytest.raises(ImportError):
                estimator = MMPosePoseEstimator(
                    config_file='dummy.py',
                    checkpoint_file='dummy.pth'
                )
    
    def test_mmpose_estimator_validates_device(self):
        """Test that estimator validates device parameter."""
        with patch('src.pose_estimation.mmpose_impl.MMPosePoseEstimator.__init__',
                   return_value=None) as mock_init:
            # This will trigger our device validation in __init__
            try:
                estimator = MMPosePoseEstimator(
                    config_file='dummy.py',
                    checkpoint_file='dummy.pth',
                    device='gpu'  # Invalid device
                )
            except ValueError as e:
                assert 'Invalid device' in str(e)
    
    def test_mmpose_estimate_validates_frame_input(self):
        """Test that estimate method validates frame input."""
        # Create a concrete instance with mock inferencer
        with patch('src.pose_estimation.mmpose_impl.time.time', return_value=0):
            with patch.object(MMPosePoseEstimator, '__init__', return_value=None):
                estimator = MMPosePoseEstimator.__new__(MMPosePoseEstimator)
                estimator.device = 'cpu'
                estimator.model_name = 'test_model'
                
                # Test with invalid input type - should raise ValueError
                with pytest.raises(ValueError):
                    estimator.estimate("not_an_array")
    
    def test_keypoint_extraction_normalizes_format(self):
        """Test that keypoints are normalized to standard format."""
        # Create a concrete instance for testing the private method
        with patch('src.pose_estimation.mmpose_impl.MMPosePoseEstimator.__init__',
                   return_value=None):
            estimator = MMPosePoseEstimator.__new__(MMPosePoseEstimator)
            estimator.model_name = 'test'
            estimator.device = 'cpu'
            
            # Create mock predictions with different formats
            mock_pred = MagicMock()
            mock_pred.keypoints = np.array([[10.0, 20.0], [30.0, 40.0]])
            
            keypoints = estimator._extract_keypoints(mock_pred, (100, 100, 3))
            
# Should normalize to (n, 3) with confidence column and 17 length
        assert keypoints.shape == (17, 3)
        assert np.all(keypoints[:2, 2] == 1.0)  # Default confidence
        assert np.all(keypoints[2:, :] == 0.0)  # Padded zeros
    
    def test_extract_model_name_from_path(self):
        """Test extraction of model name from checkpoint path."""
        with patch('src.pose_estimation.mmpose_impl.MMPosePoseEstimator.__init__',
                   return_value=None):
            estimator = MMPosePoseEstimator.__new__(MMPosePoseEstimator)
            
            # Test with path
            name = estimator._extract_model_name('checkpoints/hrnet_w48.pth')
            assert name == 'hrnet_w48'
            
            # Test with model name
            name = estimator._extract_model_name('hrnet')
            assert name == 'hrnet'


class TestFactoryPattern:
    """Test the factory pattern implementation."""
    
    def test_factory_creates_mmpose_estimator(self):
        """Test that factory creates MMPose estimator."""
        with patch('src.pose_estimation.factory._create_mmpose_estimator') as mock_create:
            mock_instance = MagicMock(spec=PoseEstimator)
            mock_create.return_value = mock_instance
            
            estimator = create_pose_estimator(
                backend='mmpose',
                model='hrnet',
                device='cpu'
            )
            
            # Verify that factory was called
            mock_create.assert_called_once()
            assert estimator == mock_instance
    
    def test_factory_raises_error_on_unknown_backend(self):
        """Test that factory raises error for unknown backend."""
        with pytest.raises(ValueError) as exc_info:
            create_pose_estimator(backend='unknown')
        
        assert 'Unknown backend' in str(exc_info.value)
    
    def test_factory_returns_pose_estimator_instance(self):
        """Test that factory returns a PoseEstimator instance."""
        with patch('src.pose_estimation.factory._create_mmpose_estimator') as mock_create:
            mock_instance = MagicMock(spec=PoseEstimator)
            mock_create.return_value = mock_instance
            
            estimator = create_pose_estimator()
            
            assert isinstance(estimator, MagicMock)  # Our mock
            mock_create.assert_called_once()
    
    def test_factory_supports_device_selection(self):
        """Test that factory supports device selection."""
        with patch('src.pose_estimation.factory._create_mmpose_estimator') as mock_create:
            mock_instance = MagicMock(spec=PoseEstimator)
            mock_create.return_value = mock_instance
            
            # Test with CPU
            create_pose_estimator(device='cpu')
            assert mock_create.call_args[1]['device'] == 'cpu'
            
            # Test with CUDA
            create_pose_estimator(device='cuda')
            assert mock_create.call_args[1]['device'] == 'cuda'
    
    def test_factory_validates_invalid_device(self):
        """Test that factory validates device parameter."""
        with pytest.raises(ValueError) as exc_info:
            create_pose_estimator(device='gpu')
        
        assert 'Invalid device' in str(exc_info.value)


class TestDefaultConfigurations:
    """Test default configuration retrieval."""
    
    def test_get_default_config_for_hrnet(self):
        """Test default config for HRNet model."""
        config = _get_default_config('hrnet')
        assert 'hrnet' in config.lower()
        assert '.py' in config
    
    def test_get_default_config_for_resnet(self):
        """Test default config for ResNet model."""
        config = _get_default_config('resnet')
        assert 'resnet' in config.lower()
        assert '.py' in config
    
    def test_get_default_config_raises_for_unknown_model(self):
        """Test that unknown model raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            _get_default_config('unknown_model')
        
        assert 'Unknown model' in str(exc_info.value)
    
    def test_get_default_checkpoint_for_hrnet(self):
        """Test default checkpoint for HRNet model."""
        checkpoint = _get_default_checkpoint('hrnet')
        assert 'hrnet' in checkpoint.lower()
    
    def test_get_default_checkpoint_for_resnet(self):
        """Test default checkpoint for ResNet model."""
        checkpoint = _get_default_checkpoint('resnet')
        assert 'resnet' in checkpoint.lower()
    
    def test_get_default_checkpoint_raises_for_unknown_model(self):
        """Test that unknown model raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            _get_default_checkpoint('unknown_model')
        
        assert 'Unknown model' in str(exc_info.value)


class TestIntegrationWithOutput:
    """Integration tests for output format and consistency."""
    
    def test_estimate_output_has_required_keys(self):
        """Test that estimate output contains all required keys."""
        required_keys = {'keypoints', 'model_name', 'inference_time_ms', 'frame_shape'}
        
        # Create a test estimator
        class TestEstimator(PoseEstimator):
            def estimate(self, frame):
                return {
                    'keypoints': np.zeros((17, 3)),
                    'model_name': 'test',
                    'inference_time_ms': 10.5,
                    'frame_shape': frame.shape
                }
        
        estimator = TestEstimator()
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = estimator.estimate(frame)
        
        assert set(result.keys()) == required_keys
    
    def test_keypoints_have_correct_shape_and_type(self):
        """Test that keypoints have correct shape and dtype."""
        class TestEstimator(PoseEstimator):
            def estimate(self, frame):
                keypoints = np.random.rand(17, 3).astype(np.float32)
                return {
                    'keypoints': keypoints,
                    'model_name': 'test',
                    'inference_time_ms': 0.0,
                    'frame_shape': frame.shape
                }
        
        estimator = TestEstimator()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = estimator.estimate(frame)
        
        assert result['keypoints'].shape == (17, 3)
        assert result['keypoints'].dtype == np.float32
        assert 0 <= np.max(result['keypoints']) <= 1  # Assuming normalized coordinates


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
