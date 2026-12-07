"""Pose visualization module for rendering keypoints, skeleton, angles, and confidence."""

import numpy as np
import cv2
from typing import Tuple, Dict, Optional


class PoseVisualizer:
    """Visualizer for pose estimation results.
    
    Renders keypoints, skeleton connections, joint angles, and confidence scores
    onto video frames for pose estimation analysis and debugging.
    
    Supports COCO 17-keypoint format and configurable visualization parameters.
    """
    
    # Default configuration
    kp_radius_default: int = 5
    line_width_default: int = 2
    confidence_threshold_default: float = 0.3
    font_size: float = 0.5
    
    # Color palette (BGR format for OpenCV)
    COLORS: Dict[str, Tuple[int, int, int]] = {
        'green': (0, 255, 0),
        'yellow': (0, 255, 255),
        'red': (0, 0, 255),
        'blue': (255, 200, 0),
        'white': (255, 255, 255),
        'black': (0, 0, 0),
    }
    
    # COCO skeleton connections (15 edges total as per COCO format)
    COCO_SKELETON_PAIRS: list = [
        (5, 6),    # shoulders
        (5, 7),    # left shoulder-elbow
        (7, 9),    # left elbow-wrist
        (6, 8),    # right shoulder-elbow
        (8, 10),   # right elbow-wrist
        (11, 12),  # hips
        (11, 13),  # left hip-knee
        (13, 15),  # left knee-ankle
        (12, 14),  # right hip-knee
        (14, 16),  # right knee-ankle
        (5, 11),   # left shoulder-hip
        (6, 12),   # right shoulder-hip
        (1, 2),    # eyes
        (0, 1),    # nose-left_eye
        (0, 2),    # nose-right_eye
        # Foot landmarks (MediaPipe Holistic only — skipped for 17-KP models)
        (15, 59),  # left ankle → left heel
        (59, 61),  # left heel  → left foot index
        (16, 60),  # right ankle → right heel
        (60, 62),  # right heel  → right foot index
    ]
    
    # Joint angles to calculate (index triplets: [p1, vertex, p2])
    JOINT_ANGLES: Dict[str, Tuple[int, int, int]] = {
        'left_elbow': (5, 7, 9),
        'right_elbow': (6, 8, 10),
        'left_knee': (11, 13, 15),
        'right_knee': (12, 14, 16),
        'left_shoulder': (1, 5, 7),
        'right_shoulder': (2, 6, 8),
    }
    
    def __init__(self):
        """Initialize the PoseVisualizer."""
        pass
    
    def render_keypoints(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        radius: int = 5,
        threshold: float = 0.3,
        show_labels: bool = True,
    ) -> np.ndarray:
        """Render keypoints on the frame.
        
        Args:
            frame: Input frame as numpy array (H, W, 3) in BGR format
            keypoints: Array of keypoints with shape (n, 3) where each row is [x, y, confidence]
            radius: Radius of keypoint circles in pixels
            threshold: Confidence threshold - keypoints below this are not drawn
            show_labels: Whether to show keypoint indices as text labels
        
        Returns:
            Frame with rendered keypoints
        """
        frame = frame.copy()
        
        if keypoints is None or len(keypoints) == 0:
            return frame
        
        for idx, kp in enumerate(keypoints):
            x, y, confidence = kp[0], kp[1], kp[2]
            
            # Skip if confidence is NaN or below threshold
            if np.isnan(confidence) or confidence < threshold:
                continue
            
            # Skip if coordinates are NaN
            if np.isnan(x) or np.isnan(y):
                continue
            
            # Convert to integer coordinates
            x, y = int(np.clip(x, 0, frame.shape[1] - 1)), int(np.clip(y, 0, frame.shape[0] - 1))
            
            # Calculate color based on confidence
            color = self._confidence_to_color(confidence)
            
            # Draw circle
            cv2.circle(frame, (x, y), radius, color, -1)
            
            # Draw label if requested
            if show_labels:
                cv2.putText(
                    frame,
                    str(idx),
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    self.COLORS['white'],
                    1,
                )
        
        return frame
    
    def render_skeleton(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        threshold: float = 0.3,
        line_width: int = 2,
        color: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """Render skeleton connections on the frame.
        
        Args:
            frame: Input frame as numpy array (H, W, 3) in BGR format
            keypoints: Array of keypoints with shape (n, 3) where each row is [x, y, confidence]
            threshold: Confidence threshold - connections are only drawn if both keypoints exceed this
            line_width: Width of skeleton lines in pixels
            color: RGB color tuple for skeleton lines (default: light blue)
        
        Returns:
            Frame with rendered skeleton
        """
        frame = frame.copy()
        
        if keypoints is None or len(keypoints) == 0:
            return frame
        
        if color is None:
            color = self.COLORS['blue']
        
        for p1_idx, p2_idx in self.COCO_SKELETON_PAIRS:
            # Check indices are valid
            if p1_idx >= len(keypoints) or p2_idx >= len(keypoints):
                continue
            
            p1 = keypoints[p1_idx]
            p2 = keypoints[p2_idx]
            
            x1, y1, conf1 = p1[0], p1[1], p1[2]
            x2, y2, conf2 = p2[0], p2[1], p2[2]
            
            # Skip if confidence is below threshold or NaN
            if np.isnan(conf1) or np.isnan(conf2) or conf1 < threshold or conf2 < threshold:
                continue
            
            # Skip if coordinates are NaN
            if np.isnan(x1) or np.isnan(y1) or np.isnan(x2) or np.isnan(y2):
                continue
            
            # Convert to integer coordinates and clip to frame bounds
            x1 = int(np.clip(x1, 0, frame.shape[1] - 1))
            y1 = int(np.clip(y1, 0, frame.shape[0] - 1))
            x2 = int(np.clip(x2, 0, frame.shape[1] - 1))
            y2 = int(np.clip(y2, 0, frame.shape[0] - 1))
            
            # Draw line
            cv2.line(frame, (x1, y1), (x2, y2), color, line_width)
        
        return frame
    
    def render_confidence(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        font_scale: float = 0.5,
        show: bool = True,
    ) -> np.ndarray:
        """Render confidence scores as text labels.
        
        Args:
            frame: Input frame as numpy array (H, W, 3) in BGR format
            keypoints: Array of keypoints with shape (n, 3) where each row is [x, y, confidence]
            font_scale: Font size scale for confidence text
            show: Whether to show confidence scores
        
        Returns:
            Frame with rendered confidence scores
        """
        frame = frame.copy()
        
        if not show or keypoints is None or len(keypoints) == 0:
            return frame
        
        for idx, kp in enumerate(keypoints):
            x, y, confidence = kp[0], kp[1], kp[2]
            
            # Skip if confidence is NaN or below threshold
            if np.isnan(confidence):
                continue
            
            # Skip if coordinates are NaN
            if np.isnan(x) or np.isnan(y):
                continue
            
            # Convert to integer coordinates and clip to frame bounds
            x = int(np.clip(x, 0, frame.shape[1] - 1))
            y = int(np.clip(y, 0, frame.shape[0] - 1))
            
            # Format confidence text
            conf_text = f"{confidence:.2f}"
            
            # Draw text with background
            cv2.putText(
                frame,
                conf_text,
                (x + 10, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                self.COLORS['white'],
                1,
            )
        
        return frame
    
    def render_joint_angles(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        threshold: float = 0.3,
        font_scale: float = 0.5,
    ) -> np.ndarray:
        """Render joint angles on the frame.
        
        Args:
            frame: Input frame as numpy array (H, W, 3) in BGR format
            keypoints: Array of keypoints with shape (n, 3) where each row is [x, y, confidence]
            threshold: Confidence threshold - angles are only calculated if all 3 keypoints exceed this
            font_scale: Font size scale for angle text
        
        Returns:
            Frame with rendered joint angles
        """
        frame = frame.copy()
        
        if keypoints is None or len(keypoints) == 0:
            return frame
        
        for angle_name, (p1_idx, vertex_idx, p2_idx) in self.JOINT_ANGLES.items():
            # Check indices are valid
            if p1_idx >= len(keypoints) or vertex_idx >= len(keypoints) or p2_idx >= len(keypoints):
                continue
            
            p1 = keypoints[p1_idx]
            vertex = keypoints[vertex_idx]
            p2 = keypoints[p2_idx]
            
            x1, y1, conf1 = p1[0], p1[1], p1[2]
            xv, yv, confv = vertex[0], vertex[1], vertex[2]
            x2, y2, conf2 = p2[0], p2[1], p2[2]
            
            # Skip if confidence is below threshold or NaN
            if (np.isnan(conf1) or np.isnan(confv) or np.isnan(conf2) or
                conf1 < threshold or confv < threshold or conf2 < threshold):
                continue
            
            # Skip if coordinates are NaN
            if (np.isnan(x1) or np.isnan(y1) or np.isnan(xv) or np.isnan(yv) or
                np.isnan(x2) or np.isnan(y2)):
                continue
            
            # Calculate angle
            angle = self._calculate_angle(
                (x1, y1),
                (xv, yv),
                (x2, y2)
            )
            
            # Convert vertex position to frame coordinates for text placement
            xv = int(np.clip(xv, 0, frame.shape[1] - 1))
            yv = int(np.clip(yv, 0, frame.shape[0] - 1))
            
            # Format angle text
            angle_text = f"{angle:.0f}°"
            
            # Draw angle text
            cv2.putText(
                frame,
                angle_text,
                (xv - 20, yv - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                self.COLORS['white'],
                1,
            )
        
        return frame
    
    def _confidence_to_color(self, confidence: float) -> Tuple[int, int, int]:
        """Convert confidence score to BGR color.
        
        Args:
            confidence: Confidence value in range [0.0, 1.0]
        
        Returns:
            BGR color tuple
        """
        if confidence > 0.7:
            return self.COLORS['green']
        elif confidence > 0.4:
            return self.COLORS['yellow']
        else:
            return self.COLORS['red']
    
    def _calculate_angle(
        self,
        p1: Tuple[float, float],
        vertex: Tuple[float, float],
        p2: Tuple[float, float],
    ) -> float:
        """Calculate angle at vertex formed by p1-vertex-p2.
        
        Args:
            p1: First point coordinates (x, y)
            vertex: Vertex point coordinates (x, y)
            p2: Second point coordinates (x, y)
        
        Returns:
            Angle in degrees
        """
        # Convert to numpy arrays
        p1 = np.array(p1, dtype=np.float32)
        vertex = np.array(vertex, dtype=np.float32)
        p2 = np.array(p2, dtype=np.float32)
        
        # Calculate vectors
        v1 = p1 - vertex
        v2 = p2 - vertex
        
        # Calculate angle using dot product and arccos
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        # Handle edge case where norm is zero
        if norm_v1 < 1e-6 or norm_v2 < 1e-6:
            return 0.0
        
        # Calculate cosine of angle
        cosine_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
        
        # Clip to [-1, 1] to handle numerical errors
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        
        # Calculate angle in radians and convert to degrees
        angle_rad = np.arccos(cosine_angle)
        angle_deg = np.degrees(angle_rad)
        
        return float(angle_deg)
