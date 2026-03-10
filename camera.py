"""
Camera management module for AR Voxel Construction System
"""
import cv2
from config import CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS


class Camera:
    """Manages webcam capture and frame processing"""
    
    def __init__(self):
        self.cap = None
        self.is_initialized = False
        
    def initialize(self):
        """Initialize the camera"""
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open camera")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        
        self.is_initialized = True
        print(f"Camera initialized: {CAMERA_WIDTH}x{CAMERA_HEIGHT} @ {CAMERA_FPS}fps")
        
    def read_frame(self):
        """
        Read a frame from the camera
        
        Returns:
            tuple: (success, frame) where frame is flipped horizontally for mirror effect
        """
        if not self.is_initialized:
            return False, None
            
        success, frame = self.cap.read()
        
        if success:
            # Flip horizontally for mirror effect (more intuitive for user)
            frame = cv2.flip(frame, 1)
            
        return success, frame
    
    def release(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            self.is_initialized = False
            print("Camera released")
    
    def __del__(self):
        """Cleanup on deletion"""
        self.release()
