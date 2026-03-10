"""
Configuration and constants for AR Voxel Construction System
"""
import numpy as np

# Camera Settings
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# Voxel Grid Settings
GRID_SIZE = 20  # 20x20x20 voxel grid
VOXEL_SIZE = 30  # Size of each voxel in pixels when rendered
MAX_VOXELS = 1000  # Maximum number of voxels to prevent performance issues

# Color Palette (BGR format for OpenCV)
COLOR_PALETTE = [
    (255, 100, 100),   # Light Blue
    (100, 255, 100),   # Light Green
    (100, 100, 255),   # Light Red
    (255, 255, 100),   # Cyan
    (255, 100, 255),   # Magenta
    (100, 255, 255),   # Yellow
    (200, 200, 200),   # Light Gray
    (255, 255, 255),   # White
    (150, 0, 150),     # Purple
    (0, 165, 255),     # Orange
]

# Gesture Detection Thresholds
PINCH_THRESHOLD = 0.05  # Distance threshold to START pinch (stricter)
PINCH_RELEASE_THRESHOLD = 0.07  # Distance threshold to END pinch (more lenient - hysteresis)
PINCH_HOLD_TIME = 0.1  # Seconds pinch must be held before building starts (reduced for responsiveness)
MIN_GRID_MOVE_DISTANCE = 1  # Minimum grid cells to move before placing new voxel
PALM_PUSH_VELOCITY_THRESHOLD = 0.3  # Velocity threshold for palm push
PEACE_SIGN_THRESHOLD = 0.08  # Distance threshold for peace sign
ALL_FINGERS_PINCH_THRESHOLD = 0.15  # Threshold for all fingers pinched
THUMBS_UP_THRESHOLD = 0.7  # Confidence threshold for thumbs up

# Drag Settings
DRAG_MIN_DISTANCE = 0.02  # Minimum distance to register as drag movement
VOXEL_PLACEMENT_INTERVAL = 0.1  # Time interval between voxel placements during drag (seconds)

# Camera/View Settings
DEFAULT_ZOOM = 1.0
MIN_ZOOM = 0.3
MAX_ZOOM = 3.0
ZOOM_SPEED = 0.1

DEFAULT_ROTATION_Y = 0.0  # Rotation around Y-axis in degrees
ROTATION_SPEED = 3.0  # Degrees per frame when rotating

# 3D Projection Settings
FOV = 60  # Field of view in degrees
NEAR_PLANE = 0.1
FAR_PLANE = 100.0
CAMERA_DISTANCE = 15  # Distance of camera from origin

# UI Settings
UI_COLOR = (255, 255, 255)  # White
UI_FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
UI_FONT_SCALE = 0.6
UI_THICKNESS = 2

# Color Palette UI
PALETTE_POSITION = (50, 50)  # Top-left position
PALETTE_SWATCH_SIZE = 60
PALETTE_SPACING = 10
PALETTE_COLS = 5  # Number of color swatches per row

# Hand Landmark Drawing
HAND_COLOR = (0, 255, 0)  # Green
HAND_THICKNESS = 2
LANDMARK_RADIUS = 5

# Voxel Rendering
VOXEL_OUTLINE_COLOR = (50, 50, 50)  # Dark gray
VOXEL_OUTLINE_THICKNESS = 1
SHADING_FACTOR = 0.7  # How much to darken side faces

# Performance
HAND_DETECTION_CONFIDENCE = 0.7
HAND_TRACKING_CONFIDENCE = 0.5
MAX_NUM_HANDS = 2  # Track two hands for dual-hand gestures

# Cursor Settings
CURSOR_COLOR = (0, 255, 255)  # Yellow
CURSOR_SIZE = 10
CURSOR_THICKNESS = 2
