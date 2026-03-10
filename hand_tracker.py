"""
Hand tracking and gesture recognition using MediaPipe
"""
import cv2
import mediapipe as mp
import numpy as np
from config import (
    HAND_DETECTION_CONFIDENCE, HAND_TRACKING_CONFIDENCE, MAX_NUM_HANDS,
    PINCH_THRESHOLD, PINCH_RELEASE_THRESHOLD, PALM_PUSH_VELOCITY_THRESHOLD, PEACE_SIGN_THRESHOLD,
    ALL_FINGERS_PINCH_THRESHOLD, THUMBS_UP_THRESHOLD
)


class HandTracker:
    """Tracks hands and recognizes gestures using MediaPipe"""
    
    # Finger tip and base landmark indices
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20
    
    THUMB_BASE = 2
    INDEX_BASE = 5
    MIDDLE_BASE = 9
    RING_BASE = 13
    PINKY_BASE = 17
    
    WRIST = 0
    PALM_BASE = 0
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=HAND_DETECTION_CONFIDENCE,
            min_tracking_confidence=HAND_TRACKING_CONFIDENCE
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Gesture state tracking
        self.previous_hand_position = None
        self.is_pinching = False
        self.pinch_start_position = None
        
        # Pinch state for hysteresis (prevents jitter at threshold boundary)
        self.is_currently_pinching = False
        
    def process_frame(self, frame):
        """
        Process a frame to detect hands
        
        Args:
            frame: BGR image from camera
            
        Returns:
            results: MediaPipe hand detection results
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        return results
    
    def get_hand_landmarks(self, results):
        """
        Extract hand landmarks from results
        
        Args:
            results: MediaPipe hand detection results
            
        Returns:
            dict: Dictionary with 'left' and 'right' hand landmarks if detected
        """
        hands = {'left': None, 'right': None}
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for i, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                # MediaPipe returns "Left" for right hand and "Right" for left hand (mirrored)
                label = handedness.classification[0].label
                if label == "Left":  # This is actually right hand
                    hands['right'] = hand_landmarks
                elif label == "Right":  # This is actually left hand
                    hands['left'] = hand_landmarks
        
        return hands
    
    def draw_hand_landmarks(self, frame, results):
        """Draw hand landmarks on the frame"""
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS
                )
    
    def get_landmark_position(self, landmarks, landmark_id):
        """
        Get 3D position of a specific landmark
        
        Args:
            landmarks: Hand landmarks object
            landmark_id: Index of the landmark
            
        Returns:
            tuple: (x, y, z) normalized coordinates
        """
        landmark = landmarks.landmark[landmark_id]
        return (landmark.x, landmark.y, landmark.z)
    
    def calculate_distance(self, pos1, pos2):
        """Calculate Euclidean distance between two 3D points"""
        return np.sqrt(sum((a - b) ** 2 for a, b in zip(pos1, pos2)))
    
    def detect_pinch(self, landmarks):
        """
        Detect pinch gesture with hysteresis for stability.
        Uses different thresholds for starting vs releasing pinch.
        
        Returns:
            tuple: (is_pinching, pinch_position)
        """
        thumb_tip = self.get_landmark_position(landmarks, self.THUMB_TIP)
        index_tip = self.get_landmark_position(landmarks, self.INDEX_TIP)
        
        distance = self.calculate_distance(thumb_tip, index_tip)
        
        # Hysteresis: stricter threshold to START pinch, lenient to MAINTAIN
        if self.is_currently_pinching:
            # Currently pinching - use release threshold (more lenient)
            is_pinching = distance < PINCH_RELEASE_THRESHOLD
        else:
            # Not pinching - use start threshold (stricter)
            is_pinching = distance < PINCH_THRESHOLD
        
        # Update state
        self.is_currently_pinching = is_pinching
        
        if is_pinching:
            # Pinch position is midpoint between thumb and index
            pinch_pos = tuple((a + b) / 2 for a, b in zip(thumb_tip, index_tip))
            return True, pinch_pos
        
        return False, None
    
    def detect_palm_push(self, landmarks):
        """
        Detect palm push gesture (open palm moving forward/away from camera)
        
        Returns:
            tuple: (is_pushing, push_direction)
        """
        # Get palm center (wrist position)
        palm_pos = self.get_landmark_position(landmarks, self.WRIST)
        
        # Check if all fingers are extended (open palm)
        is_open_palm = self._is_palm_open(landmarks)
        
        if not is_open_palm:
            self.previous_hand_position = None
            return False, None
        
        # Calculate velocity in Z direction (depth)
        if self.previous_hand_position is not None:
            z_velocity = palm_pos[2] - self.previous_hand_position[2]
            
            # Pushing away from camera (z increases)
            if z_velocity > PALM_PUSH_VELOCITY_THRESHOLD:
                self.previous_hand_position = palm_pos
                return True, "away"
            # Pulling toward camera (z decreases) - also treat as push
            elif z_velocity < -PALM_PUSH_VELOCITY_THRESHOLD:
                self.previous_hand_position = palm_pos
                return True, "toward"
        
        self.previous_hand_position = palm_pos
        return False, None
    
    def detect_peace_sign(self, landmarks):
        """
        Detect peace sign (index and middle fingers extended, others closed)
        
        Returns:
            bool: True if peace sign detected
        """
        # Check if index and middle fingers are extended
        index_extended = self._is_finger_extended(landmarks, self.INDEX_TIP, self.INDEX_BASE)
        middle_extended = self._is_finger_extended(landmarks, self.MIDDLE_TIP, self.MIDDLE_BASE)
        
        # Check if ring and pinky are NOT extended
        ring_extended = self._is_finger_extended(landmarks, self.RING_TIP, self.RING_BASE)
        pinky_extended = self._is_finger_extended(landmarks, self.PINKY_TIP, self.PINKY_BASE)
        
        # Peace sign: index and middle up, ring and pinky down
        is_peace = index_extended and middle_extended and not ring_extended and not pinky_extended
        
        return is_peace
    
    def detect_all_fingers_pinch(self, landmarks):
        """
        Detect all fingers pinched together or spread apart
        
        Returns:
            str: "pinch_in" if all fingers together, "pinch_out" if spread, None otherwise
        """
        # Get all fingertip positions
        thumb_tip = self.get_landmark_position(landmarks, self.THUMB_TIP)
        index_tip = self.get_landmark_position(landmarks, self.INDEX_TIP)
        middle_tip = self.get_landmark_position(landmarks, self.MIDDLE_TIP)
        ring_tip = self.get_landmark_position(landmarks, self.RING_TIP)
        pinky_tip = self.get_landmark_position(landmarks, self.PINKY_TIP)
        
        # Calculate center point of all fingertips
        center = tuple(sum(coords) / 5 for coords in zip(
            thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip
        ))
        
        # Calculate maximum distance from center (more reliable than average)
        max_distance = max(
            self.calculate_distance(tip, center)
            for tip in [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
        )
        
        # All fingers pinched together (tighter threshold)
        if max_distance < 0.05:  # Very tight pinch
            return "pinch_in"
        # All fingers spread apart (looser threshold)
        elif max_distance > 0.15:  # Spread out
            return "pinch_out"
        
        return None
    
    def detect_thumbs_up(self, landmarks):
        """
        Detect thumbs up gesture (for color selection)
        
        Returns:
            bool: True if thumbs up detected
        """
        # Check if thumb is extended
        thumb_extended = self._is_finger_extended(landmarks, self.THUMB_TIP, self.THUMB_BASE)
        
        # Check other fingers - ALL must be closed for thumbs up
        index_extended = self._is_finger_extended(landmarks, self.INDEX_TIP, self.INDEX_BASE)
        middle_extended = self._is_finger_extended(landmarks, self.MIDDLE_TIP, self.MIDDLE_BASE)
        ring_extended = self._is_finger_extended(landmarks, self.RING_TIP, self.RING_BASE)
        pinky_extended = self._is_finger_extended(landmarks, self.PINKY_TIP, self.PINKY_BASE)
        
        # STRICT: Only thumb extended, ALL other fingers must be closed
        is_thumbs_up = (thumb_extended and 
                       not index_extended and 
                       not middle_extended and 
                       not ring_extended and 
                       not pinky_extended)
        
        return is_thumbs_up
    
    def detect_pointing(self, landmarks):
        """
        Detect pointing gesture (index finger extended, others closed) and hand rotation
        
        Returns:
            tuple: (is_pointing, rotation_angle) where rotation_angle is hand tilt in degrees
        """
        # Check if only index finger is extended (thumb can be extended too)
        index_extended = self._is_finger_extended(landmarks, self.INDEX_TIP, self.INDEX_BASE)
        middle_extended = self._is_finger_extended(landmarks, self.MIDDLE_TIP, self.MIDDLE_BASE)
        ring_extended = self._is_finger_extended(landmarks, self.RING_TIP, self.RING_BASE)
        pinky_extended = self._is_finger_extended(landmarks, self.PINKY_TIP, self.PINKY_BASE)
        
        # Pointing: index extended, middle/ring/pinky NOT extended (thumb doesn't matter)
        is_pointing = (index_extended and 
                      not middle_extended and 
                      not ring_extended and 
                      not pinky_extended)
        
        if not is_pointing:
            return False, 0
        
        # Calculate hand rotation by comparing index finger direction
        index_tip = self.get_landmark_position(landmarks, self.INDEX_TIP)
        wrist = self.get_landmark_position(landmarks, self.WRIST)
        
        # Calculate angle of hand tilt (x-direction)
        dx = index_tip[0] - wrist[0]
        dy = index_tip[1] - wrist[1]
        
        # Convert to rotation angle
        angle = np.arctan2(dx, -dy) * 180 / np.pi
        
        return True, angle
    
    def _is_finger_extended(self, landmarks, tip_id, base_id):
        """
        Check if a finger is extended by comparing tip and base positions
        
        Args:
            landmarks: Hand landmarks
            tip_id: Landmark ID of fingertip
            base_id: Landmark ID of finger base
            
        Returns:
            bool: True if finger is extended
        """
        tip = self.get_landmark_position(landmarks, tip_id)
        base = self.get_landmark_position(landmarks, base_id)
        
        # Finger is extended if tip is significantly above base (lower y value)
        # For thumb, check x-distance as well
        if tip_id == self.THUMB_TIP:
            distance = self.calculate_distance(tip, base)
            return distance > 0.1
        else:
            return tip[1] < base[1] - 0.05
    
    def _is_palm_open(self, landmarks):
        """Check if palm is open (all fingers extended)"""
        index_extended = self._is_finger_extended(landmarks, self.INDEX_TIP, self.INDEX_BASE)
        middle_extended = self._is_finger_extended(landmarks, self.MIDDLE_TIP, self.MIDDLE_BASE)
        ring_extended = self._is_finger_extended(landmarks, self.RING_TIP, self.RING_BASE)
        pinky_extended = self._is_finger_extended(landmarks, self.PINKY_TIP, self.PINKY_BASE)
        
        return index_extended and middle_extended and ring_extended and pinky_extended
    
    def _is_palm_partially_open(self, landmarks):
        """Check if palm is partially open (at least 2 out of 4 fingers extended)"""
        index_extended = self._is_finger_extended(landmarks, self.INDEX_TIP, self.INDEX_BASE)
        middle_extended = self._is_finger_extended(landmarks, self.MIDDLE_TIP, self.MIDDLE_BASE)
        ring_extended = self._is_finger_extended(landmarks, self.RING_TIP, self.RING_BASE)
        pinky_extended = self._is_finger_extended(landmarks, self.PINKY_TIP, self.PINKY_BASE)
        
        # Count extended fingers
        extended_count = sum([index_extended, middle_extended, ring_extended, pinky_extended])
        return extended_count >= 2  # At least 2 fingers extended (more relaxed)
    
    def get_hand_center(self, landmarks):
        """Get the center position of the hand (wrist)"""
        return self.get_landmark_position(landmarks, self.WRIST)
    
    def get_index_finger_position(self, landmarks):
        """Get the position of the index finger tip (for pointing)"""
        return self.get_landmark_position(landmarks, self.INDEX_TIP)
    
    def get_thumb_position(self, landmarks):
        """Get the position of the thumb tip (for thumbs up gesture)"""
        return self.get_landmark_position(landmarks, self.THUMB_TIP)
    
    def detect_dual_hand_rotation(self, left_hand, right_hand):
        """
        Detect dual-hand rotation gesture:
        - Left hand: palm facing camera (anchor)
        - Right hand: open palm for rotation control
        
        Args:
            left_hand: Left hand landmarks
            right_hand: Right hand landmarks
            
        Returns:
            tuple: (is_rotating, rotation_angle) where angle is based on right hand position
        """
        # If both hands are detected, enable rotation (very simple condition)
        if left_hand is None or right_hand is None:
            return False, None
        
        # Calculate rotation angle based on right hand center position relative to left hand
        left_center = self.get_hand_center(left_hand)
        right_center = self.get_hand_center(right_hand)
        
        # Calculate angle between hands
        dx = right_center[0] - left_center[0]
        dy = right_center[1] - left_center[1]
        
        # Convert to angle (in degrees)
        import math
        angle = math.degrees(math.atan2(dy, dx))
        
        # Always return True if both hands are detected
        print(f"Both hands detected - Rotation enabled! Angle: {angle:.1f}°")
        return True, angle
    
    def cleanup(self):
        """Release MediaPipe resources"""
        if self.hands is not None:
            try:
                self.hands.close()
            except ValueError:
                pass  # Already closed
            self.hands = None
