"""
Main application for AR Voxel Construction System
"""
import cv2
import time
import numpy as np
from camera import Camera
from hand_tracker import HandTracker
from voxel_engine import VoxelEngine
from renderer import Renderer
from ui_manager import UIManager
from config import CAMERA_WIDTH, CAMERA_HEIGHT, ZOOM_SPEED, ROTATION_SPEED, DRAG_MIN_DISTANCE, GRID_SIZE, PINCH_HOLD_TIME, MIN_GRID_MOVE_DISTANCE

# Application modes
class AppMode:
    BUILD = "BUILD"    # Pinch + drag adds voxels, zoom disabled
    PAUSE = "PAUSE"    # All pinch and zoom logic ignored
    ZOOM = "ZOOM"      # Only zoom gestures work

class ARVoxelApp:
    """Main application class"""
    
    def __init__(self):
        # Initialize components
        self.camera = Camera()
        self.hand_tracker = HandTracker()
        self.voxel_engine = VoxelEngine()
        self.renderer = Renderer(CAMERA_WIDTH, CAMERA_HEIGHT)
        self.ui_manager = UIManager()
        
        # Application state
        self.running = False
        self.current_gesture = None
        self.cursor_position = (10, 10, 10)  # 3D cursor position
        
        # Mode system
        self.current_mode = AppMode.BUILD  # Start in BUILD mode
        self.pause_start_time = None  # Track when PAUSE mode started
        
        # Voxel construction state (simplified)
        self.is_dragging = False
        self.last_placed_grid_position = None  # Track last grid cell
        self.last_drag_position = None  # Track last drag position
        
        # Pinch stability state
        self.pinch_start_time = None  # When pinch started (for hold detection)
        self.pinch_confirmed = False  # True after hold time elapsed
        
        # Position smoothing to reduce jitter during drag
        self.smoothed_x = None
        self.smoothed_y = None
        self.smoothing_factor = 0.95  # Very high smoothing to filter out hand tremors
        
        # Zoom debouncing state
        self.last_zoom_time = 0
        self.last_zoom_gesture = None
        
        # Rotation state (trackball-style 3D rotation)
        self.last_rotation_angle = None
        self.is_rotating = False
        self.rotation_start_x = None  # Track finger X position for Y-axis rotation
        self.rotation_start_y = None  # Track finger Y position for X-axis rotation
        
    def initialize(self):
        """Initialize the application"""
        print("Initializing AR Voxel Construction System...")
        self.camera.initialize()
        print("System ready!")
        
    def run(self):
        """Main application loop"""
        self.running = True
        
        print("\n=== AR Voxel Construction System ===")
        print("Controls:")
        print("  - Pinch + Drag: Place voxels (BUILD mode only)")
        print("  - Palm Push: Delete voxels")
        print("  - Peace Sign (hold 0.3s): Toggle color palette")
        print("  - Point at color + Thumbs Up: Select color")
        print("  - All Fingers Pinch In/Out: Zoom (ZOOM mode only)")
        print("  - Left Palm + Right Palm: 360° Rotation")
        print("  - Point + Rotate: Single-hand rotation (palette closed)")
        print("  ")
        print("  - Z: Toggle ZOOM mode")
        print("  - Q: Quit")
        print("  - C: Clear all voxels")
        print("  - R: Reset view")
        print("  ")
        print("  Current Mode: BUILD")
        print("=====================================\n")
        
        while self.running:
            # Read frame
            success, frame = self.camera.read_frame()
            if not success:
                print("Failed to read frame")
                break
            
            # Process hand tracking
            results = self.hand_tracker.process_frame(frame)
            hands = self.hand_tracker.get_hand_landmarks(results)
            
            # Handle gestures if hands detected
            if hands['left'] or hands['right']:
                self.handle_gestures(hands, frame.shape[1], frame.shape[0])
            else:
                # Reset drag state when no hands detected
                self.is_dragging = False
                self.last_drag_position = None
                self.current_gesture = None
            
            # Render scene
            self.render_frame(frame, results)
            
            # Display frame
            cv2.imshow("AR Voxel Construction", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                self.running = False
            elif key == ord('c') or key == ord('C'):
                self.voxel_engine.clear_all()
                print("Cleared all voxels")
            elif key == ord('r') or key == ord('R'):
                self.renderer.set_zoom(1.0)
                self.renderer.set_rotation_y(0.0)
                print("Reset view")
            elif key == ord('z') or key == ord('Z'):
                self.toggle_zoom_mode()
        
        self.cleanup()
    
    def toggle_zoom_mode(self):
        """Toggle between BUILD and ZOOM modes"""
        if self.current_mode == AppMode.ZOOM:
            self.current_mode = AppMode.BUILD
            print("Switched to BUILD mode - Pinch to place voxels")
        else:
            self.current_mode = AppMode.ZOOM
            print("Switched to ZOOM mode - Pinch to zoom")
    
    def pinch_position_to_grid(self, pinch_pos, frame_width, frame_height):
        """
        Convert PINCH position to voxel grid coordinates using FIXED coordinate system.
        X→right, Y→up, Z→forward. No rotations applied before voxel quantization.
        
        Args:
            pinch_pos: (x, y, z) normalized coordinates from detect_pinch
            frame_width, frame_height: Frame dimensions
        
        Returns: (grid_x, grid_y, grid_z) integer coordinates
        """
        # Step 1: Convert MediaPipe normalized coords [0,1] to pixel space
        raw_x = pinch_pos[0] * frame_width
        raw_y = pinch_pos[1] * frame_height
        
        # Step 2: Apply minimal smoothing to reduce jitter
        if self.smoothed_x is None:
            self.smoothed_x = raw_x
            self.smoothed_y = raw_y
        else:
            self.smoothed_x = self.smoothing_factor * raw_x + (1 - self.smoothing_factor) * self.smoothed_x
            self.smoothed_y = self.smoothing_factor * raw_y + (1 - self.smoothing_factor) * self.smoothed_y
        
        pixel_x = int(self.smoothed_x)
        pixel_y = int(self.smoothed_y)
        
        # Step 3: Use pinch depth for Z axis
        depth_normalized = max(0.0, min(1.0, 0.5 + pinch_pos[2]))  # Clamp to [0,1]
        
        # Step 4: Use fixed coordinate system (no view rotation applied)
        grid_pos = self.renderer.screen_to_grid(pixel_x, pixel_y, depth_normalized)
        
        return grid_pos
    
    def handle_gestures(self, hands, frame_width, frame_height):
        """Process detected gestures based on current mode"""
        
        left_hand = hands['left']
        right_hand = hands['right']
        
        # Primary hand for single-hand gestures (prefer right hand, fallback to left)
        primary_hand = right_hand if right_hand else left_hand
        
        # Priority 0: Check for dual-hand rotation (works in all modes)
        is_dual_rotating, rotation_angle = self.hand_tracker.detect_dual_hand_rotation(left_hand, right_hand)
        
        if is_dual_rotating:
            self.current_gesture = "Dual-Hand Rotation"
            
            # Track rotation changes
            if self.last_rotation_angle is not None:
                angle_delta = rotation_angle - self.last_rotation_angle
                
                # Handle angle wraparound
                if angle_delta > 180:
                    angle_delta -= 360
                elif angle_delta < -180:
                    angle_delta += 360
                
                # Apply rotation (only if significant change)
                if abs(angle_delta) > 3:
                    self.renderer.adjust_rotation_y(angle_delta * 0.5)
                    print(f"Dual-Hand Rotating - Angle: {self.renderer.rotation_y:.1f}°")
            
            self.last_rotation_angle = rotation_angle
            
            # Update cursor position using left hand center when dual-rotating
            if left_hand:
                cursor_source = self.hand_tracker.get_hand_center(left_hand)
                depth_normalized = cursor_source[2]
                pixel_x = int(cursor_source[0] * frame_width)
                pixel_y = int(cursor_source[1] * frame_height)
                self.cursor_position = self.renderer.screen_to_grid(pixel_x, pixel_y, depth_normalized)
            return  # Skip other gestures during dual-hand rotation
        else:
            self.last_rotation_angle = None
        
        # Exit early if no primary hand
        if primary_hand is None:
            return
            
        # Handle PAUSE mode - auto-return to BUILD after 1 second
        if self.current_mode == AppMode.PAUSE:
            if self.pause_start_time is None:
                self.pause_start_time = time.time()
            elif time.time() - self.pause_start_time > 1.0:  # 1 second pause
                self.current_mode = AppMode.BUILD
                self.pause_start_time = None
                print("Auto-returned to BUILD mode")
                return
            else:
                return  # Stay in PAUSE mode
            
        # Mode-specific gesture handling
        if self.current_mode == AppMode.BUILD:
            self._handle_build_mode(primary_hand, frame_width, frame_height)
        elif self.current_mode == AppMode.ZOOM:
            self._handle_zoom_mode(primary_hand, frame_width, frame_height)
    
    def _handle_build_mode(self, hand, frame_width, frame_height):
        """Handle gestures in BUILD mode - uses PINCH POSITION (thumb-index midpoint)"""
        
        # Check for pinch gesture - pinch_pos is the midpoint of thumb and index
        is_pinching, pinch_pos = self.hand_tracker.detect_pinch(hand)
        
        current_time = time.time()
        
        if is_pinching and pinch_pos is not None:
            # Track when pinch started for hold detection
            if self.pinch_start_time is None:
                self.pinch_start_time = current_time
                self.pinch_confirmed = False
                # Reset smoothing on new pinch to prevent position drift
                self.smoothed_x = None
                self.smoothed_y = None
            
            # Check if pinch has been held long enough
            pinch_hold_duration = current_time - self.pinch_start_time
            
            if not self.pinch_confirmed:
                if pinch_hold_duration >= PINCH_HOLD_TIME:
                    self.pinch_confirmed = True
                    self.current_gesture = "Pinch Confirmed"
                else:
                    # Still waiting for hold confirmation - show pinch position cursor
                    self.current_gesture = f"Pinch Hold ({pinch_hold_duration:.1f}s)"
                    pixel_x = int(pinch_pos[0] * frame_width)
                    pixel_y = int(pinch_pos[1] * frame_height)
                    self.cursor_position = self.renderer.screen_to_grid(pixel_x, pixel_y, 0.5)
                    return  # Don't build yet
            
            self.current_gesture = "Pinch + Drag (BUILD)"
            
            # Get stable grid position from PINCH position (smoothed)
            current_grid_pos = self.pinch_position_to_grid(pinch_pos, frame_width, frame_height)
            
            # CRITICAL: Cursor shows EXACTLY where voxel will be placed
            self.cursor_position = current_grid_pos
            
            if not self.is_dragging:
                # START: Place first voxel at current grid position
                self.is_dragging = True
                result = self.voxel_engine.add_voxel(*current_grid_pos)
                self.last_placed_grid_position = current_grid_pos
                print(f"BUILD START: Grid {current_grid_pos}, Added: {result}, Total: {self.voxel_engine.get_voxel_count()}")
            else:
                # CONTINUOUS BUILD: Place voxel if moved enough in consistent direction
                if self.last_placed_grid_position:
                    dx = abs(current_grid_pos[0] - self.last_placed_grid_position[0])
                    dy = abs(current_grid_pos[1] - self.last_placed_grid_position[1])
                    dz = abs(current_grid_pos[2] - self.last_placed_grid_position[2])
                    total_distance = dx + dy + dz
                    
                    # Only place if moved significantly enough to overcome hand shake
                    if total_distance >= MIN_GRID_MOVE_DISTANCE:
                        result = self.voxel_engine.add_voxel(*current_grid_pos)
                        if result:
                            print(f"VOXEL ADDED: Grid {current_grid_pos}, Total: {self.voxel_engine.get_voxel_count()}")
                        self.last_placed_grid_position = current_grid_pos
                else:
                    # Fallback: just place the voxel
                    result = self.voxel_engine.add_voxel(*current_grid_pos)
                    self.last_placed_grid_position = current_grid_pos
        else:
            # Pinch released - reset pinch state
            self.pinch_start_time = None
            self.pinch_confirmed = False
            
            # Show cursor at index finger when not pinching
            index_tip_pos = self.hand_tracker.get_index_finger_position(hand)
            pixel_x = int(index_tip_pos[0] * frame_width)
            pixel_y = int(index_tip_pos[1] * frame_height)
            self.cursor_position = self.renderer.screen_to_grid(pixel_x, pixel_y, 0.5)
            
            # Enter PAUSE mode if was building
            if self.is_dragging:
                self.is_dragging = False
                self.last_drag_position = None
                self.current_mode = AppMode.PAUSE
                self.pause_start_time = None  # Will be set in main handler
                print("Pinch released - Entered PAUSE mode")
                return
        
        # Other gestures in BUILD mode (only when not pinching)
        if not is_pinching:
            self._handle_common_gestures(hand, frame_width, frame_height)
    
    def _handle_zoom_mode(self, hand, frame_width, frame_height):
        """Handle gestures in ZOOM mode - only zoom, no voxel building"""
        
        # Update cursor position using hand center
        cursor_source = self.hand_tracker.get_hand_center(hand)
        depth_normalized = cursor_source[2]
        pixel_x = int(cursor_source[0] * frame_width)
        pixel_y = int(cursor_source[1] * frame_height)
        self.cursor_position = self.renderer.screen_to_grid(pixel_x, pixel_y, depth_normalized)
        
        # Check for all-finger pinch (zoom) - ONLY in ZOOM mode
        pinch_state = self.hand_tracker.detect_all_fingers_pinch(hand)
        current_time = time.time()
        
        # DEBOUNCING: Only zoom once per gesture with minimum time interval
        # This makes zoom slow and gradual instead of continuous and fast
        ZOOM_DEBOUNCE_TIME = 0.3  # 300ms between zoom steps
        
        if pinch_state == "pinch_in":
            self.current_gesture = "Zoom Out (ZOOM mode)"
            
            # Only zoom if enough time passed since last zoom OR gesture changed
            time_since_last_zoom = current_time - self.last_zoom_time
            gesture_changed = self.last_zoom_gesture != "pinch_in"
            
            if time_since_last_zoom >= ZOOM_DEBOUNCE_TIME or gesture_changed:
                current_zoom = self.renderer.zoom
                # Slower zoom increment
                self.renderer.set_zoom(current_zoom - ZOOM_SPEED * 0.3)
                print(f"Zoom Out - New zoom: {self.renderer.zoom:.2f}")
                self.last_zoom_time = current_time
                self.last_zoom_gesture = "pinch_in"
                
        elif pinch_state == "pinch_out":
            self.current_gesture = "Zoom In (ZOOM mode)"
            
            # Only zoom if enough time passed since last zoom OR gesture changed
            time_since_last_zoom = current_time - self.last_zoom_time
            gesture_changed = self.last_zoom_gesture != "pinch_out"
            
            if time_since_last_zoom >= ZOOM_DEBOUNCE_TIME or gesture_changed:
                current_zoom = self.renderer.zoom
                # Slower zoom increment
                self.renderer.set_zoom(current_zoom + ZOOM_SPEED * 0.3)
                print(f"Zoom In - New zoom: {self.renderer.zoom:.2f}")
                self.last_zoom_time = current_time
                self.last_zoom_gesture = "pinch_out"
        else:
            # Reset gesture tracking when not zooming
            self.last_zoom_gesture = None
            # Other gestures in ZOOM mode
            self._handle_common_gestures(hand, frame_width, frame_height)
    
    def _handle_common_gestures(self, hand, frame_width, frame_height):
        """Handle gestures common to both BUILD and ZOOM modes"""
        
        # Check for palm push (delete voxels)
        is_pushing, push_dir = self.hand_tracker.detect_palm_push(hand)
        if is_pushing:
            self.current_gesture = "Palm Push"
            # Delete voxel at cursor position
            self.voxel_engine.remove_voxel(*self.cursor_position)
            return
        
        # Handle color palette interactions when open (highest priority)
        if self.ui_manager.show_palette:
            current_time = time.time()
            
            # Use index finger for pointing at colors
            is_pointing, _ = self.hand_tracker.detect_pointing(hand)
            
            if is_pointing:
                self.current_gesture = "Pointing at Color"
                # Get index finger position for color hovering
                index_pos = self.hand_tracker.get_index_finger_position(hand)
                hovered_color_idx = self.ui_manager.check_color_selection(
                    index_pos[0], index_pos[1], frame_width, frame_height
                )
                
                if hovered_color_idx is not None:
                    # Store hovered color and timestamp
                    self.ui_manager.hovered_color = hovered_color_idx
                    self._last_hover_time = current_time
            else:
                # Check if we should maintain the hovered color for 3 seconds
                if (hasattr(self, '_last_hover_time') and 
                    self.ui_manager.hovered_color is not None and 
                    current_time - self._last_hover_time < 3.0):
                    # Keep the hovered color active for 3 seconds
                    pass
                else:
                    # Reset hovered color after 3 seconds of not pointing
                    self.ui_manager.hovered_color = None
            
            # Check for thumbs up to confirm color selection - ONLY when NOT pointing
            is_thumbs_up = self.hand_tracker.detect_thumbs_up(hand)
            if is_thumbs_up and not is_pointing and self.ui_manager.hovered_color is not None:
                # Add debouncing to prevent rapid color changes
                if not hasattr(self, '_color_select_debounce') or current_time - self._color_select_debounce > 0.5:
                    self.current_gesture = "Thumbs Up - Selecting Color"
                    self.voxel_engine.set_current_color(self.ui_manager.hovered_color)
                    print(f"Selected color {self.ui_manager.hovered_color}")
                    self._color_select_debounce = current_time
                    # Close palette after selection
                    self.ui_manager.set_palette_visible(False)
                    # Reset hover state
                    self.ui_manager.hovered_color = None
                return
                    
            # Check for peace sign to close palette
            is_peace = self.hand_tracker.detect_peace_sign(hand)
            if is_peace:
                self.current_gesture = "Peace Sign (Close Palette)"
                # Only close palette if peace sign is held for 0.5 seconds
                if not hasattr(self, '_peace_close_start') or self._peace_close_start is None:
                    self._peace_close_start = current_time
                
                hold_time = current_time - self._peace_close_start
                if hold_time >= 0.5:
                    if not hasattr(self, '_peace_debounce') or current_time - self._peace_debounce > 1.0:
                        self.ui_manager.set_palette_visible(False)
                        self._peace_debounce = current_time
                        self._peace_close_start = None
                        print("Color palette closed")
                        return
            else:
                self._peace_close_start = None
                    
            return  # Don't process other gestures when palette is open
        
        # Check for peace sign (open palette) - only when palette is closed
        is_peace = self.hand_tracker.detect_peace_sign(hand)
        if is_peace:
            self.current_gesture = "Peace Sign (Open Palette)"
            current_time = time.time()
            
            # Track how long peace sign has been held
            if not hasattr(self, '_peace_start_time') or self._peace_start_time is None:
                self._peace_start_time = current_time
            
            # Require peace sign to be held for 0.5 seconds before opening
            hold_time = current_time - self._peace_start_time
            if hold_time >= 0.5:
                # Open palette
                if not hasattr(self, '_peace_debounce') or current_time - self._peace_debounce > 1.0:
                    self.ui_manager.set_palette_visible(True)
                    self._peace_debounce = current_time
                    self._peace_start_time = None  # Reset hold timer
                    print("Color palette opened - Point at colors and thumbs up to select")
            return
        else:
            # Reset peace sign hold timer when gesture is not detected
            self._peace_start_time = None
        
        # Check for pointing (trackball-style 3D rotation) - only when palette is closed
        is_pointing, _ = self.hand_tracker.detect_pointing(hand)
        
        if is_pointing:
            self.current_gesture = "Point + Rotate (Trackball 3D)"
            
            # Get index finger position for rotation
            index_pos = self.hand_tracker.get_index_finger_position(hand)
            current_x = index_pos[0]  # Normalized X position [0, 1]
            current_y = index_pos[1]  # Normalized Y position [0, 1]
            
            if not self.is_rotating:
                # Start rotation - record initial position
                self.is_rotating = True
                self.rotation_start_x = current_x
                self.rotation_start_y = current_y
            else:
                # Continue rotation - trackball style
                if self.rotation_start_x is not None and self.rotation_start_y is not None:
                    # Calculate movement in both directions
                    delta_x = current_x - self.rotation_start_x
                    delta_y = current_y - self.rotation_start_y
                    
                    # Rotation sensitivity
                    sensitivity = 250.0  # degrees per full screen movement
                    
                    # Horizontal movement -> Y-axis rotation (yaw)
                    # Vertical movement -> X-axis rotation (pitch)
                    rotation_y_delta = delta_x * sensitivity
                    rotation_x_delta = -delta_y * sensitivity  # Negative for natural direction
                    
                    # Apply rotations if movement is significant
                    if abs(rotation_y_delta) > 0.5 or abs(rotation_x_delta) > 0.5:
                        if abs(rotation_y_delta) > 0.5:
                            self.renderer.adjust_rotation_y(rotation_y_delta)
                        if abs(rotation_x_delta) > 0.5:
                            self.renderer.adjust_rotation_x(rotation_x_delta)
                        
                        print(f"Rotating 3D: Y={self.renderer.rotation_y:.1f}° X={self.renderer.rotation_x:.1f}°")
                        
                        # Update start positions for continuous tracking
                        self.rotation_start_x = current_x
                        self.rotation_start_y = current_y
        else:
            # Reset pointing rotation state when not pointing
            self.is_rotating = False
            self.rotation_start_x = None
            self.rotation_start_y = None
            # Note: Don't reset last_rotation_angle here - it's used for dual-hand rotation
    
    def render_frame(self, frame, hand_results):
        """Render all visual elements on the frame"""
        
        # Draw grid floor (optional reference)
        self.renderer.draw_grid_floor(frame)
        
        # Render all voxels
        self.renderer.render_voxels(frame, self.voxel_engine)
        
        # Draw 3D cursor
        self.renderer.draw_3d_cursor(frame, *self.cursor_position)
        
        # Draw hand landmarks
        self.hand_tracker.draw_hand_landmarks(frame, hand_results)
        
        # Draw UI elements
        self.ui_manager.draw_current_color_indicator(frame, self.voxel_engine.get_current_color_bgr())
        self.ui_manager.draw_color_palette(frame, self.voxel_engine.get_current_color())
        
        # Draw finger position indicators when palette is open
        if self.ui_manager.show_palette:
            hands = self.hand_tracker.get_hand_landmarks(hand_results)
            primary_hand = hands['right'] if hands['right'] else hands['left']
            if primary_hand:
                # Draw index finger crosshair for pointing
                index_pos = self.hand_tracker.get_index_finger_position(primary_hand)
                index_px = int(index_pos[0] * frame.shape[1])
                index_py = int(index_pos[1] * frame.shape[0])
                
                # Draw crosshair for index finger position
                cv2.drawMarker(frame, (index_px, index_py), (0, 255, 255), cv2.MARKER_CROSS, 15, 3)
                cv2.putText(frame, "Point", (index_px + 10, index_py - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # Show instruction text
                cv2.putText(frame, "Point at color + Thumbs Up to select", 
                           (50, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw status text
        status_lines = [
            f"Mode: {self.current_mode}",
            f"Voxels: {self.voxel_engine.get_voxel_count()}",
            f"Cursor: {self.cursor_position}",
            f"Zoom: {self.renderer.zoom:.2f}",
            f"Rotation: {self.renderer.rotation_y:.1f}°",
        ]
        
        if self.current_gesture:
            status_lines.insert(1, f"Gesture: {self.current_gesture}")
        
        self.ui_manager.draw_status_text(frame, status_lines)
    
    def cleanup(self):
        """Cleanup resources"""
        print("\nShutting down...")
        self.hand_tracker.cleanup()
        self.camera.release()
        cv2.destroyAllWindows()
        print("Goodbye!")


def main():
    """Entry point"""
    app = ARVoxelApp()
    
    try:
        app.initialize()
        app.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    finally:
        app.cleanup()


if __name__ == "__main__":
    main()
