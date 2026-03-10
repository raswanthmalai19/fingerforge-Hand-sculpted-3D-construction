"""
UI Manager for color palette and visual feedback
"""
import cv2
import numpy as np
from config import (
    COLOR_PALETTE, PALETTE_POSITION, PALETTE_SWATCH_SIZE, 
    PALETTE_SPACING, PALETTE_COLS, UI_COLOR, UI_FONT, 
    UI_FONT_SCALE, UI_THICKNESS
)


class UIManager:
    """Manages UI elements like color palette and status display"""
    
    def __init__(self):
        self.show_palette = False
        self.hovered_color = None  # Track which color is being hovered over
        self.palette_rects = []  # List of (rect, color_index) for click detection
        self._calculate_palette_layout()
        
    def _calculate_palette_layout(self):
        """Pre-calculate color palette swatch positions"""
        self.palette_rects = []
        x_start, y_start = PALETTE_POSITION
        
        for i, color in enumerate(COLOR_PALETTE):
            row = i // PALETTE_COLS
            col = i % PALETTE_COLS
            
            x = x_start + col * (PALETTE_SWATCH_SIZE + PALETTE_SPACING)
            y = y_start + row * (PALETTE_SWATCH_SIZE + PALETTE_SPACING)
            
            rect = (x, y, PALETTE_SWATCH_SIZE, PALETTE_SWATCH_SIZE)
            self.palette_rects.append((rect, i))
    
    def toggle_palette(self):
        """Toggle color palette visibility"""
        self.show_palette = not self.show_palette
    
    def set_palette_visible(self, visible):
        """Set color palette visibility"""
        self.show_palette = visible
    
    def draw_color_palette(self, frame, current_color_index):
        """
        Draw the color palette on the frame
        
        Args:
            frame: Image to draw on
            current_color_index: Currently selected color index (will be highlighted)
        """
        if not self.show_palette:
            return
        
        # Draw semi-transparent background
        overlay = frame.copy()
        x_start, y_start = PALETTE_POSITION
        
        # Calculate palette dimensions
        rows = (len(COLOR_PALETTE) + PALETTE_COLS - 1) // PALETTE_COLS
        palette_width = PALETTE_COLS * (PALETTE_SWATCH_SIZE + PALETTE_SPACING) + PALETTE_SPACING
        palette_height = rows * (PALETTE_SWATCH_SIZE + PALETTE_SPACING) + PALETTE_SPACING + 40
        
        cv2.rectangle(
            overlay,
            (x_start - 10, y_start - 40),
            (x_start + palette_width, y_start + palette_height),
            (50, 50, 50),
            -1
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw title
        cv2.putText(
            frame,
            "Color Palette - Point to Select",
            (x_start, y_start - 15),
            UI_FONT,
            UI_FONT_SCALE,
            UI_COLOR,
            UI_THICKNESS
        )
        
        # Draw color swatches
        for (rect, color_idx) in self.palette_rects:
            x, y, w, h = rect
            color = COLOR_PALETTE[color_idx]
            
            # Draw swatch
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
            
            # Draw border (thicker if selected or hovered)
            if color_idx == current_color_index:
                border_thickness = 4
                border_color = (255, 255, 255)  # White for selected
            elif color_idx == self.hovered_color:
                border_thickness = 3
                border_color = (0, 255, 255)  # Yellow for hovered
            else:
                border_thickness = 2
                border_color = (100, 100, 100)  # Gray for normal
            cv2.rectangle(frame, (x, y), (x + w, y + h), border_color, border_thickness)
    
    def check_color_selection(self, point_x, point_y, frame_width, frame_height):
        """
        Check if a point (normalized 0-1) is over a color swatch
        
        Args:
            point_x, point_y: Normalized coordinates (0-1)
            frame_width, frame_height: Frame dimensions for denormalization
            
        Returns:
            int or None: Color index if point is over a swatch, None otherwise
        """
        if not self.show_palette:
            return None
        
        # Convert normalized to pixel coordinates
        px = int(point_x * frame_width)
        py = int(point_y * frame_height)
        
        # Check each swatch with some tolerance for easier selection
        tolerance = 10  # Add 10 pixel tolerance around each swatch
        for (rect, color_idx) in self.palette_rects:
            x, y, w, h = rect
            # Expand the hit area by tolerance
            if (x - tolerance) <= px <= (x + w + tolerance) and (y - tolerance) <= py <= (y + h + tolerance):
                return color_idx
        
        return None
    
    def draw_status_text(self, frame, text_lines):
        """
        Draw status text on the frame
        
        Args:
            frame: Image to draw on
            text_lines: List of strings to display
        """
        y_offset = frame.shape[0] - 20  # Start from bottom
        
        for line in reversed(text_lines):
            cv2.putText(
                frame,
                line,
                (10, y_offset),
                UI_FONT,
                UI_FONT_SCALE,
                UI_COLOR,
                UI_THICKNESS
            )
            y_offset -= 30
    
    def draw_current_color_indicator(self, frame, color_bgr):
        """
        Draw current color indicator in top-right corner
        
        Args:
            frame: Image to draw on
            color_bgr: Current color as BGR tuple
        """
        indicator_size = 50
        margin = 20
        x = frame.shape[1] - indicator_size - margin
        y = margin
        
        # Draw color swatch
        cv2.rectangle(
            frame,
            (x, y),
            (x + indicator_size, y + indicator_size),
            color_bgr,
            -1
        )
        
        # Draw border
        cv2.rectangle(
            frame,
            (x, y),
            (x + indicator_size, y + indicator_size),
            (255, 255, 255),
            3
        )
        
        # Draw label
        cv2.putText(
            frame,
            "Current Color",
            (x - 30, y - 10),
            UI_FONT,
            0.5,
            UI_COLOR,
            1
        )
    
    def draw_gesture_hint(self, frame, gesture_name):
        """
        Draw current gesture detection hint
        
        Args:
            frame: Image to draw on
            gesture_name: Name of detected gesture
        """
        if gesture_name:
            text = f"Gesture: {gesture_name}"
            cv2.putText(
                frame,
                text,
                (10, 30),
                UI_FONT,
                UI_FONT_SCALE,
                (0, 255, 255),  # Yellow
                UI_THICKNESS
            )
