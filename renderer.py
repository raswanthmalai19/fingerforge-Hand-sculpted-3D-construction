"""
3D Renderer for voxels with perspective projection
"""
import cv2
import numpy as np
from config import (
    GRID_SIZE, VOXEL_SIZE, FOV, CAMERA_DISTANCE, COLOR_PALETTE,
    VOXEL_OUTLINE_COLOR, VOXEL_OUTLINE_THICKNESS, SHADING_FACTOR,
    CURSOR_COLOR, CURSOR_SIZE, CURSOR_THICKNESS
)


class Renderer:
    """Renders 3D voxels with perspective projection"""
    
    def __init__(self, frame_width, frame_height):
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Camera parameters
        self.zoom = 1.0
        self.rotation_x = 0.0  # Rotation around X-axis (pitch) in degrees
        self.rotation_y = 0.0  # Rotation around Y-axis (yaw) in degrees
        self.rotation_z = 0.0  # Rotation around Z-axis (roll) in degrees
        
        # Projection matrix
        self.aspect_ratio = frame_width / frame_height
        self.fov_rad = np.radians(FOV)
        self.f = 1.0 / np.tan(self.fov_rad / 2.0)
        
    def set_zoom(self, zoom):
        """Set camera zoom level"""
        self.zoom = max(0.3, min(3.0, zoom))
    
    def set_rotation_y(self, rotation):
        """Set camera rotation around Y-axis in degrees"""
        self.rotation_y = rotation % 360
    
    def adjust_rotation_y(self, delta):
        """Adjust Y-axis rotation by delta degrees"""
        self.rotation_y = (self.rotation_y + delta) % 360
    
    def adjust_rotation_x(self, delta):
        """Adjust X-axis rotation (pitch) by delta degrees"""
        # Clamp X rotation to prevent flipping
        self.rotation_x = max(-85, min(85, self.rotation_x + delta))
    
    def adjust_rotation_z(self, delta):
        """Adjust Z-axis rotation (roll) by delta degrees"""
        self.rotation_z = (self.rotation_z + delta) % 360
    
    def world_to_screen(self, x, y, z):
        """
        Convert 3D world coordinates to 2D screen coordinates
        
        Args:
            x, y, z: World coordinates (voxel grid coordinates)
            
        Returns:
            tuple: (screen_x, screen_y, depth) or None if behind camera
        """
        # Center the grid
        x_centered = x - GRID_SIZE / 2
        y_centered = y - GRID_SIZE / 2
        z_centered = z - GRID_SIZE / 2
        
        # Apply 3D rotation: Y-axis (yaw) -> X-axis (pitch) -> Z-axis (roll)
        # Step 1: Y-axis rotation (yaw - left/right)
        angle_y = np.radians(self.rotation_y)
        cos_y = np.cos(angle_y)
        sin_y = np.sin(angle_y)
        x_temp = x_centered * cos_y - z_centered * sin_y
        z_temp = x_centered * sin_y + z_centered * cos_y
        
        # Step 2: X-axis rotation (pitch - up/down)
        angle_x = np.radians(self.rotation_x)
        cos_x = np.cos(angle_x)
        sin_x = np.sin(angle_x)
        y_temp = y_centered * cos_x - z_temp * sin_x
        z_rot = y_centered * sin_x + z_temp * cos_x
        
        # Step 3: Z-axis rotation (roll - tilt)
        angle_z = np.radians(self.rotation_z)
        cos_z = np.cos(angle_z)
        sin_z = np.sin(angle_z)
        x_rot = x_temp * cos_z - y_temp * sin_z
        y_rot = x_temp * sin_z + y_temp * cos_z
        
        # Calculate depth for sorting (z_rot is depth after rotation)
        z_depth = z_rot
        
        # ORTHOGRAPHIC PROJECTION: Size stays constant regardless of depth
        # Only zoom affects the scale, not distance from camera
        scale = 60.0 * self.zoom  # Base scale factor adjusted by zoom (increased for bigger voxels)
        
        x_proj = x_rot * scale
        y_proj = y_rot * scale
        
        # Convert to screen coordinates (centered on screen)
        screen_x = int(self.frame_width / 2 + x_proj)
        screen_y = int(self.frame_height / 2 - y_proj)
        
        return (screen_x, screen_y, z_depth)
    
    def render_voxels(self, frame, voxel_engine):
        """
        Render all voxels on the frame
        
        Args:
            frame: Image to draw on
            voxel_engine: VoxelEngine instance
        """
        voxels = voxel_engine.get_all_voxels()
        
        if not voxels:
            return
        
        # Sort voxels by depth (painter's algorithm - draw far to near)
        voxel_list = []
        for (x, y, z), color_idx in voxels.items():
            screen_pos = self.world_to_screen(x + 0.5, y + 0.5, z + 0.5)
            if screen_pos:
                voxel_list.append((screen_pos[2], x, y, z, color_idx))
        
        # Sort by depth (far to near)
        voxel_list.sort(reverse=True)
        
        # Draw each voxel
        for depth, x, y, z, color_idx in voxel_list:
            self._draw_voxel(frame, x, y, z, COLOR_PALETTE[color_idx])
    
    def _draw_voxel(self, frame, x, y, z, color):
        """
        Draw a single voxel as a solid cube with all 6 faces.
        """
        # 8 cube vertices
        #      7-------6
        #     /|      /|
        #    3-------2 |
        #    | |     | |
        #    | 4-----|-5
        #    |/      |/
        #    0-------1
        vertices = [
            (x, y, z),              # 0: front-bottom-left
            (x + 1, y, z),          # 1: front-bottom-right
            (x + 1, y + 1, z),      # 2: front-top-right
            (x, y + 1, z),          # 3: front-top-left
            (x, y, z + 1),          # 4: back-bottom-left
            (x + 1, y, z + 1),      # 5: back-bottom-right
            (x + 1, y + 1, z + 1),  # 6: back-top-right
            (x, y + 1, z + 1),      # 7: back-top-left
        ]
        
        # Project all vertices to screen
        screen_vertices = []
        depths = []
        for vx, vy, vz in vertices:
            screen_pos = self.world_to_screen(vx, vy, vz)
            if screen_pos is None:
                return
            screen_vertices.append((screen_pos[0], screen_pos[1]))
            depths.append(screen_pos[2])
        
        # All 6 faces with CORRECT vertex order (clockwise when viewed from outside)
        faces = [
            ([0, 1, 2, 3], 1.0),    # Front face (z=0)
            ([5, 4, 7, 6], 0.6),    # Back face (z=1)
            ([4, 0, 3, 7], 0.75),   # Left face (x=0)
            ([1, 5, 6, 2], 0.75),   # Right face (x=1)
            ([3, 2, 6, 7], 0.9),    # Top face (y=1)
            ([4, 5, 1, 0], 0.5),    # Bottom face (y=0)
        ]
        
        # Sort faces by depth (far to near)
        face_data = []
        for face_indices, brightness in faces:
            avg_depth = sum(depths[i] for i in face_indices) / 4
            face_data.append((face_indices, brightness, avg_depth))
        face_data.sort(key=lambda f: f[2], reverse=True)
        
        # Draw ALL faces - farthest first
        for face_indices, brightness, _ in face_data:
            points = np.array([screen_vertices[i] for i in face_indices], np.int32)
            shaded_color = tuple(int(c * brightness) for c in color)
            cv2.fillConvexPoly(frame, points, shaded_color)
            cv2.polylines(frame, [points], True, VOXEL_OUTLINE_COLOR, VOXEL_OUTLINE_THICKNESS)
    
    def draw_3d_cursor(self, frame, x, y, z):
        """
        Draw a 3D cursor at the specified position
        
        Args:
            frame: Image to draw on
            x, y, z: World coordinates
        """
        screen_pos = self.world_to_screen(x, y, z)
        
        if screen_pos is None:
            return
        
        sx, sy, _ = screen_pos
        
        # Draw crosshair
        cv2.line(frame, (sx - CURSOR_SIZE, sy), (sx + CURSOR_SIZE, sy), CURSOR_COLOR, CURSOR_THICKNESS)
        cv2.line(frame, (sx, sy - CURSOR_SIZE), (sx, sy + CURSOR_SIZE), CURSOR_COLOR, CURSOR_THICKNESS)
        
        # Draw circle
        cv2.circle(frame, (sx, sy), CURSOR_SIZE, CURSOR_COLOR, CURSOR_THICKNESS)
    
    def screen_to_world_fixed(self, screen_x, screen_y, depth_z):
        """
        Convert screen coordinates to fixed world coordinates without any rotation.
        This ensures consistent axis mapping: X→right, Y→up, Z→forward.
        
        Args:
            screen_x, screen_y: Screen pixel coordinates
            depth_z: Depth value (0-1, where 0.5 is center)
            
        Returns:
            tuple: (X, Y, Z) world coordinates in fixed space
        """
        # Direct pixel to grid mapping for smooth construction
        # Map the full screen to the full grid size
        X = (screen_x / self.frame_width) * GRID_SIZE
        Y = (1.0 - screen_y / self.frame_height) * GRID_SIZE  # Flip Y axis
        Z = depth_z * GRID_SIZE  # Use depth for Z axis
        
        return (X, Y, Z)
    
    def screen_to_world_rotated(self, screen_x, screen_y, depth_z):
        """
        Convert screen coordinates to world coordinates with inverse view rotation applied.
        This makes axes relative to the current view.
        
        Args:
            screen_x, screen_y: Screen pixel coordinates
            depth_z: Depth value (0-1)
            
        Returns:
            tuple: (X, Y, Z) world coordinates
        """
        # Reverse orthographic projection
        scale = 60.0 * self.zoom
        x_proj = screen_x - self.frame_width / 2
        y_proj = self.frame_height / 2 - screen_y
        x_rot = x_proj / scale
        y_rot = y_proj / scale
        
        # Inverse Z-axis rotation (roll)
        angle_z = np.radians(-self.rotation_z)
        cos_z = np.cos(angle_z)
        sin_z = np.sin(angle_z)
        x_temp = x_rot * cos_z - y_rot * sin_z
        y_temp = x_rot * sin_z + y_rot * cos_z
        
        # Inverse X-axis rotation (pitch)
        angle_x = np.radians(-self.rotation_x)
        cos_x = np.cos(angle_x)
        sin_x = np.sin(angle_x)
        y_centered = y_temp * cos_x - depth_z * sin_x
        z_temp = y_temp * sin_x + depth_z * cos_x
        
        # Inverse Y-axis rotation (yaw)
        angle_y = np.radians(-self.rotation_y)
        cos_y = np.cos(angle_y)
        sin_y = np.sin(angle_y)
        x_centered = x_temp * cos_y - z_temp * sin_y
        z_centered = x_temp * sin_y + z_temp * cos_y
        
        # Uncenter
        X = x_centered + GRID_SIZE / 2
        Y = y_centered + GRID_SIZE / 2
        Z = z_centered + GRID_SIZE / 2
        
        return (X, Y, Z)
    
    def world_to_grid_fixed(self, X, Y, Z):
        """
        Convert fixed world coordinates to grid indices.
        Simple quantization without any transformations.
        
        Args:
            X, Y, Z: Fixed world coordinates
            
        Returns:
            tuple: (i, j, k) grid indices
        """
        # Use floor for smooth continuous construction
        i = int(np.floor(X))
        j = int(np.floor(Y))
        k = int(np.floor(Z))
        
        # Clamp to valid range
        i = max(0, min(GRID_SIZE - 1, i))
        j = max(0, min(GRID_SIZE - 1, j))
        k = max(0, min(GRID_SIZE - 1, k))
        
        return (i, j, k)
        
    def screen_to_grid(self, screen_x, screen_y, depth_z):
        """
        Convert screen coordinates to grid coordinates using view-rotated coordinate system.
        This makes axes relative to the current camera view.
        
        Args:
            screen_x, screen_y: Screen pixel coordinates
            depth_z: Depth value (0-1, where 0 is near, 1 is far)
            
        Returns:
            tuple: (grid_x, grid_y, grid_z) as integers
        """
        # Use view-rotated coordinate system for intuitive axis mapping
        X, Y, Z = self.screen_to_world_rotated(screen_x, screen_y, depth_z)
        return self.world_to_grid_fixed(X, Y, Z)
    
    def draw_grid_floor(self, frame):
        """Draw a reference grid floor (optional visual aid)"""
        # Draw a simple grid at y=0
        for i in range(0, GRID_SIZE + 1, 2):
            # Lines parallel to X-axis
            start = self.world_to_screen(0, 0, i)
            end = self.world_to_screen(GRID_SIZE, 0, i)
            if start and end:
                cv2.line(frame, (start[0], start[1]), (end[0], end[1]), (80, 80, 80), 1)
            
            # Lines parallel to Z-axis
            start = self.world_to_screen(i, 0, 0)
            end = self.world_to_screen(i, 0, GRID_SIZE)
            if start and end:
                cv2.line(frame, (start[0], start[1]), (end[0], end[1]), (80, 80, 80), 1)