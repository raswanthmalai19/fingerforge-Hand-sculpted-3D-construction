"""
Voxel engine for managing 3D voxel grid and operations
"""
import numpy as np
from config import GRID_SIZE, MAX_VOXELS, COLOR_PALETTE


class VoxelEngine:
    """Manages voxel data structure and operations"""
    
    def __init__(self):
        # Store voxels as a dictionary: (x, y, z) -> color_index
        self.voxels = {}
        self.current_color_index = 0
        
    def add_voxel(self, x, y, z, color_index=None):
        """
        Add a voxel at the specified position
        
        Args:
            x, y, z: Grid coordinates (integers)
            color_index: Index into COLOR_PALETTE, uses current color if None
            
        Returns:
            bool: True if voxel was added, False if position invalid or limit reached
        """
        # Check bounds
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and 0 <= z < GRID_SIZE):
            return False
        
        # Check voxel limit
        if len(self.voxels) >= MAX_VOXELS and (x, y, z) not in self.voxels:
            return False
        
        # Use current color if not specified
        if color_index is None:
            color_index = self.current_color_index
            
        self.voxels[(x, y, z)] = color_index
        return True
    
    def remove_voxel(self, x, y, z):
        """
        Remove a voxel at the specified position
        
        Args:
            x, y, z: Grid coordinates (integers)
            
        Returns:
            bool: True if voxel was removed, False if no voxel at position
        """
        if (x, y, z) in self.voxels:
            del self.voxels[(x, y, z)]
            return True
        return False
    
    def get_voxel(self, x, y, z):
        """
        Get the color index of a voxel at the specified position
        
        Args:
            x, y, z: Grid coordinates (integers)
            
        Returns:
            int or None: Color index if voxel exists, None otherwise
        """
        return self.voxels.get((x, y, z))
    
    def has_voxel(self, x, y, z):
        """Check if a voxel exists at the specified position"""
        return (x, y, z) in self.voxels
    
    def get_all_voxels(self):
        """
        Get all voxels
        
        Returns:
            dict: Dictionary of (x, y, z) -> color_index
        """
        return self.voxels.copy()
    
    def clear_all(self):
        """Remove all voxels"""
        self.voxels.clear()
    
    def set_current_color(self, color_index):
        """Set the current color for new voxels"""
        if 0 <= color_index < len(COLOR_PALETTE):
            self.current_color_index = color_index
            return True
        return False
    
    def get_current_color(self):
        """Get the current color index"""
        return self.current_color_index
    
    def get_current_color_bgr(self):
        """Get the current color as BGR tuple"""
        return COLOR_PALETTE[self.current_color_index]
    
    def get_voxel_count(self):
        """Get the number of voxels in the grid"""
        return len(self.voxels)
    
    def get_voxels_in_region(self, x_min, x_max, y_min, y_max, z_min, z_max):
        """
        Get all voxels within a specified region
        
        Returns:
            list: List of (x, y, z) coordinates
        """
        voxels_in_region = []
        for (x, y, z) in self.voxels.keys():
            if x_min <= x <= x_max and y_min <= y <= y_max and z_min <= z <= z_max:
                voxels_in_region.append((x, y, z))
        return voxels_in_region
    
    def add_voxels_along_line(self, x1, y1, z1, x2, y2, z2, color_index=None):
        """
        Add voxels along a 3D line from (x1,y1,z1) to (x2,y2,z2) using Bresenham's algorithm
        
        Args:
            x1, y1, z1: Start coordinates
            x2, y2, z2: End coordinates
            color_index: Color for the voxels
            
        Returns:
            int: Number of voxels added
        """
        if color_index is None:
            color_index = self.current_color_index
            
        added = 0
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        dz = abs(z2 - z1)
        
        xs = 1 if x2 > x1 else -1
        ys = 1 if y2 > y1 else -1
        zs = 1 if z2 > z1 else -1
        
        # Driving axis is the one with the greatest distance
        if dx >= dy and dx >= dz:
            # X is driving axis
            p1 = 2 * dy - dx
            p2 = 2 * dz - dx
            while x1 != x2:
                if self.add_voxel(int(x1), int(y1), int(z1), color_index):
                    added += 1
                if p1 >= 0:
                    y1 += ys
                    p1 -= 2 * dx
                if p2 >= 0:
                    z1 += zs
                    p2 -= 2 * dx
                p1 += 2 * dy
                p2 += 2 * dz
                x1 += xs
        elif dy >= dx and dy >= dz:
            # Y is driving axis
            p1 = 2 * dx - dy
            p2 = 2 * dz - dy
            while y1 != y2:
                if self.add_voxel(int(x1), int(y1), int(z1), color_index):
                    added += 1
                if p1 >= 0:
                    x1 += xs
                    p1 -= 2 * dy
                if p2 >= 0:
                    z1 += zs
                    p2 -= 2 * dy
                p1 += 2 * dx
                p2 += 2 * dz
                y1 += ys
        else:
            # Z is driving axis
            p1 = 2 * dx - dz
            p2 = 2 * dy - dz
            while z1 != z2:
                if self.add_voxel(int(x1), int(y1), int(z1), color_index):
                    added += 1
                if p1 >= 0:
                    x1 += xs
                    p1 -= 2 * dz
                if p2 >= 0:
                    y1 += ys
                    p2 -= 2 * dz
                p1 += 2 * dx
                p2 += 2 * dy
                z1 += zs
        
        # Add the final voxel
        if self.add_voxel(int(x2), int(y2), int(z2), color_index):
            added += 1
            
        return added
