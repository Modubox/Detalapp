"""
Orientation enforcement module.
Ensures teeth point in +Z direction after processing.
"""
import numpy as np
import pyvista as pv
import logging

logger = logging.getLogger(__name__)


def compute_z_distribution_metrics(mesh: pv.PolyData) -> dict:
    """
    Compute metrics about Z distribution to determine orientation.
    
    Returns dict with:
    - z_range: total Z range
    - z_mean: mean Z value
    - z_median: median Z value
    - z_q25, z_q75: quartiles
    - top_detail_ratio: ratio of vertices in top 25% vs bottom 25%
    """
    points = mesh.points
    z_values = points[:, 2]
    
    z_min = np.min(z_values)
    z_max = np.max(z_values)
    z_range = z_max - z_min
    
    z_mean = np.mean(z_values)
    z_median = np.median(z_values)
    
    z_q25 = np.percentile(z_values, 25)
    z_q75 = np.percentile(z_values, 75)
    
    # Count vertices in top 25% vs bottom 25%
    top_threshold = z_min + 0.75 * z_range
    bottom_threshold = z_min + 0.25 * z_range
    
    top_count = np.sum(z_values >= top_threshold)
    bottom_count = np.sum(z_values <= bottom_threshold)
    
    top_detail_ratio = top_count / bottom_count if bottom_count > 0 else 1.0
    
    return {
        'z_range': z_range,
        'z_mean': z_mean,
        'z_median': z_median,
        'z_q25': z_q25,
        'z_q75': z_q75,
        'top_detail_ratio': top_detail_ratio,
        'z_min': z_min,
        'z_max': z_max
    }


def is_teeth_pointing_up(mesh: pv.PolyData) -> bool:
    """
    Determine if teeth are pointing upward (+Z direction).
    
    Teeth typically have more detail/vertices at the top (occlusal surface).
    The base should be smooth and planar at the bottom.
    
    Strategy:
    1. Check if more vertices are concentrated in the upper portion
    2. The base (bottom) should have fewer vertices (it's a simple flat surface)
    3. Teeth (top) should have more vertices (complex geometry)
    """
    metrics = compute_z_distribution_metrics(mesh)
    
    # If top has more detail than bottom, teeth are pointing up
    # We expect teeth (complex) at top, base (simple) at bottom
    # A ratio > 1.0 means more vertices at top than bottom
    teeth_up = metrics['top_detail_ratio'] > 0.8
    
    logger.info(f"Orientation check: top_detail_ratio={metrics['top_detail_ratio']:.2f}, "
                f"teeth_up={teeth_up}")
    
    return teeth_up


def enforce_teeth_orientation(mesh: pv.PolyData) -> pv.PolyData:
    """
    Ensure teeth point upward (+Z direction).
    
    If teeth are pointing down, flip the mesh in Z direction.
    Returns a copy of the mesh with correct orientation.
    """
    if is_teeth_pointing_up(mesh):
        logger.info("Teeth already pointing up (+Z), no flip needed")
        return mesh.copy()
    
    logger.info("Teeth pointing down (-Z), flipping mesh")
    
    # Flip in Z direction
    flipped = mesh.copy()
    points = flipped.points.copy()
    
    # Get Z center
    z_center = (np.min(points[:, 2]) + np.max(points[:, 2])) / 2
    
    # Flip around center
    points[:, 2] = 2 * z_center - points[:, 2]
    flipped.points = points
    
    # Reverse face winding to maintain correct normals
    if flipped.faces.size > 0:
        faces = flipped.faces.copy()
        # PyVista stores faces as: [n, v0, v1, v2, n, v0, v1, v2, ...]
        # We need to swap v1 and v2 for each face to reverse winding
        i = 0
        while i < len(faces):
            n = faces[i]
            if i + n < len(faces):
                # Swap vertices to reverse winding (swap v1 and v2)
                if n == 3:
                    faces[i+1], faces[i+2] = faces[i+2], faces[i+1]
                i += n + 1
            else:
                break
        flipped.faces = faces
    
    logger.info("Mesh flipped successfully")
    return flipped


def rezero_mesh(mesh: pv.PolyData, tolerance: float = 0.05) -> pv.PolyData:
    """
    Translate mesh so that its minimum Z value is at 0.
    
    Args:
        mesh: Input mesh
        tolerance: Acceptable deviation from Z=0 in mm
        
    Returns:
        Mesh with base at Z=0
    """
    points = mesh.points.copy()
    z_min = np.min(points[:, 2])
    
    if abs(z_min) > tolerance:
        logger.info(f"Re-zeroing mesh: current z_min={z_min:.3f}mm, "
                   f"translating by {-z_min:.3f}mm")
        points[:, 2] -= z_min
        
        rezeroed = mesh.copy()
        rezeroed.points = points
        
        # Verify
        new_z_min = np.min(rezeroed.points[:, 2])
        logger.info(f"After re-zero: z_min={new_z_min:.6f}mm")
        
        return rezeroed
    else:
        logger.info(f"Mesh already at Z=0 (z_min={z_min:.6f}mm), no translation needed")
        return mesh.copy()
