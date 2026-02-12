"""
Base (socle) generator module.
Creates hollow bases with different shapes for upper/lower jaw.
"""
import numpy as np
import pyvista as pv
import logging
from typing import Tuple, List
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
import alphashape

logger = logging.getLogger(__name__)


def get_footprint_from_mesh(mesh: pv.PolyData, z_ratio: float = 0.3,
                           jaw_type: str = "upper") -> List[Tuple[float, float]]:
    """
    Extract 2D footprint from mesh at a specific height.
    
    Args:
        mesh: Input tooth shell mesh
        z_ratio: Height ratio for slicing (0=bottom, 1=top)
        jaw_type: "upper" or "lower"
        
    Returns:
        List of (x, y) points forming the footprint
    """
    points = mesh.points
    z_min = np.min(points[:, 2])
    z_max = np.max(points[:, 2])
    z_range = z_max - z_min
    
    # Slice at specified height
    slice_z = z_min + z_range * z_ratio
    
    # Get points near this Z level
    tolerance = z_range * 0.1
    mask = np.abs(points[:, 2] - slice_z) < tolerance
    slice_points = points[mask]
    
    if len(slice_points) < 10:
        logger.warning(f"Too few points in slice ({len(slice_points)}), using all points")
        slice_points = points
    
    # Project to 2D
    points_2d = slice_points[:, :2]
    
    # Compute alpha shape (concave hull)
    try:
        alpha = 2.0  # Adjust for more/less detail
        alpha_shape = alphashape.alphashape(points_2d, alpha)
        
        if hasattr(alpha_shape, 'exterior'):
            coords = list(alpha_shape.exterior.coords)
        elif hasattr(alpha_shape, 'geoms'):
            # Multiple polygons, take the largest
            largest = max(alpha_shape.geoms, key=lambda p: p.area)
            coords = list(largest.exterior.coords)
        else:
            logger.warning("Alpha shape failed, using convex hull")
            from scipy.spatial import ConvexHull
            hull = ConvexHull(points_2d)
            coords = [points_2d[i] for i in hull.vertices]
    except Exception as e:
        logger.warning(f"Alpha shape failed: {e}, using bounding box")
        # Fallback: bounding box
        x_min, x_max = np.min(points_2d[:, 0]), np.max(points_2d[:, 0])
        y_min, y_max = np.min(points_2d[:, 1]), np.max(points_2d[:, 1])
        coords = [
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
            (x_min, y_min)
        ]
    
    return coords


def expand_footprint(footprint: List[Tuple[float, float]], 
                     margin: float, jaw_type: str = "upper") -> List[Tuple[float, float]]:
    """
    Expand footprint outward by margin.
    
    For upper jaw: maintain polygonal shape
    For lower jaw: make more elliptical
    
    Args:
        footprint: List of (x, y) points
        margin: Expansion distance in mm
        jaw_type: "upper" or "lower"
        
    Returns:
        Expanded footprint
    """
    # Convert to shapely polygon
    poly = Polygon(footprint)
    
    # Buffer (expand) the polygon
    if jaw_type == "lower":
        # For lower jaw, use more segments for smoother, rounder shape
        expanded = poly.buffer(margin, resolution=32)
    else:
        # For upper jaw, use fewer segments for more angular shape
        expanded = poly.buffer(margin, resolution=8, join_style=2)  # mitered joins
    
    # Extract coordinates
    coords = list(expanded.exterior.coords)
    
    return coords


def create_hollow_base(footprint: List[Tuple[float, float]], 
                       base_height: float = 20.0,
                       wall_thickness: float = 2.8,
                       floor_thickness: float = 2.0,
                       jaw_type: str = "upper") -> pv.PolyData:
    """
    Create a hollow base with specified wall and floor thickness.
    
    Args:
        footprint: 2D outline of base
        base_height: Total height of base in mm
        wall_thickness: Thickness of walls in mm
        floor_thickness: Thickness of floor in mm
        jaw_type: "upper" or "lower"
        
    Returns:
        Hollow base mesh
    """
    logger.info(f"Creating hollow {jaw_type} base: height={base_height}mm, "
               f"wall={wall_thickness}mm, floor={floor_thickness}mm")
    
    # Outer footprint
    outer_footprint = np.array(footprint[:-1] if footprint[0] == footprint[-1] else footprint)
    n_points = len(outer_footprint)
    
    # Create inner footprint by shrinking
    poly_outer = Polygon(outer_footprint)
    centroid = poly_outer.centroid
    cx, cy = centroid.x, centroid.y
    
    # Shrink by wall thickness toward centroid
    inner_footprint = []
    for x, y in outer_footprint:
        dx, dy = x - cx, y - cy
        dist = np.sqrt(dx*dx + dy*dy)
        if dist > wall_thickness:
            scale = (dist - wall_thickness) / dist
            inner_footprint.append((cx + dx * scale, cy + dy * scale))
        else:
            inner_footprint.append((cx, cy))
    
    inner_footprint = np.array(inner_footprint)
    
    vertices = []
    faces = []
    
    # Create vertices
    # Outer bottom (Z=0)
    for x, y in outer_footprint:
        vertices.append([x, y, 0])
    outer_bottom_start = 0
    
    # Outer top (Z=base_height)
    for x, y in outer_footprint:
        vertices.append([x, y, base_height])
    outer_top_start = n_points
    
    # Inner bottom (Z=floor_thickness)
    for x, y in inner_footprint:
        vertices.append([x, y, floor_thickness])
    inner_bottom_start = 2 * n_points
    
    # Inner top (Z=base_height)
    for x, y in inner_footprint:
        vertices.append([x, y, base_height])
    inner_top_start = 3 * n_points
    
    # Create faces
    # 1. Outer bottom (floor - only around edges, center is hollow)
    for i in range(n_points):
        i_next = (i + 1) % n_points
        # Triangle between outer bottom and inner bottom
        v0 = outer_bottom_start + i
        v1 = inner_bottom_start + i
        v2 = inner_bottom_start + i_next
        faces.append([3, v0, v1, v2])
        
        v0 = outer_bottom_start + i
        v1 = inner_bottom_start + i_next
        v2 = outer_bottom_start + i_next
        faces.append([3, v0, v1, v2])
    
    # 2. Outer walls (outer bottom to outer top)
    for i in range(n_points):
        i_next = (i + 1) % n_points
        v0 = outer_bottom_start + i
        v1 = outer_top_start + i
        v2 = outer_top_start + i_next
        faces.append([3, v0, v1, v2])
        
        v0 = outer_bottom_start + i
        v1 = outer_top_start + i_next
        v2 = outer_bottom_start + i_next
        faces.append([3, v0, v1, v2])
    
    # 3. Inner walls (inner bottom to inner top)
    for i in range(n_points):
        i_next = (i + 1) % n_points
        # Note: reverse winding for inner surface
        v0 = inner_bottom_start + i
        v1 = inner_top_start + i_next
        v2 = inner_top_start + i
        faces.append([3, v0, v1, v2])
        
        v0 = inner_bottom_start + i
        v1 = inner_bottom_start + i_next
        v2 = inner_top_start + i_next
        faces.append([3, v0, v1, v2])
    
    # 4. Top rim (connect outer top to inner top)
    for i in range(n_points):
        i_next = (i + 1) % n_points
        v0 = outer_top_start + i
        v1 = inner_top_start + i
        v2 = inner_top_start + i_next
        faces.append([3, v0, v1, v2])
        
        v0 = outer_top_start + i
        v1 = inner_top_start + i_next
        v2 = outer_top_start + i_next
        faces.append([3, v0, v1, v2])
    
    # Convert to numpy arrays
    vertices = np.array(vertices, dtype=np.float32)
    faces_array = []
    for face in faces:
        faces_array.extend(face)
    faces_array = np.array(faces_array, dtype=np.int32)
    
    # Create mesh
    mesh = pv.PolyData(vertices, faces_array)
    
    logger.info(f"Created hollow base with {mesh.n_points} vertices, {mesh.n_faces} faces")
    
    return mesh


def generate_base_for_shell(shell: pv.PolyData, jaw_type: str = "upper",
                            base_height: float = 20.0,
                            margin_ok: float = 8.0,
                            margin_uk: float = 6.0,
                            wall_thickness: float = 2.8,
                            floor_thickness: float = 2.0) -> pv.PolyData:
    """
    Generate a base (socle) for a tooth shell.
    
    Args:
        shell: Input tooth shell mesh
        jaw_type: "upper" or "lower"
        base_height: Height of base in mm
        margin_ok: Margin for upper jaw in mm
        margin_uk: Margin for lower jaw in mm
        wall_thickness: Wall thickness in mm
        floor_thickness: Floor thickness in mm
        
    Returns:
        Base mesh
    """
    logger.info(f"Generating {jaw_type} jaw base")
    
    # Determine margin based on jaw type
    margin = margin_ok if jaw_type == "upper" else margin_uk
    
    # Extract footprint
    footprint = get_footprint_from_mesh(shell, z_ratio=0.3, jaw_type=jaw_type)
    
    # Expand footprint
    expanded_footprint = expand_footprint(footprint, margin, jaw_type)
    
    # Create hollow base
    base = create_hollow_base(
        expanded_footprint,
        base_height=base_height,
        wall_thickness=wall_thickness,
        floor_thickness=floor_thickness,
        jaw_type=jaw_type
    )
    
    return base
