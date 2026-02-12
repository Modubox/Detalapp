"""
Voxel-based mesh processing.
Provides robust union operation using voxelization and marching cubes.
"""
import numpy as np
import pyvista as pv
import vtk
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


def voxelize_mesh(mesh: pv.PolyData, voxel_size: float = 0.2) -> pv.ImageData:
    """
    Convert mesh to voxel grid.
    
    Args:
        mesh: Input mesh
        voxel_size: Size of voxels in mm (smaller = more detail but slower)
        
    Returns:
        Voxel grid as ImageData
    """
    logger.info(f"Voxelizing mesh with voxel_size={voxel_size}mm")
    
    # Get bounds and create a slightly larger grid
    bounds = mesh.bounds
    padding = voxel_size * 2
    
    x_min, x_max = bounds[0] - padding, bounds[1] + padding
    y_min, y_max = bounds[2] - padding, bounds[3] + padding
    z_min, z_max = bounds[4] - padding, bounds[5] + padding
    
    # Calculate dimensions
    x_dim = int((x_max - x_min) / voxel_size) + 1
    y_dim = int((y_max - y_min) / voxel_size) + 1
    z_dim = int((z_max - z_min) / voxel_size) + 1
    
    logger.info(f"Voxel grid dimensions: {x_dim} x {y_dim} x {z_dim} "
               f"= {x_dim * y_dim * z_dim:,} voxels")
    
    # Create voxel grid
    voxels = pv.ImageData()
    voxels.dimensions = (x_dim, y_dim, z_dim)
    voxels.origin = (x_min, y_min, z_min)
    voxels.spacing = (voxel_size, voxel_size, voxel_size)
    
    # Use VTK's voxelization
    pol2stenc = vtk.vtkPolyDataToImageStencil()
    pol2stenc.SetInputData(mesh)
    pol2stenc.SetOutputOrigin(voxels.origin)
    pol2stenc.SetOutputSpacing(voxels.spacing)
    pol2stenc.SetOutputWholeExtent(voxels.extent)
    pol2stenc.Update()
    
    # Convert stencil to image data
    stencil = pol2stenc.GetOutput()
    
    imgstenc = vtk.vtkImageStencilToImage()
    imgstenc.SetInputData(stencil)
    imgstenc.SetInsideValue(1)
    imgstenc.SetOutsideValue(0)
    imgstenc.Update()
    
    voxel_grid = pv.wrap(imgstenc.GetOutput())
    
    # Count filled voxels
    scalars = voxel_grid.point_data.get_array(0)
    if scalars is not None:
        filled = np.sum(scalars > 0)
        total = len(scalars)
        logger.info(f"Filled voxels: {filled:,} / {total:,} ({100*filled/total:.1f}%)")
    
    return voxel_grid


def union_voxel_grids(grids: List[pv.ImageData]) -> pv.ImageData:
    """
    Union multiple voxel grids.
    
    Args:
        grids: List of voxel grids to union
        
    Returns:
        Unified voxel grid
    """
    if len(grids) == 0:
        raise ValueError("No grids to union")
    
    if len(grids) == 1:
        return grids[0]
    
    logger.info(f"Unioning {len(grids)} voxel grids")
    
    # Start with first grid
    result = grids[0].copy()
    result_scalars = result.point_data.get_array(0).copy()
    
    # Union with remaining grids
    for i, grid in enumerate(grids[1:], 1):
        logger.info(f"Unioning grid {i+1}/{len(grids)}")
        
        # Ensure grids have same dimensions and spacing
        if grid.dimensions != result.dimensions:
            logger.warning(f"Grid {i+1} has different dimensions, resampling")
            # Resample to match result grid
            resampled = grid.sample(result)
            grid_scalars = resampled.point_data.get_array(0)
        else:
            grid_scalars = grid.point_data.get_array(0)
        
        # Union: set voxel to 1 if either grid has it filled
        result_scalars = np.maximum(result_scalars, grid_scalars)
    
    result.point_data[result.point_data.keys()[0]] = result_scalars
    
    filled = np.sum(result_scalars > 0)
    total = len(result_scalars)
    logger.info(f"Union result: {filled:,} / {total:,} filled voxels ({100*filled/total:.1f}%)")
    
    return result


def marching_cubes(voxel_grid: pv.ImageData, iso_value: float = 0.5) -> pv.PolyData:
    """
    Extract surface from voxel grid using marching cubes.
    
    Args:
        voxel_grid: Input voxel grid
        iso_value: Iso-surface value (0.5 is midpoint between 0 and 1)
        
    Returns:
        Surface mesh
    """
    logger.info("Extracting surface with marching cubes")
    
    # Use VTK's flying edges (optimized marching cubes)
    try:
        surface = voxel_grid.contour([iso_value], method='flying_edges')
        logger.info(f"Marching cubes generated {surface.n_faces:,} faces, {surface.n_points:,} points")
    except Exception as e:
        logger.warning(f"Flying edges failed: {e}, trying marching cubes")
        surface = voxel_grid.contour([iso_value], method='marching_cubes')
        logger.info(f"Marching cubes generated {surface.n_faces:,} faces, {surface.n_points:,} points")
    
    return surface


def decimate_mesh(mesh: pv.PolyData, target_reduction: float = 0.7,
                  max_faces: int = 400000, preserve_topology: bool = True) -> pv.PolyData:
    """
    Reduce mesh face count using quadric decimation.
    
    Args:
        mesh: Input mesh
        target_reduction: Target reduction ratio (0.7 = reduce by 70%)
        max_faces: Maximum allowed faces
        preserve_topology: If True, preserve mesh topology
        
    Returns:
        Decimated mesh
    """
    initial_faces = mesh.n_faces
    
    if initial_faces <= max_faces:
        logger.info(f"Mesh has {initial_faces:,} faces, no decimation needed (limit: {max_faces:,})")
        return mesh
    
    logger.info(f"Decimating mesh from {initial_faces:,} faces (limit: {max_faces:,})")
    
    # Calculate reduction needed
    reduction_ratio = max(target_reduction, 1.0 - (max_faces / initial_faces))
    reduction_ratio = min(0.95, reduction_ratio)  # Don't reduce more than 95%
    
    logger.info(f"Using reduction ratio: {reduction_ratio:.2%}")
    
    # Use quadric decimation
    decimator = vtk.vtkQuadricDecimation()
    decimator.SetInputData(mesh)
    decimator.SetTargetReduction(reduction_ratio)
    
    if preserve_topology:
        decimator.AttributeErrorMetricOn()
        decimator.VolumePreservationOn()
    
    decimator.Update()
    
    decimated = pv.wrap(decimator.GetOutput())
    final_faces = decimated.n_faces
    
    logger.info(f"Decimation complete: {initial_faces:,} -> {final_faces:,} faces "
               f"({100*(1-final_faces/initial_faces):.1f}% reduction)")
    
    return decimated


def clean_mesh(mesh: pv.PolyData) -> pv.PolyData:
    """
    Clean mesh: remove duplicate points, degenerate faces, etc.
    
    Args:
        mesh: Input mesh
        
    Returns:
        Cleaned mesh
    """
    logger.info("Cleaning mesh")
    
    initial_points = mesh.n_points
    initial_faces = mesh.n_faces
    
    # Clean
    cleaned = mesh.clean(
        point_merging=True,
        tolerance=0.0001,
        lines_to_points=False,
        polys_to_lines=False,
        strips_to_polys=False
    )
    
    logger.info(f"Cleaning: {initial_points:,} -> {cleaned.n_points:,} points, "
               f"{initial_faces:,} -> {cleaned.n_faces:,} faces")
    
    return cleaned


def compute_normals(mesh: pv.PolyData, consistent: bool = True) -> pv.PolyData:
    """
    Compute consistent normals.
    
    Args:
        mesh: Input mesh
        consistent: If True, enforce consistent normal orientation
        
    Returns:
        Mesh with computed normals
    """
    logger.info("Computing normals")
    
    with_normals = mesh.compute_normals(
        cell_normals=True,
        point_normals=True,
        consistent_normals=consistent,
        auto_orient_normals=True,
        flip_normals=False
    )
    
    return with_normals


def voxel_union(meshes: List[pv.PolyData], voxel_size: float = 0.2,
                post_process: bool = True) -> pv.PolyData:
    """
    Perform voxel-based union of multiple meshes.
    
    This is the robust fallback when Boolean operations fail or timeout.
    
    Args:
        meshes: List of meshes to union
        voxel_size: Voxel size in mm (smaller = more detail, slower)
        post_process: If True, apply post-processing (decimate, clean, normals)
        
    Returns:
        Unified mesh
    """
    logger.info(f"Starting voxel union of {len(meshes)} meshes")
    logger.info(f"Voxel size: {voxel_size}mm")
    
    # Step 1: Voxelize all meshes
    voxel_grids = []
    for i, mesh in enumerate(meshes):
        logger.info(f"Voxelizing mesh {i+1}/{len(meshes)}")
        voxel_grid = voxelize_mesh(mesh, voxel_size=voxel_size)
        voxel_grids.append(voxel_grid)
    
    # Step 2: Union voxel grids
    unified_voxels = union_voxel_grids(voxel_grids)
    
    # Step 3: Extract surface with marching cubes
    surface = marching_cubes(unified_voxels)
    
    if not post_process:
        logger.info("Skipping post-processing")
        return surface
    
    # Step 4: Post-processing
    logger.info("Starting post-processing pipeline")
    
    # 4a: Decimate to reduce face count
    surface = decimate_mesh(surface, target_reduction=0.7, max_faces=400000)
    
    # 4b: Clean mesh
    surface = clean_mesh(surface)
    
    # 4c: Compute normals
    surface = compute_normals(surface, consistent=True)
    
    logger.info("Voxel union complete")
    
    return surface
