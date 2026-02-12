"""
Main mesh processor.
Handles loading, processing, and merging of dental meshes with bases.
"""
import numpy as np
import pyvista as pv
import vtk
import logging
import time
import multiprocessing
from typing import Optional, Tuple
from pathlib import Path

from .orientation import enforce_teeth_orientation, rezero_mesh
from .voxel_processor import voxel_union, decimate_mesh, clean_mesh, compute_normals
from .base_generator import generate_base_for_shell
from .validator import validate_mesh, ValidationResult

logger = logging.getLogger(__name__)


def _vtk_boolean_worker(shell_path: str, base_path: str, output_path: str, 
                        operation: str = "union"):
    """
    Worker function to run VTK boolean in separate process.
    This allows us to timeout/kill if it hangs.
    """
    try:
        import pyvista as pv
        import vtk
        
        # Load meshes
        shell = pv.read(shell_path)
        base = pv.read(base_path)
        
        # Perform boolean union
        boolean_filter = vtk.vtkBooleanOperationPolyDataFilter()
        boolean_filter.SetOperationToUnion()
        boolean_filter.SetInputData(0, shell)
        boolean_filter.SetInputData(1, base)
        boolean_filter.Update()
        
        result = pv.wrap(boolean_filter.GetOutput())
        
        # Save result
        result.save(output_path)
        
        return True
    except Exception as e:
        import logging
        logging.error(f"VTK Boolean failed: {e}")
        return False


def vtk_boolean_union_with_timeout(shell: pv.PolyData, base: pv.PolyData,
                                   timeout_seconds: float = 20.0) -> Optional[pv.PolyData]:
    """
    Attempt VTK boolean union with timeout.
    
    If operation takes longer than timeout, kill it and return None.
    
    Args:
        shell: Tooth shell mesh
        base: Base mesh
        timeout_seconds: Maximum time to wait
        
    Returns:
        Unified mesh or None if timeout/failure
    """
    logger.info(f"Attempting VTK boolean union (timeout: {timeout_seconds}s)")
    
    # Save inputs to temp files for subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        shell_path = Path(tmpdir) / "shell.vtk"
        base_path = Path(tmpdir) / "base.vtk"
        output_path = Path(tmpdir) / "result.vtk"
        
        shell.save(str(shell_path))
        base.save(str(base_path))
        
        # Run in separate process
        process = multiprocessing.Process(
            target=_vtk_boolean_worker,
            args=(str(shell_path), str(base_path), str(output_path), "union")
        )
        
        start_time = time.time()
        process.start()
        process.join(timeout=timeout_seconds)
        
        elapsed = time.time() - start_time
        
        if process.is_alive():
            logger.warning(f"VTK boolean timed out after {elapsed:.1f}s, terminating process")
            process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                logger.warning("Process still alive, killing forcefully")
                process.kill()
                process.join()
            return None
        
        if process.exitcode != 0:
            logger.warning(f"VTK boolean process failed with exit code {process.exitcode}")
            return None
        
        # Load result
        if output_path.exists():
            result = pv.read(str(output_path))
            logger.info(f"VTK boolean succeeded in {elapsed:.1f}s")
            return result
        else:
            logger.warning("VTK boolean did not produce output file")
            return None


def post_process_merged_mesh(mesh: pv.PolyData, 
                             from_voxel: bool = False) -> pv.PolyData:
    """
    Apply post-processing pipeline after merge.
    
    Critical steps (Phase A requirements):
    1. Re-zero: ensure base at Z=0
    2. Orientation: ensure teeth point +Z
    3. Face count reduction (especially after voxel)
    4. Clean mesh
    5. Compute normals
    
    Args:
        mesh: Merged mesh
        from_voxel: If True, more aggressive decimation needed
        
    Returns:
        Post-processed mesh
    """
    logger.info("=" * 60)
    logger.info("POST-PROCESSING PIPELINE")
    logger.info("=" * 60)
    
    # Step 1: Re-zero
    logger.info("Step 1: Re-zeroing mesh")
    mesh = rezero_mesh(mesh, tolerance=0.05)
    
    # Step 2: Enforce orientation
    logger.info("Step 2: Enforcing teeth orientation")
    mesh = enforce_teeth_orientation(mesh)
    
    # Step 3: Re-zero again (after potential flip)
    logger.info("Step 3: Re-zeroing after orientation")
    mesh = rezero_mesh(mesh, tolerance=0.05)
    
    # Step 4: Decimate if needed (especially for voxel output)
    if from_voxel or mesh.n_faces > 400000:
        logger.info("Step 4: Decimating mesh")
        mesh = decimate_mesh(mesh, target_reduction=0.7, max_faces=400000)
    else:
        logger.info("Step 4: Skipping decimation (face count OK)")
    
    # Step 5: Clean mesh
    logger.info("Step 5: Cleaning mesh")
    mesh = clean_mesh(mesh)
    
    # Step 6: Compute normals
    logger.info("Step 6: Computing normals")
    mesh = compute_normals(mesh, consistent=True)
    
    logger.info("=" * 60)
    logger.info("POST-PROCESSING COMPLETE")
    logger.info("=" * 60)
    
    return mesh


class DentalMeshProcessor:
    """Main processor for dental mesh generation."""
    
    def __init__(self):
        self.shell = None
        self.base = None
        self.merged = None
        self.jaw_type = "upper"
        self.processing_log = []
        
    def load_shell(self, file_path: str):
        """Load tooth shell STL file."""
        logger.info(f"Loading shell from: {file_path}")
        
        self.shell = pv.read(file_path)
        
        # Convert units if needed (some STLs are in meters, we need mm)
        bounds = self.shell.bounds
        max_dim = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
        
        if max_dim < 10:  # Likely in meters
            logger.warning(f"Shell appears to be in wrong units (max_dim={max_dim}), scaling by 1000")
            points = self.shell.points * 1000
            self.shell.points = points
            self.processing_log.append("Units corrected: scaled by 1000 (meters to mm)")
        
        logger.info(f"Loaded shell: {self.shell.n_points} points, {self.shell.n_faces} faces")
        logger.info(f"Bounds: X=[{bounds[0]:.1f}, {bounds[1]:.1f}], "
                   f"Y=[{bounds[2]:.1f}, {bounds[3]:.1f}], "
                   f"Z=[{bounds[4]:.1f}, {bounds[5]:.1f}]")
        
    def generate_base(self, jaw_type: str = "upper", base_height: float = 20.0):
        """Generate base for loaded shell."""
        if self.shell is None:
            raise ValueError("No shell loaded")
        
        self.jaw_type = jaw_type
        logger.info(f"Generating {jaw_type} jaw base (height={base_height}mm)")
        
        self.base = generate_base_for_shell(
            self.shell,
            jaw_type=jaw_type,
            base_height=base_height
        )
        
        logger.info(f"Base generated: {self.base.n_points} points, {self.base.n_faces} faces")
        
    def merge_meshes(self, force_voxel: bool = False, 
                    max_boolean_seconds: float = 20.0) -> Tuple[bool, str]:
        """
        Merge shell and base.
        
        Args:
            force_voxel: If True, skip VTK boolean and use voxel directly
            max_boolean_seconds: Timeout for VTK boolean
            
        Returns:
            (success, method_used)
        """
        if self.shell is None or self.base is None:
            raise ValueError("Shell and base must be loaded/generated first")
        
        logger.info("=" * 60)
        logger.info("MERGE OPERATION")
        logger.info("=" * 60)
        
        method_used = "unknown"
        timeout_occurred = False
        
        if force_voxel:
            logger.info("Force voxel mode enabled, skipping VTK boolean")
            method_used = "voxel_union"
            self.merged = voxel_union([self.shell, self.base], voxel_size=0.2, post_process=False)
            from_voxel = True
        else:
            # Try VTK boolean first
            logger.info("Attempting VTK boolean union")
            result = vtk_boolean_union_with_timeout(
                self.shell, self.base, 
                timeout_seconds=max_boolean_seconds
            )
            
            if result is not None:
                logger.info("VTK boolean succeeded")
                method_used = "vtk_boolean"
                self.merged = result
                from_voxel = False
            else:
                logger.warning("VTK boolean failed/timeout, falling back to voxel union")
                method_used = "voxel_union"
                timeout_occurred = True
                self.merged = voxel_union([self.shell, self.base], voxel_size=0.2, post_process=False)
                from_voxel = True
        
        self.processing_log.append(f"Merge method: {method_used}")
        if timeout_occurred:
            self.processing_log.append(f"VTK boolean timeout occurred (>{max_boolean_seconds}s)")
        
        # Apply post-processing pipeline
        self.merged = post_process_merged_mesh(self.merged, from_voxel=from_voxel)
        
        logger.info("=" * 60)
        logger.info("MERGE COMPLETE")
        logger.info("=" * 60)
        
        return True, method_used
    
    def validate(self, strict: bool = True) -> ValidationResult:
        """Validate the merged mesh."""
        if self.merged is None:
            raise ValueError("No merged mesh to validate")
        
        logger.info("=" * 60)
        logger.info("VALIDATION")
        logger.info("=" * 60)
        
        result = validate_mesh(self.merged, jaw_type=self.jaw_type, strict=strict)
        
        logger.info(result.get_report())
        
        return result
    
    def save(self, output_path: str, force_export: bool = False):
        """
        Save merged mesh to file.
        
        Args:
            output_path: Output file path
            force_export: If True, export even if validation fails
        """
        if self.merged is None:
            raise ValueError("No merged mesh to save")
        
        # Validate first
        validation = self.validate(strict=not force_export)
        
        if not validation.is_valid() and not force_export:
            raise ValueError("Validation failed. Use force_export=True to export anyway.")
        
        logger.info(f"Saving mesh to: {output_path}")
        self.merged.save(output_path)
        logger.info(f"Saved successfully")
        
    def get_processing_summary(self) -> str:
        """Get a summary of processing steps."""
        lines = ["=" * 60, "PROCESSING SUMMARY", "=" * 60]
        
        for log_entry in self.processing_log:
            lines.append(f"  • {log_entry}")
        
        if self.merged:
            lines.append("")
            lines.append(f"Final mesh: {self.merged.n_points:,} points, {self.merged.n_faces:,} faces")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)
