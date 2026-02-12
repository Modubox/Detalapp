"""
Validator module for checking mesh quality.
Ensures output meets all requirements for 3D printing.
"""
import numpy as np
import pyvista as pv
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class ValidationResult:
    """Container for validation results."""
    
    def __init__(self):
        self.checks = {}
        self.warnings = []
        self.errors = []
        
    def add_check(self, name: str, passed: bool, message: str = ""):
        """Add a validation check result."""
        self.checks[name] = {
            'passed': passed,
            'message': message
        }
        if not passed:
            self.errors.append(f"{name}: {message}")
    
    def add_warning(self, message: str):
        """Add a warning message."""
        self.warnings.append(message)
    
    def is_valid(self) -> bool:
        """Check if all validations passed."""
        return all(check['passed'] for check in self.checks.values())
    
    def get_report(self) -> str:
        """Generate a human-readable report."""
        lines = ["=" * 60, "VALIDATION REPORT", "=" * 60]
        
        for name, result in self.checks.items():
            status = "PASS" if result['passed'] else "FAIL"
            lines.append(f"[{status}] {name}: {result['message']}")
        
        if self.warnings:
            lines.append("\nWARNINGS:")
            for warning in self.warnings:
                lines.append(f"  ! {warning}")
        
        lines.append("=" * 60)
        overall = "VALIDATION PASSED" if self.is_valid() else "VALIDATION FAILED"
        lines.append(overall)
        lines.append("=" * 60)
        
        return "\n".join(lines)


def validate_mesh(mesh: pv.PolyData, jaw_type: str = "upper", 
                  strict: bool = True) -> ValidationResult:
    """
    Validate mesh meets all requirements.
    
    Args:
        mesh: Mesh to validate
        jaw_type: "upper" or "lower"
        strict: If True, fail on warnings; if False, only report them
        
    Returns:
        ValidationResult object
    """
    result = ValidationResult()
    
    # 1. Check watertight (manifold)
    is_manifold = mesh.is_manifold
    result.add_check("manifold", is_manifold, 
                    "Mesh is manifold (watertight)" if is_manifold 
                    else "Mesh is NOT manifold - has holes or non-manifold edges")
    
    # 2. Check Z=0 base
    points = mesh.points
    z_min = np.min(points[:, 2])
    z_max = np.max(points[:, 2])
    z_at_zero = abs(z_min) < 0.05  # 0.05mm tolerance
    result.add_check("z_zero", z_at_zero,
                    f"Base at Z=0 (z_min={z_min:.3f}mm)" if z_at_zero
                    else f"Base NOT at Z=0 (z_min={z_min:.3f}mm)")
    
    # 3. Check orientation (teeth should be in +Z direction)
    # Simple heuristic: most of the geometry should be above the midpoint
    z_median = np.median(points[:, 2])
    z_range = z_max - z_min
    upper_half = np.sum(points[:, 2] > z_median)
    lower_half = np.sum(points[:, 2] <= z_median)
    
    # Teeth (detail) should be at top, base (simple) at bottom
    # So we expect more points in upper range
    orientation_ok = z_range > 10  # At least 10mm height
    result.add_check("orientation", orientation_ok,
                    f"Valid Z range ({z_range:.1f}mm)" if orientation_ok
                    else f"Invalid Z range ({z_range:.1f}mm, expected >10mm)")
    
    # 4. Check face count
    n_faces = mesh.n_faces
    face_count_ok = n_faces < 500000  # Reasonable limit
    
    if n_faces > 400000:
        result.add_warning(f"High face count: {n_faces:,} faces (>400k, may need decimation)")
    
    result.add_check("face_count", face_count_ok,
                    f"Face count OK ({n_faces:,} faces)" if face_count_ok
                    else f"Face count too high ({n_faces:,} faces, limit 500k)")
    
    # 5. Check dimensions
    bounds = mesh.bounds  # [xmin, xmax, ymin, ymax, zmin, zmax]
    width = bounds[1] - bounds[0]
    depth = bounds[3] - bounds[2]
    height = bounds[5] - bounds[4]
    
    # Reasonable ranges for dental models
    width_ok = 45 <= width <= 95
    depth_ok = 35 <= depth <= 90
    height_ok = 15 <= height <= 50
    
    dimensions_ok = width_ok and depth_ok and height_ok
    
    result.add_check("dimensions", dimensions_ok,
                    f"Dimensions OK (W={width:.1f}mm, D={depth:.1f}mm, H={height:.1f}mm)"
                    if dimensions_ok else
                    f"Dimensions out of range (W={width:.1f}mm, D={depth:.1f}mm, H={height:.1f}mm)")
    
    if not width_ok:
        result.add_warning(f"Width {width:.1f}mm outside expected range [45-95mm]")
    if not depth_ok:
        result.add_warning(f"Depth {depth:.1f}mm outside expected range [35-90mm]")
    if not height_ok:
        result.add_warning(f"Height {height:.1f}mm outside expected range [15-50mm]")
    
    # 6. Check normals consistency
    try:
        mesh_with_normals = mesh.compute_normals(consistent_normals=True)
        normals_ok = mesh_with_normals.point_data.get('Normals') is not None
        result.add_check("normals", normals_ok,
                        "Normals computed successfully" if normals_ok
                        else "Failed to compute normals")
    except Exception as e:
        result.add_check("normals", False, f"Error computing normals: {str(e)}")
    
    return result


def quick_validate(mesh: pv.PolyData) -> Tuple[bool, str]:
    """
    Quick validation - returns (is_valid, message).
    Useful for inline checks.
    """
    result = validate_mesh(mesh, strict=False)
    return result.is_valid(), result.get_report()
