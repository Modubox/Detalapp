# Dental Socle Generator

Automated generator for print-ready dental models with standardized bases.

## Overview

This tool processes STL scans of dental shells (tooth crowns) and automatically generates print-ready models with hollow, shaped bases (socles) according to dental standards.

### Key Features

- **Always print-ready**: Guaranteed watertight, manifold output with consistent normals
- **Standardized bases**: Angular/polygonal for upper jaw (OK), round/elliptical for lower jaw (UK)
- **Hollow construction**: Wall thickness 2.8mm, floor thickness 2.0mm
- **Robust processing**: Never crashes or hangs, automatic fallback mechanisms
- **Local processing**: No cloud dependencies, all operations run locally

## Requirements

- Python 3.8+
- VTK 9.3.0
- PyVista 0.43.1
- NumPy, SciPy, Shapely, alphashape

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

Process upper jaw (OK):
```bash
python test_cli.py --upper shell_upper.stl --output outputs/OK_ready.stl
```

Process lower jaw (UK):
```bash
python test_cli.py --lower shell_lower.stl --output outputs/UK_ready.stl
```

### Options

- `--upper FILE` - Input STL for upper jaw
- `--lower FILE` - Input STL for lower jaw
- `--output FILE` - Output STL path (required)
- `--height MM` - Base height in mm (default: 20.0, min: 15.0)
- `--force-voxel` - Force voxel union mode (skip VTK boolean)
- `--max-boolean-seconds SEC` - Timeout for VTK boolean (default: 20)
- `--export-on-fail` - Export even if validation fails (debug mode)
- `--verbose, -v` - Verbose output

### Examples

Force voxel mode for guaranteed speed:
```bash
python test_cli.py --upper shell.stl --force-voxel --output outputs/OK_voxel.stl
```

Debug mode (export on validation failure):
```bash
python test_cli.py --upper shell.stl --export-on-fail --output outputs/OK_debug.stl
```

Custom base height:
```bash
python test_cli.py --lower shell.stl --height 18.0 --output outputs/UK_18mm.stl
```

## Processing Pipeline

1. **Load Shell**: Load and validate input STL, auto-correct units if needed
2. **Generate Base**: Create hollow base with jaw-specific shape and margins
3. **Merge**: Union shell and base using VTK boolean or voxel fallback
4. **Post-Process**:
   - Re-zero: Ensure base at Z=0
   - Orientation: Ensure teeth point +Z
   - Decimation: Reduce face count if needed (marching cubes output)
   - Clean: Remove duplicates and degenerate faces
   - Normals: Compute consistent normals
5. **Validate**: Check watertight, manifold, dimensions, orientation
6. **Export**: Save as binary STL

## Architecture

```
core/
├── mesh_processor.py    - Main processing pipeline
├── base_generator.py    - Base/socle generation
├── voxel_processor.py   - Voxel-based union operations
├── orientation.py       - Orientation enforcement
└── validator.py         - Quality validation

test_cli.py             - Command-line interface
```

## Validation Checks

The output is validated for:
- **Manifold**: Watertight mesh with no holes
- **Z-Zero**: Base at Z=0 (tolerance ±0.05mm)
- **Orientation**: Teeth pointing +Z direction
- **Face count**: Reasonable polygon count (<500k faces)
- **Dimensions**: Plausible dental model size (45-95mm width, 35-90mm depth)
- **Normals**: Consistent normal orientation

## Standards

- **Upper jaw (OK)**: 
  - Angular/polygonal base shape
  - 8mm margin around shell
  
- **Lower jaw (UK)**:
  - Round/elliptical base shape
  - 6mm margin around shell

- **Base construction**:
  - Hollow with 2.8mm wall thickness
  - 2.0mm floor thickness
  - Default 20mm height (configurable 15-50mm)

## Phase A Status

✓ Core architecture implemented
✓ Voxel union with marching cubes
✓ Post-processing pipeline (rezero, orientation, decimation)
✓ VTK boolean with timeout
✓ Validation with reasonable tolerances
✓ CLI with all required flags

## Future Phases

- **Phase B**: Enhanced footprint detection and template-based shapes
- **Phase C**: Dual viewport UI with drag & drop, live preview

## License

Proprietary - Modubox
