"""
Command-line interface for testing the dental socle generator.
"""
import argparse
import logging
import sys
from pathlib import Path

from core.mesh_processor import DentalMeshProcessor


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    
    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.addHandler(console_handler)
    
    # Suppress some verbose loggers
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('matplotlib').setLevel(logging.WARNING)


def main():
    parser = argparse.ArgumentParser(
        description='Dental Socle Generator - CLI Test Interface'
    )
    
    # Input
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--upper', type=str, 
                            help='Path to upper jaw (OK) STL file')
    input_group.add_argument('--lower', type=str,
                            help='Path to lower jaw (UK) STL file')
    
    # Output
    parser.add_argument('--output', type=str, required=True,
                       help='Output STL file path')
    
    # Processing options
    parser.add_argument('--height', type=float, default=20.0,
                       help='Base height in mm (default: 20.0, min: 15.0)')
    
    parser.add_argument('--force-voxel', action='store_true',
                       help='Force voxel union mode (skip VTK boolean)')
    
    parser.add_argument('--max-boolean-seconds', type=float, default=20.0,
                       help='Max seconds for VTK boolean before timeout (default: 20)')
    
    parser.add_argument('--export-on-fail', action='store_true',
                       help='Export STL even if validation fails (debug mode)')
    
    # Logging
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # Determine jaw type and input file
    if args.upper:
        jaw_type = "upper"
        input_file = args.upper
    else:
        jaw_type = "lower"
        input_file = args.lower
    
    # Validate input file exists
    if not Path(input_file).exists():
        logger.error(f"Input file not found: {input_file}")
        return 1
    
    # Validate height
    if args.height < 15.0:
        logger.warning(f"Height {args.height}mm is below minimum 15mm, using 15mm")
        args.height = 15.0
    
    # Create output directory if needed
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Banner
    logger.info("=" * 70)
    logger.info("DENTAL SOCLE GENERATOR - CLI")
    logger.info("=" * 70)
    logger.info(f"Input: {input_file}")
    logger.info(f"Jaw type: {jaw_type.upper()}")
    logger.info(f"Base height: {args.height}mm")
    logger.info(f"Output: {args.output}")
    logger.info(f"Force voxel: {args.force_voxel}")
    logger.info(f"VTK boolean timeout: {args.max_boolean_seconds}s")
    logger.info(f"Export on fail: {args.export_on_fail}")
    logger.info("=" * 70)
    
    try:
        # Create processor
        processor = DentalMeshProcessor()
        
        # Load shell
        logger.info("\n" + "=" * 70)
        logger.info("STEP 1: LOADING SHELL")
        logger.info("=" * 70)
        processor.load_shell(input_file)
        
        # Generate base
        logger.info("\n" + "=" * 70)
        logger.info("STEP 2: GENERATING BASE")
        logger.info("=" * 70)
        processor.generate_base(jaw_type=jaw_type, base_height=args.height)
        
        # Merge
        logger.info("\n" + "=" * 70)
        logger.info("STEP 3: MERGING SHELL AND BASE")
        logger.info("=" * 70)
        success, method = processor.merge_meshes(
            force_voxel=args.force_voxel,
            max_boolean_seconds=args.max_boolean_seconds
        )
        
        if not success:
            logger.error("Merge failed")
            return 1
        
        # Validate
        logger.info("\n" + "=" * 70)
        logger.info("STEP 4: VALIDATION")
        logger.info("=" * 70)
        validation = processor.validate(strict=not args.export_on_fail)
        
        # Save
        logger.info("\n" + "=" * 70)
        logger.info("STEP 5: EXPORT")
        logger.info("=" * 70)
        
        try:
            processor.save(args.output, force_export=args.export_on_fail)
            logger.info(f"✓ Successfully exported to: {args.output}")
        except ValueError as e:
            if args.export_on_fail:
                # Force export despite validation failure
                logger.warning(f"Validation failed but export forced: {e}")
                processor.merged.save(args.output)
                logger.info(f"✓ Exported (with validation errors) to: {args.output}")
            else:
                logger.error(f"Export failed: {e}")
                logger.error("Use --export-on-fail to export anyway")
                return 1
        
        # Final summary
        logger.info("\n" + processor.get_processing_summary())
        
        # Final result
        logger.info("\n" + "=" * 70)
        if validation.is_valid():
            logger.info("✓✓✓ SUCCESS - ALL VALIDATIONS PASSED ✓✓✓")
        else:
            if args.export_on_fail:
                logger.warning("⚠ WARNING - VALIDATION FAILED BUT EXPORTED ⚠")
            else:
                logger.error("✗✗✗ FAILED - VALIDATION ERRORS ✗✗✗")
        logger.info("=" * 70)
        
        return 0 if validation.is_valid() or args.export_on_fail else 1
        
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
