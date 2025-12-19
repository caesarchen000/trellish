#!/usr/bin/env python3
"""
Generate 3D mesh from an image using TRELLIS.2

Usage:
    python generate_mesh.py [input_image] [--output OUTPUT] [--resolution RESOLUTION]
    
Examples:
    python generate_mesh.py my_image.png
    python generate_mesh.py my_image.png --output result.obj
    python generate_mesh.py my_image.png --faces 20000  # Small mesh (20k faces)
    python generate_mesh.py my_image.png --faces 100000 --texture-size 4096  # High quality
"""

import os
import sys
import argparse
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Can save GPU memory

import torch
from PIL import Image
from trellis2.pipelines import Trellis2ImageTo3DPipeline
import o_voxel
import numpy as np


def generate_mesh(
    image_path: str,
    output_path: str = "output_mesh.obj",
    resolution: str = "1024",
    decimation_target: int = 50000,
    texture_size: int = 2048,
    verbose: bool = True
):
    """
    Generate a 3D mesh from an input image.
    
    Args:
        image_path: Path to the input image
        output_path: Path where the output OBJ file will be saved
        resolution: Resolution for generation ("512", "1024", or "1536")
        decimation_target: Target number of faces for mesh simplification (lower = smaller file)
        texture_size: Size of the texture map (power of 2, e.g., 1024, 2048). Lower = smaller file
        verbose: Whether to print progress messages
    """
    
    if verbose:
        print(f"Loading pipeline...")
    
    # Load the pipeline
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.cuda()
    
    if verbose:
        print(f"Loading image: {image_path}")
    
    # Load and process image
    image = Image.open(image_path)
    
    if verbose:
        print(f"Generating 3D mesh (resolution: {resolution})...")
        print("This may take a few minutes...")
    
    # Generate mesh with specified resolution
    pipeline_type_map = {
        "512": "512",
        "1024": "1024_cascade",
        "1536": "1536_cascade"
    }
    
    if resolution not in pipeline_type_map:
        raise ValueError(f"Resolution must be one of: 512, 1024, 1536 (got {resolution})")
    
    mesh = pipeline.run(
        image,
        pipeline_type=pipeline_type_map[resolution]
    )[0]
    
    if verbose:
        print(f"Simplifying mesh (target: {decimation_target} faces)...")
    
    # Simplify mesh (required for nvdiffrast compatibility)
    mesh.simplify(16777216)  # nvdiffrast limit
    
    if verbose:
        print(f"Exporting mesh to {output_path}...")
        print(f"  - Texture size: {texture_size}x{texture_size}")
        print(f"  - Decimation target: {decimation_target} faces")
    
    # Process mesh (remeshing, UV unwrapping, texture baking)
    # This returns a trimesh object that we can export to OBJ
    processed_mesh = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=True,
        remesh_band=1,
        remesh_project=0,
        verbose=verbose,
    )

    # --- Normalize scale so the maximum distance between any two points <= 0.15 (e.g. 15 cm) ---
    # For an axis-aligned mesh, the maximum distance between any two points is the diagonal
    # of the bounding box (max corner - min corner).
    try:
        bounds = processed_mesh.bounds  # (2, 3) array: [min, max]
        extents = bounds[1] - bounds[0]
        diag = float(np.linalg.norm(extents))
        target_diag = 0.15  # 15 cm in meters (assuming units are meters)

        if diag > 0:
            scale = min(1.0, target_diag / diag)
            if verbose:
                print(f"Normalizing mesh scale:")
                print(f"  - Original bbox diagonal: {diag:.4f}")
                print(f"  - Target diagonal:        {target_diag:.4f}")
                print(f"  - Applied scale factor:   {scale:.4f}")
            processed_mesh.apply_scale(scale)
    except Exception as e:
        if verbose:
            print(f"Warning: failed to normalize mesh scale: {e}")
    
    # Export to OBJ format
    # This will create .obj and .mtl files, and save texture as .png
    processed_mesh.export(output_path)
    
    if verbose:
        print(f"\n✓ Success! Mesh saved to: {output_path}")
        file_size = os.path.getsize(output_path) / (1024 * 1024)  # Size in MB
        print(f"  File size: {file_size:.2f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Generate 3D mesh from an image using TRELLIS.2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "input_image",
        nargs="?",
        default="assets/example_image/T.png",
        help="Path to input image (default: assets/example_image/T.png)"
    )
    
    parser.add_argument(
        "--output", "-o",
        default="output_mesh.obj",
        help="Output OBJ file path (default: output_mesh.obj)"
    )
    
    parser.add_argument(
        "--resolution", "-r",
        choices=["512", "1024", "1536"],
        default="1024",
        help="Generation resolution (default: 1024). Higher = better quality but slower"
    )
    
    parser.add_argument(
        "--faces", "-f",
        type=int,
        default=50000,
        dest="decimation_target",
        help="Number of faces in the output mesh (default: 50000). Lower = smaller file but less detail. Examples: 10000 (small), 50000 (medium), 100000 (high), 500000 (very high)"
    )
    
    parser.add_argument(
        "--texture-size",
        type=int,
        default=2048,
        choices=[512, 1024, 2048, 4096, 8192],
        help="Texture map size (default: 2048). Must be power of 2. Lower = smaller file but less texture detail"
    )
    
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress messages"
    )
    
    args = parser.parse_args()
    
    # Validate input file exists
    if not os.path.exists(args.input_image):
        print(f"Error: Input image not found: {args.input_image}")
        sys.exit(1)
    
    # Generate mesh
    try:
        generate_mesh(
            image_path=args.input_image,
            output_path=args.output,
            resolution=args.resolution,
            decimation_target=args.decimation_target,
            texture_size=args.texture_size,
            verbose=not args.quiet
        )
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
