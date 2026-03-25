#!/usr/bin/env python3
"""Demo: End-to-end SIMART pipeline on a synthetic articulated cabinet.

This demo creates a simple cabinet (base box + door) and demonstrates:
1. Mesh voxelization
2. Sparse 3D VQ-VAE encoding/decoding
3. Graph-based part segmentation
4. URDF generation with kinematic parameters

Usage:
    python examples/demo_pipeline.py [--output-dir OUTPUT_DIR] [--no-vqvae]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from simart.mesh.io import create_box_mesh
from simart.pipeline import SIMARTPipeline, PartSpec


def create_cabinet_mesh() -> tuple[np.ndarray, np.ndarray, list[PartSpec]]:
    """Create a synthetic cabinet with a base and a door.

    The cabinet consists of:
    - Part 0 (base): A box at origin
    - Part 1 (door): A thin box on the front face, hinged on the left side

    Returns:
        Tuple of (vertices, faces, part_specs).
    """
    # Base body
    base_verts, base_faces = create_box_mesh(
        center=(0.0, 0.0, 0.0), size=(0.5, 0.6, 0.4)
    )

    # Door (thin panel on front)
    door_verts, door_faces = create_box_mesh(
        center=(0.0, -0.31, 0.0), size=(0.48, 0.02, 0.38)
    )

    # Combine meshes
    num_base_verts = len(base_verts)
    combined_verts = np.vstack([base_verts, door_verts])
    combined_faces = np.vstack([base_faces, door_faces + num_base_verts])

    # Define part specs with seed points
    # Seed points for base: sample from base center region
    base_seeds = base_verts.copy()
    # Seed points for door: sample from door region
    door_seeds = door_verts.copy()

    part_specs = [
        PartSpec(
            part_id=0,
            name="base",
            seed_points=base_seeds,
            joint_type="fixed",
            parent_id=None,
            material="Wood",
            density=600.0,
        ),
        PartSpec(
            part_id=1,
            name="door",
            seed_points=door_seeds,
            joint_type="revolute",
            parent_id=0,
            joint_origin=(-0.24, -0.3, 0.0),
            joint_axis=(0.0, 0.0, 1.0),
            joint_limits=(-1.57, 0.0),  # -90 to 0 degrees
            material="Wood",
            density=500.0,
        ),
    ]

    return combined_verts, combined_faces, part_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="SIMART pipeline demo")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/demo_cabinet",
        help="Directory to save outputs",
    )
    parser.add_argument(
        "--no-vqvae",
        action="store_true",
        help="Skip VQ-VAE encoding (faster, segmentation only)",
    )
    args = parser.parse_args()

    print("=== SIMART Pipeline Demo ===\n")

    # Create synthetic cabinet
    print("1. Creating synthetic cabinet mesh...")
    vertices, faces, part_specs = create_cabinet_mesh()
    print(f"   Vertices: {len(vertices)}, Faces: {len(faces)}")
    print(f"   Parts: {[s.name for s in part_specs]}")

    # Run pipeline
    print("\n2. Running SIMART pipeline...")
    pipeline = SIMARTPipeline(
        use_vqvae=not args.no_vqvae,
        segmenter_config={"sigma_scale": 0.05, "num_smoothing_iters": 3},
    )

    result = pipeline.run(
        vertices=vertices,
        faces=faces,
        part_specs=part_specs,
        object_name="cabinet",
        global_scale=0.5,
        output_dir=args.output_dir,
    )

    # Report results
    print("\n3. Results:")
    print(f"   Vertex labels: {np.unique(result.vertex_labels)}")
    print(f"   Face labels: {np.unique(result.face_labels)}")
    print(f"   Parts extracted: {list(result.parts.keys())}")
    for pid, (v, f) in result.parts.items():
        print(f"     Part {pid}: {len(v)} vertices, {len(f)} faces")

    if result.voxel_grid is not None:
        occupied = result.voxel_grid.sum()
        total = result.voxel_grid.size
        print(f"\n   Voxel grid: {occupied:.0f}/{total} occupied ({100*occupied/total:.1f}%)")

    if result.sparse_tokens_text:
        num_tokens = len(result.sparse_tokens_text.strip().split("\n"))
        print(f"   Sparse tokens: {num_tokens}")

    print(f"\n4. URDF generated ({len(result.urdf_string)} chars)")
    print(f"   Saved to: {args.output_dir}/")

    # Print first few lines of URDF
    lines = result.urdf_string.split("\n")
    print("\n   URDF preview:")
    for line in lines[:15]:
        print(f"   {line}")
    if len(lines) > 15:
        print(f"   ... ({len(lines) - 15} more lines)")

    print("\n=== Demo complete ===")


if __name__ == "__main__":
    main()
