"""End-to-end SIMART pipeline.

Orchestrates the full flow: mesh -> voxelize -> VQ-VAE -> segment -> URDF.
In the MVP (without pretrained MLLM), seed points are provided externally.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .mesh.voxelization import grid_to_tensor, voxelize_mesh
from .segmentation.graph_segment import GraphSegmenter
from .urdf.generator import (
    ArticulatedAsset,
    URDFGenerator,
    build_asset_from_parts,
)
from .vqvae.model import SparseVQVAE
from .vqvae.tokenizer import SparseTokenizer


@dataclass
class PartSpec:
    """Specification for an articulated part."""

    part_id: int
    name: str
    seed_points: np.ndarray  # (N, 3) seed point cloud
    joint_type: str = "fixed"  # "fixed", "revolute", "prismatic"
    parent_id: int | None = None
    joint_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    joint_limits: tuple[float, float] = (0.0, 0.0)
    material: str = "Plastic"
    density: float = 1200.0


@dataclass
class PipelineResult:
    """Result of the SIMART pipeline."""

    vertex_labels: np.ndarray
    face_labels: np.ndarray
    parts: dict[int, tuple[np.ndarray, np.ndarray]]  # part_id -> (verts, faces)
    urdf_string: str
    voxel_grid: np.ndarray | None = None
    codebook_indices: torch.Tensor | None = None
    sparse_tokens_text: str | None = None
    reconstruction: np.ndarray | None = None


class SIMARTPipeline:
    """End-to-end SIMART pipeline for mesh articulation.

    In the full system, the MLLM generates part specifications from visual/geometric
    inputs. In this MVP, part specifications (seed points + kinematic params) are
    provided externally.

    Args:
        use_vqvae: Whether to run the VQ-VAE encoding/decoding (default True).
        voxel_resolution: Resolution for voxelization (default 64).
        vqvae_config: Optional VQ-VAE configuration overrides.
        segmenter_config: Optional segmenter configuration overrides.
    """

    def __init__(
        self,
        use_vqvae: bool = True,
        voxel_resolution: int = 64,
        vqvae_config: dict | None = None,
        segmenter_config: dict | None = None,
    ):
        self.use_vqvae = use_vqvae
        self.voxel_resolution = voxel_resolution

        # Initialize components
        if use_vqvae:
            config = vqvae_config or {}
            self.vqvae = SparseVQVAE(**config)
            self.vqvae.eval()
            self.tokenizer = SparseTokenizer()

        seg_config = segmenter_config or {}
        self.segmenter = GraphSegmenter(**seg_config)
        self.urdf_gen = URDFGenerator()

    @torch.no_grad()
    def run(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        part_specs: list[PartSpec],
        object_name: str = "object",
        global_scale: float = 1.0,
        output_dir: str | Path | None = None,
    ) -> PipelineResult:
        """Run the full pipeline.

        Args:
            vertices: Mesh vertices (V, 3).
            faces: Mesh faces (F, 3).
            part_specs: List of part specifications with seed points and kinematic params.
            object_name: Name for the output URDF.
            global_scale: Global scale in meters.
            output_dir: Optional directory to save outputs.

        Returns:
            PipelineResult with all outputs.
        """
        result = PipelineResult(
            vertex_labels=np.array([]),
            face_labels=np.array([]),
            parts={},
            urdf_string="",
        )

        # Step 1: Voxelize (optional, for VQ-VAE path)
        if self.use_vqvae:
            grid = voxelize_mesh(vertices, faces, self.voxel_resolution)
            result.voxel_grid = grid

            # Step 2: VQ-VAE encode
            x = grid_to_tensor(grid)
            x_recon, indices, vq_loss = self.vqvae(x)
            result.codebook_indices = indices

            # Step 3: Tokenize
            tokens = self.tokenizer.serialize(indices)
            result.sparse_tokens_text = self.tokenizer.tokens_to_text(tokens)

            # Step 4: Decode reconstruction
            result.reconstruction = torch.sigmoid(x_recon).squeeze().numpy()

        # Step 5: Segment mesh using seed points
        seed_points = {spec.part_id: spec.seed_points for spec in part_specs}
        vertex_labels, face_labels = self.segmenter.segment(
            vertices, faces, seed_points
        )
        result.vertex_labels = vertex_labels
        result.face_labels = face_labels

        # Step 6: Extract part meshes
        result.parts = self.segmenter.extract_parts(vertices, faces, face_labels)

        # Step 7: Build URDF
        parts_dict = {}
        for spec in part_specs:
            parts_dict[spec.part_id] = {
                "name": spec.name,
                "joint_type": spec.joint_type,
                "parent": spec.parent_id,
                "joint_origin": spec.joint_origin,
                "joint_axis": spec.joint_axis,
                "joint_limits": spec.joint_limits,
                "material": spec.material,
                "density": spec.density,
            }

        asset = build_asset_from_parts(object_name, parts_dict, global_scale)
        result.urdf_string = self.urdf_gen.generate(asset)

        # Save outputs if directory provided
        if output_dir is not None:
            self._save_outputs(output_dir, result, asset)

        return result

    def _save_outputs(
        self,
        output_dir: str | Path,
        result: PipelineResult,
        asset: ArticulatedAsset,
    ) -> None:
        """Save pipeline outputs to directory."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Save URDF
        (out / "model.urdf").write_text(result.urdf_string, encoding="utf-8")

        # Save sparse tokens
        if result.sparse_tokens_text:
            (out / "sparse_tokens.txt").write_text(
                result.sparse_tokens_text, encoding="utf-8"
            )

        # Save part meshes (as OBJ if trimesh available)
        try:
            from .mesh.io import save_mesh

            parts_dir = out / "parts"
            parts_dir.mkdir(exist_ok=True)
            for pid, (verts, faces) in result.parts.items():
                save_mesh(parts_dir / f"part_{pid}.obj", verts, faces)
        except ImportError:
            pass
