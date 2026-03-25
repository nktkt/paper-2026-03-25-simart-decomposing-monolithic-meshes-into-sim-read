"""Integration tests for the SIMART pipeline."""

import numpy as np

from simart.mesh.io import create_box_mesh
from simart.pipeline import PartSpec, SIMARTPipeline


class TestPipelineNoVQVAE:
    """Test pipeline without VQ-VAE (segmentation + URDF only)."""

    def test_single_part(self):
        vertices, faces = create_box_mesh()
        pipeline = SIMARTPipeline(use_vqvae=False)

        result = pipeline.run(
            vertices=vertices,
            faces=faces,
            part_specs=[
                PartSpec(part_id=0, name="base", seed_points=vertices),
            ],
            object_name="box",
        )

        assert np.all(result.vertex_labels == 0)
        assert np.all(result.face_labels == 0)
        assert 0 in result.parts
        assert len(result.urdf_string) > 0

    def test_two_parts(self):
        va, fa = create_box_mesh(center=(-2, 0, 0))
        vb, fb = create_box_mesh(center=(2, 0, 0))
        vertices = np.vstack([va, vb])
        faces = np.vstack([fa, fb + len(va)])

        pipeline = SIMARTPipeline(
            use_vqvae=False,
            segmenter_config={"sigma_scale": 0.05},
        )

        result = pipeline.run(
            vertices=vertices,
            faces=faces,
            part_specs=[
                PartSpec(
                    part_id=0,
                    name="base",
                    seed_points=va,
                    joint_type="fixed",
                ),
                PartSpec(
                    part_id=1,
                    name="door",
                    seed_points=vb,
                    joint_type="revolute",
                    parent_id=0,
                    joint_axis=(0, 0, 1),
                    joint_limits=(-1.57, 0),
                ),
            ],
            object_name="cabinet",
        )

        assert len(np.unique(result.vertex_labels)) == 2
        assert 0 in result.parts
        assert 1 in result.parts
        assert "revolute" in result.urdf_string

    def test_urdf_is_valid_xml(self):
        import xml.etree.ElementTree as ET

        vertices, faces = create_box_mesh()
        pipeline = SIMARTPipeline(use_vqvae=False)

        result = pipeline.run(
            vertices=vertices,
            faces=faces,
            part_specs=[
                PartSpec(part_id=0, name="base", seed_points=vertices),
            ],
        )

        # Should parse without error
        root = ET.fromstring(result.urdf_string)
        assert root.tag == "robot"


class TestPipelineWithVQVAE:
    """Test pipeline with VQ-VAE (full path)."""

    def test_full_pipeline(self):
        vertices, faces = create_box_mesh(size=(0.5, 0.5, 0.5))
        pipeline = SIMARTPipeline(
            use_vqvae=True,
            vqvae_config={"latent_dim": 16, "num_embeddings": 64, "base_channels": 4},
        )

        result = pipeline.run(
            vertices=vertices,
            faces=faces,
            part_specs=[
                PartSpec(part_id=0, name="body", seed_points=vertices),
            ],
        )

        assert result.voxel_grid is not None
        assert result.voxel_grid.shape == (64, 64, 64)
        assert result.codebook_indices is not None
        assert result.sparse_tokens_text is not None
        assert result.reconstruction is not None
        assert len(result.urdf_string) > 0
