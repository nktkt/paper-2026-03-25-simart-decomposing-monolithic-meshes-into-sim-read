"""Tests for graph-based mesh segmentation."""

import numpy as np

from simart.mesh.io import create_box_mesh
from simart.segmentation.graph_segment import GraphSegmenter


class TestGraphSegmenter:
    def test_single_part(self):
        """All vertices assigned to the single part."""
        vertices, faces = create_box_mesh()
        segmenter = GraphSegmenter()
        seed_points = {0: vertices}

        vertex_labels, face_labels = segmenter.segment(vertices, faces, seed_points)
        assert len(vertex_labels) == len(vertices)
        assert len(face_labels) == len(faces)
        assert np.all(vertex_labels == 0)
        assert np.all(face_labels == 0)

    def test_two_parts(self):
        """Two separate boxes should be segmented correctly."""
        # Box A at (-2, 0, 0)
        va, fa = create_box_mesh(center=(-2, 0, 0), size=(1, 1, 1))
        # Box B at (2, 0, 0)
        vb, fb = create_box_mesh(center=(2, 0, 0), size=(1, 1, 1))

        # Combine
        vertices = np.vstack([va, vb])
        faces = np.vstack([fa, fb + len(va)])

        segmenter = GraphSegmenter(sigma_scale=0.1)
        seed_points = {
            0: va,  # Seeds near box A
            1: vb,  # Seeds near box B
        }

        vertex_labels, face_labels = segmenter.segment(vertices, faces, seed_points)

        # Box A vertices (first 8) should be part 0
        assert np.all(vertex_labels[:len(va)] == 0)
        # Box B vertices (last 8) should be part 1
        assert np.all(vertex_labels[len(va):] == 1)

    def test_no_parts(self):
        """Empty seed points should return zeros."""
        vertices, faces = create_box_mesh()
        segmenter = GraphSegmenter()
        vertex_labels, face_labels = segmenter.segment(vertices, faces, {})
        assert len(vertex_labels) == len(vertices)
        assert np.all(vertex_labels == 0)

    def test_face_majority_vote(self):
        """Face labels determined by majority of vertex labels."""
        segmenter = GraphSegmenter()

        vertex_labels = np.array([0, 0, 1, 1], dtype=np.int32)
        faces = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64)

        face_labels = segmenter._face_majority_vote(vertex_labels, faces)
        assert face_labels[0] == 0  # 2 votes for 0, 1 for 1
        assert face_labels[1] == 1  # 1 vote for 0, 2 for 1


class TestExtractParts:
    def test_extract_two_parts(self):
        """Extract separate meshes from labeled faces."""
        va, fa = create_box_mesh(center=(-1, 0, 0))
        vb, fb = create_box_mesh(center=(1, 0, 0))
        vertices = np.vstack([va, vb])
        faces = np.vstack([fa, fb + len(va)])

        face_labels = np.array(
            [0] * len(fa) + [1] * len(fb), dtype=np.int32
        )

        segmenter = GraphSegmenter()
        parts = segmenter.extract_parts(vertices, faces, face_labels)

        assert 0 in parts
        assert 1 in parts
        assert len(parts[0][0]) == len(va)  # same number of vertices
        assert len(parts[0][1]) == len(fa)  # same number of faces
        assert len(parts[1][0]) == len(vb)
        assert len(parts[1][1]) == len(fb)
