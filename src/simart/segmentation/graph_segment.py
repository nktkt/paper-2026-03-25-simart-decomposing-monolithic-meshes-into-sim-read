"""Graph-based surface segmentation for mesh part decomposition.

Implements the segmentation pipeline from Section 3.4 of the paper:
1. Initialize vertex-wise probability P(v,p) using Gaussian kernel (Eq. 2)
2. Apply iterative graph-smoothing on the mesh adjacency matrix
3. Assign final face labels via majority voting
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial import KDTree


class GraphSegmenter:
    """Segment a mesh into functional parts using seed points.

    Given seed point clouds for each part (decoded from the VQ-VAE), the
    segmenter assigns each vertex/face to the most likely part using a
    Gaussian kernel + graph smoothing approach.

    Args:
        sigma_scale: Scale factor for sigma relative to bounding box diagonal.
            sigma = sigma_scale * bbox_diagonal (default 0.1).
        num_smoothing_iters: Number of graph smoothing iterations (default 5).
        smoothing_weight: Weight for neighbor averaging vs. current label (default 0.5).
    """

    def __init__(
        self,
        sigma_scale: float = 0.1,
        num_smoothing_iters: int = 5,
        smoothing_weight: float = 0.5,
    ):
        self.sigma_scale = sigma_scale
        self.num_smoothing_iters = num_smoothing_iters
        self.smoothing_weight = smoothing_weight

    def segment(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        seed_points: dict[int, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Segment mesh into parts based on seed point clouds.

        Args:
            vertices: Mesh vertices (V, 3).
            faces: Mesh faces (F, 3).
            seed_points: Dict mapping part_id -> seed point cloud (N_p, 3).

        Returns:
            Tuple of:
                - vertex_labels: Per-vertex part labels (V,).
                - face_labels: Per-face part labels (F,).
        """
        V = len(vertices)
        num_parts = len(seed_points)
        part_ids = sorted(seed_points.keys())

        if num_parts == 0:
            return np.zeros(V, dtype=np.int32), np.zeros(len(faces), dtype=np.int32)

        if num_parts == 1:
            pid = part_ids[0]
            return (
                np.full(V, pid, dtype=np.int32),
                np.full(len(faces), pid, dtype=np.int32),
            )

        # Compute sigma from bounding box
        bbox_diag = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
        sigma = self.sigma_scale * bbox_diag
        if sigma < 1e-10:
            sigma = 1.0

        # Step 1: Compute initial vertex probabilities using Gaussian kernel (Eq. 2)
        # P(v, p) ∝ exp(-d(v, S_p)^2 / (2 * sigma^2))
        probs = np.zeros((V, num_parts), dtype=np.float64)

        for idx, pid in enumerate(part_ids):
            pts = np.asarray(seed_points[pid])
            if len(pts) == 0:
                continue
            tree = KDTree(pts)
            dists, _ = tree.query(vertices)  # distance to nearest seed point
            probs[:, idx] = np.exp(-dists**2 / (2 * sigma**2))

        # Normalize probabilities
        prob_sum = probs.sum(axis=1, keepdims=True)
        prob_sum = np.where(prob_sum < 1e-12, 1.0, prob_sum)
        probs /= prob_sum

        # Step 2: Build adjacency and apply graph smoothing
        adjacency = self._build_adjacency(vertices, faces)
        probs = self._graph_smooth(probs, adjacency)

        # Step 3: Assign vertex labels
        vertex_label_indices = probs.argmax(axis=1)
        vertex_labels = np.array([part_ids[i] for i in vertex_label_indices], dtype=np.int32)

        # Step 4: Face labels via majority voting
        face_labels = self._face_majority_vote(vertex_labels, faces)

        return vertex_labels, face_labels

    def _build_adjacency(
        self, vertices: np.ndarray, faces: np.ndarray
    ) -> dict[int, list[int]]:
        """Build vertex adjacency from face connectivity."""
        adj: dict[int, set[int]] = defaultdict(set)
        for f in faces:
            for i in range(3):
                for j in range(3):
                    if i != j:
                        adj[int(f[i])].add(int(f[j]))

        return {k: list(v) for k, v in adj.items()}

    def _graph_smooth(
        self,
        probs: np.ndarray,
        adjacency: dict[int, list[int]],
    ) -> np.ndarray:
        """Apply iterative graph smoothing on vertex probabilities.

        At each iteration, each vertex's probability is updated as a
        weighted average of its current value and its neighbors' average.
        """
        V = probs.shape[0]
        w = self.smoothing_weight

        for _ in range(self.num_smoothing_iters):
            new_probs = probs.copy()
            for v in range(V):
                neighbors = adjacency.get(v, [])
                if len(neighbors) == 0:
                    continue
                neighbor_avg = probs[neighbors].mean(axis=0)
                new_probs[v] = (1.0 - w) * probs[v] + w * neighbor_avg
            probs = new_probs

            # Re-normalize
            prob_sum = probs.sum(axis=1, keepdims=True)
            prob_sum = np.where(prob_sum < 1e-12, 1.0, prob_sum)
            probs /= prob_sum

        return probs

    def _face_majority_vote(
        self, vertex_labels: np.ndarray, faces: np.ndarray
    ) -> np.ndarray:
        """Assign face labels by majority vote of vertex labels."""
        face_labels = np.zeros(len(faces), dtype=np.int32)
        for i, f in enumerate(faces):
            labels = vertex_labels[f]
            # Majority vote (in case of tie, pick first)
            unique, counts = np.unique(labels, return_counts=True)
            face_labels[i] = unique[counts.argmax()]
        return face_labels

    def extract_parts(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        face_labels: np.ndarray,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Extract individual part meshes from face labels.

        Args:
            vertices: Mesh vertices (V, 3).
            faces: Mesh faces (F, 3).
            face_labels: Per-face part labels (F,).

        Returns:
            Dict mapping part_id -> (part_vertices, part_faces).
        """
        parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        unique_labels = np.unique(face_labels)

        for label in unique_labels:
            mask = face_labels == label
            part_faces_orig = faces[mask]

            # Remap vertex indices
            used_verts = np.unique(part_faces_orig)
            vert_map = {old: new for new, old in enumerate(used_verts)}

            part_vertices = vertices[used_verts]
            part_faces = np.array(
                [[vert_map[v] for v in f] for f in part_faces_orig], dtype=np.int64
            )

            parts[int(label)] = (part_vertices, part_faces)

        return parts
