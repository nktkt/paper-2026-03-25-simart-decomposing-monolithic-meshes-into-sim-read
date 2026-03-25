"""Mesh to voxel grid conversion utilities."""

from __future__ import annotations

import numpy as np
import torch


def voxelize_points(
    points: np.ndarray,
    resolution: int = 64,
    padding: float = 0.05,
) -> np.ndarray:
    """Convert a point cloud to a binary occupancy voxel grid.

    Points are normalized to fit within [padding, 1-padding] of the grid,
    then discretized into voxel cells.

    Args:
        points: Point cloud of shape (N, 3).
        resolution: Voxel grid resolution (default 64).
        padding: Fractional padding on each side.

    Returns:
        Binary occupancy grid of shape (resolution, resolution, resolution).
    """
    points = np.asarray(points, dtype=np.float64)

    # Normalize to [0, 1]
    pmin = points.min(axis=0)
    pmax = points.max(axis=0)
    extent = pmax - pmin
    extent = np.where(extent < 1e-8, 1.0, extent)  # avoid division by zero

    normalized = (points - pmin) / extent

    # Scale to [padding, 1-padding] * resolution
    scale = (1.0 - 2.0 * padding) * resolution
    offset = padding * resolution
    voxel_coords = (normalized * scale + offset).astype(np.int64)

    # Clamp to valid range
    voxel_coords = np.clip(voxel_coords, 0, resolution - 1)

    # Fill grid
    grid = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    grid[voxel_coords[:, 0], voxel_coords[:, 1], voxel_coords[:, 2]] = 1.0

    return grid


def voxelize_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    resolution: int = 64,
    num_surface_samples: int = 100000,
    padding: float = 0.05,
) -> np.ndarray:
    """Convert a triangle mesh to a binary occupancy voxel grid.

    Samples points on the mesh surface and voxelizes them.

    Args:
        vertices: Mesh vertices (V, 3).
        faces: Mesh faces (F, 3) as vertex index triplets.
        resolution: Voxel grid resolution (default 64).
        num_surface_samples: Number of points to sample on surface.
        padding: Fractional padding.

    Returns:
        Binary occupancy grid of shape (resolution, resolution, resolution).
    """
    # Sample points on mesh surface using barycentric coordinates
    points = _sample_mesh_surface(vertices, faces, num_surface_samples)
    return voxelize_points(points, resolution, padding)


def _sample_mesh_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_samples: int,
) -> np.ndarray:
    """Sample points uniformly on mesh surface using area-weighted sampling."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    # Compute face areas
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = areas.sum()

    if total_area < 1e-12:
        # Degenerate mesh: return vertices
        return vertices

    # Sample faces proportional to area
    probs = areas / total_area
    face_indices = np.random.choice(len(faces), size=num_samples, p=probs)

    # Random barycentric coordinates
    r1 = np.random.rand(num_samples)
    r2 = np.random.rand(num_samples)
    sqrt_r1 = np.sqrt(r1)

    u = 1.0 - sqrt_r1
    v = sqrt_r1 * (1.0 - r2)
    w = sqrt_r1 * r2

    sampled_v0 = vertices[faces[face_indices, 0]]
    sampled_v1 = vertices[faces[face_indices, 1]]
    sampled_v2 = vertices[faces[face_indices, 2]]

    points = u[:, None] * sampled_v0 + v[:, None] * sampled_v1 + w[:, None] * sampled_v2
    return points


def grid_to_points(grid: np.ndarray) -> np.ndarray:
    """Convert a binary voxel grid back to point cloud (occupied cell centers).

    Args:
        grid: Binary occupancy grid (D, H, W).

    Returns:
        Point cloud (N, 3) with coordinates normalized to [0, 1].
    """
    occupied = np.argwhere(grid > 0.5)
    if len(occupied) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    resolution = grid.shape[0]
    return (occupied.astype(np.float64) + 0.5) / resolution


def grid_to_tensor(grid: np.ndarray) -> torch.Tensor:
    """Convert numpy voxel grid to PyTorch tensor with batch and channel dims.

    Args:
        grid: Numpy array of shape (D, H, W).

    Returns:
        Tensor of shape (1, 1, D, H, W).
    """
    return torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0)
