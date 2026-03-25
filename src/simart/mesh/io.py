"""Mesh I/O utilities using trimesh."""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import trimesh

    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False


def load_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a mesh file and return vertices and faces.

    Supports OBJ, PLY, STL, and other formats via trimesh.

    Args:
        path: Path to mesh file.

    Returns:
        Tuple of (vertices (V, 3), faces (F, 3)).
    """
    if not HAS_TRIMESH:
        raise ImportError("trimesh is required for mesh I/O: pip install trimesh")

    mesh = trimesh.load(str(path), force="mesh")
    return np.array(mesh.vertices), np.array(mesh.faces)


def save_mesh(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_colors: np.ndarray | None = None,
) -> None:
    """Save a mesh to file.

    Args:
        path: Output path (.obj, .ply, etc.).
        vertices: Vertices (V, 3).
        faces: Faces (F, 3).
        face_colors: Optional per-face RGBA colors (F, 4).
    """
    if not HAS_TRIMESH:
        raise ImportError("trimesh is required for mesh I/O: pip install trimesh")

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    if face_colors is not None:
        mesh.visual.face_colors = face_colors
    mesh.export(str(path))


def create_box_mesh(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Create a simple box mesh.

    Args:
        center: Center of the box (x, y, z).
        size: Size of the box (w, h, d).

    Returns:
        Tuple of (vertices (8, 3), faces (12, 3)).
    """
    cx, cy, cz = center
    sx, sy, sz = [s / 2.0 for s in size]

    vertices = np.array(
        [
            [cx - sx, cy - sy, cz - sz],
            [cx + sx, cy - sy, cz - sz],
            [cx + sx, cy + sy, cz - sz],
            [cx - sx, cy + sy, cz - sz],
            [cx - sx, cy - sy, cz + sz],
            [cx + sx, cy - sy, cz + sz],
            [cx + sx, cy + sy, cz + sz],
            [cx - sx, cy + sy, cz + sz],
        ],
        dtype=np.float64,
    )

    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],  # front
            [4, 6, 5], [4, 7, 6],  # back
            [0, 4, 5], [0, 5, 1],  # bottom
            [2, 6, 7], [2, 7, 3],  # top
            [0, 3, 7], [0, 7, 4],  # left
            [1, 5, 6], [1, 6, 2],  # right
        ],
        dtype=np.int64,
    )

    return vertices, faces
