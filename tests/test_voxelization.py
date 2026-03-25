"""Tests for mesh voxelization."""

import numpy as np
import torch

from simart.mesh.io import create_box_mesh
from simart.mesh.voxelization import grid_to_points, grid_to_tensor, voxelize_mesh, voxelize_points


class TestVoxelizePoints:
    def test_output_shape(self):
        points = np.random.rand(1000, 3)
        grid = voxelize_points(points, resolution=32)
        assert grid.shape == (32, 32, 32)

    def test_binary_output(self):
        points = np.random.rand(100, 3)
        grid = voxelize_points(points, resolution=16)
        assert set(np.unique(grid)).issubset({0.0, 1.0})

    def test_occupied_voxels(self):
        points = np.random.rand(500, 3)
        grid = voxelize_points(points, resolution=16)
        assert grid.sum() > 0

    def test_single_point(self):
        points = np.array([[0.5, 0.5, 0.5]])
        grid = voxelize_points(points, resolution=16)
        assert grid.sum() == 1.0


class TestVoxelizeMesh:
    def test_box_mesh(self):
        vertices, faces = create_box_mesh(center=(0, 0, 0), size=(1, 1, 1))
        grid = voxelize_mesh(vertices, faces, resolution=32, num_surface_samples=10000)
        assert grid.shape == (32, 32, 32)
        assert grid.sum() > 0

    def test_resolution(self):
        vertices, faces = create_box_mesh()
        grid_16 = voxelize_mesh(vertices, faces, resolution=16, num_surface_samples=5000)
        grid_32 = voxelize_mesh(vertices, faces, resolution=32, num_surface_samples=10000)
        assert grid_16.shape == (16, 16, 16)
        assert grid_32.shape == (32, 32, 32)


class TestGridToPoints:
    def test_empty_grid(self):
        grid = np.zeros((16, 16, 16))
        points = grid_to_points(grid)
        assert len(points) == 0

    def test_single_occupied(self):
        grid = np.zeros((16, 16, 16))
        grid[8, 8, 8] = 1.0
        points = grid_to_points(grid)
        assert len(points) == 1
        np.testing.assert_allclose(points[0], [8.5 / 16, 8.5 / 16, 8.5 / 16])

    def test_coordinates_in_unit_cube(self):
        grid = np.zeros((16, 16, 16))
        grid[0, 0, 0] = 1.0
        grid[15, 15, 15] = 1.0
        points = grid_to_points(grid)
        assert np.all(points >= 0.0)
        assert np.all(points <= 1.0)


class TestGridToTensor:
    def test_shape(self):
        grid = np.zeros((64, 64, 64))
        tensor = grid_to_tensor(grid)
        assert tensor.shape == (1, 1, 64, 64, 64)

    def test_dtype(self):
        grid = np.zeros((16, 16, 16), dtype=np.float32)
        tensor = grid_to_tensor(grid)
        assert tensor.dtype == torch.float32
