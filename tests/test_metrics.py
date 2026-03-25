"""Tests for evaluation metrics."""

import numpy as np
import pytest

from simart.metrics.evaluation import (
    axis_error,
    chamfer_distance,
    compute_iou,
    origin_error,
    type_accuracy,
)


class TestTypeAccuracy:
    def test_perfect(self):
        pred = ["revolute", "fixed", "prismatic"]
        gt = ["revolute", "fixed", "prismatic"]
        assert type_accuracy(pred, gt) == 1.0

    def test_zero(self):
        pred = ["revolute", "revolute"]
        gt = ["fixed", "prismatic"]
        assert type_accuracy(pred, gt) == 0.0

    def test_partial(self):
        pred = ["revolute", "fixed"]
        gt = ["revolute", "prismatic"]
        assert type_accuracy(pred, gt) == 0.5

    def test_empty(self):
        assert type_accuracy([], []) == 0.0


class TestAxisError:
    def test_identical_axes(self):
        axes = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
        err = axis_error(axes, axes)
        assert err == pytest.approx(0.0, abs=1e-6)

    def test_opposite_axes(self):
        """Axes and -axes should have zero error (undirected)."""
        pred = np.array([[1, 0, 0]], dtype=float)
        gt = np.array([[-1, 0, 0]], dtype=float)
        err = axis_error(pred, gt)
        assert err == pytest.approx(0.0, abs=1e-6)

    def test_orthogonal_axes(self):
        """Orthogonal axes should have pi/2 error."""
        pred = np.array([[1, 0, 0]], dtype=float)
        gt = np.array([[0, 1, 0]], dtype=float)
        err = axis_error(pred, gt)
        assert err == pytest.approx(np.pi / 2, abs=1e-6)

    def test_empty(self):
        assert axis_error(np.array([]).reshape(0, 3), np.array([]).reshape(0, 3)) == 0.0


class TestOriginError:
    def test_identical(self):
        origins = np.array([[0, 0, 0], [1, 2, 3]], dtype=float)
        err = origin_error(origins, origins)
        assert err == pytest.approx(0.0, abs=1e-8)

    def test_known_distance(self):
        pred = np.array([[0, 0, 0]], dtype=float)
        gt = np.array([[3, 4, 0]], dtype=float)
        err = origin_error(pred, gt)
        assert err == pytest.approx(5.0, abs=1e-8)

    def test_empty(self):
        assert origin_error(np.array([]).reshape(0, 3), np.array([]).reshape(0, 3)) == 0.0


class TestIoU:
    def test_perfect_match(self):
        labels = np.array([0, 0, 1, 1, 2, 2])
        iou = compute_iou(labels, labels)
        assert iou == pytest.approx(1.0, abs=1e-8)

    def test_complete_mismatch(self):
        """Two pred parts, neither overlapping with the single GT part."""
        pred = np.array([0, 0, 1, 1])
        gt = np.array([2, 2, 2, 2])
        iou = compute_iou(pred, gt)
        # Best match: pred 0 or 1 -> gt 2, IoU = 2/4 = 0.5
        assert iou == pytest.approx(0.5, abs=1e-8)

    def test_partial_overlap(self):
        pred = np.array([0, 0, 1, 1])
        gt = np.array([0, 1, 1, 1])
        # Part 0: pred={0,1}, gt={0} -> intersection=1, union=2 -> IoU=0.5
        # Part 1: pred={2,3}, gt={1,2,3} -> intersection=2, union=3 -> IoU=0.667
        iou = compute_iou(pred, gt)
        expected = (0.5 + 2 / 3) / 2
        assert iou == pytest.approx(expected, abs=1e-6)


class TestChamferDistance:
    def test_identical_clouds(self):
        points = np.random.rand(100, 3)
        cd = chamfer_distance(points, points)
        assert cd == pytest.approx(0.0, abs=1e-8)

    def test_known_distance(self):
        pred = np.array([[0, 0, 0]], dtype=float)
        gt = np.array([[1, 0, 0]], dtype=float)
        cd = chamfer_distance(pred, gt)
        # Both directions: distance^2 = 1, mean = 1, total = 2
        assert cd == pytest.approx(2.0, abs=1e-8)

    def test_symmetric(self):
        a = np.random.rand(50, 3)
        b = np.random.rand(50, 3)
        assert chamfer_distance(a, b) == pytest.approx(chamfer_distance(b, a), abs=1e-8)

    def test_empty_returns_inf(self):
        a = np.random.rand(10, 3)
        b = np.zeros((0, 3))
        assert chamfer_distance(a, b) == float("inf")
