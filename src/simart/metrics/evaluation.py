"""Evaluation metrics for articulated asset generation.

Implements the five metrics from Section 4.1:
1. Type Accuracy (Type ↑): Joint type classification accuracy
2. Axis Error (Axis ↓): Angular deviation of predicted joint axis
3. Origin Error (Origin ↓): L2 distance between predicted/GT joint origins
4. Intersection over Union (IoU ↑): Overlap of part segments
5. Chamfer Distance (CD ↓): Reconstruction error of part meshes
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree


def type_accuracy(
    pred_types: list[str],
    gt_types: list[str],
) -> float:
    """Compute joint type classification accuracy.

    Args:
        pred_types: Predicted joint types (e.g., ["revolute", "fixed"]).
        gt_types: Ground truth joint types.

    Returns:
        Accuracy in [0, 1].
    """
    if len(pred_types) == 0:
        return 0.0
    assert len(pred_types) == len(gt_types), "Length mismatch"
    correct = sum(p == g for p, g in zip(pred_types, gt_types))
    return correct / len(pred_types)


def axis_error(
    pred_axes: np.ndarray,
    gt_axes: np.ndarray,
) -> float:
    """Compute mean angular deviation between predicted and GT joint axes.

    The error is the angle between the two axis vectors (in radians),
    considering that axes are undirected (axis and -axis are equivalent).

    Args:
        pred_axes: Predicted axes (N, 3), each row is a unit vector.
        gt_axes: Ground truth axes (N, 3), each row is a unit vector.

    Returns:
        Mean angular error in radians.
    """
    pred_axes = np.asarray(pred_axes, dtype=np.float64)
    gt_axes = np.asarray(gt_axes, dtype=np.float64)

    if len(pred_axes) == 0:
        return 0.0

    # Normalize
    pred_norms = np.linalg.norm(pred_axes, axis=1, keepdims=True)
    gt_norms = np.linalg.norm(gt_axes, axis=1, keepdims=True)
    pred_norms = np.where(pred_norms < 1e-8, 1.0, pred_norms)
    gt_norms = np.where(gt_norms < 1e-8, 1.0, gt_norms)
    pred_axes = pred_axes / pred_norms
    gt_axes = gt_axes / gt_norms

    # Cosine similarity (absolute value since axis direction is ambiguous)
    cos_sim = np.abs(np.sum(pred_axes * gt_axes, axis=1))
    cos_sim = np.clip(cos_sim, 0.0, 1.0)

    angles = np.arccos(cos_sim)
    return float(np.mean(angles))


def origin_error(
    pred_origins: np.ndarray,
    gt_origins: np.ndarray,
) -> float:
    """Compute mean L2 distance between predicted and GT joint origins.

    Args:
        pred_origins: Predicted origins (N, 3).
        gt_origins: Ground truth origins (N, 3).

    Returns:
        Mean L2 distance.
    """
    pred_origins = np.asarray(pred_origins, dtype=np.float64)
    gt_origins = np.asarray(gt_origins, dtype=np.float64)

    if len(pred_origins) == 0:
        return 0.0

    distances = np.linalg.norm(pred_origins - gt_origins, axis=1)
    return float(np.mean(distances))


def compute_iou(
    pred_labels: np.ndarray,
    gt_labels: np.ndarray,
) -> float:
    """Compute mean Intersection over Union for part segmentation.

    Matches predicted parts to GT parts using the Hungarian algorithm
    (or greedy matching for simplicity) and computes mean IoU.

    Args:
        pred_labels: Predicted per-vertex/face labels (N,).
        gt_labels: Ground truth per-vertex/face labels (N,).

    Returns:
        Mean IoU in [0, 1].
    """
    pred_labels = np.asarray(pred_labels, dtype=np.int32)
    gt_labels = np.asarray(gt_labels, dtype=np.int32)

    pred_unique = np.unique(pred_labels)
    gt_unique = np.unique(gt_labels)

    if len(gt_unique) == 0:
        return 0.0

    # Compute IoU matrix
    iou_matrix = np.zeros((len(pred_unique), len(gt_unique)))
    for i, pl in enumerate(pred_unique):
        pred_mask = pred_labels == pl
        for j, gl in enumerate(gt_unique):
            gt_mask = gt_labels == gl
            intersection = np.sum(pred_mask & gt_mask)
            union = np.sum(pred_mask | gt_mask)
            iou_matrix[i, j] = intersection / max(union, 1)

    # Greedy matching: for each GT part, find best matching pred part
    used_pred = set()
    total_iou = 0.0
    for j in range(len(gt_unique)):
        best_iou = 0.0
        best_i = -1
        for i in range(len(pred_unique)):
            if i not in used_pred and iou_matrix[i, j] > best_iou:
                best_iou = iou_matrix[i, j]
                best_i = i
        if best_i >= 0:
            used_pred.add(best_i)
        total_iou += best_iou

    return total_iou / len(gt_unique)


def chamfer_distance(
    pred_points: np.ndarray,
    gt_points: np.ndarray,
) -> float:
    """Compute bidirectional Chamfer Distance between two point clouds.

    CD = mean(min_dist(pred->gt)) + mean(min_dist(gt->pred))

    Args:
        pred_points: Predicted point cloud (N, 3).
        gt_points: Ground truth point cloud (M, 3).

    Returns:
        Chamfer distance (lower is better).
    """
    pred_points = np.asarray(pred_points, dtype=np.float64)
    gt_points = np.asarray(gt_points, dtype=np.float64)

    if len(pred_points) == 0 or len(gt_points) == 0:
        return float("inf")

    tree_pred = KDTree(pred_points)
    tree_gt = KDTree(gt_points)

    # pred -> gt
    dists_p2g, _ = tree_gt.query(pred_points)
    # gt -> pred
    dists_g2p, _ = tree_pred.query(gt_points)

    cd = float(np.mean(dists_p2g**2) + np.mean(dists_g2p**2))
    return cd
