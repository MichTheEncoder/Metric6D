"""Surface descriptor indexing and pose perturbation helpers for Metric6D."""

from __future__ import annotations

import cv2
import numpy as np
import torch.nn.functional as F


def surface_indices(mask, size, edge_mask=None):
    """Prefer the first foreground edge in a cell, then the first interior pixel."""
    priority = mask.float()
    if edge_mask is not None:
        priority = priority * (1 + edge_mask.reshape_as(priority).float())
    values, indices = F.adaptive_max_pool2d(priority, size, return_indices=True)
    return values > 0, indices


def sample_pose_perturbation(R_gt, t_gt, diameter, rng, mode="coarse"):
    """Apply camera-frame rotation jitter about the object origin, then translation."""
    R, t = np.asarray(R_gt).reshape(3, 3), np.asarray(t_gt).reshape(3)

    def draw(lo, hi, xy, z):
        axis = rng.normal(size=3)
        delta = axis * (np.deg2rad(rng.uniform(lo, hi)) / np.linalg.norm(axis))
        shift = rng.uniform(-1, 1, 3) * [diameter * xy, diameter * xy, t[2] * z]
        return (cv2.Rodrigues(delta)[0] @ R).astype(np.float32), (t + shift).astype(np.float32)

    if mode == "mixed":
        mode = "coarse" if rng.random() < 0.6 else "fine"
    if mode == "coarse":
        return draw(0, 60 if rng.random() < 0.2 else 45, 0.15, 0.25)
    if mode == "fine":
        return draw(0, 10, 0.05, 0.05)
    raise ValueError(f"Unknown pose perturbation mode: {mode!r}")
