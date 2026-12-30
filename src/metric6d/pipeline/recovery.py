"""Local pose recovery shared by live single-camera and calibrated rig tracking."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from metric6d.objgen.object_generation import compute_ray_rotation_correction
from metric6d.refiner import refine_object_multiview


def match_centers(previous, candidates, gate):
    """Return one-to-one (track, detection) indices within a 3D distance gate in mm."""
    if not previous or not candidates:
        return []
    dist = np.linalg.norm(np.stack(previous)[:, None] - np.stack(candidates)[None], axis=2)
    return [(i, j) for i, j in zip(*linear_sum_assignment(np.minimum(dist, gate))) if dist[i, j] < gate]


def project_vertices_bbox_xyxy(
    verts_sample: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
) -> list[float] | None:
    """Fast 2D projected bounding box [x1, y1, x2, y2] in image pixels."""
    pts = verts_sample @ np.asarray(R, dtype=np.float64).T + np.asarray(t, dtype=np.float64)[None, :]
    pts = pts[pts[:, 2] > 10.0]
    if not len(pts):
        return None
    uv = pts @ np.asarray(K, dtype=np.float64).T
    xy = uv[:, :2] / uv[:, 2:3]
    x1 = float(np.clip(xy[:, 0].min(), 0.0, float(width)))
    y1 = float(np.clip(xy[:, 1].min(), 0.0, float(height)))
    x2 = float(np.clip(xy[:, 0].max(), 0.0, float(width)))
    y2 = float(np.clip(xy[:, 1].max(), 0.0, float(height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def _local_rotations(matcher, bank, obj_id, rgb, K, bbox_xyxy):
    """Rank CAD rotations from a square ROI. Avoid paging in an offloaded DINO model."""
    if matcher is None or bank is None or bbox_xyxy is None:
        return []
    index = bank["obj_ids"].index(obj_id)
    if next(matcher.dino.parameters()).device != bank["global_feats"].device:
        return []
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * 1.25
    ix1, iy1 = int(round(cx - 0.5 * side)), int(round(cy - 0.5 * side))
    ix2, iy2 = int(round(cx + 0.5 * side)), int(round(cy + 0.5 * side))
    px1, py1 = max(0, ix1), max(0, iy1)
    px2, py2 = min(w, ix2), min(h, iy2)
    if px2 - px1 < 16 or py2 - py1 < 16:
        return []
    patch = rgb[py1:py2, px1:px2]
    # Pad to square if clipped by frame border
    pl, pt = px1 - ix1, py1 - iy1
    pr, pb = ix2 - px2, iy2 - py2
    if pl > 0 or pt > 0 or pr > 0 or pb > 0:
        patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    crop_224 = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)
    crop_t = torch.from_numpy(crop_224).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    mask_t = torch.ones((1, 1, 224, 224), dtype=torch.float32)
    q_g, q_s = matcher.encode_batch(crop_t, mask_t)
    g_bank = bank["global_feats"][index]  # (T, Dg)
    s_bank = bank["spatial_feats"][index]  # (T, Ds)
    g_sim = (q_g[0] @ g_bank.T).float()
    s_sim = (q_s[0].to(s_bank.dtype) @ s_bank.T).float()
    sim = 0.65 * g_sim + 0.35 * s_sim
    order = torch.argsort(sim, descending=True).cpu().numpy()
    R_ray = compute_ray_rotation_correction(cx, cy, K)
    templates = matcher.templates
    chosen: list[np.ndarray] = []
    for idx in order[:40]:
        R_cand = R_ray @ templates[int(idx)]
        if all(
            float(np.degrees(np.arccos(np.clip((np.trace(R_cand.T @ prev) - 1.0) * 0.5, -1.0, 1.0)))) >= 45.0
            for prev in chosen
        ):
            chosen.append(R_cand)
            if len(chosen) == 2:
                break
    return chosen


@torch.inference_mode()
def refine_local_pose(pipeline, obj_id, images, Ks, Ts, R, t, view, bbox, matcher, bank,
                      *, min_view_logit=None):
    """Generate hypotheses in a visible camera, refine together in the rig coordinate frame."""
    cam_R = Ts[view][:3, :3]
    deltas = [(0, 0, 0), (0, 40, 0), (0, -40, 0), (35, 0, 0), (-35, 0, 0)]
    rotations = Rotation.from_euler("xyz", deltas, degrees=True).as_matrix() @ (cam_R @ R)
    seeds = [(cam_R.T @ r, t) for r in rotations]
    for r in _local_rotations(matcher, bank, obj_id, images[view], Ks[view], bbox):
        seeds.append((cam_R.T @ r, t))
    return refine_object_multiview(
        pipeline.refiner, pipeline.renderer, pipeline.meshes[obj_id], images, Ks, Ts, seeds,
        num_iters=2, prune_ratio=0.5, crop_size=pipeline.crop_size, pad_scale=1.90,
        ransac_thresh_crop_px=4.0, screen_to_k=2, screen_min_logit=-3.8,
        iter0_early_stop_logit=-3.2, post_pnp_rescore=True, batch_views=True,
        dedup_pnp=True, min_view_logit=min_view_logit, min_pnp_views=pipeline.min_pnp_views,
    )
