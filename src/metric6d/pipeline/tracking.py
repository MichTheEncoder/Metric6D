"""One-step RGB tracking. Camera-space crops are batched, object poses are solved in the rig frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from metric6d.refiner.matching import (
    _crop, _get_pnp_executor, _image, _project_box, _refinement_padding, reciprocal_edge_match,
)
from metric6d.refiner.model import _render_geom_kwargs
from metric6d.refiner.mv_pnp import solve_mv_pnp
from metric6d.renderer import compute_crop_intrinsics
from metric6d.utils.warmup import warmup_forward


@dataclass
class TrackSeed:
    obj_id: int
    R: np.ndarray
    t: np.ndarray
    prediction: tuple[np.ndarray, np.ndarray] | None = None
    baseline: float | None = None
    recovery_prediction: tuple[np.ndarray, np.ndarray] | None = None


@dataclass
class TrackedPose:
    R: np.ndarray
    t: np.ndarray
    logit: float
    view_logits: list[float]
    view_inliers: list[int]
    reproj_error_px: float
    rescued: bool = False
    high_residual: bool = False


class Match(NamedTuple):
    uv: np.ndarray
    xyz: np.ndarray
    scale: float
    logit: float


@torch.inference_mode()
def warmup_tracking(refiner, crop_size, batch_chunk, *, compile_model=True):
    """Build a scene-independent paired forward with the layouts produced by _chunk."""
    device = next(refiner.parameters()).device
    batch = min(4, batch_chunk)
    real = torch.zeros((batch, 3, crop_size, crop_size), device=device)
    # The renderer returns BHWC moved to BCHW, unlike the contiguous real crops.
    render = torch.zeros((batch, crop_size, crop_size, 3), device=device).movedim(-1, 1)
    kwargs = {}
    if refiner.use_render_geom:
        kwargs["render_geom"] = torch.zeros((batch, 5, crop_size, crop_size), device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        forward, _ = warmup_forward(refiner.forward_paired_batch, real, render, **kwargs,
                                    compile_model=compile_model, max_batch=batch_chunk)
    return forward


def _rolled_pairs(forward, real, render, *, render_geom=None):
    """Retry square crops at quarter turns. Keep one match grid per physical camera."""
    def rolls(x):
        return torch.cat([torch.rot90(x, k, (-2, -1)) for k in range(4)])

    kwargs = {}
    if render_geom is not None:
        # Rotate camera-space normal vectors along with the pixel grid.
        geom = rolls(render_geom)
        for k, part in enumerate(geom.chunk(4)):
            x, y = part[:, 0].clone(), part[:, 1].clone()
            part[:, 0], part[:, 1] = ((x, y), (y, -x), (-x, -y), (-y, x))[k]
        kwargs["render_geom"] = geom
    out = forward(rolls(real), rolls(render), **kwargs)
    scores = out["score_logit"].reshape(4, len(real))
    best, indices = scores.masked_fill(~torch.isfinite(scores), -torch.inf).max(0)
    turns = indices.tolist()
    result = {"score_logit": best}
    for key in ("feat_real", "feat_render", "seg_logits"):
        features = out[key].reshape(4, len(real), *out[key].shape[1:])
        result[key] = torch.stack([torch.rot90(features[k, i], -k, (-2, -1)) for i, k in enumerate(turns)])
    return result


def _chunk(pipeline, images, K, pairs, pad_scale, retry):
    # Pairs are sorted by mesh so repeated instances and cameras share one rasterization.
    device, size = images[0].device, pipeline.crop_size
    rotations = torch.as_tensor(np.stack([p[2] for p in pairs]), device=device, dtype=torch.float32)
    translations = torch.as_tensor(np.stack([p[3] for p in pairs]), device=device, dtype=torch.float32)
    boxes, intrinsics, spans = [], [], []
    for i, (obj, v, _, _) in enumerate(pairs):
        verts = pipeline.meshes[obj].vertices
        boxes.append(_project_box(verts, rotations[i:i+1], translations[i:i+1], K[v], images[v]))
        intrinsics.append(K[v])
        if not i or obj != pairs[i-1][0]:
            spans.append(i)
    boxes = torch.stack(boxes)
    if pad_scale is None:
        pad_scale = _refinement_padding(boxes, size)
    crops_K, crops = compute_crop_intrinsics(torch.stack(intrinsics), boxes, size, pad_scale)
    real = torch.cat([_crop(images[p[1]], crops[i], size) for i, p in enumerate(pairs)])
    renders = []
    for start, end in zip(spans, spans[1:] + [len(pairs)]):
        mesh = pipeline.meshes[pairs[start][0]]
        renders.append(pipeline.renderer.render_batch(
            mesh, rotations[start:end], translations[start:end], crops_K[start:end], size,
        ))
    net = pipeline.refiner
    keys = ["rgb", "mask", "edge_mask", "xyz_obj"]
    if getattr(net, "use_render_geom", False):
        keys.append("normal_cam")
    buf = renders[0] if len(renders) == 1 else {k: torch.cat([r[k] for r in renders]) for k in keys}
    forward = pipeline.paired_forward
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        kwargs = _render_geom_kwargs(net, buf)
        out = _rolled_pairs(forward, real, buf["rgb"], **kwargs) if retry else forward(real, buf["rgb"], **kwargs)
    fr, fs = out["feat_real"].float(), out["feat_render"].float()
    seg = out["seg_logits"].float().sigmoid()
    visible = buf["mask"].flatten(1).any(1)
    logits = out["score_logit"].float().masked_fill(~visible, torch.nan)
    scales = (crops[:, 2:] - crops[:, :2]) / size
    points = []
    for i in range(len(pairs)):
        uv, xyz, _ = reciprocal_edge_match(fr[i], fs[i], buf["edge_mask"][i], buf["xyz_obj"][i], seg[i])
        points.append(torch.cat((crops[i, :2] + uv * scales[i], xyz), dim=1))
    # Transfer one contiguous set of correspondences per chunk. Preserve empty views.
    packed = torch.cat(points).cpu().numpy()
    meta = torch.stack((scales[:, 0], logits), dim=1).cpu().tolist()
    start = 0
    for part, (scale, logit) in zip(points, meta):
        row = packed[start:start + len(part)]
        yield Match(row[:, :2], row[:, 2:], scale, logit)
        start += len(part)


def paired_matches(pipeline, images, Ks, pairs, pad_scale, batch_chunk, *, retry=False):
    """Return correspondences in input order for (mesh id, camera index, R_cam, t_cam)."""
    if batch_chunk < 1:
        raise ValueError("batch_chunk must be positive")
    retry = retry and batch_chunk >= 4
    if retry:
        batch_chunk //= 4
    K = torch.as_tensor(np.asarray(Ks), device=images[0].device, dtype=torch.float32)
    order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])
    result = [None] * len(pairs)
    for start in range(0, len(order), batch_chunk):
        ids = order[start:start + batch_chunk]
        chunk = _chunk(pipeline, images, K, [pairs[i] for i in ids], pad_scale, retry)
        for i, match in zip(ids, chunk, strict=True):
            result[i] = match
    return result


def _solve(matches, Ks, Ts, pose, threshold, min_view_logit, min_views):
    logits = np.array([m.logit for m in matches])
    valid = np.isfinite(logits) & (logits >= min_view_logit)
    if valid.sum() < min_views:
        return None
    uv = [m.uv if ok else m.uv[:0] for ok, m in zip(valid, matches)]
    xyz = [m.xyz if ok else m.xyz[:0] for ok, m in zip(valid, matches)]
    scale = np.median([m.scale for ok, m in zip(valid, matches) if ok])
    tolerance = float(np.clip(threshold * scale, 1, 8))
    sol = solve_mv_pnp(uv, xyz, Ks, Ts, *pose, ransac_thresh_px=tolerance,
                       prefer_init_lm=True, min_views=min_views)
    if not sol.success or not np.isfinite(sol.t).all() or not np.isfinite(sol.R).all():
        return None
    parts = np.split(sol.inlier_mask, np.cumsum(list(map(len, uv)))[:-1])
    counts = [int(p.sum()) if T[2, :3] @ sol.t + T[2, 3] > 30 else 0 for p, T in zip(parts, Ts)]
    supported = np.asarray(counts) >= 6
    if supported.sum() < min_views:
        return None
    return TrackedPose(sol.R, sol.t, float(logits[supported].mean()), logits.tolist(), counts, sol.reproj_error_px,
                       high_residual=min_views > 1 and sol.reproj_error_px > .5 * tolerance)


@torch.inference_mode()
def track_poses(pipeline, views_rgb, views_K, views_T_cw, seeds, *, batch_chunk=16, min_view_logit=0.):
    """One result per instance, or None without measured support. All input/output poses are in mm."""
    if not seeds:
        return []
    V = len(views_rgb)
    if not V or V != len(views_K) or V != len(views_T_cw):
        raise ValueError("Tracking needs corresponding images, intrinsics and extrinsics")
    if V < pipeline.min_pnp_views:
        return [None] * len(seeds)
    images = [_image(im, pipeline.device) for im in views_rgb]
    Ks, Ts = np.asarray(views_K, dtype=np.float64), np.asarray(views_T_cw, dtype=np.float64)
    diameters = [pipeline.meshes[s.obj_id].diameter for s in seeds]

    def refine(requests, *, retry=False):
        pairs = [(seeds[i].obj_id, v, T[:3, :3] @ R, T[:3, :3] @ t + T[:3, 3])
                 for i, (R, t) in requests for v, T in enumerate(Ts)]
        multi = pipeline.min_pnp_views > 1
        if multi:
            padding = 1.65 if retry else None
        else:
            padding = 1.5 if retry else 1.55
        rows = paired_matches(pipeline, images, Ks, pairs, padding, batch_chunk, retry=retry and multi)

        def solve(j):
            i, pose = requests[j]
            result = _solve(rows[j*V:(j+1)*V], Ks, Ts, pose, pipeline.ransac_thresh_crop_px or 4.,
                            min_view_logit, pipeline.min_pnp_views)
            if result is not None and np.linalg.norm(result.t - seeds[i].t) > max(60., .85 * diameters[i]):
                return None
            return result

        if len(requests) == 1:
            return [solve(0)]
        return list(_get_pnp_executor().map(solve, range(len(requests))))

    initial = [(i, s.prediction or (s.R, s.t)) for i, s in enumerate(seeds)]
    results = refine(initial)
    # Live budget: at most one more batched round for weak or badly off-centre tracks.
    retries = []
    for (i, (R, t)), result in zip(initial, results):
        seed = seeds[i]
        if result is None:
            retries.append((i, (seed.R, seed.t)))
            if seed.recovery_prediction is not None:
                retries.append((i, seed.recovery_prediction))
            continue
        drop = 0. if seed.baseline is None else seed.baseline - result.logit
        angle = np.degrees(np.arccos(np.clip((np.trace(R.T @ result.R) - 1) / 2, -1., 1.)))
        if drop > 2.6 or (drop > 2.1 and result.reproj_error_px > 3.6):
            # Do not lower the healthy-frame baseline during a confidence dip.
            result.rescued = True
            retries.append((i, (seed.R, seed.t)))
            retries.append((i, (result.R, result.t)))
        elif result.high_residual:
            # A borderline pair of cameras can outscore a better aligned set.
            # Recheck the last measured pose at a different scale in this frame.
            retries.append((i, (seed.R, seed.t)))
        elif angle > 22. or np.linalg.norm(result.t - t) > .35 * diameters[i]:
            retries.append((i, (result.R, result.t)))
    if retries:
        for (i, _), candidate in zip(retries, refine(retries, retry=True)):
            previous = results[i]
            if candidate is not None and (previous is None or
                    (not candidate.high_residual, candidate.logit) > (not previous.high_residual, previous.logit)):
                candidate.rescued = True
                results[i] = candidate
    return results
