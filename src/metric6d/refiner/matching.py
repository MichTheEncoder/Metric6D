"""Edge-restricted reciprocal matching and iterative calibrated pose refinement."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import ceil

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from metric6d.renderer import compute_crop_intrinsics

from .geometry import surface_indices
from .model import RealImageFeatures, _render_geom_kwargs
from .mv_pnp import solve_mv_pnp

_PNP_EXECUTOR: ThreadPoolExecutor | None = None


def _get_pnp_executor() -> ThreadPoolExecutor:
    global _PNP_EXECUTOR
    if _PNP_EXECUTOR is None:
        _PNP_EXECUTOR = ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4))
    return _PNP_EXECUTOR


def _pair_chunks(fn, real_batch, render_rgb, chunk, render_geom):
    total = len(render_rgb)
    singleton = isinstance(real_batch, RealImageFeatures) and len(real_batch.patches) == 1
    for start in range(0, total, chunk):
        idx = slice(start, start + chunk)
        cache = real_batch if total <= chunk or singleton else real_batch.select(idx)
        kwargs = {} if render_geom is None else {"render_geom": render_geom[idx]}
        yield fn(cache, render_rgb[idx], **kwargs)


def _forward_chunked(refiner, real_batch: RealImageFeatures, render_rgb: Tensor, chunk: int = 32,
                     render_geom: Tensor | None = None) -> dict[str, Tensor]:
    parts = list(_pair_chunks(refiner.forward_pair, real_batch, render_rgb, chunk, render_geom))
    if len(parts) == 1:
        return parts[0]
    return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}


def _score_chunked(refiner, real_batch: RealImageFeatures, render_rgb: Tensor, chunk: int = 32,
                   render_geom: Tensor | None = None) -> Tensor:
    parts = list(_pair_chunks(refiner.score_renders, real_batch, render_rgb, chunk, render_geom))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


@torch.no_grad()
def reciprocal_edge_match(
    feat_real, feat_render, edge_mask, xyz_obj, seg_probs=None, sim_thresh=0.5,
    max_edge_pts=1024, subpixel_refine=True, seg_thresh=0.2,
):
    """Match one pair of CHW maps. XYZ (3,H,W) defines the output crop size.

    Inputs may have a singleton batch. Keep one actual foreground XYZ per
    occupied edge cell, even when the silhouette is only one crop pixel wide.
    """
    if max_edge_pts < 1:
        raise ValueError("Expected a positive edge budget")
    if feat_real.ndim == 4:
        feat_real, feat_render = feat_real.squeeze(0), feat_render.squeeze(0)
    d, h, w = feat_real.shape
    if xyz_obj.ndim == 4:
        xyz_obj = xyz_obj.squeeze(0)
    if xyz_obj.shape[0] != 3:
        xyz_obj = xyz_obj.movedim(-1, 0)
    H, W = xyz_obj.shape[-2:]
    edge = edge_mask.reshape(1, 1, *edge_mask.shape[-2:]).float()
    if edge.shape[-2:] != (H, W):
        edge = F.interpolate(edge, (H, W), mode="nearest")
    occupied, index = surface_indices(edge, (h, w))
    ids = occupied.flatten().nonzero().flatten()
    if len(ids) > max_edge_pts:
        ids = ids[torch.linspace(0, len(ids) - 1, max_edge_pts, device=ids.device).round().long()]
    if not len(ids):
        return feat_real.new_empty(0, 2), xyz_obj.new_empty(0, 3), feat_real.new_empty(0)
    queries = feat_render.reshape(d, -1)[:, ids].T
    sims = F.normalize(queries, dim=1) @ F.normalize(feat_real.flatten(1), dim=0)
    if seg_probs is not None:
        prob = seg_probs.reshape(1, 1, *seg_probs.shape[-2:]).float()
        prob = F.interpolate(prob, (h, w), mode="bilinear", align_corners=False)
        sims.masked_fill_(prob.flatten()[None] <= seg_thresh, -torch.inf)
    scores, best = sims.max(1)
    rows = torch.arange(len(ids), device=ids.device)
    keep = (scores > sim_thresh) & (sims.argmax(0)[best] == rows)
    rows, best = rows[keep], best[keep]
    xy = torch.stack((best % w, best // w), -1)
    if subpixel_refine:
        offsets = torch.arange(-1, 2, device=xy.device)
        window = xy[:, None] + torch.cartesian_prod(offsets, offsets)
        x, y = window.unbind(-1)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        col = (x + y * w).clamp(0, h * w - 1)
        weights = sims[rows[:, None], col].float().masked_fill(~valid, -torch.inf)
        xy = (window * (weights / 0.07).softmax(1).unsqueeze(-1)).sum(1)
    uv = (xy.float() + 0.5) * xy.new_tensor([W / w, H / h], dtype=torch.float32) - 0.5
    xyz = xyz_obj.flatten(1)[:, index.flatten()[ids[rows]]].T
    return uv, xyz, scores[keep]


@dataclass
class RefinedObjectResult:
    """Object-to-world pose, mean logit, and probability maps in final crop space."""

    best_R: np.ndarray
    best_t: np.ndarray
    best_score: float
    masks_per_view: list[Tensor]
    history: list[dict]
    candidate_poses: list[dict] = field(default_factory=list)


def _append_diverse_candidate(
    cands: list[dict],
    R_np: np.ndarray,
    t_np: np.ndarray,
    rgb_logit: float,
    *,
    is_flip: bool,
    max_cands: int = 4,
    cos_thresh: float = 0.9659258,  # cos(15 deg) -> trace >= 1 + 2*cos(15 deg) = 2.93185
) -> None:
    """Append a refined or discrete-flip pose candidate if distinct in SO(3) from existing ones."""
    if len(cands) >= max_cands or not np.isfinite(rgb_logit):
        return
    R_a = np.asarray(R_np, dtype=np.float64).reshape(3, 3)
    t_a = np.asarray(t_np, dtype=np.float64).reshape(3)
    if not (np.isfinite(R_a).all() and np.isfinite(t_a).all()):
        return
    trace_thresh = 1.0 + 2.0 * cos_thresh
    for prev in cands:
        if float(np.sum(R_a * prev["R"])) >= trace_thresh:
            return
    cands.append(dict(R=R_a, t=t_a, rgb_logit=float(rgb_logit), is_flip=bool(is_flip)))


def _image(rgb, device):
    image = torch.as_tensor(rgb, device=device)
    if image.ndim == 2:
        image = image[None]
    elif image.shape[0] not in (1, 3):
        image = image.movedim(-1, 0)
    if image.dtype == torch.uint8:
        image = image.float() / 255
    return image.float().expand(3, -1, -1)


def _project_box(vertices, R, t, K, image):
    """Enclose the projected union of one or more object poses."""
    camera = (vertices @ R.transpose(-1, -2) + t[:, None]).reshape(-1, 3)
    front = camera[camera[:, 2] > 1e-6]
    if len(front):
        p = front @ K.T
        uv = p[:, :2] / p[:, 2:]
        lo, hi = uv.amin(0), uv.amax(0)
        if (hi > lo).all():
            return torch.cat((lo, hi))
    h, w = image.shape[-2:]
    return K.new_tensor([0, 0, w, h])


def _refinement_padding(box, size):
    """Keep context for small projections and preserve edge detail for large ones."""
    span = (box[..., 2:] - box[..., :2]).amax(dim=-1)
    return torch.where(span < size / 2, 1.6, 1.15)


def _crop(image, box, size):
    """Use exactly the affine in compute_crop_intrinsics, including at borders."""
    h, w = image.shape[-2:]
    axis = torch.arange(size, device=image.device)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)
    xy = box[:2] + grid * ((box[2:] - box[:2]) / size)
    grid = (xy + 0.5) * image.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(image[None], grid[None], align_corners=False)


@torch.inference_mode()
def refine_object_multiview(
    refiner, renderer, mesh_asset, views_rgb, views_K, views_T_cw, init_poses_world,
    views_bboxes=None, num_iters=3, prune_ratio=0.5, crop_size=256, pad_scale=1.4,
    sim_thresh=0.5, ransac_thresh_px=4.0,
    *,
    ransac_thresh_crop_px: float | None = None,
    screen_to_k: int | None = None,
    screen_min_logit: float | None = None,
    check_180_flips: bool = False,
    post_pnp_rescore: bool = False,
    batch_views: bool = False,
    dedup_pnp: bool = False,
    early_stop_logit: float | None = None,
    iter0_early_stop_logit: float | None = None,
    flip_min_logit: float | None = None,
    precomputed_iter0_caches: list[tuple[Tensor, Tensor, object]] | None = None,
    prefer_init_lm: bool = False,
    min_view_logit: float | None = None,
    min_pnp_views: int = 1,
    depth_refiner=None,
    depth_logit_weight: float = 0.0,
    depth_snap_pnp: bool = False,
) -> RefinedObjectResult:
    """Refine a sequence of (R,t) object-to-world pairs or 4x4 transforms.

    Inputs use RGB float [0,1] or uint8, xyxy detections and world-to-camera
    extrinsics. Pass the network in eval mode. Each view shares one crop
    across hypotheses, recentered on the previous leader after the first pass.
    """
    if not 0 <= prune_ratio < 1 or num_iters < 1 or not len(views_rgb) or not len(init_poses_world):
        raise ValueError("Invalid pruning ratio or empty refinement problem")
    vertices = mesh_asset.vertices

    def tensor(value):
        if isinstance(value, np.ndarray) and not value.flags.writeable:
            value = value.copy()
        return torch.as_tensor(value, device=vertices.device, dtype=vertices.dtype)

    poses = []
    for pose in init_poses_world:
        if len(pose) == 2:
            R, t = pose
        else:
            transform = tensor(pose)
            R, t = transform[:3, :3], transform[:3, 3]
        poses.append((tensor(R).reshape(3, 3), tensor(t).reshape(3)))
    rotations, translations = map(torch.stack, zip(*poses))
    views = [(_image(rgb, vertices.device), tensor(K), tensor(T))
             for rgb, K, T in zip(views_rgb, views_K, views_T_cw, strict=True)]
    V = len(views)
    intrinsics = [K.cpu().numpy() for _, K, _ in views]
    extrinsics = [T.cpu().numpy() for _, _, T in views]
    T_R_all = torch.stack([T[:3, :3] for _, _, T in views])
    T_t_all = torch.stack([T[:3, 3] for _, _, T in views])
    seed_views = None
    if min_pnp_views > 1 and views_bboxes is not None:
        detected = [box is not None for box in views_bboxes]
        if sum(detected) >= min_pnp_views:
            seed_views = torch.tensor(detected, device=vertices.device)

    def rescore(logits, prior_logits):
        # Compare poses on the same cameras. Occluded views excluded from PnP
        # would otherwise suppress the aligned score and undo a valid update.
        if min_pnp_views > 1:
            logits = logits.masked_fill(~torch.isfinite(prior_logits), torch.nan)
        return logits.nanmean(0).nan_to_num(nan=-torch.inf)

    # Optional fast coarse-to-fine scorer pre-screening before iterative PnP.
    # Caches per-view real crops & features so iteration 0 reuses them at zero cost.
    history = []
    iter0_cache: list[tuple[Tensor, Tensor, object] | None] = (
        list(precomputed_iter0_caches)
        if precomputed_iter0_caches is not None and len(precomputed_iter0_caches) == V
        else [None] * V
    )
    use_depth_guide = depth_refiner is not None and V == 1
    use_depth_score = use_depth_guide and float(depth_logit_weight) > 0.0
    if screen_to_k is not None and len(rotations) > screen_to_k and hasattr(refiner, "score_renders"):
        n_all = len(rotations)
        scr_scores = []
        scr_depth_scores = []
        for v, (image, K, T) in enumerate(views):
            R = T[:3, :3] @ rotations
            t = translations @ T[:3, :3].T + T[:3, 3]
            if iter0_cache[v] is not None:
                K_crop, crop, cache = iter0_cache[v]
            else:
                box = views_bboxes[v] if views_bboxes is not None else None
                if box is None:
                    box = _project_box(vertices, R[:min(n_all, 8)], t[:min(n_all, 8)], K, image)
                K_crop, crop = compute_crop_intrinsics(K, box, crop_size, pad_scale)
                with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                    cache = refiner.encode_image(_crop(image, crop, crop_size))
                iter0_cache[v] = (K_crop, crop, cache)
            v_logits = []
            for start in range(0, n_all, 16):
                end = min(start + 16, n_all)
                buf = renderer.render_batch(mesh_asset, R[start:end], t[start:end], K_crop, crop_size)
                with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                    sc = refiner.score_renders(cache, buf["rgb"], **_render_geom_kwargs(refiner, buf)).float()
                vis = buf["mask"].flatten(1).any(1)
                v_logits.append(sc.masked_fill(~vis, torch.nan))
            if use_depth_score and v == 0:
                scr_depth_scores.append(
                    depth_refiner.score_poses_z_snapped_batch(
                        mesh_asset, R, t, crop=crop, K_crop=K_crop, crop_size=crop_size
                    )
                )
            scr_scores.append(torch.cat(v_logits, dim=0))
        scr_mean = torch.stack(scr_scores).nanmean(0).nan_to_num(nan=-torch.inf)
        scr_rank = scr_mean
        if use_depth_score and scr_depth_scores:
            ds_scr = torch.cat(scr_depth_scores, dim=0).to(scr_mean.device)
            scr_rank = scr_mean + float(depth_logit_weight) * torch.log(ds_scr.clamp_min(0.05))
        best_scr = float(scr_mean.max().item())
        keep_prior = min(screen_to_k // 2, n_all)
        if keep_prior > 0:
            rem = scr_rank[keep_prior:].argsort(descending=True, stable=True) + keep_prior
            pri = torch.arange(keep_prior, device=scr_rank.device)
            top_idx = torch.cat([pri, rem[: screen_to_k - keep_prior]], dim=0)
            top_idx = top_idx[scr_rank[top_idx].argsort(descending=True, stable=True)]
        else:
            top_idx = scr_rank.argsort(descending=True, stable=True)[:screen_to_k]
        rotations, translations = rotations[top_idx], translations[top_idx]
        screen_crops = [c[1].cpu().tolist() for c in iter0_cache if c is not None]
        if screen_min_logit is not None and best_scr < screen_min_logit:
            empty_masks = [torch.zeros((crop_size, crop_size), device=vertices.device) for _ in views]
            return RefinedObjectResult(
                rotations[0].cpu().numpy(), translations[0].cpu().numpy(), best_scr,
                empty_masks, [dict(stage="screen", num_hypotheses=n_all, num_kept=1,
                                   kept_indices=[int(top_idx[0].item())], scores=[best_scr],
                                   inliers=[0], accepted=[False], matches=[[0]],
                                   crops=screen_crops)],
            )
        history.append(dict(
            stage="screen", num_hypotheses=n_all, num_kept=len(top_idx),
            kept_indices=top_idx.tolist(), scores=scr_mean.tolist(),
            inliers=[0] * n_all, accepted=[False] * n_all,
            matches=[[0] for _ in range(n_all)], crops=screen_crops,
        ))

    last_view_caches: list[tuple[Tensor, Tensor, object]] = []
    last_real_batch: RealImageFeatures | None = None
    last_iter_idx = 0
    last_best_shift = float("inf")
    last_best_depth_score = 0.5
    empty_uv = np.empty((0, 2), dtype=np.float32)
    empty_xyz = np.empty((0, 3), dtype=np.float32)

    for iteration in range(num_iters):
        last_iter_idx = iteration
        n = len(rotations)
        K_crops: list[Tensor] = []
        crop_tensors: list[Tensor] = []
        crops: list[list[float]] = []
        view_caches: list[tuple[Tensor, Tensor, object]] = []
        real_batch: RealImageFeatures | None = None

        # Step 1: Compute per-view crops and encode real images (batched across V when batch_views=True).
        if iteration == 0 and all(c is not None for c in iter0_cache):
            for v in range(V):
                K_crop, crop, cache = iter0_cache[v]
                K_crops.append(K_crop)
                crop_tensors.append(crop)
                crops.append(crop.cpu().tolist())
                view_caches.append((K_crop, crop, cache))
            if batch_views and all(isinstance(c[2], RealImageFeatures) for c in view_caches):
                real_batch = RealImageFeatures.concat([c[2] for c in view_caches])
        else:
            raw_crops_to_enc = []
            for v, (image, K, T) in enumerate(views):
                if iteration == 0 and iter0_cache[v] is not None:
                    K_crop, crop, _ = iter0_cache[v]
                else:
                    box = views_bboxes[v] if iteration == 0 and views_bboxes is not None else None
                    if box is None:
                        count = 1 if iteration else n
                        R_v = T[:3, :3] @ rotations[:count]
                        t_v = translations[:count] @ T[:3, :3].T + T[:3, 3]
                        box = _project_box(vertices, R_v, t_v, K, image)
                    padding = pad_scale if not iteration else 1.3
                    if iteration and iteration == num_iters - 1 and min_pnp_views > 1:
                        padding = _refinement_padding(box, crop_size)
                    K_crop, crop = compute_crop_intrinsics(K, box, crop_size, padding)
                K_crops.append(K_crop)
                crop_tensors.append(crop)
                crops.append(crop.cpu().tolist())
                raw_crops_to_enc.append(_crop(image, crop, crop_size))
            if batch_views and V > 1:
                with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                    enc_all = refiner.encode_image(torch.cat(raw_crops_to_enc, dim=0))
                if isinstance(enc_all, RealImageFeatures):
                    real_batch = enc_all
                    for v in range(V):
                        view_caches.append((K_crops[v], crop_tensors[v], enc_all.slice(v)))
                else:
                    for v in range(V):
                        view_caches.append((K_crops[v], crop_tensors[v], enc_all[v : v + 1]))
            else:
                for v in range(V):
                    if iteration == 0 and iter0_cache[v] is not None:
                        cache = iter0_cache[v][2]
                    else:
                        with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                            cache = refiner.encode_image(raw_crops_to_enc[v])
                    view_caches.append((K_crops[v], crop_tensors[v], cache))
                if batch_views and all(isinstance(c[2], RealImageFeatures) for c in view_caches):
                    real_batch = RealImageFeatures.concat([c[2] for c in view_caches])

        # Step 2: Render & forward_pair (batched across all V views when batch_views=True).
        scores, masks = [], []
        gpu_uv_list: list[Tensor] = []
        gpu_xyz_list: list[Tensor] = []
        pair_meta: list[tuple[int, int, int]] = []  # (k, v, count)

        if batch_views and real_batch is not None:
            R_vn = (T_R_all[:, None] @ rotations[None]).reshape(V * n, 3, 3)
            t_vn = (torch.einsum("vij,nj->vni", T_R_all, translations) + T_t_all[:, None]).reshape(V * n, 3)
            K_vn = torch.stack(K_crops)[:, None].expand(V, n, 3, 3).reshape(V * n, 3, 3)
            buffers = renderer.render_batch(mesh_asset, R_vn, t_vn, K_vn, crop_size)
            with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                output = _forward_chunked(
                    refiner, real_batch.repeat_interleave(n), buffers["rgb"], **_render_geom_kwargs(refiner, buffers)
                )
            seg_all = output["seg_logits"].float().sigmoid().unflatten(0, (V, n))
            feat_real_all = output["feat_real"].float().unflatten(0, (V, n))
            feat_rend_all = output["feat_render"].float().unflatten(0, (V, n))
            edge_all = buffers["edge_mask"].unflatten(0, (V, n))
            xyz_all = buffers["xyz_obj"].unflatten(0, (V, n))
            vis_all = buffers["mask"].flatten(1).any(1).unflatten(0, (V, n))
            sc_all = output["score_logit"].float().unflatten(0, (V, n)).masked_fill(~vis_all, torch.nan)
            vis_cpu = vis_all.cpu().tolist()
            for v in range(V):
                masks.append(seg_all[v])
                scores.append(sc_all[v])
                crop = crop_tensors[v]
                scale_uv = (crop[2:] - crop[:2]) / crop_size
                for k in range(n):
                    if not vis_cpu[v][k]:
                        pair_meta.append((k, v, 0))
                        continue
                    uv, xyz, _ = reciprocal_edge_match(
                        feat_real_all[v, k], feat_rend_all[v, k], edge_all[v, k],
                        xyz_all[v, k], seg_all[v, k], sim_thresh,
                    )
                    cnt = len(uv)
                    pair_meta.append((k, v, cnt))
                    if cnt:
                        gpu_uv_list.append(crop[:2] + uv * scale_uv)
                        gpu_xyz_list.append(xyz)
        else:
            for v, (image, K, T) in enumerate(views):
                R = T[:3, :3] @ rotations
                t = translations @ T[:3, :3].T + T[:3, 3]
                K_crop, crop, cache = view_caches[v]
                buffers = renderer.render_batch(mesh_asset, R, t, K_crop, crop_size)
                with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                    output = refiner.forward_pair(cache, buffers["rgb"], **_render_geom_kwargs(refiner, buffers))
                segmentation = output["seg_logits"].float().sigmoid()
                feat_real = output["feat_real"].float()
                feat_render = output["feat_render"].float()
                masks.append(segmentation)
                visible = buffers["mask"].flatten(1).any(1)
                scores.append(output["score_logit"].float().masked_fill(~visible, torch.nan))
                vis_cpu_v = visible.cpu().tolist()
                scale_uv = (crop[2:] - crop[:2]) / crop_size
                for k in range(n):
                    if not vis_cpu_v[k]:
                        pair_meta.append((k, v, 0))
                        continue
                    uv, xyz, _ = reciprocal_edge_match(
                        feat_real[k], feat_render[k], buffers["edge_mask"][k],
                        buffers["xyz_obj"][k], segmentation[k], sim_thresh,
                    )
                    cnt = len(uv)
                    pair_meta.append((k, v, cnt))
                    if cnt:
                        gpu_uv_list.append(crop[:2] + uv * scale_uv)
                        gpu_xyz_list.append(xyz)

        # Single batched GPU -> CPU transfer for all correspondences in this iteration.
        matches: list[list[tuple[np.ndarray, np.ndarray]]] = [[(empty_uv, empty_xyz)] * V for _ in range(n)]
        if gpu_uv_list:
            all_uv_np = torch.cat(gpu_uv_list, dim=0).cpu().numpy()
            all_xyz_np = torch.cat(gpu_xyz_list, dim=0).cpu().numpy()
            offset = 0
            for k, v, cnt in pair_meta:
                if cnt:
                    matches[k][v] = (all_uv_np[offset : offset + cnt], all_xyz_np[offset : offset + cnt])
                    offset += cnt

        # Step 3: Solve MV-PnP across hypotheses in parallel (C++ PoseLib releases the GIL).
        view_logits = torch.stack(scores, dim=1)
        if min_view_logit is not None:
            # Coarse orientations can score poorly even in the cameras that
            # triangulated the seed. Admit all visually supported views at the final solve.
            valid = torch.isfinite(view_logits)
            if min_pnp_views == 1 or iteration == num_iters - 1:
                valid &= view_logits >= min_view_logit
            elif seed_views is not None:
                valid &= seed_views
            for k, v in (~valid).nonzero().tolist():
                matches[k][v] = (empty_uv, empty_xyz)
            view_logits = view_logits.masked_fill(~valid, torch.nan)
        mean = view_logits.nanmean(1).nan_to_num(nan=-torch.inf)
        prev_R, prev_t = rotations.clone(), translations.clone()
        rots_np = rotations.cpu().numpy()
        trans_np = translations.cpu().numpy()
        if ransac_thresh_crop_px is not None:
            crop_scales = [(c[2] - c[0]) / float(crop_size) for c in crops]
            eff_ransac_px = float(np.clip(
                float(ransac_thresh_crop_px) * float(np.median(crop_scales)), 1.0, 8.0
            ))
        else:
            eff_ransac_px = float(ransac_thresh_px)

        def _solve_k(k_idx: int):
            uv, xyz = zip(*matches[k_idx])
            return solve_mv_pnp(
                uv, xyz, intrinsics, extrinsics, rots_np[k_idx], trans_np[k_idx],
                ransac_thresh_px=eff_ransac_px, prefer_init_lm=prefer_init_lm, min_views=min_pnp_views,
            )

        if n >= 2:
            solutions = list(_get_pnp_executor().map(_solve_k, range(n)))
        else:
            solutions = [_solve_k(0)]

        # Keep Metric6D PnP translations in native RGB scale (avoids crashing RGB scorer on bloated meshes);
        # only rescue wild single-view PnP depth explosions (step > max_step) when depth_snap_pnp=True.
        accepted, inliers = [], []
        rescued_idx: list[int] = []
        for k, solution in enumerate(solutions):
            inliers.append(solution.num_inliers)
            sol_t = tensor(solution.t)
            step = sol_t - translations[k]
            max_step = max(2.5 * mesh_asset.diameter, 0.5 * float(translations[k].norm().item()))
            ok = solution.success and solution.num_inliers >= 6 and step.norm() <= max_step
            if not ok and use_depth_guide and depth_snap_pnp and solution.success and solution.num_inliers >= 6:
                rescued_idx.append(k)
            accepted.append(bool(ok))
            if ok:
                rotations[k] = tensor(solution.R)
                translations[k] = sol_t

        if rescued_idx:
            R_res = torch.stack([T_R_all[0] @ tensor(solutions[k].R) for k in rescued_idx])
            t_res = torch.stack([T_R_all[0] @ tensor(solutions[k].t) + T_t_all[0] for k in rescued_idx])
            t_res_snap = depth_refiner.snap_z_batch(
                mesh_asset, R_res, t_res,
                crop=crop_tensors[0], K_crop=K_crops[0], crop_size=crop_size,
            )
            for local_i, k_idx in enumerate(rescued_idx):
                sol_t = (t_res_snap[local_i] - T_t_all[0]) @ T_R_all[0]
                max_step = max(2.5 * mesh_asset.diameter, 0.5 * float(translations[k_idx].norm().item()))
                if float((sol_t - translations[k_idx]).norm().item()) <= max_step:
                    rotations[k_idx] = tensor(solutions[k_idx].R)
                    translations[k_idx] = sol_t
                    accepted[k_idx] = True

        # Step 4: Optional pose deduplication & batched post-PnP re-scoring before pruning.
        superseded: set[int] = set()
        if post_pnp_rescore and any(accepted) and hasattr(refiner, "score_renders"):
            upd = [k for k, ok in enumerate(accepted) if ok]
            if dedup_pnp and len(upd) > 1:
                upd_sorted = sorted(upd, key=lambda idx: -inliers[idx])
                upd_unique: list[int] = []
                t_thresh = 0.08 * mesh_asset.diameter
                # cos(8 deg) = 0.99027 -> trace(R1 @ R2^T) >= 1 + 2 * cos(8 deg) = 2.9805
                for cand in upd_sorted:
                    dup = False
                    for rep in upd_unique:
                        if float((translations[cand] - translations[rep]).norm().item()) < t_thresh:
                            tr = float((rotations[cand] * rotations[rep]).sum().item())
                            if tr >= 2.9805:
                                dup = True
                                break
                    if dup:
                        superseded.add(cand)
                    else:
                        upd_unique.append(cand)
                upd = upd_unique

            if upd:
                nu = len(upd)
                if batch_views and real_batch is not None:
                    Ru = (T_R_all[:, None] @ rotations[upd][None]).reshape(V * nu, 3, 3)
                    tu = (torch.einsum("vij,nj->vni", T_R_all, translations[upd]) + T_t_all[:, None]).reshape(V * nu, 3)
                    Ku = torch.stack(K_crops)[:, None].expand(V, nu, 3, 3).reshape(V * nu, 3, 3)
                    buf_u = renderer.render_batch(mesh_asset, Ru, tu, Ku, crop_size)
                    with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                        sc_u = _score_chunked(
                            refiner, real_batch.repeat_interleave(nu), buf_u["rgb"], **_render_geom_kwargs(refiner, buf_u)
                        ).float()
                    vis_u = buf_u["mask"].flatten(1).any(1)
                    post_logits = sc_u.masked_fill(~vis_u, torch.nan).unflatten(0, (V, nu))
                else:
                    post_scores = []
                    for v, (image, K, T) in enumerate(views):
                        K_crop, crop_v, cache = view_caches[v]
                        Ru = T[:3, :3] @ rotations[upd]
                        tu = translations[upd] @ T[:3, :3].T + T[:3, 3]
                        buf_u = renderer.render_batch(mesh_asset, Ru, tu, K_crop, crop_size)
                        with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                            sc_u = refiner.score_renders(cache, buf_u["rgb"], **_render_geom_kwargs(refiner, buf_u)).float()
                        vis_u = buf_u["mask"].flatten(1).any(1)
                        post_scores.append(sc_u.masked_fill(~vis_u, torch.nan))
                    post_logits = torch.stack(post_scores)

                post_mean = rescore(post_logits, view_logits[upd].T)
                slack = 0.25 if iteration == 0 else 0.10
                for idx_u, k_idx in enumerate(upd):
                    new_sc = float(post_mean[idx_u].item())
                    old_sc = float(mean[k_idx].item())
                    if np.isfinite(new_sc) and new_sc >= old_sc - slack:
                        mean[k_idx] = post_mean[idx_u]
                    else:
                        rotations[k_idx] = prev_R[k_idx]
                        translations[k_idx] = prev_t[k_idx]
                        accepted[k_idx] = False
            for k_idx in superseded:
                mean[k_idx] = -torch.inf

        if min_pnp_views > 1:
            # A strong score in one camera must not outrank a verified multi-camera pose.
            mean.masked_fill_(~torch.as_tensor(accepted, device=mean.device), -torch.inf)

        # Decoupled multi-hypothesis depth scoring: evaluate every active candidate at its OWN
        # optimal ray-snapped depth WITHOUT mutating Metric6D's RGB-aligned translations!
        if use_depth_score:
            active_idx = [k for k in range(n) if k not in superseded and np.isfinite(float(mean[k].item()))]
            depth_scores_iter = torch.full((n,), 0.5, device=mean.device, dtype=torch.float32)
            if active_idx:
                R_act = T_R_all[0][None] @ rotations[active_idx]
                t_act = translations[active_idx] @ T_R_all[0].T + T_t_all[0][None]
                ds_act = depth_refiner.score_poses_z_snapped_batch(
                    mesh_asset, R_act, t_act,
                    crop=crop_tensors[0], K_crop=K_crops[0], crop_size=crop_size,
                )
                depth_scores_iter[active_idx] = ds_act.to(mean.device)
            rank_score = mean + float(depth_logit_weight) * torch.log(depth_scores_iter.clamp_min(0.05))
        else:
            depth_scores_iter = torch.full((n,), 0.5, device=mean.device, dtype=torch.float32)
            rank_score = mean
        keep = max(1, ceil(n * (1 - prune_ratio)))
        if dedup_pnp and superseded:
            n_active = int((mean > -torch.inf).sum().item())
            keep = min(keep, max(1, n_active))
        order = rank_score.argsort(descending=True, stable=True)[:keep]
        # The solver's inlier mask follows input view order, including empty views.
        counts = [[len(uv) for uv, _ in m] for m in matches]
        view_inliers = [
            [int(part.sum()) for part in np.split(sol.inlier_mask, np.cumsum(sizes)[:-1])]
            for sol, sizes in zip(solutions, counts)
        ]
        history.append(dict(num_hypotheses=n, num_kept=keep, kept_indices=order.tolist(),
                            scores=mean.tolist(), inliers=inliers, accepted=accepted,
                            matches=counts, view_inliers=view_inliers,
                            view_logits=view_logits.tolist(),
                            crops=crops))
        last_view_caches = view_caches
        last_real_batch = real_batch
        last_best_shift = float((translations[order[0]] - prev_t[order[0]]).norm().item())
        last_best_depth_score = float(depth_scores_iter[order[0]].item())
        final_rots_all = rotations.clone()
        final_trans_all = translations.clone()
        final_scores_all = mean.clone()
        rotations, translations = rotations[order], translations[order]
        best_iter_score = float(mean[order[0]].item())
        # Safe post-iter0 / post-iter1 ghost early-stop on background clutter.
        if iteration == 0 and iter0_early_stop_logit is not None and post_pnp_rescore and best_iter_score < iter0_early_stop_logit:
            break
        if iteration >= 1 and early_stop_logit is not None and post_pnp_rescore and best_iter_score < early_stop_logit:
            break
        if not any(accepted) and best_iter_score < -5.0:
            break
    best = order[0]
    best_R = rotations[0]
    best_t = translations[0]
    best_score = mean[best].item()

    # Optional fast post-refinement principal-axis symmetry verification:
    # once translation & principal axes are locked, score [I, 3x 180-deg, 6x +/-90-deg]
    # about the object AABB center and polish if a discrete flip wins cleanly.
    flip_min_score = float(flip_min_logit) if flip_min_logit is not None else (-3.5 if batch_views else -4.5)
    if check_180_flips and hasattr(refiner, "score_renders") and best_score > flip_min_score:
        center = 0.5 * (vertices.amin(0) + vertices.amax(0))
        flips = torch.stack([
            torch.eye(3, device=vertices.device, dtype=vertices.dtype),
            torch.diag(tensor([1.0, -1.0, -1.0])),
            torch.diag(tensor([-1.0, 1.0, -1.0])),
            torch.diag(tensor([-1.0, -1.0, 1.0])),
            tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
            tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
            tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
            tensor([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
            tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        ])
        cand_R = best_R[None] @ flips
        # Keep AABB center fixed in world coordinates under each discrete rotation.
        cand_t = best_t[None] + (best_R[None] @ (center[None] - (flips @ center)).unsqueeze(-1)).squeeze(-1)

        reuse_last = (
            batch_views and post_pnp_rescore and last_real_batch is not None
            and last_iter_idx > 0 and last_best_shift < 0.12 * mesh_asset.diameter
        )
        flip_views = view_logits[best, :, None]
        f_depth: Tensor | None = None
        if reuse_last:
            # Reuse final-iteration crop caches and skip identity RGB render (already scored as best_score).
            nf = len(flips) - 1
            Rf = (T_R_all[:, None] @ cand_R[1:][None]).reshape(V * nf, 3, 3)
            tf = (torch.einsum("vij,nj->vni", T_R_all, cand_t[1:]) + T_t_all[:, None]).reshape(V * nf, 3)
            Kf = torch.stack([c[0] for c in last_view_caches])[:, None].expand(V, nf, 3, 3).reshape(V * nf, 3, 3)
            buf_f = renderer.render_batch(mesh_asset, Rf, tf, Kf, crop_size)
            with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                sc_f = _score_chunked(
                    refiner, last_real_batch.repeat_interleave(nf), buf_f["rgb"], **_render_geom_kwargs(refiner, buf_f)
                ).float()
            vis_f = buf_f["mask"].flatten(1).any(1)
            flips_mean = rescore(sc_f.masked_fill(~vis_f, torch.nan).unflatten(0, (V, nf)), flip_views)
            f_mean = torch.cat([flips_mean.new_tensor([best_score]), flips_mean], dim=0)
            if use_depth_score:
                Rf_all = T_R_all[0][None] @ cand_R
                tf_all = cand_t @ T_R_all[0].T + T_t_all[0][None]
                f_depth = depth_refiner.score_poses_z_snapped_batch(
                    mesh_asset, Rf_all, tf_all,
                    crop=last_view_caches[0][1], K_crop=last_view_caches[0][0], crop_size=crop_size,
                )
        elif batch_views:
            nf = len(flips)
            f_K_crops, f_crops, f_raw = [], [], []
            for image, K, T in views:
                Rc0 = T[:3, :3] @ cand_R[:1]
                tc0 = cand_t[:1] @ T[:3, :3].T + T[:3, 3]
                box = _project_box(vertices, Rc0, tc0, K, image)
                K_crop, crop = compute_crop_intrinsics(K, box, crop_size, 1.35)
                f_K_crops.append(K_crop)
                f_crops.append(crop)
                f_raw.append(_crop(image, crop, crop_size))
            with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                f_real = refiner.encode_image(torch.cat(f_raw, dim=0))
            Rf = (T_R_all[:, None] @ cand_R[None]).reshape(V * nf, 3, 3)
            tf = (torch.einsum("vij,nj->vni", T_R_all, cand_t) + T_t_all[:, None]).reshape(V * nf, 3)
            Kf = torch.stack(f_K_crops)[:, None].expand(V, nf, 3, 3).reshape(V * nf, 3, 3)
            buf_f = renderer.render_batch(mesh_asset, Rf, tf, Kf, crop_size)
            with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                sc_f = _score_chunked(
                    refiner, f_real.repeat_interleave(nf), buf_f["rgb"], **_render_geom_kwargs(refiner, buf_f)
                ).float()
            vis_f = buf_f["mask"].flatten(1).any(1)
            f_mean = rescore(sc_f.masked_fill(~vis_f, torch.nan).unflatten(0, (V, nf)), flip_views)
            if use_depth_score:
                Rf_all = T_R_all[0][None] @ cand_R
                tf_all = cand_t @ T_R_all[0].T + T_t_all[0][None]
                f_depth = depth_refiner.score_poses_z_snapped_batch(
                    mesh_asset, Rf_all, tf_all, crop=f_crops[0], K_crop=f_K_crops[0], crop_size=crop_size,
                )
        else:
            f_scores = []
            for v, (image, K, T) in enumerate(views):
                Rc = T[:3, :3] @ cand_R
                tc = cand_t @ T[:3, :3].T + T[:3, 3]
                box = _project_box(vertices, Rc[:1], tc[:1], K, image)
                K_crop, crop = compute_crop_intrinsics(K, box, crop_size, 1.35)
                buf = renderer.render_batch(mesh_asset, Rc, tc, K_crop, crop_size)
                with torch.autocast(vertices.device.type, dtype=torch.bfloat16, enabled=vertices.is_cuda):
                    cache = refiner.encode_image(_crop(image, crop, crop_size))
                    sc = refiner.score_renders(cache, buf["rgb"], **_render_geom_kwargs(refiner, buf)).float()
                vis = buf["mask"].flatten(1).any(1)
                f_scores.append(sc.masked_fill(~vis, torch.nan))
                if use_depth_score and v == 0:
                    f_depth = depth_refiner.score_poses_z_snapped_batch(
                        mesh_asset, Rc, tc, crop=crop, K_crop=K_crop, crop_size=crop_size,
                    )
            f_mean = rescore(torch.stack(f_scores), flip_views)

        f_rank = (
            f_mean + float(depth_logit_weight) * torch.log(f_depth.to(f_mean.device).clamp_min(0.05))
            if use_depth_score and f_depth is not None
            else f_mean
        )
        win = int(f_rank.argmax().item())
        if win > 0 and float(f_rank[win].item()) > float(f_rank[0].item()) + 0.25:
            # Polish the winning discrete flip with 2 fast B=1 MV-PnP iterations.
            polished = refine_object_multiview(
                refiner, renderer, mesh_asset, views_rgb, views_K, views_T_cw,
                [(cand_R[win].cpu().numpy(), cand_t[win].cpu().numpy())],
                num_iters=2, prune_ratio=0.0, crop_size=crop_size, pad_scale=1.35,
                sim_thresh=sim_thresh, ransac_thresh_px=ransac_thresh_px,
                ransac_thresh_crop_px=ransac_thresh_crop_px,
                check_180_flips=False, post_pnp_rescore=post_pnp_rescore,
                min_pnp_views=min_pnp_views, min_view_logit=min_view_logit,
                batch_views=batch_views,
                depth_refiner=depth_refiner,
                depth_logit_weight=depth_logit_weight,
                depth_snap_pnp=depth_snap_pnp,
            )
            win_score = max(float(f_mean[win].item()), polished.best_score)
            cands: list[dict] = []
            _append_diverse_candidate(cands, polished.best_R, polished.best_t, win_score, is_flip=False)
            id_sc = float(f_mean[0].item())
            if np.isfinite(id_sc) and id_sc >= win_score - 3.5:
                _append_diverse_candidate(cands, best_R.cpu().numpy(), best_t.cpu().numpy(), id_sc, is_flip=False)
            for j in f_mean.argsort(descending=True).tolist():
                if j in (0, win):
                    continue
                fj = float(f_mean[j].item())
                if np.isfinite(fj) and fj >= win_score - 3.5:
                    _append_diverse_candidate(
                        cands, cand_R[j].cpu().numpy(), cand_t[j].cpu().numpy(), fj, is_flip=True
                    )
            for idx_k in final_scores_all.argsort(descending=True).tolist():
                sk = float(final_scores_all[idx_k].item())
                if np.isfinite(sk) and sk >= win_score - 4.0:
                    _append_diverse_candidate(
                        cands, final_rots_all[idx_k].cpu().numpy(), final_trans_all[idx_k].cpu().numpy(),
                        sk, is_flip=False,
                    )
            return RefinedObjectResult(
                polished.best_R, polished.best_t, win_score,
                polished.masks_per_view, polished.history, cands,
            )
        if np.isfinite(float(f_mean[0].item())):
            best_score = float(f_mean[0].item())
        cands = []
        _append_diverse_candidate(cands, best_R.cpu().numpy(), best_t.cpu().numpy(), best_score, is_flip=False)
        for j in f_mean.argsort(descending=True).tolist():
            if j == 0:
                continue
            fj = float(f_mean[j].item())
            if np.isfinite(fj) and fj >= best_score - 3.5:
                _append_diverse_candidate(
                    cands, cand_R[j].cpu().numpy(), cand_t[j].cpu().numpy(), fj, is_flip=True
                )
        for idx_k in final_scores_all.argsort(descending=True).tolist():
            sk = float(final_scores_all[idx_k].item())
            if np.isfinite(sk) and sk >= best_score - 4.0:
                _append_diverse_candidate(
                    cands, final_rots_all[idx_k].cpu().numpy(), final_trans_all[idx_k].cpu().numpy(),
                    sk, is_flip=False,
                )
    else:
        cands = []
        _append_diverse_candidate(cands, best_R.cpu().numpy(), best_t.cpu().numpy(), best_score, is_flip=False)
        for idx_k in final_scores_all.argsort(descending=True).tolist():
            sk = float(final_scores_all[idx_k].item())
            if np.isfinite(sk) and sk >= best_score - 4.0:
                _append_diverse_candidate(
                    cands, final_rots_all[idx_k].cpu().numpy(), final_trans_all[idx_k].cpu().numpy(),
                    sk, is_flip=False,
                )

    probabilities = [F.interpolate(mask[best][None], (crop_size, crop_size), mode="bilinear",
                                   align_corners=False)[0, 0] for mask in masks]
    return RefinedObjectResult(best_R.cpu().numpy(), best_t.cpu().numpy(),
                               best_score, probabilities, history, cands)
