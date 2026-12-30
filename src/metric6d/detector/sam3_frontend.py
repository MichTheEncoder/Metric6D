"""Zero-shot SAM 3 + DINOv3 Dense-Patch CAD frontend for Metric6DPipeline."""

from __future__ import annotations

import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import nms

from metric6d.backbones import DINOv3Backbone
from metric6d.detector.templates import render_object_views
from metric6d.objgen import sample_so3_templates
from metric6d.objgen.object_generation import compute_ray_rotation_correction
from metric6d.refiner.rgbd import (
    compute_depth_normals,
    depth_init_translation,
    depth_scale_compatibility,
    estimate_mask_depth_stats,
    is_box_occluded_or_truncated,
)
from metric6d.renderer import BatchMeshRenderer
from metric6d.utils import get_paths
from metric6d.utils.warmup import warmup_forward

INDUSTRIAL_PROMPTS = ("object", "metal part", "industrial part", "mechanical component")
INDUSTRIAL_FAST_PROMPTS = ("metal part", "mechanical component")
TLESS_PROMPTS = ("object", "industrial part", "plastic part", "mechanical component")
EVERYDAY_PROMPTS = ("object", "box", "bottle", "can", "tool", "mug")
EVERYDAY_EXPANDED_PROMPTS = (
    "object", "toy", "figurine", "animal", "box", "bottle", "can",
    "cup", "mug", "bowl", "carton", "container", "tool", "plastic object",
)
UNIFIED_PROMPTS = (
    "object", "metal part", "industrial part", "mechanical component", "plastic part",
    "toy", "figurine", "animal", "box", "bottle", "can",
    "cup", "mug", "bowl", "carton", "container", "tool", "plastic object",
)

_PROMPT_PRESETS: dict[str, tuple[str, ...]] = {
    "unified": UNIFIED_PROMPTS,
    "default": UNIFIED_PROMPTS,
    "expanded": UNIFIED_PROMPTS,
    "fast": INDUSTRIAL_FAST_PROMPTS,
    "industrial": INDUSTRIAL_PROMPTS,
    "industrial_fast": INDUSTRIAL_FAST_PROMPTS,
    "tless": TLESS_PROMPTS,
    "everyday": EVERYDAY_PROMPTS,
    "everyday_expanded": EVERYDAY_EXPANDED_PROMPTS,
}


def resolve_sam3_prompts(prompt_mode: str | None = None) -> tuple[str, ...]:
    """Resolve SAM 3 text prompts strictly from mode name (never from dataset names)."""
    key = "unified" if prompt_mode is None else str(prompt_mode).lower()
    if key not in _PROMPT_PRESETS:
        raise ValueError(f"Unknown SAM 3 prompt mode: {prompt_mode!r}")
    return _PROMPT_PRESETS[key]


def is_dark_or_gray_image(rgb: np.ndarray) -> bool:
    """Detect monochrome or low-exposure camera images directly from pixel content."""
    if rgb.ndim == 2:
        return True
    if rgb.ndim == 3 and rgb.shape[-1] == 3:
        if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2]):
            return True
    scale = 255.0 if np.issubdtype(rgb.dtype, np.integer) else 1.0
    if float(rgb.mean()) / scale < 0.25:
        sample = rgb[::4, ::4] if rgb.shape[0] >= 16 and rgb.shape[1] >= 16 else rgb
        if float(np.percentile(sample, 90)) / scale < 0.50:
            return True
    return False


def is_sparse_bg_mask(mask: np.ndarray, xyxy: list[float] | tuple[float, ...], h: int, w: int) -> bool:
    """Conservatively reject sprawling Swiss-cheese background clutter (racks, boards, walls)."""
    x1, y1, x2, y2 = xyxy
    bw, bh = max(1.0, float(x2) - float(x1)), max(1.0, float(y2) - float(y1))
    box_frac = (bw * bh) / max(1.0, float(h * w))
    if box_frac > 0.60:
        return True
    mh, mw = mask.shape[:2]
    m_area = float(mask.sum())
    if m_area < 12.0:
        return True
    sx, sy = mw / max(1.0, float(w)), mh / max(1.0, float(h))
    fill = m_area / max(1.0, bw * sx * bh * sy)
    if box_frac > 0.15 and fill < 0.25:
        return True
    if box_frac > 0.10:
        sm_w, sm_h = min(256, mw), min(256, mh)
        sm = cv2.resize(mask.astype(np.uint8), (sm_w, sm_h), interpolation=cv2.INTER_NEAREST)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(sm, connectivity=8)
        big_ccs = int((stats[1:, cv2.CC_STAT_AREA] >= 6).sum()) if n_cc > 1 else 0
        if big_ccs >= 10 and fill < 0.35:
            return True
    return False


def deduplicate_proposals(
    props: list[dict],
    *,
    iou_thresh: float = 0.70,
    max_props: int = 120,
    nms_mode: str = "box",
) -> list[dict]:
    """Deduplicate SAM 3 proposals using box IoU or downsampled mask IoU NMS."""
    if not props:
        return []
    if nms_mode not in ("box", "mask"):
        raise ValueError(f"Unknown prop_nms_mode: {nms_mode}")
    if nms_mode == "box":
        keep = nms(
            torch.tensor([p["xyxy"] for p in props], dtype=torch.float32),
            torch.tensor([p["score"] for p in props], dtype=torch.float32),
            iou_thresh,
        ).tolist()[:max_props]
        return [props[i] for i in keep]

    order = np.argsort([-float(p["score"]) for p in props], kind="mergesort")
    eh, ew = 270, 360
    ms = np.stack(
        [cv2.resize(props[i]["mask"].astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST) > 0 for i in order],
        axis=0,
    )
    flat = ms.reshape(len(ms), -1).astype(np.float32)
    areas = flat.sum(axis=1)
    inter = flat @ flat.T
    miou = inter / np.maximum(areas[:, None] + areas[None, :] - inter, 1e-6)
    keep_idx: list[int] = []
    suppressed = np.zeros(len(order), dtype=bool)
    for ii in range(len(order)):
        if suppressed[ii]:
            continue
        keep_idx.append(int(order[ii]))
        suppressed[miou[ii] > iou_thresh] = True
        if len(keep_idx) >= max_props:
            break
    return [props[i] for i in keep_idx]


def resolve_sam3_weights(weights: str | Path | None = None) -> Path:
    """Resolve local SAM 3 HuggingFace directory without hardcoded personal paths."""
    if weights is not None:
        return Path(weights)
    env = os.getenv("METRIC6D_SAM3_DIR")
    if env:
        return Path(env)
    return get_paths()["pretrained_dir"] / "sam3"


def encode_spatial_and_global(
    cls_token: torch.Tensor,
    patch_tokens: torch.Tensor,
    grid_size: tuple[int, int],
    fg_mask_b1hw: torch.Tensor,
    spatial_grid: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build foreground-aware global and normalized SxS spatial patch descriptors.

    The inner product of two flattened spatial descriptors equals the geometric-mean
    foreground-normalized sum of cell-wise cosine similarities, simultaneously scoring
    3D part orientation, in-plane rotation, and silhouette overlap in a single matmul.
    """
    b, _, c = patch_tokens.shape
    gh, gw = grid_size
    patch_2d = patch_tokens.float().transpose(1, 2).reshape(b, c, gh, gw)
    fg_patch = F.adaptive_avg_pool2d(fg_mask_b1hw.float(), (gh, gw)) > 0.10  # (B, 1, gh, gw)
    fg_flat = fg_patch.flatten(2).transpose(1, 2)  # (B, gh*gw, 1)
    fg_count = fg_flat.sum(dim=1).clamp_min(1.0)
    fg_mean = (patch_tokens.float() * fg_flat).sum(dim=1) / fg_count
    # Fall back to global patch mean if a crop has zero detected foreground pixels.
    has_fg = fg_flat.sum(dim=1) > 0.5
    mean_patch = torch.where(has_fg, fg_mean, patch_tokens.float().mean(dim=1))
    global_feat = F.normalize(torch.cat([cls_token.float(), mean_patch], dim=-1), dim=-1)

    pooled = F.adaptive_avg_pool2d(patch_2d, (spatial_grid, spatial_grid))  # (B, C, S, S)
    fg_s = (F.adaptive_avg_pool2d(fg_mask_b1hw.float(), (spatial_grid, spatial_grid)) > 0.12).float()
    # Normalize each foreground spatial cell independently, zero background cells,
    # then L2-normalize across the S*S*C vector (divides by sqrt(|F|)).
    cells = F.normalize(pooled, dim=1, eps=1e-6) * fg_s
    spatial_flat = F.normalize(cells.flatten(1), dim=-1, eps=1e-6)
    return global_feat, spatial_flat


@torch.no_grad()
def encode_normal_grid_batch(
    normals_b3hw: torch.Tensor,
    mask_b1hw: torch.Tensor,
    spatial_grid: int = 7,
) -> torch.Tensor:
    """Pool tight-bbox-cropped (1.15x square) camera-space surface normals onto an L2-normalized SxS grid.

    Matches the exact 1.15x square framing used by _build_dino_crops so observed depth normals
    and rendered CAD template normals compare cleanly via a single cosine inner product.
    """
    b, _, h, w = normals_b3hw.shape
    m = mask_b1hw[:, 0] > 0.5
    ys_any = m.any(dim=2)
    xs_any = m.any(dim=1)
    idx_y = torch.arange(h, device=m.device, dtype=torch.float32)
    idx_x = torch.arange(w, device=m.device, dtype=torch.float32)
    y1 = torch.where(ys_any, idx_y[None], torch.full_like(idx_y[None], float(h))).amin(dim=1)
    y2 = torch.where(ys_any, idx_y[None], torch.full_like(idx_y[None], -1.0)).amax(dim=1) + 1.0
    x1 = torch.where(xs_any, idx_x[None], torch.full_like(idx_x[None], float(w))).amin(dim=1)
    x2 = torch.where(xs_any, idx_x[None], torch.full_like(idx_x[None], -1.0)).amax(dim=1) + 1.0
    valid = (x2 > x1) & (y2 > y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = torch.maximum(x2 - x1, y2 - y1).clamp_min(4.0) * 1.15
    theta = torch.zeros((b, 2, 3), device=m.device, dtype=torch.float32)
    theta[:, 0, 0] = side / float(w)
    theta[:, 1, 1] = side / float(h)
    theta[:, 0, 2] = 2.0 * cx / float(w) - 1.0
    theta[:, 1, 2] = 2.0 * cy / float(h) - 1.0
    samp_sz = int(spatial_grid) * 4
    grid = F.affine_grid(theta, (b, 3, samp_sz, samp_sz), align_corners=False)
    masked_n = normals_b3hw.float() * m[:, None].float()
    sampled = F.grid_sample(masked_n, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    pooled = F.avg_pool2d(sampled, kernel_size=4, stride=4).flatten(1)
    out = F.normalize(pooled, dim=-1, eps=1e-6)
    out[~valid] = 0.0
    return out


@torch.no_grad()
def extract_obs_normal_grids(
    depth_mm: np.ndarray,
    K: np.ndarray,
    props: list[dict],
    device: torch.device,
    *,
    spatial_grid: int = 7,
) -> torch.Tensor:
    """Extract canonicalized 7x7 camera-space depth normal descriptors for each 2D proposal."""
    n_p = len(props)
    dim = 3 * int(spatial_grid) * int(spatial_grid)
    out = torch.zeros((n_p, dim), device=device, dtype=torch.float32)
    if n_p == 0:
        return out
    depth_t = torch.as_tensor(np.asarray(depth_mm, dtype=np.float32), device=device)
    K_t = torch.as_tensor(np.asarray(K, dtype=np.float32).reshape(3, 3), device=device)
    _, n_obs, valid_d, valid_n = compute_depth_normals(depth_t, K_t)
    h, w = depth_t.shape[:2]
    K_np = np.asarray(K, dtype=np.float64).reshape(3, 3)

    for i, p in enumerate(props):
        x1, y1, x2, y2 = [float(v) for v in p["xyxy"]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 2.0 or bh < 2.0:
            continue
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(bw, bh) * 1.15
        cx1, cy1 = int(round(cx - 0.5 * side)), int(round(cy - 0.5 * side))
        cx2, cy2 = int(round(cx + 0.5 * side)), int(round(cy + 0.5 * side))
        ix1, iy1, ix2, iy2 = max(0, cx1), max(0, cy1), min(w, cx2), min(h, cy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue

        mask = p["mask"]
        mh, mw = mask.shape[:2]
        if (mh, mw) == (h, w):
            sub_m = torch.from_numpy((mask[iy1:iy2, ix1:ix2] > 0)).to(device)
        else:
            sx, sy = mw / float(w), mh / float(h)
            mx1 = max(0, int(np.floor(ix1 * sx)))
            my1 = max(0, int(np.floor(iy1 * sy)))
            mx2 = min(mw, max(mx1 + 1, int(np.ceil(ix2 * sx))))
            my2 = min(mh, max(my1 + 1, int(np.ceil(iy2 * sy))))
            sub_u8 = (mask[my1:my2, mx1:mx2] > 0).astype(np.uint8)
            sub_m = torch.from_numpy(
                cv2.resize(sub_u8, (ix2 - ix1, iy2 - iy1), interpolation=cv2.INTER_NEAREST) > 0
            ).to(device)

        m_fg = sub_m & valid_n[iy1:iy2, ix1:ix2] & valid_d[iy1:iy2, ix1:ix2]
        if int(m_fg.sum().item()) < 24:
            continue
        # Reject background table/wall bleed normals inside the SAM 3 mask via IQR depth trimming
        sub_d = depth_t[iy1:iy2, ix1:ix2]
        zs = sub_d[m_fg]
        q25, q50, q75 = torch.quantile(zs, torch.tensor([0.25, 0.50, 0.75], device=device))
        tol = torch.clamp(2.0 * (q75 - q25) + 25.0, min=50.0)
        m_trim = m_fg & ((sub_d - q50).abs() <= tol)
        if int(m_trim.sum().item()) >= 24:
            m_fg = m_trim

        # Rotate camera-frame normals back into canonical +Z template camera (inverse of ray correction)
        R_ray = compute_ray_rotation_correction(cx, cy, K_np).astype(np.float32)
        R_inv = torch.from_numpy(R_ray.T).to(device)
        n_rot = torch.einsum("ij,jhw->ihw", R_inv, n_obs[:, iy1:iy2, ix1:ix2]) * m_fg[None].float()
        pl, pt = max(0, -cx1), max(0, -cy1)
        pr, pb = max(0, cx2 - w), max(0, cy2 - h)
        if pl or pt or pr or pb:
            n_rot = F.pad(n_rot, (pl, pr, pt, pb))
        pooled = F.adaptive_avg_pool2d(n_rot[None], (spatial_grid, spatial_grid)).flatten(1)
        out[i] = F.normalize(pooled, dim=-1, eps=1e-6)[0]
    return out


def nms_3d_cross_object(predictions: list[dict], models: dict, ratio: float = 0.25,
                        *, same_class: str = "diameter") -> list[dict]:
    """Keep the cross-class rule fixed. Optionally use the leader's CAD axes within a class.

    'oriented' compares transformed AABB centers in the higher scoring pose's
    frame. The longest exclusion radius is unchanged. The other two radii
    shrink in proportion to their respective CAD extents.
    """
    if same_class not in ("diameter", "oriented", "off"):
        raise ValueError(f"Unknown same-class NMS mode: {same_class}")
    ordered = sorted(predictions, key=lambda p: -float(p["score"]))
    kept: list[dict] = []
    for cand in ordered:
        t_c = np.asarray(cand["t"], dtype=np.float64)
        d_c = float(models[cand["obj_id"]]["diameter"])
        conflict = False
        for prev in kept:
            if prev["obj_id"] == cand["obj_id"] and same_class != "diameter":
                if same_class == "off":
                    continue
                model = models[cand["obj_id"]]
                size = np.array([model[f"size_{a}"] for a in "xyz"], float)
                if not np.all(size > 0):
                    raise ValueError("Oriented NMS needs positive CAD extents")
                center = np.array([model[f"min_{a}"] for a in "xyz"]) + size / 2
                rotation = np.asarray(prev["R"]).reshape(3, 3)
                delta = (t_c.reshape(3) - np.asarray(prev["t"]).reshape(3)
                         + (np.asarray(cand["R"]).reshape(3, 3) - rotation) @ center)
                dist = np.linalg.norm((rotation.T @ delta) * (size.max() / size))
                if dist < ratio * d_c:
                    conflict = True
                    break
                continue
            dist = float(np.linalg.norm(t_c - np.asarray(prev["t"], dtype=np.float64)))
            d_min = min(d_c, float(models[prev["obj_id"]]["diameter"]))
            if dist < ratio * d_min:
                conflict = True
                break
        if not conflict:
            kept.append(cand)
    return kept


class DINOv3SpatialCADMatcher:
    """Frozen DINOv3 global + dense SxS spatial patch CAD matcher and coarse SO(3) scorer."""

    def __init__(
        self,
        device: torch.device,
        backbone: str = "dinov3-vitb16-pretrain-lvd1689m",
        *,
        num_templates: int = 600,
        spatial_grid: int = 7,
        cls_spatial_weight: float = 0.20,
        rot_spatial_weight: float = 0.55,
        rot_temp: float = 0.035,
        dtype: torch.dtype | None = None,
        compile_model: bool = False,
    ):
        self.device = device
        self.num_templates = int(num_templates)
        self.spatial_grid = int(spatial_grid)
        self.cls_spatial_weight = float(cls_spatial_weight)
        self.rot_spatial_weight = float(rot_spatial_weight)
        self.rot_temp = float(rot_temp)
        self.templates = sample_so3_templates(self.num_templates)
        dino_model = DINOv3Backbone(backbone)
        self.dino = (
            dino_model.to(device=device, dtype=dtype).eval()
            if (dtype is not None and device.type == "cuda")
            else dino_model.to(device).eval()
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            crops = torch.zeros((4, 3, 224, 224), device=device)
            self._encode, _ = warmup_forward(self.dino.forward, crops, return_multi_scale=False,
                                             compile_model=compile_model, max_batch=64)

    @torch.inference_mode()
    def encode_batch(
        self,
        rgb_bchw: torch.Tensor,
        fg_mask_b1hw: torch.Tensor | None = None,
        batch_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_list, s_list = [], []
        for i in range(0, len(rgb_bchw), batch_size):
            chunk = rgb_bchw[i:i + batch_size].to(self.device, dtype=torch.float32)
            if fg_mask_b1hw is None:
                fg = (chunk.amax(dim=1, keepdim=True) > 1e-3).float()
            else:
                fg = fg_mask_b1hw[i:i + batch_size].to(self.device, dtype=torch.float32)
            x = (chunk - self.mean) / self.std
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                feats = self._encode(x, return_multi_scale=False)
            g, s = encode_spatial_and_global(
                feats["cls_token"], feats["patch_tokens"], feats["grid_size"], fg, self.spatial_grid
            )
            g_list.append(g)
            s_list.append(s.to(torch.bfloat16 if self.device.type == "cuda" else torch.float32))
        return torch.cat(g_list, dim=0), torch.cat(s_list, dim=0)

    @torch.inference_mode()
    def build_cad_bank(self, renderer: BatchMeshRenderer, meshes: dict, *, include_normals: bool = False) -> dict:
        rot_t = torch.from_numpy(self.templates).to(self.device, dtype=torch.float32)
        obj_ids = sorted(meshes)
        g_bank, s_bank, n_bank = [], [], []
        for oid in obj_ids:
            if include_normals:
                renders, normals, masks = render_object_views(
                    renderer, meshes[oid], rot_t, view_size=224, batch_size=32, return_normals=True
                )
                n_feat = encode_normal_grid_batch(normals, masks, spatial_grid=self.spatial_grid)
                n_bank.append(n_feat)
            else:
                renders = render_object_views(renderer, meshes[oid], rot_t, view_size=224, batch_size=32)
            g, s = self.encode_batch(renders)
            g_bank.append(g)
            s_bank.append(s)
        bank = dict(
            obj_ids=obj_ids,
            global_feats=torch.stack(g_bank, dim=0),   # (O, T, Dg) float32
            spatial_feats=torch.stack(s_bank, dim=0),  # (O, T, Ds) bf16
        )
        if include_normals:
            bank["normal_feats"] = torch.stack(n_bank, dim=0)  # (O, T, 3*S*S) float32
        return bank

    @torch.inference_mode()
    def match_crops(
        self,
        crops_bchw: torch.Tensor,
        masks_b1hw: torch.Tensor,
        prop_scores: list[float],
        prop_xyxy: list[list[float]],
        bank: dict,
        *,
        multi_view: bool = False,
        top2_tie_ratio: float | None = None,
        max_cads_per_prop: int = 2,
        min_sim: float = 0.22,
        nms_iou: float = 0.60,
        top_obj_shortlist: int = 4,
        prop_scale_weights: np.ndarray | None = None,
        prop_front_centroids: list[np.ndarray | None] | None = None,
        prop_occluded: list[bool] | None = None,
        prop_spans: list[float | None] | None = None,
        prop_normal_feats: torch.Tensor | None = None,
        normal_rot_weight: float = 0.0,
        depth_fast_prune: bool = False,
        K: np.ndarray | None = None,
        depth_init_guarded: bool = False,
        obj_meta: dict[int, dict] | None = None,
        prop_masks: list[np.ndarray] | None = None,
    ) -> dict[int, dict]:
        if len(crops_bchw) == 0:
            return {}
        obj_ids: list[int] = bank["obj_ids"]
        g_bank: torch.Tensor = bank["global_feats"]   # (O, T, Dg)
        s_bank: torch.Tensor = bank["spatial_feats"]  # (O, T, Ds)
        n_obj, n_tpl = g_bank.shape[:2]

        q_g, q_s = self.encode_batch(crops_bchw, masks_b1hw)  # (P, Dg), (P, Ds)
        # Fast global screening across all objects and templates
        g_sims = torch.einsum("pd,otd->pot", q_g, g_bank)  # (P, O, T)
        g_top5 = g_sims.topk(k=min(5, n_tpl), dim=-1).values.mean(dim=-1)  # (P, O)
        if prop_scale_weights is not None:
            scale_w_t = torch.as_tensor(prop_scale_weights, device=self.device, dtype=torch.float32)
            g_top5_rank = torch.where(g_top5 > 0, g_top5 * scale_w_t, g_top5)
        else:
            g_top5_rank = g_top5

        k_short = min(top_obj_shortlist, n_obj)
        short_objs = g_top5_rank.topk(k=k_short, dim=-1).indices  # (P, K_o)

        # Compute exact 7x7 dense-patch spatial similarity across ALL T templates for shortlisted objects
        n_prop = len(crops_bchw)
        blended_scores = torch.full((n_prop, n_obj), -1.0, device=self.device, dtype=torch.float32)
        blended_sims_short: list[dict[int, torch.Tensor]] = [{} for _ in range(n_prop)]

        # Group by shortlisted object to run large coalesced bf16 GEMMs
        n_bank: torch.Tensor | None = bank.get("normal_feats")
        use_norm_rot = (
            prop_normal_feats is not None
            and n_bank is not None
            and float(normal_rot_weight) > 0.0
        )
        w_nrot = float(np.clip(normal_rot_weight, 0.0, 1.0)) if use_norm_rot else 0.0
        has_norm_all = (
            prop_normal_feats.abs().sum(dim=-1) > 1e-4
            if use_norm_rot
            else None
        )
        for oi in range(n_obj):
            p_idx = (short_objs == oi).any(dim=-1).nonzero(as_tuple=False).flatten()
            if len(p_idx) == 0:
                continue
            # (P_o, Ds) @ (Ds, T) -> (P_o, T)
            s_sim = (q_s[p_idx] @ s_bank[oi].T).float()
            g_sim = g_sims[p_idx, oi]
            # Occlusion-tolerant blend for CAD identity classification; sharper spatial
            # blend for SO(3) coarse orientation distribution.
            cls_comb = (1.0 - self.cls_spatial_weight) * g_sim + self.cls_spatial_weight * s_sim
            rot_comb = (1.0 - self.rot_spatial_weight) * g_sim + self.rot_spatial_weight * s_sim
            if use_norm_rot and has_norm_all is not None and n_bank is not None:
                n_sim = (prop_normal_feats[p_idx] @ n_bank[oi].T).float()
                has_n = has_norm_all[p_idx]
                rot_comb = torch.where(has_n[:, None], (1.0 - w_nrot) * rot_comb + w_nrot * n_sim, rot_comb)
            obj_sc = cls_comb.topk(k=min(5, n_tpl), dim=-1).values.mean(dim=-1)
            blended_scores[p_idx, oi] = obj_sc
            for row_i, pi in enumerate(p_idx.tolist()):
                blended_sims_short[pi][oi] = rot_comb[row_i]

        raw_scores_np = blended_scores.cpu().numpy()
        if prop_scale_weights is not None:
            scores_np = np.where(raw_scores_np > 0, raw_scores_np * prop_scale_weights, raw_scores_np)
        else:
            scores_np = raw_scores_np
        best_o = scores_np.argmax(axis=1)
        best_s = scores_np[np.arange(n_prop), best_o]
        raw_best_s = raw_scores_np[np.arange(n_prop), best_o]
        comb_rank = np.maximum(0.0, best_s) * np.power(np.asarray(prop_scores, dtype=np.float32), 0.25)

        keep = nms(
            torch.tensor(prop_xyxy, dtype=torch.float32),
            torch.tensor(comb_rank, dtype=torch.float32),
            nms_iou,
        ).tolist()

        tie_ratio = (0.94 if multi_view else 0.0) if top2_tie_ratio is None else float(top2_tie_ratio)
        max_cads = max(1, int(max_cads_per_prop))
        per_obj: dict[int, list[tuple[list[float], float, np.ndarray, np.ndarray | None, np.ndarray | None, int]]] = defaultdict(list)
        for i in keep:
            if raw_best_s[i] < min_sim:
                continue
            order = np.argsort(-scores_np[i])
            cands = [int(order[0])]
            allow_secondary = (not depth_fast_prune) or (float(raw_best_s[i]) >= 0.28)
            if tie_ratio > 0.0 and max_cads > 1 and allow_secondary:
                for r_idx in range(1, min(max_cads, len(order))):
                    oi_r = int(order[r_idx])
                    if scores_np[i, oi_r] >= tie_ratio * scores_np[i, order[0]] and oi_r in blended_sims_short[i]:
                        cands.append(oi_r)
            for rank_k, oi in enumerate(cands):
                sim_vec = blended_sims_short[i].get(oi)
                if sim_vec is None:
                    continue
                oid = obj_ids[oi]
                raw_oi = float(raw_scores_np[i, oi])
                # Occlusion-aware per-CAD 3D physical span pre-filter (protected by high DINOv3 sim >= 0.48
                # so true small objects with noisy background bleed are never pruned).
                if depth_fast_prune and prop_spans is not None and obj_meta is not None and oid in obj_meta and raw_oi < 0.48:
                    span_i = prop_spans[i]
                    diam_i = float(obj_meta[oid]["diameter"])
                    if span_i is not None and span_i > 1.0 and diam_i > 1.0:
                        sr = float(span_i) / diam_i
                        if sr > 2.10:
                            continue
                        if prop_occluded is not None and (not prop_occluded[i]) and sr < 0.22:
                            continue
                rot_prob = torch.softmax(sim_vec / self.rot_temp, dim=-1).cpu().numpy()
                sc = float(max(0.0, scores_np[i, oi]) * (prop_scores[i] ** 0.25))
                if rank_k >= 1:
                    sc *= 0.95 ** rank_k
                init_t = None
                if prop_front_centroids is not None:
                    c3 = prop_front_centroids[i]
                    if c3 is not None and obj_meta is not None and oid in obj_meta:
                        meta = obj_meta[oid]
                        extents = None
                        if all(k in meta for k in ("size_x", "size_y", "size_z")):
                            extents = (float(meta["size_x"]), float(meta["size_y"]), float(meta["size_z"]))
                        init_t = depth_init_translation(c3, float(meta["diameter"]), extents)
                        # In guarded mode, only allow snapping oversized z_box (>1.45*z_dep) down to
                        # observed depth when the 2D proposal is physically occluded or image-truncated;
                        # unoccluded smaller boxes matched to larger CADs must not hallucinate on-plane.
                        if (
                            depth_init_guarded
                            and prop_occluded is not None
                            and K is not None
                            and not prop_occluded[i]
                            and float(init_t[2]) > 20.0
                        ):
                            bx = prop_xyxy[i]
                            diag = float(np.hypot(bx[2] - bx[0], bx[3] - bx[1]))
                            if diag > 1e-3:
                                focal = float(np.sqrt(float(K[0, 0]) * float(K[1, 1])))
                                z_box = focal * float(meta["diameter"]) / diag
                                if z_box > 1.45 * float(init_t[2]):
                                    init_t = np.zeros(3, dtype=np.float32)
                    else:
                        init_t = np.zeros(3, dtype=np.float32)
                pm = prop_masks[i] if prop_masks is not None else None
                k_cap = 0 if (not depth_fast_prune or (rank_k <= 1 and raw_oi >= 0.28)) else 6
                per_obj[oid].append((prop_xyxy[i], sc, rot_prob, init_t, pm, k_cap))

        out: dict[int, dict] = {}
        for oid, rows in per_obj.items():
            entry = dict(
                bboxes_xyxy=np.asarray([r[0] for r in rows], dtype=np.float32),
                scores=np.asarray([r[1] for r in rows], dtype=np.float32),
                rot_dists=np.stack([r[2] for r in rows], axis=0).astype(np.float32),
            )
            if prop_front_centroids is not None:
                entry["init_ts"] = np.stack([r[3] for r in rows], axis=0).astype(np.float32)
            if prop_masks is not None:
                entry["prop_masks"] = [r[4] for r in rows]
            if depth_fast_prune:
                entry["k_caps"] = np.asarray([r[5] for r in rows], dtype=np.int32)
            out[oid] = entry
        return out


class SAM3DINOv3Frontend:
    """Zero-shot SAM 3 instance proposer paired with DINOv3SpatialCADMatcher."""

    def __init__(
        self,
        device: torch.device,
        *,
        sam3_weights: str | Path | None = None,
        dino_backbone: str = "dinov3-vitb16-pretrain-lvd1689m",
        num_templates: int = 600,
        spatial_grid: int = 7,
        cls_spatial_weight: float = 0.20,
        rot_spatial_weight: float = 0.55,
        rot_temp: float = 0.035,
        prop_thresh: float = 0.14,
        prop_nms_iou: float = 0.70,
        prop_nms_mode: str = "box",
        max_props: int = 120,
        top2_tie_ratio: float | None = None,
        max_cads_per_prop: int = 2,
        sparse_bg_filter: bool = False,
        exemplar_mode: str = "off",
        exemplar_max_classes: int = 6,
        exemplar_min_score: float = 0.28,
        roi_zoom: bool = False,
        dtype: torch.dtype | None = None,
        compile_models: bool = False,
    ):
        from transformers import Sam3Model, Sam3Processor

        if prop_nms_mode not in ("box", "mask"):
            raise ValueError(f"Unknown prop_nms_mode: {prop_nms_mode}")
        if exemplar_mode not in ("off", "only", "union"):
            raise ValueError(f"Unknown exemplar_mode: {exemplar_mode}")

        self.device = device
        self.prop_thresh = float(prop_thresh)
        self.prop_nms_iou = float(prop_nms_iou)
        self.prop_nms_mode = prop_nms_mode
        self.max_props = int(max_props)
        self.top2_tie_ratio = top2_tie_ratio
        self.max_cads_per_prop = max(1, int(max_cads_per_prop))
        self.sparse_bg_filter = bool(sparse_bg_filter)
        self.exemplar_mode = exemplar_mode
        self.exemplar_max_classes = int(exemplar_max_classes)
        self.exemplar_min_score = float(exemplar_min_score)
        self.roi_zoom = bool(roi_zoom)

        w_path = resolve_sam3_weights(sam3_weights)
        if not w_path.is_dir():
            raise FileNotFoundError(
                f"SAM 3 weights directory not found at {w_path}. "
                "Set METRIC6D_SAM3_DIR or pass --sam3-weights."
            )
        self.proc = Sam3Processor.from_pretrained(str(w_path), local_files_only=True)
        sam3_kwargs: dict = {"local_files_only": True}
        if dtype is not None and device.type == "cuda":
            sam3_kwargs["dtype"] = dtype
        self.sam3 = Sam3Model.from_pretrained(str(w_path), **sam3_kwargs).to(device).eval()
        self.matcher = DINOv3SpatialCADMatcher(
            device,
            backbone=dino_backbone,
            num_templates=num_templates,
            spatial_grid=spatial_grid,
            cls_spatial_weight=cls_spatial_weight,
            rot_spatial_weight=rot_spatial_weight,
            rot_temp=rot_temp,
            dtype=dtype,
            compile_model=compile_models,
        )
        self.templates = self.matcher.templates
        self._prop_cache: dict[str, tuple[list[dict], float]] = {}
        self._det_cache: dict[tuple[str, bool, bool], tuple[dict[int, dict], float]] = {}

        dummy = Image.new("RGB", (640, 480), (100, 100, 100))
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pixels = self.proc(images=dummy, return_tensors="pt")["pixel_values"].to(device)
            self._vision, vis = warmup_forward(self.sam3.get_vision_features, pixels, compile_model=compile_models)
            ti = self.proc(text=["object"], return_tensors="pt").to(device)
            self._text, _ = warmup_forward(self.sam3.forward, vision_embeds=vis, input_ids=ti["input_ids"],
                                           attention_mask=ti["attention_mask"], compile_model=compile_models)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def clear_prop_cache(self):
        self._prop_cache.clear()
        self._det_cache.clear()

    def build_cad_bank(self, renderer: BatchMeshRenderer, meshes: dict, *, include_normals: bool = False) -> dict:
        return self.matcher.build_cad_bank(renderer, meshes, include_normals=include_normals)

    def _run_text_prompts(
        self,
        vis,
        prompts: tuple[str, ...] | list[str],
        h: int,
        w: int,
        mh: int,
        mw: int,
        *,
        prop_thresh: float | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Decode text prompts on precomputed SAM 3 vision embeddings."""
        thresh = self.prop_thresh if prop_thresh is None else float(prop_thresh)
        sx, sy = w / mw, h / mh
        raw_props: list[dict] = []
        bg_props: list[dict] = []
        for prompt in prompts:
            ti = self.proc(text=[prompt], return_tensors="pt").to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                out = self._text(vision_embeds=vis, input_ids=ti["input_ids"], attention_mask=ti["attention_mask"])
            res = self.proc.post_process_instance_segmentation(
                out, threshold=thresh, mask_threshold=0.5, target_sizes=[(mh, mw)]
            )[0]
            boxes_np = res["boxes"].float().cpu().numpy()
            scores_np = res["scores"].float().cpu().numpy()
            masks_np = (res["masks"] > 0.5).cpu().numpy()
            for box, sc, mask in zip(boxes_np, scores_np, masks_np):
                x1, y1, x2, y2 = float(box[0] * sx), float(box[1] * sy), float(box[2] * sx), float(box[3] * sy)
                if (x2 - x1) < 8 or (y2 - y1) < 8:
                    continue
                if (x2 - x1) * (y2 - y1) > 0.70 * h * w:
                    continue
                item = dict(xyxy=[x1, y1, x2, y2], score=float(sc), mask=mask)
                if self.sparse_bg_filter and is_sparse_bg_mask(mask, item["xyxy"], h, w):
                    bg_props.append(item)
                else:
                    raw_props.append(item)
        return raw_props, bg_props

    def _run_exemplar_boxes(
        self,
        vis,
        pil: Image.Image,
        pos_boxes: list[list[float]],
        neg_boxes: list[list[float]],
        h: int,
        w: int,
        mh: int,
        mw: int,
        *,
        prop_thresh: float | None = None,
    ) -> list[dict]:
        """Run SAM 3 visual exemplar prompting reusing precomputed vision embeddings."""
        if not pos_boxes:
            return []
        thresh = self.prop_thresh if prop_thresh is None else float(prop_thresh)
        sx, sy = w / mw, h / mh
        all_b = pos_boxes + neg_boxes
        all_l = [1] * len(pos_boxes) + [0] * len(neg_boxes)
        inp = self.proc(images=pil, input_boxes=[all_b], input_boxes_labels=[all_l], return_tensors="pt")
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.sam3(
                vision_embeds=vis,
                input_ids=inp["input_ids"].to(self.device),
                attention_mask=inp["attention_mask"].to(self.device),
                input_boxes=inp["input_boxes"].to(self.device),
                input_boxes_labels=inp["input_boxes_labels"].to(self.device),
            )
        res = self.proc.post_process_instance_segmentation(
            out, threshold=thresh, mask_threshold=0.5, target_sizes=[(mh, mw)]
        )[0]
        props: list[dict] = []
        for box, sc, mask in zip(
            res["boxes"].float().cpu().numpy(),
            res["scores"].float().cpu().numpy(),
            (res["masks"] > 0.5).cpu().numpy(),
        ):
            x1, y1, x2, y2 = float(box[0] * sx), float(box[1] * sy), float(box[2] * sx), float(box[3] * sy)
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue
            if (x2 - x1) * (y2 - y1) > 0.70 * h * w:
                continue
            item = dict(xyxy=[x1, y1, x2, y2], score=float(sc), mask=mask)
            if self.sparse_bg_filter and is_sparse_bg_mask(mask, item["xyxy"], h, w):
                continue
            props.append(item)
        return props

    def _run_roi_zoom(
        self,
        rgb: np.ndarray,
        prompts: tuple[str, ...] | list[str],
        scored_boxes: list[list[float]],
        exemplar_groups: list[list[list[float]]],
        h: int,
        w: int,
        mh: int,
        mw: int,
    ) -> list[dict]:
        """Zoom into the high-confidence foreground cluster for higher spatial resolution and query density."""
        if len(scored_boxes) < 2:
            return []
        b_arr = np.asarray(scored_boxes[:min(35, len(scored_boxes))], dtype=np.float32)
        rx1 = max(0, int(np.floor(b_arr[:, 0].min() - 0.04 * w)))
        ry1 = max(0, int(np.floor(b_arr[:, 1].min() - 0.04 * h)))
        rx2 = min(w, int(np.ceil(b_arr[:, 2].max() + 0.04 * w)))
        ry2 = min(h, int(np.ceil(b_arr[:, 3].max() + 0.04 * h)))
        if (rx2 - rx1) < 32 or (ry2 - ry1) < 32:
            return []
        if (rx2 - rx1) * (ry2 - ry1) >= 0.85 * h * w:
            return []

        sub = rgb[ry1:ry2, rx1:rx2]
        rh, rw = sub.shape[:2]
        msx, msy = mw / w, mh / h
        mx1, my1 = int(round(rx1 * msx)), int(round(ry1 * msy))
        mx2 = min(mw, max(mx1 + 1, int(round(rx2 * msx))))
        my2 = min(mh, max(my1 + 1, int(round(ry2 * msy))))
        tmh, tmw = my2 - my1, mx2 - mx1
        sub_pil = Image.fromarray(sub)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            vis_r = self._vision(
                self.proc(images=sub_pil, return_tensors="pt")["pixel_values"].to(self.device)
            )

        roi_prompts = list(prompts)[:2] if len(prompts) > 2 else list(prompts)
        local_props, _ = self._run_text_prompts(vis_r, roi_prompts, rh, rw, tmh, tmw)
        # Also run one fast exemplar pass inside ROI reusing vis_r
        if exemplar_groups:
            pos_roi = [
                [max(0.0, b[0] - rx1), max(0.0, b[1] - ry1), min(float(rw), b[2] - rx1), min(float(rh), b[3] - ry1)]
                for b in exemplar_groups[0]
                if b[2] > rx1 + 10 and b[0] < rx2 - 10 and b[3] > ry1 + 10 and b[1] < ry2 - 10
            ]
            if pos_roi:
                local_props.extend(self._run_exemplar_boxes(vis_r, sub_pil, pos_roi, [], rh, rw, tmh, tmw))

        mapped: list[dict] = []
        for p in local_props:
            bx = [p["xyxy"][0] + rx1, p["xyxy"][1] + ry1, p["xyxy"][2] + rx1, p["xyxy"][3] + ry1]
            full_m = np.zeros((mh, mw), dtype=bool)
            full_m[my1:my2, mx1:mx2] = p["mask"]
            if self.sparse_bg_filter and is_sparse_bg_mask(full_m, bx, h, w):
                continue
            mapped.append(dict(xyxy=bx, score=p["score"], mask=full_m))
        return mapped

    def _select_exemplars(
        self, dets: dict[int, dict], bg_props: list[dict]
    ) -> tuple[list[list[list[float]]], list[list[float]], list[list[float]]]:
        """Pick high-confidence positive exemplar boxes, shared negative BG boxes, and foreground ROI boxes."""
        all_scored: list[tuple[float, list[float], int]] = []
        per_class: list[tuple[float, list[list[float]]]] = []
        for oid, d in dets.items():
            boxes = d["bboxes_xyxy"]
            scores = d["scores"]
            if len(scores) == 0:
                continue
            order = np.argsort(-scores)
            cls_boxes = [boxes[i].tolist() for i in order if float(scores[i]) >= self.exemplar_min_score]
            for i in order:
                if float(scores[i]) >= self.exemplar_min_score:
                    all_scored.append((float(scores[i]), boxes[i].tolist(), int(oid)))
            if cls_boxes:
                per_class.append((float(scores[order[0]]), cls_boxes))

        bg_sorted = sorted(bg_props, key=lambda p: -p["score"])
        neg_boxes = [p["xyxy"] for p in bg_sorted[:2]]
        if not all_scored:
            return [], neg_boxes, []

        all_scored.sort(key=lambda x: -x[0])
        top1_sc = all_scored[0][0]

        # Foreground ROI boxes: relative gate keeps tight focus on true CAD cluster and ignores BG rack FPs
        roi_gate = max(self.exemplar_min_score, 0.72 * top1_sc)
        roi_boxes = [b for sc, b, _ in all_scored if sc >= roi_gate][:35]
        if len(roi_boxes) < 2:
            roi_boxes = [b for _, b, _ in all_scored[:min(10, len(all_scored))]]

        # Positive exemplars: always start with the global top-3 cleanest detections (1 fast call);
        # add extra per-class exemplar groups ONLY for genuinely confident additional CAD classes
        # (>= max(0.45, 0.88 * top1_sc)) so background FPs never spawn spurious exemplar passes.
        per_class.sort(key=lambda x: -x[0])
        cls_gate = max(0.45, 0.88 * top1_sc)
        strong_classes = [(sc, bxs) for sc, bxs in per_class if sc >= cls_gate][: min(3, self.exemplar_max_classes)]
        if len(strong_classes) <= 1:
            pos_groups = [[b for _, b, _ in all_scored[:3]]]
        else:
            pos_groups = [bxs[:2] for _, bxs in strong_classes]

        return pos_groups, neg_boxes, roi_boxes

    @staticmethod
    def _build_dino_crops(
        rgb: np.ndarray, props: list[dict], *, dark_lift: bool
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float], list[list[float]], list[dict]]:
        h, w = rgb.shape[:2]
        crops, masks, scores, xyxy, kept_props = [], [], [], [], []
        for p in props:
            x1, y1, x2, y2 = p["xyxy"]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            side = max(bw, bh) * 1.15
            cx1, cy1 = int(round(cx - 0.5 * side)), int(round(cy - 0.5 * side))
            cx2, cy2 = int(round(cx + 0.5 * side)), int(round(cy + 0.5 * side))
            pl, pt = max(0, -cx1), max(0, -cy1)
            pr, pb = max(0, cx2 - w), max(0, cy2 - h)
            ix1, iy1, ix2, iy2 = max(0, cx1), max(0, cy1), min(w, cx2), min(h, cy2)
            patch = rgb[iy1:iy2, ix1:ix2].astype(np.float32) / 255.0
            if patch.size == 0:
                continue
            mh, mw = p["mask"].shape[:2]
            if (mh, mw) == (h, w):
                m_patch = p["mask"][iy1:iy2, ix1:ix2].astype(np.float32)
                mpl, mpt, mpr, mpb = pl, pt, pr, pb
            else:
                msx, msy = mw / w, mh / h
                mcx1, mcy1 = int(round(cx1 * msx)), int(round(cy1 * msy))
                mcx2, mcy2 = int(round(cx2 * msx)), int(round(cy2 * msy))
                mpl, mpt = max(0, -mcx1), max(0, -mcy1)
                mpr, mpb = max(0, mcx2 - mw), max(0, mcy2 - mh)
                mix1, miy1 = max(0, mcx1), max(0, mcy1)
                mix2, miy2 = min(mw, max(mix1 + 1, mcx2)), min(mh, max(miy1 + 1, mcy2))
                m_patch = p["mask"][miy1:miy2, mix1:mix2].astype(np.float32)
            if pl or pt or pr or pb:
                patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0))
            if mpl or mpt or mpr or mpb:
                m_patch = cv2.copyMakeBorder(m_patch, mpt, mpb, mpl, mpr, cv2.BORDER_CONSTANT, value=0.0)
            if patch.size == 0 or m_patch.size == 0:
                continue
            crop224 = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)
            mask224 = cv2.resize(m_patch, (224, 224), interpolation=cv2.INTER_NEAREST)
            m_bool = mask224 > 0.5
            if dark_lift and m_bool.any():
                fg_mean = float(crop224[m_bool].mean())
                if 0.02 < fg_mean < 0.28:
                    gain = min(3.0, 0.48 / fg_mean)
                    crop224 = np.clip(crop224 * gain, 0.0, 1.0)
            crop224[~m_bool] = 0.0
            crops.append(torch.from_numpy(crop224).permute(2, 0, 1).contiguous())
            masks.append(torch.from_numpy(mask224)[None].contiguous())
            scores.append(p["score"])
            xyxy.append(p["xyxy"])
            kept_props.append(p)
        return crops, masks, scores, xyxy, kept_props

    @staticmethod
    def _filter_oversized_depth_props(
        props: list[dict],
        depth_mm: np.ndarray | None,
        K: np.ndarray | None,
        models: dict[int, dict] | None,
        *,
        max_scale_ratio: float = 1.80,
    ) -> list[dict]:
        """Reject background proposals whose valid 3D surface span exceeds max_scale_ratio x largest CAD."""
        if not props or depth_mm is None or K is None or not models:
            return props
        max_diam = max(float(m["diameter"]) for m in models.values())
        if max_diam <= 1e-3:
            return props
        limit = float(max_scale_ratio) * max_diam
        kept: list[dict] = []
        for p in props:
            stats = p.get("_depth_stats")
            if stats is None:
                stats = estimate_mask_depth_stats(depth_mm, K, p["mask"], p["xyxy"])
                p["_depth_stats"] = stats
            _, span = stats
            if span is not None and span > limit:
                continue
            kept.append(p)
        return kept

    @staticmethod
    def _prop_depth_priors(
        props: list[dict],
        depth_mm: np.ndarray | None,
        K: np.ndarray | None,
        bank: dict,
        models: dict[int, dict] | None,
        *,
        depth_scale_prior: bool,
        depth_init_t: bool,
        depth_init_guarded: bool = False,
        need_spans: bool = False,
        need_occ: bool = False,
    ) -> tuple[np.ndarray | None, list[np.ndarray | None] | None, list[bool] | None, list[float | None] | None]:
        if depth_mm is None or K is None or not (depth_scale_prior or depth_init_t or need_spans or need_occ):
            return None, None, None, None
        obj_ids: list[int] = bank["obj_ids"]
        diams = [float(models[oid]["diameter"]) for oid in obj_ids] if models is not None else []
        scale_w = (
            np.ones((len(props), len(obj_ids)), dtype=np.float32)
            if (depth_scale_prior and models is not None)
            else None
        )
        centroids: list[np.ndarray | None] | None = [] if (depth_init_t and models is not None) else None
        occluded: list[bool] | None = [] if ((depth_init_t and depth_init_guarded) or need_spans or need_occ) else None
        spans: list[float | None] | None = [] if (need_spans and models is not None) else None
        for i, p in enumerate(props):
            stats = p.get("_depth_stats")
            if stats is None:
                stats = estimate_mask_depth_stats(depth_mm, K, p["mask"], p["xyxy"])
                p["_depth_stats"] = stats
            c3, span = stats
            if scale_w is not None and span is not None:
                for oi, d_mm in enumerate(diams):
                    scale_w[i, oi] = depth_scale_compatibility(span, d_mm)
            if centroids is not None:
                centroids.append(c3)
            if spans is not None:
                spans.append(span)
            if occluded is not None:
                occ = p.get("_depth_occ")
                if occ is None:
                    occ = (
                        is_box_occluded_or_truncated(depth_mm, p["mask"], p["xyxy"], float(c3[2]))
                        if c3 is not None
                        else False
                    )
                    p["_depth_occ"] = occ
                occluded.append(bool(occ))
        return scale_w, centroids, occluded, spans

    @torch.inference_mode()
    def propose(self, rgb: np.ndarray, prompts: tuple[str, ...] | list[str], cache_key: str | None = None) -> tuple[list[dict], float]:
        if cache_key is not None and cache_key in self._prop_cache:
            return self._prop_cache[cache_key]
        h, w = rgb.shape[:2]
        # SAM 3 internally operates near 1008px; capping mask upsampling at 1024px
        # avoids allocating/copying gigabytes of 4K float32 masks while preserving
        # exact full-resolution boxes and 224x224 DINOv3 crop masks.
        m_scale = min(1.0, 1024.0 / max(h, w))
        mh = max(1, int(round(h * m_scale)))
        mw = max(1, int(round(w * m_scale)))
        pil = Image.fromarray(rgb)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            vis = self._vision(self.proc(images=pil, return_tensors="pt")["pixel_values"].to(self.device))
        raw_props, _ = self._run_text_prompts(vis, prompts, h, w, mh, mw)
        props = deduplicate_proposals(
            raw_props, iou_thresh=self.prop_nms_iou, max_props=self.max_props, nms_mode=self.prop_nms_mode
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        if cache_key is not None and len(self._prop_cache) < 256:
            self._prop_cache[cache_key] = (props, dt)
        return props, dt

    @torch.inference_mode()
    def detect_view(
        self,
        rgb: np.ndarray,
        prompts: tuple[str, ...] | list[str],
        bank: dict,
        *,
        cache_key: str | None = None,
        multi_view: bool = False,
        dark_lift: bool | None = None,
        depth_mm: np.ndarray | None = None,
        K: np.ndarray | None = None,
        models: dict[int, dict] | None = None,
        depth_scale_prior: bool = False,
        depth_init_t: bool = False,
        depth_init_guarded: bool = False,
        depth_bg_filter: bool = False,
        depth_normal_rot_weight: float = 0.0,
        depth_fast_prune: bool = False,
        return_prop_masks: bool = False,
    ) -> tuple[dict[int, dict], float]:
        eff_dark_lift = is_dark_or_gray_image(rgb) if dark_lift is None else bool(dark_lift)
        use_two_pass = (self.exemplar_mode != "off") or self.roi_zoom
        use_depth_feats = depth_mm is not None and K is not None and models is not None and (depth_scale_prior or depth_init_t or depth_fast_prune)
        use_depth_bg = depth_bg_filter and depth_mm is not None and K is not None and models is not None
        use_fast_prune = depth_fast_prune and depth_mm is not None and K is not None and models is not None
        use_norm_rot = (
            depth_mm is not None
            and K is not None
            and float(depth_normal_rot_weight) > 0.0
            and "normal_feats" in bank
        )
        det_ck = (
            (
                cache_key, bool(multi_view), bool(eff_dark_lift),
                bool(depth_scale_prior and use_depth_feats),
                bool(depth_init_t and use_depth_feats),
                bool(depth_init_guarded and depth_init_t and use_depth_feats),
                bool(use_depth_bg),
                round(float(depth_normal_rot_weight), 3) if use_norm_rot else 0.0,
                bool(use_fast_prune),
                bool(return_prop_masks),
            )
            if cache_key is not None
            else None
        )
        if use_two_pass and det_ck is not None and det_ck in self._det_cache:
            return self._det_cache[det_ck]

        if not use_two_pass:
            props, prop_s = self.propose(rgb, prompts, cache_key=cache_key)
            if use_depth_bg:
                props = self._filter_oversized_depth_props(props, depth_mm, K, models)
            if not props:
                return {}, prop_s
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            crops, masks, scores, xyxy, kept_props = self._build_dino_crops(rgb, props, dark_lift=eff_dark_lift)
            if not crops:
                return {}, prop_s
            scale_w, centroids, occluded, spans = self._prop_depth_priors(
                kept_props, depth_mm, K, bank, models,
                depth_scale_prior=depth_scale_prior, depth_init_t=depth_init_t,
                depth_init_guarded=depth_init_guarded, need_spans=use_fast_prune, need_occ=use_norm_rot,
            )
            prop_nfeats = (
                extract_obs_normal_grids(depth_mm, K, kept_props, self.device, spatial_grid=self.matcher.spatial_grid)
                if use_norm_rot
                else None
            )
            out = self.matcher.match_crops(
                torch.stack(crops, dim=0),
                torch.stack(masks, dim=0),
                scores,
                xyxy,
                bank,
                multi_view=multi_view,
                top2_tie_ratio=self.top2_tie_ratio,
                max_cads_per_prop=self.max_cads_per_prop,
                prop_scale_weights=scale_w,
                prop_front_centroids=centroids,
                prop_occluded=occluded,
                prop_spans=spans,
                prop_normal_feats=prop_nfeats,
                normal_rot_weight=depth_normal_rot_weight if use_norm_rot else 0.0,
                depth_fast_prune=use_fast_prune,
                K=K,
                depth_init_guarded=depth_init_guarded,
                obj_meta=models,
                prop_masks=[p["mask"] for p in kept_props] if return_prop_masks else None,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return out, prop_s + (time.perf_counter() - t0)

        # Two-pass SAM 3 frontend: Pass 1 text scan -> DINOv3 scoring -> optional per-class
        # visual exemplar self-prompting (reusing vision_embeds) and/or foreground ROI zoom.
        h, w = rgb.shape[:2]
        m_scale = min(1.0, 1024.0 / max(h, w))
        mh = max(1, int(round(h * m_scale)))
        mw = max(1, int(round(w * m_scale)))
        pil = Image.fromarray(rgb)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            vis = self._vision(self.proc(images=pil, return_tensors="pt")["pixel_values"].to(self.device))
        raw_p1, bg_props = self._run_text_prompts(vis, prompts, h, w, mh, mw)
        if use_depth_bg:
            raw_p1 = self._filter_oversized_depth_props(raw_p1, depth_mm, K, models)
        props_p1 = deduplicate_proposals(
            raw_p1, iou_thresh=self.prop_nms_iou, max_props=self.max_props, nms_mode=self.prop_nms_mode
        )
        if not props_p1:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return {}, time.perf_counter() - t0

        crops1, masks1, scores1, xyxy1, kept_p1 = self._build_dino_crops(rgb, props_p1, dark_lift=eff_dark_lift)
        if not crops1:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return {}, time.perf_counter() - t0
        scale_w1, centroids1, occluded1, spans1 = self._prop_depth_priors(
            kept_p1, depth_mm, K, bank, models,
            depth_scale_prior=depth_scale_prior, depth_init_t=depth_init_t,
            depth_init_guarded=depth_init_guarded, need_spans=use_fast_prune, need_occ=use_norm_rot,
        )
        prop_nfeats1 = (
            extract_obs_normal_grids(depth_mm, K, kept_p1, self.device, spatial_grid=self.matcher.spatial_grid)
            if use_norm_rot
            else None
        )
        dets_p1 = self.matcher.match_crops(
            torch.stack(crops1, dim=0),
            torch.stack(masks1, dim=0),
            scores1,
            xyxy1,
            bank,
            multi_view=multi_view,
            top2_tie_ratio=self.top2_tie_ratio,
            max_cads_per_prop=self.max_cads_per_prop,
            prop_scale_weights=scale_w1,
            prop_front_centroids=centroids1,
            prop_occluded=occluded1,
            prop_spans=spans1,
            prop_normal_feats=prop_nfeats1,
            normal_rot_weight=depth_normal_rot_weight if use_norm_rot else 0.0,
            depth_fast_prune=use_fast_prune,
            K=K,
            depth_init_guarded=depth_init_guarded,
            obj_meta=models,
            prop_masks=[p["mask"] for p in kept_p1] if return_prop_masks else None,
        )

        pos_groups, neg_boxes, scored_boxes = self._select_exemplars(dets_p1, bg_props)
        extra_props: list[dict] = []
        if self.exemplar_mode in ("only", "union") and pos_groups:
            for grp in pos_groups:
                extra_props.extend(self._run_exemplar_boxes(vis, pil, grp, neg_boxes, h, w, mh, mw))
        if self.roi_zoom and scored_boxes:
            extra_props.extend(self._run_roi_zoom(rgb, prompts, scored_boxes, pos_groups, h, w, mh, mw))

        if self.exemplar_mode == "only" and extra_props:
            cand_final = self._filter_oversized_depth_props(extra_props, depth_mm, K, models) if use_depth_bg else extra_props
            final_props = deduplicate_proposals(
                cand_final, iou_thresh=self.prop_nms_iou, max_props=self.max_props, nms_mode=self.prop_nms_mode
            )
        elif extra_props:
            extra_f = self._filter_oversized_depth_props(extra_props, depth_mm, K, models) if use_depth_bg else extra_props
            final_props = deduplicate_proposals(
                raw_p1 + extra_f,
                iou_thresh=self.prop_nms_iou,
                max_props=self.max_props,
                nms_mode=self.prop_nms_mode,
            )
        else:
            # No extra proposals generated -> Pass 1 detections are already exact.
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt = time.perf_counter() - t0
            if det_ck is not None and len(self._det_cache) < 256:
                self._det_cache[det_ck] = (dets_p1, dt)
            return dets_p1, dt

        crops2, masks2, scores2, xyxy2, kept_p2 = self._build_dino_crops(rgb, final_props, dark_lift=eff_dark_lift)
        if not crops2:
            out = {}
        else:
            scale_w2, centroids2, occluded2, spans2 = self._prop_depth_priors(
                kept_p2, depth_mm, K, bank, models,
                depth_scale_prior=depth_scale_prior, depth_init_t=depth_init_t,
                depth_init_guarded=depth_init_guarded, need_spans=use_fast_prune, need_occ=use_norm_rot,
            )
            prop_nfeats2 = (
                extract_obs_normal_grids(depth_mm, K, kept_p2, self.device, spatial_grid=self.matcher.spatial_grid)
                if use_norm_rot
                else None
            )
            out = self.matcher.match_crops(
                torch.stack(crops2, dim=0),
                torch.stack(masks2, dim=0),
                scores2,
                xyxy2,
                bank,
                multi_view=multi_view,
                top2_tie_ratio=self.top2_tie_ratio,
                max_cads_per_prop=self.max_cads_per_prop,
                prop_scale_weights=scale_w2,
                prop_front_centroids=centroids2,
                prop_occluded=occluded2,
                prop_spans=spans2,
                prop_normal_feats=prop_nfeats2,
                normal_rot_weight=depth_normal_rot_weight if use_norm_rot else 0.0,
                depth_fast_prune=use_fast_prune,
                K=K,
                depth_init_guarded=depth_init_guarded,
                obj_meta=models,
                prop_masks=[p["mask"] for p in kept_p2] if return_prop_masks else None,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        if det_ck is not None and len(self._det_cache) < 256:
            self._det_cache[det_ck] = (out, dt)
        return out, dt
