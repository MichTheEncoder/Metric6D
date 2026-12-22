"""Zero-training GPU RGB-D utilities: 3D scale prior, depth init, point-to-plane ICP, and occlusion-aware scoring.

All lengths are in millimeters and camera coordinates follow OpenCV (+X right, +Y down, +Z forward).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from metric6d.renderer import BatchMeshRenderer, MeshAsset, compute_crop_intrinsics


def seg_prob_to_full_mask(
    seg_prob: Tensor,
    crop_xyxy: Sequence[float],
    h: int,
    w: int,
    *,
    thresh: float = 0.5,
) -> Tensor:
    """Project a (Hc, Wc) crop segmentation probability map into a full-image (H, W) bool mask."""
    device = seg_prob.device
    full = torch.zeros((h, w), device=device, dtype=torch.bool)
    x1, y1, x2, y2 = [float(v) for v in crop_xyxy]
    cw, ch = x2 - x1, y2 - y1
    if cw < 1.0 or ch < 1.0 or seg_prob.numel() == 0:
        return full
    ix1 = max(0, int(np.floor(x1)))
    iy1 = max(0, int(np.floor(y1)))
    ix2 = min(w, int(np.ceil(x2)))
    iy2 = min(h, int(np.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return full
    sh, sw = seg_prob.shape[-2], seg_prob.shape[-1]
    ys = torch.arange(iy1, iy2, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(ix1, ix2, device=device, dtype=torch.float32) + 0.5
    sy = ((ys - y1) / ch * sh - 0.5).round().long()
    sx = ((xs - x1) / cw * sw - 0.5).round().long()
    in_c = (sy[:, None] >= 0) & (sy[:, None] < sh) & (sx[None, :] >= 0) & (sx[None, :] < sw)
    prob2d = seg_prob.reshape(sh, sw)
    sampled = prob2d[sy.clamp(0, sh - 1)[:, None], sx.clamp(0, sw - 1)[None, :]]
    full[iy1:iy2, ix1:ix2] = in_c & (sampled >= thresh)
    return full


def _so3_exp(omega: Tensor) -> Tensor:
    """Rodrigues exponential map from rotation vector (..., 3) to SO(3) (..., 3, 3)."""
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True)
    small = theta < 1e-5
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    k = omega / theta_safe
    kx, ky, kz = k.unbind(dim=-1)
    zeros = torch.zeros_like(kx)
    K = torch.stack(
        [
            torch.stack([zeros, -kz, ky], dim=-1),
            torch.stack([kz, zeros, -kx], dim=-1),
            torch.stack([-ky, kx, zeros], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    R_large = eye + sin_t * K + (1.0 - cos_t) * (K @ K)
    # First-order fallback for tiny angles avoids 0/0.
    wx, wy, wz = omega.unbind(dim=-1)
    W = torch.stack(
        [
            torch.stack([zeros, -wz, wy], dim=-1),
            torch.stack([wz, zeros, -wx], dim=-1),
            torch.stack([-wy, wx, zeros], dim=-1),
        ],
        dim=-2,
    )
    R_small = eye + W + 0.5 * (W @ W)
    return torch.where(small.unsqueeze(-1), R_small, R_large)


def estimate_mask_depth_stats(
    depth_mm: np.ndarray,
    K: np.ndarray,
    mask: np.ndarray,
    xyxy: list[float] | tuple[float, ...],
    *,
    min_depth_mm: float = 50.0,
    max_depth_mm: float = 10000.0,
) -> tuple[np.ndarray | None, float | None]:
    """Compute outlier-trimmed 3D front-surface centroid (mm) and visible 3D span (mm) inside a 2D mask."""
    h, w = depth_mm.shape[:2]
    x1 = max(0, int(np.floor(xyxy[0])))
    y1 = max(0, int(np.floor(xyxy[1])))
    x2 = min(w, int(np.ceil(xyxy[2])))
    y2 = min(h, int(np.ceil(xyxy[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None, None

    mh, mw = mask.shape[:2]
    if (mh, mw) == (h, w):
        sub_mask = mask[y1:y2, x1:x2] > 0
    else:
        sx, sy = mw / float(w), mh / float(h)
        mx1 = max(0, int(np.floor(x1 * sx)))
        my1 = max(0, int(np.floor(y1 * sy)))
        mx2 = min(mw, max(mx1 + 1, int(np.ceil(x2 * sx))))
        my2 = min(mh, max(my1 + 1, int(np.ceil(y2 * sy))))
        sub_m = (mask[my1:my2, mx1:mx2] > 0).astype(np.uint8)
        sub_mask = cv2.resize(sub_m, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST) > 0

    sub_d = depth_mm[y1:y2, x1:x2]
    valid = sub_mask & np.isfinite(sub_d) & (sub_d >= min_depth_mm) & (sub_d <= max_depth_mm)
    n_valid = int(valid.sum())
    if n_valid < 12:
        return None, None

    ys, xs = np.nonzero(valid)
    zs = sub_d[ys, xs].astype(np.float64)
    # Trim depth outliers (mask-edge bleed onto background table or foreground occluder)
    q25, q50, q75 = np.percentile(zs, [25.0, 50.0, 75.0])
    iqr = max(5.0, float(q75 - q25))
    keep = np.abs(zs - q50) <= (1.5 * iqr + 15.0)
    if int(keep.sum()) < 8:
        keep = np.ones_like(zs, dtype=bool)

    us = (xs[keep] + x1).astype(np.float64)
    vs = (ys[keep] + y1).astype(np.float64)
    zk = zs[keep]

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    pts = np.stack([(us - cx) * zk / fx, (vs - cy) * zk / fy, zk], axis=1)
    centroid = np.median(pts, axis=0).astype(np.float32)

    # Robust visible 3D span: distance between 10th and 90th percentile corners along XY + Z
    # (p10-p90 rejects Kinect/Primesense flying pixels at silhouette edges better than p05-p95).
    lo = np.percentile(pts, 10.0, axis=0)
    hi = np.percentile(pts, 90.0, axis=0)
    span = float(np.linalg.norm(hi - lo))
    return centroid, span


def is_box_occluded_or_truncated(
    depth_mm: np.ndarray,
    mask: np.ndarray,
    xyxy: list[float] | tuple[float, ...],
    z_front_mm: float,
    *,
    border_px: int = 6,
    min_occ_frac: float = 0.05,
    min_depth_mm: float = 50.0,
    max_depth_mm: float = 10000.0,
) -> bool:
    """Return True if a 2D proposal touches the image border or a closer foreground occluder."""
    h, w = depth_mm.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    if x1 <= border_px or y1 <= border_px or x2 >= w - border_px or y2 >= h - border_px:
        return True
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pad = max(6, int(round(0.12 * max(bw, bh))))
    ox1 = max(0, int(np.floor(x1)) - pad)
    oy1 = max(0, int(np.floor(y1)) - pad)
    ox2 = min(w, int(np.ceil(x2)) + pad)
    oy2 = min(h, int(np.ceil(y2)) + pad)
    if ox2 - ox1 < 4 or oy2 - oy1 < 4:
        return False

    mh, mw = mask.shape[:2]
    if (mh, mw) == (h, w):
        sub_mask = mask[oy1:oy2, ox1:ox2] > 0
    else:
        sx, sy = mw / float(w), mh / float(h)
        mx1 = max(0, int(np.floor(ox1 * sx)))
        my1 = max(0, int(np.floor(oy1 * sy)))
        mx2 = min(mw, max(mx1 + 1, int(np.ceil(ox2 * sx))))
        my2 = min(mh, max(my1 + 1, int(np.ceil(oy2 * sy))))
        sub_m = (mask[my1:my2, mx1:mx2] > 0).astype(np.uint8)
        sub_mask = cv2.resize(sub_m, (ox2 - ox1, oy2 - oy1), interpolation=cv2.INTER_NEAREST) > 0

    sub_d = depth_mm[oy1:oy2, ox1:ox2]
    ring_valid = (~sub_mask) & np.isfinite(sub_d) & (sub_d >= min_depth_mm) & (sub_d <= max_depth_mm)
    n_ring = int(ring_valid.sum())
    if n_ring < 16:
        return False
    # Margin = 10mm ignores flat support planes/trays while flagging real foreground occluders (including thin parts).
    margin_mm = 10.0
    occ_frac = float((sub_d[ring_valid] < (float(z_front_mm) - margin_mm)).mean())
    return occ_frac >= float(min_occ_frac)


def depth_scale_compatibility(
    obs_span_mm: float | None,
    cad_diameter_mm: float,
    *,
    max_ratio: float = 1.35,
    min_ratio: float = 0.22,
) -> float:
    """Occlusion-aware physical scale compatibility weight in [0.60, 1.0].

    Uses a gentle floor (0.60) so look-alike CADs of incompatible physical sizes
    (within top2_tie_ratio=0.94 on T-LESS) separate decisively without dropping
    true small objects affected by noisy depth bleed on cluttered scenes (LM-O).
    """
    if obs_span_mm is None or obs_span_mm <= 1e-3 or cad_diameter_mm <= 1e-3:
        return 1.0
    ratio = float(obs_span_mm) / float(cad_diameter_mm)
    if ratio > max_ratio:
        excess = (ratio - max_ratio) / 0.35
        return float(0.60 + 0.40 * np.exp(-0.5 * excess * excess))
    if ratio < min_ratio:
        return float(0.85 + 0.15 * (ratio / min_ratio))
    return 1.0


def depth_init_translation(
    front_centroid_mm: np.ndarray,
    cad_diameter_mm: float,
    cad_extents_mm: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Shift front-surface 3D depth centroid along the viewing ray toward the CAD center."""
    p = np.asarray(front_centroid_mm, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(p))
    if norm < 1e-3:
        return p.astype(np.float32)
    if cad_extents_mm is not None and all(float(s) > 0 for s in cad_extents_mm):
        # Typical half-thickness along an arbitrary viewing ray is ~0.35 * median extent
        offset = 0.35 * float(np.median(cad_extents_mm))
    else:
        offset = 0.22 * float(cad_diameter_mm)
    return (p + (p / norm) * offset).astype(np.float32)


@torch.no_grad()
def compute_depth_normals(
    depth_mm: Tensor,
    K: Tensor,
    *,
    min_depth_mm: float = 50.0,
    max_depth_mm: float = 10000.0,
    jump_thresh_mm: float = 25.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Back-project depth (H, W) in mm to (xyz_cam (3,H,W), normals_cam (3,H,W), valid_d (H,W), valid_n (H,W))."""
    h, w = depth_mm.shape
    device = depth_mm.device
    d = depth_mm.float()
    valid_d = torch.isfinite(d) & (d >= min_depth_mm) & (d <= max_depth_mm)
    d_clean = torch.where(valid_d, d, torch.zeros_like(d))

    # Mild 3x3 average smoothing strictly within depth-continuous neighborhoods reduces sensor noise.
    d_pad = F.pad(d_clean[None, None], (1, 1, 1, 1), mode="replicate")
    v_pad = F.pad(valid_d[None, None].float(), (1, 1, 1, 1), mode="replicate")
    center = d_clean[None, None]
    d_sum = torch.zeros_like(center)
    w_sum = torch.zeros_like(center)
    for dy in range(3):
        for dx in range(3):
            nb = d_pad[:, :, dy : dy + h, dx : dx + w]
            nv = v_pad[:, :, dy : dy + h, dx : dx + w]
            compat = (nv > 0.5) & ((nb - center).abs() < jump_thresh_mm)
            wt = compat.float()
            d_sum = d_sum + nb * wt
            w_sum = w_sum + wt
    d_smooth = torch.where(w_sum > 0, d_sum / w_sum.clamp_min(1.0), d_clean[None, None])[0, 0]

    ys = torch.arange(h, device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    fx, fy = K[0, 0].float(), K[1, 1].float()
    cx, cy = K[0, 2].float(), K[1, 2].float()

    # Keep raw unsmoothed depth for exact point locations, smoothed depth for stable normals.
    xyz_raw = torch.stack([(xx - cx) * d_clean / fx, (yy - cy) * d_clean / fy, d_clean], dim=0)
    xyz_sm = torch.stack([(xx - cx) * d_smooth / fx, (yy - cy) * d_smooth / fy, d_smooth], dim=0)

    # Central finite differences for surface normals (OpenCV frame: +X right, +Y down, +Z forward ->
    # dx x dy points toward +Z, so camera-facing normals are -(dx x dy) = dy x dx).
    dx = xyz_sm[:, :, 2:] - xyz_sm[:, :, :-2]  # (3, H, W-2)
    dy = xyz_sm[:, 2:, :] - xyz_sm[:, :-2, :]  # (3, H-2, W)
    dx_c = dx[:, 1:-1, :]
    dy_c = dy[:, :, 1:-1]
    n_c = torch.cross(dy_c, dx_c, dim=0)
    n_norm = torch.linalg.norm(n_c, dim=0, keepdim=True)
    # Discontinuity check across 4 neighbors
    v_c = (
        valid_d[1:-1, 1:-1]
        & valid_d[1:-1, :-2]
        & valid_d[1:-1, 2:]
        & valid_d[:-2, 1:-1]
        & valid_d[2:, 1:-1]
        & ((d_clean[1:-1, 2:] - d_clean[1:-1, :-2]).abs() < 2.0 * jump_thresh_mm)
        & ((d_clean[2:, 1:-1] - d_clean[:-2, 1:-1]).abs() < 2.0 * jump_thresh_mm)
        & (n_norm[0] > 1e-4)
    )
    n_unit = n_c / n_norm.clamp_min(1e-6)
    # Ensure normal faces the camera (dot with -ray > 0, i.e., z < 0 roughly).
    ray = xyz_sm[:, 1:-1, 1:-1]
    flip = (n_unit * ray).sum(dim=0, keepdim=True) > 0
    n_unit = torch.where(flip, -n_unit, n_unit)

    normals = torch.zeros(3, h, w, device=device, dtype=torch.float32)
    valid_n = torch.zeros(h, w, device=device, dtype=torch.bool)
    normals[:, 1:-1, 1:-1] = torch.where(v_c[None], n_unit, torch.zeros_like(n_unit))
    valid_n[1:-1, 1:-1] = v_c
    return xyz_raw, normals, valid_d, valid_n


class RGBDPoseRefiner:
    """Fast GPU projective point-to-plane ICP and occlusion-aware depth consistency scorer."""

    def __init__(
        self,
        renderer: BatchMeshRenderer,
        K: np.ndarray,
        depth_mm: np.ndarray,
        *,
        crop_size: int = 192,
        device: torch.device | str = "cuda",
    ):
        self.renderer = renderer
        self.device = torch.device(device)
        self.crop_size = int(crop_size)
        self.h, self.w = depth_mm.shape[:2]
        self.K = torch.as_tensor(K, device=self.device, dtype=torch.float32).reshape(3, 3)
        self.depth_mm = torch.as_tensor(depth_mm, device=self.device, dtype=torch.float32)
        self.xyz_obs, self.normals_obs, self.valid_d, self.valid_n = compute_depth_normals(
            self.depth_mm, self.K
        )

    def _project_crop(self, mesh: MeshAsset, R: Tensor, t: Tensor, pad_scale: float = 1.3) -> tuple[Tensor, Tensor]:
        verts = mesh.vertices.float()
        cam = verts @ R.T + t[None]
        z = cam[:, 2].clamp_min(1.0)
        u = self.K[0, 0] * cam[:, 0] / z + self.K[0, 2]
        v = self.K[1, 1] * cam[:, 1] / z + self.K[1, 2]
        x1 = u.min().clamp(0.0, float(self.w - 1))
        y1 = v.min().clamp(0.0, float(self.h - 1))
        x2 = u.max().clamp(0.0, float(self.w))
        y2 = v.max().clamp(0.0, float(self.h))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            box = torch.tensor([0.0, 0.0, float(self.w), float(self.h)], device=self.device)
        else:
            box = torch.stack([x1, y1, x2, y2])
        return compute_crop_intrinsics(self.K, box, self.crop_size, pad_scale)

    def _sample_obs_in_crop_size(
        self, crop: Tensor, h_out: int, w_out: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample full-image depth, normals, valid_d, valid_n onto an (h_out, w_out) crop grid."""
        x1, y1, x2, y2 = crop.unbind()
        xs = x1 + (torch.arange(w_out, device=self.device, dtype=torch.float32) + 0.5) * ((x2 - x1) / w_out)
        ys = y1 + (torch.arange(h_out, device=self.device, dtype=torch.float32) + 0.5) * ((y2 - y1) / h_out)
        ix = xs.round().long().clamp(0, self.w - 1)
        iy = ys.round().long().clamp(0, self.h - 1)
        in_bounds = (xs[None, :] >= 0) & (xs[None, :] < self.w) & (ys[:, None] >= 0) & (ys[:, None] < self.h)
        d = self.depth_mm[iy[:, None], ix[None, :]]
        n = self.normals_obs[:, iy[:, None], ix[None, :]]
        vd = self.valid_d[iy[:, None], ix[None, :]] & in_bounds
        vn = self.valid_n[iy[:, None], ix[None, :]] & in_bounds
        return d, n, vd, vn

    def _sample_obs_in_crop(self, crop: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample full-image depth, normals, valid_d, valid_n onto crop pixel grid (crop_size x crop_size)."""
        return self._sample_obs_in_crop_size(crop, self.crop_size, self.crop_size)

    def _sample_mask_in_crop(self, mask_hw: Tensor, crop: Tensor) -> Tensor:
        """Sample a full-image (H, W) bool mask onto the (crop_size, crop_size) crop grid."""
        s = self.crop_size
        x1, y1, x2, y2 = crop.unbind()
        xs = x1 + (torch.arange(s, device=self.device, dtype=torch.float32) + 0.5) * ((x2 - x1) / s)
        ys = y1 + (torch.arange(s, device=self.device, dtype=torch.float32) + 0.5) * ((y2 - y1) / s)
        ix = xs.round().long().clamp(0, self.w - 1)
        iy = ys.round().long().clamp(0, self.h - 1)
        in_bounds = (xs[None, :] >= 0) & (xs[None, :] < self.w) & (ys[:, None] >= 0) & (ys[:, None] < self.h)
        return mask_hw[iy[:, None], ix[None, :]] & in_bounds

    @torch.inference_mode()
    def prepare_prop_mask(self, prop_mask: np.ndarray | Tensor | None) -> tuple[Tensor, float] | None:
        """Resize a proposal mask to (H, W), trim gross background depth bleed, and count valid pixels."""
        if prop_mask is None:
            return None
        if isinstance(prop_mask, Tensor):
            pm_np = prop_mask.detach().cpu().numpy()
        else:
            pm_np = np.asarray(prop_mask)
        if pm_np.ndim != 2 or pm_np.size == 0:
            return None
        if pm_np.shape != (self.h, self.w):
            pm_np = cv2.resize(
                (pm_np > 0).astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_NEAREST
            ) > 0
        else:
            pm_np = pm_np > 0
        pm_t = torch.as_tensor(pm_np, device=self.device, dtype=torch.bool)
        pm_vd = pm_t & self.valid_d
        n_vd = int(pm_vd.sum().item())
        if n_vd < 24:
            return None
        zs = self.depth_mm[pm_vd]
        q25, q50, q75 = torch.quantile(
            zs, torch.tensor([0.25, 0.50, 0.75], device=self.device, dtype=torch.float32)
        ).unbind()
        iqr = torch.clamp(q75 - q25, min=10.0)
        tol = torch.clamp(2.0 * iqr + 25.0, min=50.0)
        pm_obj = pm_vd & ((self.depth_mm - q50).abs() <= tol)
        n_obj = int(pm_obj.sum().item())
        if n_obj < 24:
            pm_obj = pm_vd
            n_obj = n_vd
        return pm_obj, float(n_obj)

    @torch.inference_mode()
    def score_rendered_batch(
        self,
        depth_ren: Tensor,
        normal_cam: Tensor,
        mask_ren: Tensor,
        crop: Tensor,
        diameter: float,
    ) -> Tensor:
        """Vectorized occlusion-aware depth+normal consistency score in [0.05, 1.0] for N rendered hypotheses.

        Operates directly on buffers already rendered by BatchMeshRenderer (zero extra rendering cost).
        Matches score_pose() identically for N=1.
        """
        n_batch = depth_ren.shape[0]
        h_out, w_out = depth_ren.shape[-2], depth_ren.shape[-1]
        if n_batch == 0:
            return torch.empty((0,), device=self.device, dtype=torch.float32)
        depth_obs, normals_obs, vd, vn = self._sample_obs_in_crop_size(crop.to(self.device), h_out, w_out)

        mask_b = mask_ren[:, 0] > 0.5  # (N, H, W)
        fg_valid = mask_b & vd[None]
        n_fg = mask_b.flatten(1).sum(1).float()
        n_valid = fg_valid.flatten(1).sum(1).float()

        tau = max(10.0, 0.05 * float(diameter))
        err = depth_obs[None] - depth_ren[:, 0]
        inlier = fg_valid & (err.abs() <= tau)
        occluded = fg_valid & (err < -tau)
        vis_expected = fg_valid & (~occluded)

        n_inlier = inlier.flatten(1).sum(1).float()
        n_vis_exp = vis_expected.flatten(1).sum(1).float()
        vis_inlier = n_inlier / n_vis_exp.clamp_min(1.0)
        vis_ratio = n_inlier / n_valid.clamp_min(1.0)

        tight_sum = ((1.0 - (err.abs() / tau).clamp(0.0, 1.0)) * inlier.float()).flatten(1).sum(1)
        tight_acc = torch.where(n_inlier >= 8.0, tight_sum / n_inlier.clamp_min(1.0), torch.zeros_like(n_inlier))

        normals_ren = F.normalize(normal_cam, dim=1, eps=1e-6)
        n_mask = inlier & vn[None]
        n_nmask = n_mask.flatten(1).sum(1).float()
        cos = (normals_ren * normals_obs[None]).sum(dim=1).clamp(0.0, 1.0)
        normal_agree = torch.where(
            n_nmask >= 8.0,
            (cos * n_mask.float()).flatten(1).sum(1) / n_nmask.clamp_min(1.0),
            torch.full_like(n_nmask, 0.5),
        )

        support_gate = (vis_ratio / 0.15).clamp(0.0, 1.0)
        raw_score = (
            vis_inlier * (0.45 + 0.20 * normal_agree + 0.15 * tight_acc + 0.20 * vis_ratio) * support_gate
        ).clamp(0.05, 1.0)
        # Neutral 0.5 when observed depth is missing on specular/dark regions
        has_support = (n_fg >= 16.0) & (n_valid >= 16.0)
        return torch.where(has_support, raw_score, torch.full_like(raw_score, 0.5))

    @torch.inference_mode()
    def snap_z_batch(
        self,
        mesh: MeshAsset,
        rotations: Tensor,
        translations: Tensor,
        *,
        crop: Tensor,
        K_crop: Tensor,
        crop_size: int,
        snap_size: int = 128,
    ) -> Tensor:
        """Fast 2-pass batched GPU multi-quantile (q25/q50/q75) ray-Z snap for N camera-frame poses."""
        n = rotations.shape[0]
        if n == 0:
            return translations
        R_b = rotations.to(device=self.device, dtype=torch.float32)
        t_b = translations.to(device=self.device, dtype=torch.float32)
        crop_d = crop.to(device=self.device, dtype=torch.float32)
        K_snap = K_crop.to(device=self.device, dtype=torch.float32).clone()
        scale_k = float(snap_size) / float(crop_size)
        K_snap[0] *= scale_k
        K_snap[1] *= scale_k

        K_n = K_snap[None].expand(n, 3, 3)
        buf0 = self.renderer.render_batch(mesh, R_b, t_b, K_n, snap_size)
        base_sc = self.score_rendered_batch(buf0["depth"], buf0["normal_cam"], buf0["mask"], crop_d, mesh.diameter)

        depth_obs, _, vd, _ = self._sample_obs_in_crop_size(crop_d, snap_size, snap_size)
        mask_b = (buf0["mask"][:, 0] > 0.5) & vd[None]
        d_ren = buf0["depth"][:, 0]
        max_shift = max(250.0, 2.0 * float(mesh.diameter))
        q_levels = torch.tensor([0.25, 0.50, 0.75], device=self.device, dtype=torch.float32)

        t_cands = t_b[:, None, :].expand(n, 3, 3).clone()
        has_cand = torch.zeros((n,), device=self.device, dtype=torch.bool)
        for k in range(n):
            z0 = float(t_b[k, 2].item())
            if z0 < 30.0 or not torch.isfinite(t_b[k]).all():
                continue
            mk = mask_b[k]
            if int(mk.sum().item()) < 16:
                continue
            dz = depth_obs[mk] - d_ren[k][mk]
            dz_in = dz[dz.abs() <= max_shift]
            if len(dz_in) < 12:
                continue
            qs = torch.quantile(dz_in, q_levels)
            new_z = (z0 + qs).clamp_min(40.0)
            valid_q = (z0 + qs) >= 40.0
            scales = torch.where(valid_q, new_z / z0, torch.ones_like(new_z))
            t_cands[k] = t_b[k][None] * scales[:, None]
            has_cand[k] = bool(valid_q.any().item())

        if not bool(has_cand.any().item()):
            return translations

        R_3n = R_b[:, None].expand(n, 3, 3, 3).reshape(3 * n, 3, 3)
        t_3n = t_cands.reshape(3 * n, 3)
        K_3n = K_snap[None].expand(3 * n, 3, 3)
        buf_c = self.renderer.render_batch(mesh, R_3n, t_3n, K_3n, snap_size)
        sc_c = self.score_rendered_batch(
            buf_c["depth"], buf_c["normal_cam"], buf_c["mask"], crop_d, mesh.diameter
        ).reshape(n, 3)

        all_sc = torch.cat([base_sc[:, None], sc_c], dim=1)  # (N, 4)
        all_t = torch.cat([t_b[:, None, :], t_cands], dim=1)  # (N, 4, 3)
        best_j = all_sc.argmax(dim=1)
        snapped = all_t[torch.arange(n, device=self.device), best_j]
        snapped = torch.where(has_cand[:, None], snapped, t_b)
        return snapped.to(device=translations.device, dtype=translations.dtype)

    @torch.inference_mode()
    def score_poses_z_snapped_batch(
        self,
        mesh: MeshAsset,
        rotations: Tensor,
        translations: Tensor,
        *,
        crop: Tensor,
        K_crop: Tensor,
        crop_size: int,
        snap_size: int = 128,
    ) -> Tensor:
        """Score N camera-frame orientations at each pose's optimal multi-quantile ray-snapped depth.

        Evaluates 3D surface+normal consistency WITHOUT mutating the caller's RGB translations,
        making depth scoring invariant to single-view RGB scale bias (e.g. +3% YCB-V mesh bloat).
        """
        n = rotations.shape[0]
        if n == 0:
            return torch.empty((0,), device=self.device, dtype=torch.float32)
        R_b = rotations.to(device=self.device, dtype=torch.float32)
        t_b = translations.to(device=self.device, dtype=torch.float32)
        crop_d = crop.to(device=self.device, dtype=torch.float32)
        K_snap = K_crop.to(device=self.device, dtype=torch.float32).clone()
        scale_k = float(snap_size) / float(crop_size)
        K_snap[0] *= scale_k
        K_snap[1] *= scale_k

        K_n = K_snap[None].expand(n, 3, 3)
        buf0 = self.renderer.render_batch(mesh, R_b, t_b, K_n, snap_size)
        base_sc = self.score_rendered_batch(buf0["depth"], buf0["normal_cam"], buf0["mask"], crop_d, mesh.diameter)

        depth_obs, _, vd, _ = self._sample_obs_in_crop_size(crop_d, snap_size, snap_size)
        mask_b = (buf0["mask"][:, 0] > 0.5) & vd[None]
        d_ren = buf0["depth"][:, 0]
        max_shift = max(250.0, 2.0 * float(mesh.diameter))
        q_levels = torch.tensor([0.25, 0.50, 0.75], device=self.device, dtype=torch.float32)

        t_cands = t_b[:, None, :].expand(n, 3, 3).clone()
        has_cand = torch.zeros((n,), device=self.device, dtype=torch.bool)
        for k in range(n):
            z0 = float(t_b[k, 2].item())
            if z0 < 30.0 or not torch.isfinite(t_b[k]).all():
                continue
            mk = mask_b[k]
            if int(mk.sum().item()) < 16:
                continue
            dz = depth_obs[mk] - d_ren[k][mk]
            dz_in = dz[dz.abs() <= max_shift]
            if len(dz_in) < 12:
                continue
            qs = torch.quantile(dz_in, q_levels)
            new_z = (z0 + qs).clamp_min(40.0)
            valid_q = (z0 + qs) >= 40.0
            scales = torch.where(valid_q, new_z / z0, torch.ones_like(new_z))
            t_cands[k] = t_b[k][None] * scales[:, None]
            has_cand[k] = bool(valid_q.any().item())

        if not bool(has_cand.any().item()):
            return base_sc

        R_3n = R_b[:, None].expand(n, 3, 3, 3).reshape(3 * n, 3, 3)
        t_3n = t_cands.reshape(3 * n, 3)
        K_3n = K_snap[None].expand(3 * n, 3, 3)
        buf_c = self.renderer.render_batch(mesh, R_3n, t_3n, K_3n, snap_size)
        sc_c = self.score_rendered_batch(
            buf_c["depth"], buf_c["normal_cam"], buf_c["mask"], crop_d, mesh.diameter
        ).reshape(n, 3)
        best_sc = torch.cat([base_sc[:, None], sc_c], dim=1).max(dim=1).values
        return torch.where(has_cand, best_sc, base_sc)

    @torch.inference_mode()
    def score_pose(
        self,
        mesh: MeshAsset,
        R: Tensor,
        t: Tensor,
        *,
        seg_mask_crop: Tensor | None = None,
        seg_crop_box: Tensor | None = None,
        prop_mask_info: tuple[Tensor, float] | None = None,
        obs_recall_weight: float = 0.0,
    ) -> dict[str, float]:
        """Compute occlusion-aware depth, normal, and optional bidirectional SAM3-mask 3D coverage metrics."""
        if float(t[2].item()) < 20.0 or not torch.isfinite(t).all() or not torch.isfinite(R).all():
            return dict(
                depth_score=0.05, vis_inlier=0.0, normal_agree=0.0,
                vis_ratio=0.0, obs_recall=0.0, n_valid=0,
            )
        K_crop, crop = self._project_crop(mesh, R, t, pad_scale=1.25)
        buf = self.renderer.render_batch(mesh, R[None], t[None], K_crop[None], self.crop_size)
        mask_ren = buf["mask"][0, 0] > 0.5
        depth_ren = buf["depth"][0, 0]
        # BatchMeshRenderer returns normal_cam already rotated into camera coordinates (z < 0 faces camera).
        normals_ren = F.normalize(buf["normal_cam"][0], dim=0, eps=1e-6)

        depth_obs, normals_obs, vd, vn = self._sample_obs_in_crop(crop)
        fg_valid = mask_ren & vd
        n_valid = int(fg_valid.sum().item())
        n_fg = int(mask_ren.sum().item())
        if n_fg < 16 or n_valid < 16:
            # Missing depth on specular/dark object: return neutral score rather than killing valid RGB poses.
            return dict(
                depth_score=0.5, vis_inlier=0.5, normal_agree=0.5,
                vis_ratio=0.0, obs_recall=1.0, n_valid=n_valid,
            )

        tau = max(10.0, 0.05 * float(mesh.diameter))
        err = depth_obs - depth_ren  # > +tau: free-space violation; < -tau: foreground occluder
        inlier = fg_valid & (err.abs() <= tau)
        occluded = fg_valid & (err < -tau)
        # Unoccluded rendered region that MUST agree with observed depth
        vis_expected = fg_valid & (~occluded)
        n_inlier = float(inlier.sum().item())
        n_vis_exp = float(vis_expected.sum().item())
        vis_inlier = n_inlier / max(1.0, n_vis_exp)
        vis_ratio = n_inlier / max(1.0, float(n_valid))

        # Smooth truncated-L1 accuracy bonus inside the inlier band (rewards 2-4mm tight alignment)
        if n_inlier >= 8:
            abs_err = err[inlier].abs()
            tight_acc = float((1.0 - (abs_err / tau).clamp(0.0, 1.0)).mean().item())
        else:
            tight_acc = 0.0

        # Normal cosine agreement on depth inliers
        n_mask = inlier & vn
        if int(n_mask.sum().item()) >= 8:
            cos = (normals_ren[:, n_mask] * normals_obs[:, n_mask]).sum(dim=0).clamp(0.0, 1.0)
            normal_agree = float(cos.mean().item())
        else:
            normal_agree = 0.5

        # Optional occlusion-invariant bidirectional 3D coverage of the observed proposal mask:
        # measures the fraction of depth-trimmed SAM3 instance mask pixels explained in 3D by
        # this CAD pose (scaled by exact crop-to-image pixel area so small wrong CADs whose tight
        # crop misses half of a larger object's SAM3 mask are penalized accurately).
        obs_recall = 1.0
        if prop_mask_info is not None:
            pm_obj, n_obs_obj = prop_mask_info
            if n_obs_obj >= 24.0:
                pm_c = self._sample_mask_in_crop(pm_obj, crop)
                n_obs_matched_crop = float((pm_c & inlier).sum().item())
                px_area = float(((crop[2] - crop[0]) / self.crop_size) * ((crop[3] - crop[1]) / self.crop_size))
                obs_recall = float(np.clip((n_obs_matched_crop * px_area) / max(1.0, float(n_obs_obj)), 0.0, 1.0))

        # Prevent degenerate poses hiding >85% behind a table from scoring 1.0 on a sliver of pixels,
        # while allowing heavily occluded BOP targets (min_visib >= 0.10) full credit above 15% visible support.
        # Including a gentle vis_ratio term also lets poses that explain protruding 3D geometry beat
        # 180-deg flips that hide protrusions behind a flat back face.
        support_gate = min(1.0, vis_ratio / 0.15)
        depth_score = vis_inlier * (0.45 + 0.20 * normal_agree + 0.15 * tight_acc + 0.20 * vis_ratio) * support_gate
        if prop_mask_info is not None and obs_recall_weight > 0.0:
            w_rec = float(np.clip(obs_recall_weight, 0.0, 1.0))
            depth_score = depth_score * ((1.0 - w_rec) + w_rec * obs_recall)
        depth_score = float(np.clip(depth_score, 0.05, 1.0))
        return dict(
            depth_score=depth_score,
            vis_inlier=float(vis_inlier),
            normal_agree=float(normal_agree),
            vis_ratio=float(vis_ratio),
            obs_recall=float(obs_recall),
            n_valid=n_valid,
        )

    @torch.inference_mode()
    def _align_z_along_ray(
        self,
        mesh: MeshAsset,
        R: Tensor,
        t: Tensor,
        seg_mask_full: Tensor | None = None,
        base_metrics: dict[str, float] | None = None,
        prop_mask_info: tuple[Tensor, float] | None = None,
        obs_recall_weight: float = 0.0,
    ) -> tuple[Tensor, dict[str, float]]:
        """Multi-quantile ray-preserving Z snap selecting the depth shift with best geometric fit."""
        best_m = (
            base_metrics
            if base_metrics is not None
            else self.score_pose(mesh, R, t, prop_mask_info=prop_mask_info, obs_recall_weight=obs_recall_weight)
        )
        best_t = t
        if float(t[2].item()) < 20.0 or best_m["n_valid"] < 16:
            return best_t, best_m
        K_crop, crop = self._project_crop(mesh, R, t, pad_scale=1.25)
        buf = self.renderer.render_batch(mesh, R[None], t[None], K_crop[None], self.crop_size)
        mask_ren = buf["mask"][0, 0] > 0.5
        depth_ren = buf["depth"][0, 0]
        depth_obs, _, vd, _ = self._sample_obs_in_crop(crop)

        cand = mask_ren & vd
        if int(cand.sum().item()) < 16:
            return best_t, best_m

        max_shift = max(250.0, 1.8 * float(mesh.diameter))
        dz_all = depth_obs[cand] - depth_ren[cand]
        dz_in = dz_all[dz_all.abs() <= max_shift]
        if len(dz_in) < 12:
            return best_t, best_m

        # Test q25 / q50 / q75 to stay robust under both foreground occlusion (q75) and
        # small-object background table bleed (q25), plus optional DPT visible-mask median.
        shifts = torch.quantile(
            dz_in, torch.tensor([0.25, 0.50, 0.75], device=self.device)
        ).tolist()
        if seg_mask_full is not None:
            seg_c = self._sample_mask_in_crop(seg_mask_full, crop)
            seg_cand = cand & seg_c
            if int(seg_cand.sum().item()) >= 24:
                dz_seg = depth_obs[seg_cand] - depth_ren[seg_cand]
                dz_seg_in = dz_seg[dz_seg.abs() <= max_shift]
                if len(dz_seg_in) >= 12:
                    shifts.append(float(torch.median(dz_seg_in).item()))

        z0 = float(t[2].item())
        for shift in shifts:
            new_z = z0 + float(shift)
            if new_z < 40.0 or abs(float(shift)) > max_shift:
                continue
            t_cand = t * (new_z / z0)
            m_cand = self.score_pose(
                mesh, R, t_cand, prop_mask_info=prop_mask_info, obs_recall_weight=obs_recall_weight
            )
            if m_cand["depth_score"] > best_m["depth_score"]:
                best_t, best_m = t_cand, m_cand
        return best_t, best_m

    @torch.inference_mode()
    def _mean_uv_drift(self, mesh: MeshAsset, R_a: Tensor, t_a: Tensor, R_b: Tensor, t_b: Tensor) -> float:
        """Mean 2D vertex reprojection shift (px) between two camera-frame poses."""
        verts = mesh.vertices.float()
        if len(verts) > 256:
            verts = verts[torch.linspace(0, len(verts) - 1, 256, device=self.device).long()]
        ca = verts @ R_a.T + t_a[None]
        cb = verts @ R_b.T + t_b[None]
        za = ca[:, 2].clamp_min(1.0)
        zb = cb[:, 2].clamp_min(1.0)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        uva = torch.stack([fx * ca[:, 0] / za + cx, fy * ca[:, 1] / za + cy], dim=-1)
        uvb = torch.stack([fx * cb[:, 0] / zb + cx, fy * cb[:, 1] / zb + cy], dim=-1)
        return float(torch.linalg.norm(uvb - uva, dim=-1).mean().item())

    @torch.inference_mode()
    def _run_icp_loop(
        self,
        mesh: MeshAsset,
        R_start: Tensor,
        t_start: Tensor,
        *,
        outer_iters: int = 3,
        inner_iters: int = 6,
        max_points: int = 1024,
        rgb_ray_weight: float = 0.25,
        centroid_ray_anneal: bool = False,
        fine_rgb_ray_weight: float = 0.04,
        centroid_ray_weight: float = 0.20,
    ) -> tuple[Tensor, Tensor]:
        """Run projective point-to-plane Gauss-Newton ICP with linear RGB-ray 2D anchoring.

        When centroid_ray_anneal=True, fine outer stages anneal per-point ray anchoring to
        fine_rgb_ray_weight while shifting the 2D XY anchor onto the object's 3D centroid ray,
        freeing 3D rotation and Z to converge onto observed depth normals without lateral XY drift.
        """
        d_mm = float(mesh.diameter)
        R = R_start.clone()
        t = t_start.clone()
        taus = [max(25.0, 0.25 * d_mm), max(12.0, 0.12 * d_mm), max(6.0, 0.06 * d_mm)]
        if outer_iters != 3:
            taus = np.linspace(max(25.0, 0.25 * d_mm), max(6.0, 0.06 * d_mm), max(1, outer_iters)).tolist()

        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        eye6 = torch.eye(6, device=self.device, dtype=torch.float32)

        c_obj = acx = acy = None
        coarse_stages = max(1, len(taus) // 2)
        if centroid_ray_anneal and centroid_ray_weight > 0.0 and len(taus) >= 2:
            verts_f = mesh.vertices.float()
            c_obj = 0.5 * (verts_f.amin(0) + verts_f.amax(0))
            c_anc = R_start @ c_obj + t_start
            zc_anc = max(1.0, float(c_anc[2].item()))
            acx = torch.tensor([1.0, 0.0, -float(c_anc[0].item()) / zc_anc], device=self.device, dtype=torch.float32)
            acy = torch.tensor([0.0, 1.0, -float(c_anc[1].item()) / zc_anc], device=self.device, dtype=torch.float32)

        for stage_idx, tau in enumerate(taus):
            if float(t[2].item()) < 30.0:
                break
            use_fine_anneal = centroid_ray_anneal and c_obj is not None and stage_idx >= coarse_stages
            eff_ray_w = float(fine_rgb_ray_weight) if use_fine_anneal else float(rgb_ray_weight)
            eff_cen_w = float(centroid_ray_weight) if use_fine_anneal else 0.0
            K_crop, crop = self._project_crop(mesh, R, t, pad_scale=1.25)
            buf = self.renderer.render_batch(mesh, R[None], t[None], K_crop[None], self.crop_size)
            mask_ren = buf["mask"][0, 0] > 0.5
            idx_all = mask_ren.flatten().nonzero(as_tuple=False).flatten()
            if len(idx_all) < 24:
                break
            if len(idx_all) > max_points:
                pick = torch.linspace(0, len(idx_all) - 1, max_points, device=self.device).round().long()
                idx_all = idx_all[pick]

            xyz_obj_flat = buf["xyz_obj"][0].reshape(3, -1)[:, idx_all].T.contiguous()  # (N, 3)
            # Recover object-space normals from camera-space normals rendered at outer R (n_cam = n_obj @ R.T)
            n_cam_outer = buf["normal_cam"][0].reshape(3, -1)[:, idx_all].T
            n_obj_flat = F.normalize(n_cam_outer @ R, dim=-1, eps=1e-6)  # (N, 3)

            # Linear RGB-ray constraints (a_x . p = p_x - u_x * p_z = 0, a_y . p = p_y - u_y * p_z = 0):
            # zero force along the viewing ray Z, soft metric anchor against 2D RGB-to-Depth drift.
            if eff_ray_w > 0.0:
                p_anc = xyz_obj_flat @ R_start.T + t_start[None]
                z_anc = p_anc[:, 2].clamp_min(1.0)
                ux_anc = p_anc[:, 0] / z_anc
                uy_anc = p_anc[:, 1] / z_anc
                ones_n = torch.ones_like(ux_anc)
                zeros_n = torch.zeros_like(ux_anc)
                ax_all = torch.stack([ones_n, zeros_n, -ux_anc], dim=-1)
                ay_all = torch.stack([zeros_n, ones_n, -uy_anc], dim=-1)
            else:
                ax_all = ay_all = None

            for _ in range(inner_iters):
                p_cam = xyz_obj_flat @ R.T + t[None]  # (N, 3)
                n_cam = n_obj_flat @ R.T  # (N, 3)
                z_p = p_cam[:, 2]
                in_front = z_p > 30.0
                u = fx * p_cam[:, 0] / z_p.clamp_min(1.0) + cx
                v = fy * p_cam[:, 1] / z_p.clamp_min(1.0) + cy
                iu = u.round().long()
                iv = v.round().long()
                in_img = in_front & (iu >= 0) & (iu < self.w) & (iv >= 0) & (iv < self.h)
                if int(in_img.sum().item()) < 24:
                    break
                iu_c = iu.clamp(0, self.w - 1)
                iv_c = iv.clamp(0, self.h - 1)
                vd_p = self.valid_d[iv_c, iu_c] & in_img
                vn_p = self.valid_n[iv_c, iu_c]
                q_cam = self.xyz_obs[:, iv_c, iu_c].T  # (N, 3)
                n_obs = self.normals_obs[:, iv_c, iu_c].T  # (N, 3)

                diff = p_cam - q_cam  # (N, 3)
                dist3 = torch.linalg.norm(diff, dim=-1)
                cos_n = (n_cam * n_obs).sum(dim=-1)
                # Reject distance outliers & opposite-facing normals (when observed normal is valid)
                good = vd_p & (dist3 <= tau) & ((~vn_p) | (cos_n >= 0.30))
                if int(good.sum().item()) < 20:
                    break

                pg = p_cam[good]
                dg = diff[good]
                vn_g = vn_p[good]
                # Use observed target plane normal where valid (exact linearization wrt pose update)
                ng = torch.where(vn_g[:, None], n_obs[good], n_cam[good])
                r_pl = (ng * dg).sum(dim=-1)  # (M,)

                # Huber IRLS weight on point-to-plane residual
                delta = 0.5 * tau
                w_pl = delta / torch.maximum(torch.full_like(r_pl, delta), r_pl.abs())

                # Point-to-plane Jacobian: J_pl = [p x n, s_len * n]
                s_len = max(50.0, d_mm)
                pxn = torch.cross(pg, ng, dim=-1)
                J_pl = torch.cat([pxn, ng * s_len], dim=-1)  # (M, 6)
                H = (J_pl * w_pl[:, None]).T @ J_pl
                g = (J_pl * (w_pl * r_pl)[:, None]).sum(dim=0)

                # Linear RGB-ray 2D anchor prior (holds 2D projection locked to RGB while Z stays free)
                if ax_all is not None and ay_all is not None:
                    w_ray = eff_ray_w * w_pl
                    for a_vec in (ax_all[good], ay_all[good]):
                        r_a = (a_vec * pg).sum(dim=-1)
                        J_a = torch.cat([torch.cross(pg, a_vec, dim=-1), a_vec * s_len], dim=-1)
                        H = H + (J_a * w_ray[:, None]).T @ J_a
                        g = g + (J_a * (w_ray * r_a)[:, None]).sum(dim=0)

                # Rotation-free 3D centroid RGB-ray anchor on fine stages (locks XY center, frees R and Z)
                if eff_cen_w > 0.0 and c_obj is not None and acx is not None and acy is not None:
                    c_cur = R @ c_obj + t
                    wc = eff_cen_w * float(w_pl.sum().item())
                    for a_c in (acx, acy):
                        r_c = (a_c * c_cur).sum()
                        J_c = torch.cat([torch.cross(c_cur, a_c, dim=-1), a_c * s_len], dim=-1)
                        H = H + wc * torch.outer(J_c, J_c)
                        g = g + (wc * r_c) * J_c

                # Weak point-to-point stabilizer prevents tangential drift on flat/cylindrical parts
                w_p2p = 0.04 * w_pl
                px, py, pz = pg.unbind(dim=-1)
                zeros = torch.zeros_like(px)
                J0 = torch.stack([zeros, pz, -py, torch.full_like(px, s_len), zeros, zeros], dim=-1)
                J1 = torch.stack([-pz, zeros, px, zeros, torch.full_like(px, s_len), zeros], dim=-1)
                J2 = torch.stack([py, -px, zeros, zeros, zeros, torch.full_like(px, s_len)], dim=-1)
                for Ja, ra in ((J0, dg[:, 0]), (J1, dg[:, 1]), (J2, dg[:, 2])):
                    H = H + (Ja * w_p2p[:, None]).T @ Ja
                    g = g + (Ja * (w_p2p * ra)[:, None]).sum(dim=0)

                lam = max(1.0, 1e-2 * float(H.diag().mean().item()))
                try:
                    dx = -torch.linalg.solve(H + lam * eye6, g)
                except RuntimeError:
                    break
                if not torch.isfinite(dx).all():
                    break
                dw = dx[:3]
                dv = dx[3:] * s_len
                ang = float(torch.linalg.norm(dw).item())
                step_t = float(torch.linalg.norm(dv).item())
                if ang > 0.20:
                    dw = dw * (0.20 / ang)
                if step_t > max(25.0, 0.25 * d_mm):
                    dv = dv * (max(25.0, 0.25 * d_mm) / step_t)
                dR = _so3_exp(dw)
                R = dR @ R
                t = dR @ t + dv
                if ang < 1e-4 and step_t < 0.05:
                    break
        return R, t

    @torch.inference_mode()
    def refine_pose(
        self,
        mesh: MeshAsset,
        R_init: np.ndarray,
        t_init: np.ndarray,
        *,
        seg_mask_full: Tensor | None = None,
        prop_mask_info: tuple[Tensor, float] | None = None,
        obs_recall_weight: float = 0.0,
        outer_iters: int = 4,
        inner_iters: int = 6,
        max_points: int = 1024,
        run_icp: bool = True,
        check_flips: bool = False,
        rescue_flips: bool = False,
        rgb_ray_weight: float = 0.15,
        centroid_ray_anneal: bool = False,
        max_uv_drift_px: float = 6.0,
        max_rot_deg: float = 18.0,
    ) -> dict:
        """Run multi-quantile ray Z-snap + RGB-ray-anchored point-to-plane GPU ICP with safe rollback."""
        R0 = torch.as_tensor(R_init, device=self.device, dtype=torch.float32).reshape(3, 3)
        t0 = torch.as_tensor(t_init, device=self.device, dtype=torch.float32).reshape(3)
        base_metrics = self.score_pose(
            mesh, R0, t0, prop_mask_info=prop_mask_info, obs_recall_weight=obs_recall_weight
        )
        if not run_icp or base_metrics["n_valid"] < 16:
            return dict(
                R=np.asarray(R_init, dtype=np.float64),
                t=np.asarray(t_init, dtype=np.float64),
                accepted=False,
                **base_metrics,
            )

        d_mm = float(mesh.diameter)
        # 1) Multi-quantile ray-preserving Z snap
        best_t, best_m = self._align_z_along_ray(
            mesh, R0, t0,
            seg_mask_full=seg_mask_full,
            base_metrics=base_metrics,
            prop_mask_info=prop_mask_info,
            obs_recall_weight=obs_recall_weight,
        )
        best_R = R0

        # 2) RGB-ray-anchored projective point-to-plane ICP
        R, t = self._run_icp_loop(
            mesh, best_R, best_t,
            outer_iters=outer_iters, inner_iters=inner_iters, max_points=max_points,
            rgb_ray_weight=rgb_ray_weight, centroid_ray_anneal=centroid_ray_anneal,
        )
        max_total_shift = max(120.0, 0.85 * d_mm)
        if float(torch.linalg.norm(t - best_t).item()) <= max_total_shift and float(t[2].item()) >= 40.0:
            uv_drift = self._mean_uv_drift(mesh, best_R, best_t, R, t)
            rel = R @ best_R.T
            rot_deg = float(torch.rad2deg(torch.acos(((rel.trace() - 1.0) * 0.5).clamp(-1.0, 1.0))).item())
            if uv_drift <= max_uv_drift_px and rot_deg <= max_rot_deg:
                icp_metrics = self.score_pose(
                    mesh, R, t, prop_mask_info=prop_mask_info, obs_recall_weight=obs_recall_weight
                )
                if icp_metrics["depth_score"] > best_m["depth_score"] + 0.005:
                    best_R, best_t, best_m = R, t, icp_metrics

        # 3) Optional 180-deg principal-axis flip verification / strict bad-pose rescue about mesh AABB center
        do_flips = (
            (check_flips and (best_m["depth_score"] < 0.92 or best_m["vis_ratio"] < 0.95))
            or (rescue_flips and best_m["depth_score"] < 0.62)
        )
        if do_flips:
            verts = mesh.vertices.float()
            aabb_center = 0.5 * (verts.amin(0) + verts.amax(0))
            flip_mats = (
                torch.diag(torch.tensor([1.0, -1.0, -1.0], device=self.device)),
                torch.diag(torch.tensor([-1.0, 1.0, -1.0], device=self.device)),
                torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=self.device)),
            )
            anchor_R, anchor_t = best_R.clone(), best_t.clone()
            best_flip_cand = None
            best_flip_sc = best_m["depth_score"] - 0.05
            for F_mat in flip_mats:
                R_f = anchor_R @ F_mat
                t_f0 = anchor_t + anchor_R @ (aabb_center - F_mat @ aabb_center)
                t_f, m_f = self._align_z_along_ray(
                    mesh, R_f, t_f0, seg_mask_full=None,
                    prop_mask_info=prop_mask_info, obs_recall_weight=obs_recall_weight,
                )
                if m_f["depth_score"] > best_flip_sc:
                    best_flip_sc = m_f["depth_score"]
                    best_flip_cand = (R_f, t_f)
            if best_flip_cand is not None:
                R_f, t_f = self._run_icp_loop(
                    mesh, best_flip_cand[0], best_flip_cand[1],
                    outer_iters=max(2, outer_iters - 1), inner_iters=inner_iters, max_points=max_points,
                    rgb_ray_weight=0.05 if rescue_flips and not check_flips else 0.0,
                )
                if float(torch.linalg.norm(t_f - anchor_t).item()) <= max_total_shift and float(t_f[2].item()) >= 40.0:
                    m_f = self.score_pose(
                        mesh, R_f, t_f, prop_mask_info=prop_mask_info, obs_recall_weight=obs_recall_weight
                    )
                    min_gain = 0.025 if check_flips else 0.15
                    min_abs = 0.0 if check_flips else 0.78
                    if m_f["depth_score"] > best_m["depth_score"] + min_gain and m_f["depth_score"] >= min_abs:
                        best_R, best_t, best_m = R_f, t_f, m_f

        accepted = best_t is not t0 or best_R is not R0
        return dict(
            R=best_R.cpu().numpy().astype(np.float64),
            t=best_t.cpu().numpy().astype(np.float64),
            accepted=bool(accepted),
            **best_m,
        )

    @torch.inference_mode()
    def refine_multi_hypotheses(
        self,
        mesh: MeshAsset,
        candidates: Sequence[dict],
        *,
        seg_mask_full: Tensor | None = None,
        prop_mask_info: tuple[Tensor, float] | None = None,
        obs_recall_weight: float = 0.0,
        outer_iters: int = 4,
        inner_iters: int = 6,
        max_points: int = 1024,
        run_icp: bool = True,
        depth_logit_weight: float = 2.5,
        switch_margin: float = 0.15,
        min_depth_gain: float = 0.03,
    ) -> dict:
        """Refine post-PnP diverse candidates with GPU ICP and select by joint RGB-D log-likelihood.

        Candidate 0 is the RGB winner. Additional candidates (surviving refined modes or close
        discrete flips) only overturn Candidate 0 when they improve BOTH joint RGB-D score by
        switch_margin AND post-ICP depth_score by min_depth_gain (protecting symmetric objects).
        """
        if not candidates:
            raise ValueError("Expected at least one candidate pose")
        results = []
        joint_scores = []
        for idx, cand in enumerate(candidates):
            is_flip = bool(cand.get("is_flip", False))
            res = self.refine_pose(
                mesh,
                cand["R"],
                cand["t"],
                seg_mask_full=seg_mask_full if idx == 0 else None,
                prop_mask_info=prop_mask_info,
                obs_recall_weight=obs_recall_weight,
                outer_iters=outer_iters,
                inner_iters=inner_iters,
                max_points=max_points,
                run_icp=run_icp,
                check_flips=False,
                rgb_ray_weight=0.05 if is_flip else 0.15,
                max_uv_drift_px=12.0 if is_flip else 6.0,
                max_rot_deg=20.0 if is_flip else 18.0,
            )
            rgb_logit = float(cand["rgb_logit"])
            j_sc = rgb_logit + float(depth_logit_weight) * float(np.log(max(0.05, res["depth_score"])))
            results.append(res)
            joint_scores.append(j_sc)

        win_idx = 0
        best_j = joint_scores[0]
        base_d = results[0]["depth_score"]
        for idx in range(1, len(results)):
            if (
                joint_scores[idx] > best_j
                and joint_scores[idx] > joint_scores[0] + float(switch_margin)
                and results[idx]["depth_score"] > base_d + float(min_depth_gain)
            ):
                best_j = joint_scores[idx]
                win_idx = idx
        out = dict(results[win_idx])
        out["winner_idx"] = win_idx
        out["winner_rgb_logit"] = float(candidates[win_idx]["rgb_logit"])
        return out

    @torch.inference_mode()
    def nms_3d_surface(
        self,
        predictions: Sequence[dict],
        meshes: dict[int, MeshAsset],
        models: dict[int, dict],
        *,
        vis_inliers: Sequence[float] | None = None,
        ratio: float = 0.25,
        same_class: str = "diameter",
        overlap_thresh: float = 0.50,
        superset_ratio: float = 1.35,
        superset_vi_min: float = 0.85,
        superset_score_ratio: float = 0.50,
        render_side: int = 160,
    ) -> list[dict]:
        """Rigid-body 3D observed-surface exclusion & superset NMS in camera coordinates.

        Renders all frame predictions once at low resolution (render_side) to identify the exact
        observed 3D surface pixels each prediction explains within tau = max(10mm, 0.05*d):
        1. Superset dominance: if a verified larger CAD A (vis_inlier >= superset_vi_min,
           score_A >= superset_score_ratio * score_B) explains >= superset_ratio x more observed
           3D surface pixels than B and covers >= overlap_thresh of B's surface, B is a sub-part
           sitting on A's body and is suppressed.
        2. Greedy exclusion: suppresses any lower-scoring candidate colliding in 3D center distance
           (matching nms_3d_cross_object) OR sharing >= overlap_thresh of explained observed 3D
           surface pixels with an already-kept solid object.
        """
        if same_class not in ("diameter", "oriented", "off"):
            raise ValueError(f"Unknown same-class NMS mode: {same_class}")
        n = len(predictions)
        if n <= 1:
            return list(predictions)

        side = max(32, int(render_side))
        s = float(side) / float(max(self.h, self.w))
        hs = max(1, int(round(self.h * s)))
        ws = max(1, int(round(self.w * s)))
        d_np = self.depth_mm.detach().cpu().numpy()
        d_small = cv2.resize(d_np, (ws, hs), interpolation=cv2.INTER_NEAREST)
        d_pad = np.zeros((side, side), dtype=np.float32)
        d_pad[:hs, :ws] = d_small
        d_t = torch.as_tensor(d_pad, device=self.device, dtype=torch.float32)
        vd_t = torch.isfinite(d_t) & (d_t >= 50.0) & (d_t <= 10000.0)

        K_s = self.K.clone()
        K_s[0] *= s
        K_s[1] *= s

        inliers = np.zeros((n, hs, ws), dtype=bool)
        areas = np.zeros((n,), dtype=np.float32)
        vis_inl_arr = (
            np.asarray(vis_inliers, dtype=np.float32)
            if vis_inliers is not None
            else np.zeros((n,), dtype=np.float32)
        )

        by_oid: dict[int, list[int]] = {}
        for idx, row in enumerate(predictions):
            t_arr = np.asarray(row["t"], dtype=np.float64).reshape(3)
            R_arr = np.asarray(row["R"], dtype=np.float64).reshape(3, 3)
            if t_arr[2] >= 20.0 and np.isfinite(t_arr).all() and np.isfinite(R_arr).all():
                by_oid.setdefault(int(row["obj_id"]), []).append(idx)

        for oid, idxs in by_oid.items():
            mesh = meshes[oid]
            R_b = torch.as_tensor(
                np.stack([np.asarray(predictions[i]["R"], dtype=np.float32).reshape(3, 3) for i in idxs]),
                device=self.device,
                dtype=torch.float32,
            )
            t_b = torch.as_tensor(
                np.stack([np.asarray(predictions[i]["t"], dtype=np.float32).reshape(3) for i in idxs]),
                device=self.device,
                dtype=torch.float32,
            )
            K_b = K_s[None].expand(len(idxs), 3, 3)
            buf = self.renderer.render_batch(mesh, R_b, t_b, K_b, side)
            tau = max(10.0, 0.05 * float(mesh.diameter))
            fg_valid = (buf["mask"][:, 0] > 0.5) & vd_t[None]
            err = d_t[None] - buf["depth"][:, 0]
            inl = fg_valid & (err.abs() <= tau)
            inl_np = inl[:, :hs, :ws].cpu().numpy()
            if vis_inliers is None:
                vis_exp = fg_valid & (~(err < -tau))
                n_inl_b = inl[:, :hs, :ws].flatten(1).sum(1).float()
                n_exp_b = vis_exp[:, :hs, :ws].flatten(1).sum(1).float().clamp_min(1.0)
                vi_b = (n_inl_b / n_exp_b).cpu().numpy()
            else:
                vi_b = None
            for li, idx in enumerate(idxs):
                inliers[idx] = inl_np[li]
                areas[idx] = float(inl_np[li].sum())
                if vi_b is not None:
                    vis_inl_arr[idx] = float(vi_b[li])

        flat = inliers.reshape(n, -1).astype(np.float32)
        inter = flat @ flat.T
        scores = np.asarray([float(p["score"]) for p in predictions], dtype=np.float64)

        suppressed_by_super = np.zeros(n, dtype=bool)
        if superset_ratio > 0.0 and overlap_thresh > 0.0:
            for b in range(n):
                if areas[b] < 8.0:
                    continue
                for a in range(n):
                    if a == b or areas[a] < superset_ratio * areas[b]:
                        continue
                    if (
                        inter[a, b] / areas[b] >= overlap_thresh
                        and vis_inl_arr[a] >= superset_vi_min
                        and scores[a] >= superset_score_ratio * scores[b]
                    ):
                        suppressed_by_super[b] = True
                        break

        order = sorted(range(n), key=lambda i: -scores[i])
        kept_idx: list[int] = []
        for i in order:
            if suppressed_by_super[i]:
                continue
            cand = predictions[i]
            t_c = np.asarray(cand["t"], dtype=np.float64).reshape(3)
            d_c = float(models[cand["obj_id"]]["diameter"])
            conflict = False
            for j in kept_idx:
                prev = predictions[j]
                if prev["obj_id"] == cand["obj_id"] and same_class != "diameter":
                    if same_class != "off":
                        model = models[cand["obj_id"]]
                        size = np.array([model[f"size_{a}"] for a in "xyz"], float)
                        if not np.all(size > 0):
                            raise ValueError("Oriented NMS needs positive CAD extents")
                        center = np.array([model[f"min_{a}"] for a in "xyz"]) + size / 2
                        rotation = np.asarray(prev["R"], dtype=np.float64).reshape(3, 3)
                        delta = (
                            t_c - np.asarray(prev["t"], dtype=np.float64).reshape(3)
                            + (np.asarray(cand["R"], dtype=np.float64).reshape(3, 3) - rotation) @ center
                        )
                        dist_o = float(np.linalg.norm((rotation.T @ delta) * (size.max() / size)))
                        if dist_o < ratio * d_c:
                            conflict = True
                            break
                else:
                    dist = float(np.linalg.norm(t_c - np.asarray(prev["t"], dtype=np.float64).reshape(3)))
                    d_min = min(d_c, float(models[prev["obj_id"]]["diameter"]))
                    if dist < ratio * d_min:
                        conflict = True
                        break
                if overlap_thresh > 0.0 and areas[i] >= 8.0 and areas[j] >= 8.0:
                    if inter[i, j] / areas[i] >= overlap_thresh or inter[i, j] / areas[j] >= overlap_thresh:
                        conflict = True
                        break
            if not conflict:
                kept_idx.append(i)
        return [predictions[i] for i in kept_idx]
