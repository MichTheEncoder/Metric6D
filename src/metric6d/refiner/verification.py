"""Frozen final-pose verification. Inputs and output are in the first camera frame."""

import numpy as np
import torch
from torch.nn import functional as F

from metric6d.renderer import compute_crop_intrinsics
from .matching import _crop, _image, _project_box, reciprocal_edge_match
from .model import _render_geom_kwargs
from .mv_pnp import solve_mv_pnp


def view_quality(logits, segmentation, silhouette):
    """Pool scorer logits and DPT soft Dice using only nonempty CAD views."""
    mask = F.interpolate(silhouette.float(), size=segmentation.shape[-2:], mode="area")
    mass = mask.flatten(1).sum(1)
    overlap = (mask * segmentation).flatten(1).sum(1)
    dice = 2 * overlap / (mass + segmentation.flatten(1).sum(1)).clamp_min(1e-6)
    valid = mass > 0
    n = valid.sum().clamp_min(1)
    logits = logits.reshape(-1).masked_fill(~valid, 0)
    avg = (logits.sum() / n).sigmoid() * valid.any()
    gated = ((logits * dice).sum() / dice.sum().clamp_min(1e-6)).sigmoid()
    return torch.stack([avg, dice.sum() / n, torch.where(dice.sum() > 0, gated, avg)])


class FinalPoseVerifier:
    """Reuse the two dense branches and the scorer in a single batched rig pass."""

    def __init__(self, model, renderer, images, Ks, Ts, size=256):
        self.model, self.renderer, self.size = model, renderer, size
        device = next(model.parameters()).device
        self.images = [_image(im, device) for im in images]
        self.Ks = np.stack(Ks)
        self.Ts = np.stack(Ts) @ np.linalg.inv(Ts[0])
        self.K = torch.as_tensor(self.Ks, device=device, dtype=torch.float32)
        self.T = torch.as_tensor(self.Ts, device=device, dtype=torch.float32)

    @torch.inference_mode()
    def __call__(self, mesh, R, t):
        rot = self.T[:, :3, :3] @ torch.as_tensor(R).to(self.T)
        trans = self.T[:, :3, :3] @ torch.as_tensor(t).to(self.T).reshape(3) + self.T[:, :3, 3]
        boxes = torch.stack([_project_box(mesh.vertices, r[None], p[None], k, img)
                             for r, p, k, img in zip(rot, trans, self.K, self.images, strict=True)])
        K, crops = compute_crop_intrinsics(self.K, boxes, self.size, 1.3)
        real = torch.cat([_crop(img, b, self.size) for img, b in zip(self.images, crops)])
        buf = self.renderer.render_batch(mesh, rot, trans, K, self.size)
        with torch.autocast(real.device.type, dtype=torch.bfloat16, enabled=real.is_cuda):
            out = self.model.forward_pair(real, buf["rgb"], **_render_geom_kwargs(self.model, buf))
        seg = out["seg_logits"].float().sigmoid()
        quality = view_quality(out["score_logit"].float(), seg, buf["mask"])
        uv, xyz = [], []
        for i, crop in enumerate(crops):
            xy, points, _ = reciprocal_edge_match(
                out["feat_real"][i].float(), out["feat_render"][i].float(),
                buf["edge_mask"][i], buf["xyz_obj"][i], seg[i])
            uv.append((crop[:2] + xy * ((crop[2:] - crop[:2]) / self.size)).cpu().numpy())
            xyz.append(points.cpu().numpy())
        pose = solve_mv_pnp(uv, xyz, self.Ks, self.Ts, R, t)
        accepted = pose.success and np.linalg.norm(pose.t - t) <= max(
            2.5 * mesh.diameter, 0.5 * np.linalg.norm(t))
        prob, dice, gated = quality.tolist()
        return dict(prob=prob, dice=dice, gated=gated, inliers=pose.num_inliers,
                    matches=sum(map(len, uv)), accepted=bool(accepted),
                    R=(pose.R if accepted else R).tolist(), t=(pose.t if accepted else t).tolist())
