"""Small, non-differentiable CPU rasterizer for geometry checks without CUDA."""

import numpy as np
import torch


def _rasterize(cam, K, faces, attrs, h, w):
    proj = cam @ K.T
    if np.any(proj[:, 2] <= 0):
        raise ValueError("CPU reference requires all vertices in front of the camera")
    uv = proj[:, :2] / proj[:, 2:]
    triangles = uv[faces]
    lo = np.maximum(np.ceil(triangles.min(1)), 0).astype(int)
    hi = np.minimum(np.floor(triangles.max(1)), [w - 1, h - 1]).astype(int)
    sizes = np.maximum(hi - lo + 1, 0)
    ends = sizes.prod(1).cumsum()
    depth = np.full(h * w, np.inf)
    output = np.zeros((h * w, attrs.shape[1]), np.float32)
    # Vectorize over pixels in triangle bounding boxes, bounding peak memory
    # even if a few projected triangles cover the entire crop.
    for start in range(0, ends[-1], 131072):
        offsets = np.arange(start, min(start + 131072, ends[-1]))
        ids = np.searchsorted(ends, offsets, side="right")
        dy, dx = np.divmod(offsets - np.where(ids == 0, 0, ends[ids - 1]), sizes[ids, 0])
        x, y = lo[ids].T + [dx, dy]
        a, b, c = triangles[ids].transpose(1, 2, 0)
        ux, uy = b - a
        vx, vy = c - a
        px, py = np.stack((x, y)) - a
        det = ux * vy - uy * vx
        with np.errstate(invalid="ignore", divide="ignore"):
            u, v = (px * vy - py * vx) / det, (ux * py - uy * px) / det
            weights = np.stack((1 - u - v, u, v), axis=1)
        inside = (weights >= 0).all(1)
        pixels = (y * w + x)[inside]
        vertices = faces[ids[inside]]
        weights = weights[inside] / proj[vertices, 2]
        z = 1 / weights.sum(1)
        np.minimum.at(depth, pixels, z)
        nearest = z == depth[pixels]
        bary = weights[nearest] * z[nearest, None]
        output[pixels[nearest]] = np.einsum("ij,ijk->ik", bary, attrs[vertices[nearest]])
    return output.reshape(h, w, -1), np.isfinite(depth).reshape(1, h, w)


def rasterize_cpu(cam, K, faces, attrs, h, w):
    values, masks = zip(*(_rasterize(c, k, faces.numpy(), attrs.numpy(), h, w)
                           for c, k in zip(cam.detach().numpy(), K.detach().numpy())))
    return torch.from_numpy(np.stack(values)), torch.from_numpy(np.stack(masks))
