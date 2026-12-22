"""Canonical multi-view CAD template rendering for Metric6D."""

from __future__ import annotations

import logging
import os

import torch
from torch import Tensor

from metric6d.renderer import BatchMeshRenderer, MeshAsset


@torch.no_grad()
def render_object_views(
    renderer: BatchMeshRenderer,
    mesh: MeshAsset,
    rotations: Tensor,
    view_size: int = 224,
    *,
    batch_size: int = 16,
    obj_id=None,
    release_cache=None,
    return_normals: bool = False,
):
    """Render canonical object views for offline/online CAD template banks."""
    if batch_size < 1:
        raise ValueError("Expected a positive render batch size")
    center = (mesh.vertices.amin(0) + mesh.vertices.amax(0)) / 2
    t = -(rotations @ center)
    t[:, 2] += 2.2 * mesh.diameter
    # f * diameter / distance = 0.75 * view_size at the object center.
    f, c = 2.2 * 0.75 * view_size, (view_size - 1) / 2
    K = center.new_tensor([[f, 0, c], [0, f, c], [0, 0, 1]])
    # Bound geometry as well as pixel work; nvdiffrast allocates native
    # per-view scratch buffers outside PyTorch's caching allocator.
    complexity = max(1, len(mesh.faces), len(mesh.vertices))
    limit = min(batch_size, max(1, 1_000_000 // complexity))
    chunks = []
    norm_chunks = []
    mask_chunks = []
    start = 0
    while start < len(rotations):
        end = min(start + limit, len(rotations))
        try:
            buf = renderer.render_batch(mesh, rotations[start:end], t[start:end], K, view_size)
            rgb = buf["rgb"]
            if return_normals:
                n_cam = buf["normal_cam"]
                msk = buf["mask"]
        except RuntimeError as exc:
            message = str(exc).lower()
            if not (
                isinstance(exc, torch.cuda.OutOfMemoryError)
                or "cuda out of memory" in message
                or ("cuda error: 2[" in message and "cudamalloc" in message)
            ):
                raise
            size = end - start
            free = torch.cuda.mem_get_info(rotations.device)[0] if rotations.is_cuda else None
            logging.warning(
                "Render OOM rank=%s obj_id=%s vertices=%d faces=%d views=%d "
                "free_bytes=%s retry_views=%d",
                os.getenv("RANK", "0"),
                obj_id,
                len(mesh.vertices),
                len(mesh.faces),
                size,
                free,
                size // 2,
            )
            if size == 1:
                raise
            limit = size // 2
        else:
            chunks.append(rgb)
            if return_normals:
                norm_chunks.append(n_cam)
                mask_chunks.append(msk)
            start = end
            continue
        if release_cache is not None:
            release_cache()
        if rotations.is_cuda:
            renderer.reset_after_oom(rotations.device)
    rgb_all = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
    if return_normals:
        norm_all = norm_chunks[0] if len(norm_chunks) == 1 else torch.cat(norm_chunks)
        mask_all = mask_chunks[0] if len(mask_chunks) == 1 else torch.cat(mask_chunks)
        return rgb_all, norm_all, mask_all
    return rgb_all
