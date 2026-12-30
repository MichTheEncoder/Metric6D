"""Batched CAD rendering with OpenCV intrinsics and integer pixel centers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    import trimesh

Size = int | tuple[int, int]


def _hw(size: Size) -> tuple[int, int]:
    h, w = (size, size) if isinstance(size, int) else size
    if min(h, w) <= 0:
        raise ValueError("Image dimensions must be positive")
    return h, w


def compute_crop_intrinsics(
    K: Tensor | np.ndarray, bbox_xyxy: Tensor | np.ndarray, out_size: Size, pad_scale: float | Tensor = 1.4
) -> tuple[Tensor, Tensor] | tuple[np.ndarray, np.ndarray]:
    """Center a square crop with scalar or per-box padding, then resize to (height, width)."""
    h, w = _hw(out_size)
    matrix = torch.as_tensor(K)
    if not matrix.is_floating_point():
        matrix = matrix.float()
    box = torch.as_tensor(bbox_xyxy, dtype=matrix.dtype, device=matrix.device)
    span = box[..., 2:] - box[..., :2]
    if isinstance(pad_scale, Tensor):
        pad_scale = pad_scale.to(matrix).broadcast_to(box.shape[:-1]).unsqueeze(-1)
    if ((span <= 0) | (pad_scale <= 0)).any():
        raise ValueError("Expected positive box dimensions and padding")
    side = pad_scale * span.amax(dim=-1, keepdim=True)
    start = box[..., :2] + (span - side) / 2
    crop = torch.cat((start, start + side), dim=-1)
    scale = matrix.new_tensor([w, h]) / side
    affine = torch.diag_embed(torch.cat((scale, torch.ones_like(side)), -1))
    affine[..., :2, 2] = -start * scale
    result = affine @ matrix
    if isinstance(K, Tensor):
        return result, crop
    return result.numpy(), crop.numpy()


@dataclass
class MeshAsset:
    """Object-space geometry, RGB in [0, 1], diameter in vertex units."""

    vertices: Tensor
    faces: Tensor
    vertex_normals: Tensor
    vertex_colors: Tensor
    diameter: float
    uvs: Tensor | None = None
    texture: Tensor | None = None  # (1, H, W, 3) uint8, bottom-to-top for OpenGL UVs


def _extract_uv_texture(mesh: trimesh.Trimesh, max_texture_size: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract vertex UVs and a vertically flipped uint8 RGB texture map if available."""
    visual = getattr(mesh, "visual", None)
    if visual is None or getattr(visual, "kind", None) != "texture":
        return None, None
    uv = getattr(visual, "uv", None)
    if uv is None:
        return None, None
    uv = np.asarray(uv, dtype=np.float32)
    if uv.ndim != 2 or uv.shape != (len(mesh.vertices), 2) or not np.isfinite(uv).all():
        return None, None
    material = getattr(visual, "material", None)
    if material is None:
        return None, None
    image = getattr(material, "image", None)
    if image is None:
        image = getattr(material, "baseColorTexture", None)
    if image is None:
        return None, None
    from PIL import Image

    rgb_img = image.convert("RGB")
    if max_texture_size > 0 and max(rgb_img.size) > max_texture_size:
        rgb_img = rgb_img.copy()
        rgb_img.thumbnail((max_texture_size, max_texture_size), Image.Resampling.LANCZOS)
    tex = np.asarray(rgb_img, dtype=np.uint8)
    factor = getattr(material, "baseColorFactor", None)
    if factor is not None:
        tint = np.asarray(factor, dtype=np.float32).reshape(-1)[:3]
        if tint.size == 3 and np.isfinite(tint).all():
            if tint.max() > 1.0:
                tint = tint / 255.0
            if not np.allclose(tint, 1.0, atol=1e-3):
                tex = np.clip(np.rint(tex.astype(np.float32) * tint), 0, 255).astype(np.uint8)
    # Flip vertically once so OpenGL/OBJ v=0 (bottom) aligns directly with tex row 0.
    tex = np.ascontiguousarray(tex[::-1])[None]
    return np.ascontiguousarray(uv), tex


def _diameter(vertices: np.ndarray) -> float:
    from scipy.spatial import ConvexHull, QhullError
    from scipy.spatial.distance import cdist

    try:
        vertices = vertices[ConvexHull(vertices).vertices]
    except QhullError:  # Planar meshes also have a well-defined diameter.
        pass
    # Bound temporary memory for dense CAD hulls.
    step = max(1, 2**20 // len(vertices))
    return float(
        max(cdist(vertices[i : i + step], vertices).max() for i in range(0, len(vertices), step))
    )


def load_mesh_asset(
    path_or_trimesh: str | Path | trimesh.Trimesh, device: str | torch.device = "cuda",
    *, diameter: float | None = None, max_texture_size: int = 1024,
) -> MeshAsset:
    """Load a triangle mesh once and put contiguous attributes on the render device."""
    import trimesh

    mesh = path_or_trimesh
    if isinstance(mesh, (str, Path)):
        mesh = trimesh.load(mesh, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("Expected a non-empty triangle mesh")
    uv_np, tex_np = _extract_uv_texture(mesh, max_texture_size)
    if uv_np is not None and tex_np is not None:
        # Preserve exact bilinear vertex colors alongside the UV texture map.
        rgb = tex_np[0]  # (H, W, 3) bottom-to-top -> v=0 is row 0, v=1 is row H-1
        h_t, w_t = rgb.shape[:2]
        u_c, v_c = np.clip(uv_np, 0.0, 1.0).T
        xy = np.column_stack((u_c * (w_t - 1), v_c * (h_t - 1)))
        x0, y0 = xy.astype(int).T
        x1, y1 = np.minimum(x0 + 1, w_t - 1), np.minimum(y0 + 1, h_t - 1)
        dx, dy = (xy - np.floor(xy)).T[..., None]
        bot = rgb[y0, x0] * (1.0 - dx) + rgb[y0, x1] * dx
        top = rgb[y1, x0] * (1.0 - dx) + rgb[y1, x1] * dx
        vc = np.rint(bot * (1.0 - dy) + top * dy).astype(np.uint8)
    else:
        visual = mesh.visual
        if visual.kind == "texture":
            try:
                visual = visual.to_color()
            except Exception:
                colors = None
                mat = getattr(visual, "material", None)
                if mat is not None and hasattr(mat, "to_color"):
                    colors = mat.to_color(getattr(visual, "uv", None))
                if colors is None:
                    colors = np.full((len(mesh.vertices), 4), 180, dtype=np.uint8)
                visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=colors)
        vc = getattr(visual, "vertex_colors", None)
        if vc is None or len(vc) != len(mesh.vertices):
            vc = np.full((len(mesh.vertices), 3), 180, dtype=np.uint8)
        else:
            vc = np.asarray(vc)[..., :3]

    def tensor(array: np.ndarray, dtype: torch.dtype = torch.float32) -> Tensor:
        return torch.tensor(np.array(array, order="C"), device=device, dtype=dtype)

    return MeshAsset(
        tensor(mesh.vertices),
        tensor(mesh.faces, torch.int32),
        tensor(mesh.vertex_normals),
        tensor(vc) / 255,
        _diameter(mesh.vertices) if diameter is None else diameter,
        uvs=None if uv_np is None else tensor(uv_np),
        texture=None if tex_np is None else tensor(tex_np, torch.uint8),
    )


def _clip_coordinates(cam: Tensor, K: Tensor, h: int, w: int) -> Tensor:
    """Map camera vertices to GL clip space without dividing by z before clipping."""
    u_z, v_z, z = (cam @ K.transpose(-1, -2)).unbind(-1)
    # GL samples at half-integers. Flip rows back only after interpolation.
    x = (2 * u_z + z) / w - z
    y = z - (2 * v_z + z) / h
    far = 1.1 * z.detach().amax(dim=1, keepdim=True).clamp_min(1e-6)
    near = torch.maximum(0.5 * z.detach().amin(dim=1, keepdim=True), far * 1e-5)
    z_clip = ((far + near) * z - 2 * far * near) / (far - near)
    return torch.stack((x, y, z_clip, z), -1).contiguous()


def _edges(mask: Tensor, depth: Tensor, normals: Tensor) -> Tensor:
    """Foreground side of silhouette plus relative depth and normal discontinuities."""
    binary = F.pad(mask.float(), (1, 1, 1, 1))
    gradient = F.max_pool2d(binary, 3, 1) + F.max_pool2d(-binary, 3, 1)
    sobel = depth.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    kernels = torch.stack((sobel, sobel.T)).unsqueeze(1)
    b, _, h, w = depth.shape
    fields = torch.cat((depth, normals), 1).reshape(-1, 1, h, w)
    deriv = F.conv2d(fields, kernels, padding=1).reshape(b, 4, 2, h, w)
    magnitude = deriv.square().sum(dim=2)
    sharp_depth = magnitude[:, :1] > (0.01 * depth).square()
    sharp_normal = magnitude[:, 1:].sum(1, keepdim=True) > 0.2**2
    return mask & ((gradient > 0) | sharp_depth | sharp_normal)


class BatchMeshRenderer:
    """Reuse a CUDA context across batches of poses for the same CAD asset."""

    def __init__(self, device: str | torch.device = "cuda") -> None:
        if torch.device(device).type == "cpu":
            self.dr = None
            return
        import nvdiffrast.torch as dr

        self.dr = dr
        self.context = dr.RasterizeCudaContext(device=torch.device(device))

    def reset_after_oom(self, device):
        """Discard the native rasterizer workspace before retrying a smaller batch."""
        if self.dr is not None:
            self.context = None
            torch.cuda.empty_cache()
            self.context = self.dr.RasterizeCudaContext(device=device)

    @torch.autocast("cuda", enabled=False)
    def render_batch(
        self, mesh_asset: MeshAsset, R: Tensor, t: Tensor, K: Tensor, out_size: Size
    ) -> dict[str, Tensor]:
        """Render object-to-camera poses. All outputs are BCHW with zero background."""
        h, w = _hw(out_size)
        mesh = mesh_asset
        R = R.to(mesh.vertices).reshape(-1, 3, 3)
        t = t.to(mesh.vertices).reshape(-1, 1, 3)
        K = K.to(mesh.vertices).reshape(-1, 3, 3)
        batch = max(len(R), len(t), len(K))
        R, t, K = (x.expand(batch, -1, -1) for x in (R, t, K))
        cam = mesh.vertices @ R.transpose(1, 2) + t
        use_tex = mesh.uvs is not None and mesh.texture is not None
        if self.dr is None:
            from .cpu_reference import rasterize_cpu

            if use_tex:
                attrs = torch.cat((mesh.vertices, mesh.vertex_normals, mesh.uvs), -1)
                values, mask = rasterize_cpu(cam, K, mesh.faces, attrs, h, w)
                xyz, normals, uv = values.split((3, 3, 2), dim=-1)
                tex = mesh.texture.to(device=xyz.device, dtype=torch.float32) * (1.0 / 255.0)
                tex = tex.permute(0, 3, 1, 2).expand(batch, -1, -1, -1)
                grid = torch.remainder(uv, 1.0) * 2.0 - 1.0
                colors = F.grid_sample(tex, grid, mode="bilinear", padding_mode="border", align_corners=False)
                colors = colors.permute(0, 2, 3, 1) * mask.permute(0, 2, 3, 1)
            else:
                attrs = torch.cat((mesh.vertices, mesh.vertex_normals, mesh.vertex_colors), -1)
                values, mask = rasterize_cpu(cam, K, mesh.faces, attrs, h, w)
                xyz, normals, colors = values.split(3, dim=-1)
        else:
            clip = _clip_coordinates(cam, K, h, w)
            try:
                rast, rast_db = self.dr.rasterize(
                    self.context, clip, mesh.faces, (h, w), grad_db=use_tex
                )
            except RuntimeError as exc:
                if "cudaMalloc" not in str(exc):
                    raise
                # nvdiffrast uses raw cudaMalloc bypassing PyTorch's caching allocator.
                torch.cuda.empty_cache()
                rast, rast_db = self.dr.rasterize(
                    self.context, clip, mesh.faces, (h, w), grad_db=use_tex
                )
            if use_tex:
                geom_attrs = torch.cat((mesh.vertices, mesh.vertex_normals), -1)
                geom, _ = self.dr.interpolate(geom_attrs.unsqueeze(0), rast, mesh.faces)
                uv, uv_da = self.dr.interpolate(
                    mesh.uvs.unsqueeze(0), rast, mesh.faces, rast_db=rast_db, diff_attrs="all"
                )
                tex = mesh.texture.to(dtype=torch.float32) * (1.0 / 255.0)
                colors = self.dr.texture(
                    tex, uv, uv_da=uv_da, filter_mode="linear-mipmap-linear", boundary_mode="wrap"
                ).flip(1)
                geom = geom.flip(1)
                mask = (rast[..., 3] > 0).flip(1).unsqueeze(1)
                xyz, normals = geom.split(3, dim=-1)
                colors = colors * mask.permute(0, 2, 3, 1)
            else:
                attrs = torch.cat((mesh.vertices, mesh.vertex_normals, mesh.vertex_colors), -1)
                values, _ = self.dr.interpolate(attrs.unsqueeze(0), rast, mesh.faces)
                values = values.flip(1)
                mask = (rast[..., 3] > 0).flip(1).unsqueeze(1)
                xyz, normals, colors = values.split(3, dim=-1)
        normals = F.normalize(torch.einsum("bij,bhwj->bhwi", R, normals), dim=-1)
        depth = torch.einsum("bi,bhwi->bhw", R[:, 2], xyz) + t[:, :, 2, None]
        depth = depth.unsqueeze(1) * mask
        # Ambient + camera-facing diffuse illumination.
        rgb = colors * (0.3 + 0.7 * (-normals[..., 2:]).clamp_min(0)) * mask.permute(0, 2, 3, 1)
        normals = normals.movedim(-1, 1)
        return {
            "rgb": rgb.movedim(-1, 1),
            "xyz_obj": xyz.movedim(-1, 1),
            "normal_cam": normals,
            "depth": depth,
            "mask": mask,
            "edge_mask": _edges(mask, depth, normals),
        }
