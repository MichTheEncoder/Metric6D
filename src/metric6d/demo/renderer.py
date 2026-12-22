"""Multi-object Z-buffered 3D rendering, studio shading, orbit camera, and MP4 encoding."""

from __future__ import annotations

import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from metric6d.renderer import BatchMeshRenderer, MeshAsset, load_mesh_asset

# Vibrant high-contrast palette (RGB) tuned to pop over both dark industrial and colorful scenes.
DEMO_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 229, 255),    # Electric cyan
    (56, 255, 148),   # Neon mint-emerald
    (255, 145, 56),   # Vivid tangerine
    (168, 128, 255),  # Soft violet
    (255, 86, 146),   # Coral magenta
    (255, 218, 72),   # Warm gold
    (82, 178, 255),   # Azure sky
    (154, 245, 76),   # Lime
    (255, 112, 92),   # Vermilion
    (96, 245, 220),   # Aqua
    (216, 134, 255),  # Orchid
    (255, 182, 108),  # Apricot
)

# Indigo-steel studio base colors with subtle tonal variety for dense homogeneous piles.
STUDIO_INDIGO_PALETTE: tuple[tuple[int, int, int], ...] = (
    (112, 118, 238),
    (128, 112, 242),
    (98, 132, 236),
    (138, 124, 244),
    (106, 144, 232),
    (122, 106, 230),
)


@dataclass
class SceneObject:
    """Single 3D object instance with pose in camera coordinates (mm)."""

    obj_id: int
    R: np.ndarray
    t: np.ndarray
    score: float = 1.0
    color: tuple[int, int, int] | None = None
    label: str = ""
    track_id: int | None = None
    bbox_xyxy: np.ndarray | None = None


@dataclass
class CompositeFrame:
    """Z-buffered multi-object rasterization buffers in HxW screen space."""

    depth: np.ndarray        # (H, W) float32 mm, 0 on background
    normal_cam: np.ndarray   # (H, W, 3) float32 unit normals in camera space
    albedo: np.ndarray       # (H, W, 3) float32 [0, 1] CAD base color
    instance_id: np.ndarray  # (H, W) int32, -1 on background, else index into objects
    edge_mask: np.ndarray    # (H, W) bool: silhouette + inter-instance + depth/normal creases
    outer_edge: np.ndarray   # (H, W) bool: silhouette + inter-instance boundaries


def smoothstep(u: float) -> float:
    """C2 quintic smoothstep on [0, 1] for silky cinema camera & fade motion."""
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def load_demo_mesh(
    path: str | Path,
    device: str | torch.device = "cuda",
    *,
    scale: float = 1.0,
    center: bool = False,
    diameter: float | None = None,
    max_texture_size: int = 1024,
) -> MeshAsset:
    """Load a CAD/3D mesh (.ply/.obj/.glb/.stl), optionally scaling (e.g. m->mm) or centering."""
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"Expected a non-empty triangle mesh at {path}")
    if center or abs(float(scale) - 1.0) > 1e-6:
        mesh = mesh.copy()
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        if center:
            verts = verts - 0.5 * (verts.min(axis=0) + verts.max(axis=0))
        if abs(float(scale) - 1.0) > 1e-6:
            verts = verts * float(scale)
        mesh.vertices = verts
    return load_mesh_asset(mesh, device, diameter=diameter, max_texture_size=max_texture_size)


def fit_to_canvas(
    image_rgb: np.ndarray,
    K: np.ndarray,
    canvas_hw: tuple[int, int] = (1080, 1920),
    *,
    crop_roi_xyxy: tuple[float, float, float, float] | None = None,
    mode: str = "cover",
    bg_color: tuple[int, int, int] = (8, 11, 18),
) -> tuple[np.ndarray, np.ndarray]:
    """Warp an RGB image onto a target canvas while updating pinhole K identically."""
    if image_rgb.ndim == 2:
        image_rgb = np.repeat(image_rgb[..., None], 3, axis=2)
    src_h, src_w = image_rgb.shape[:2]
    dst_h, dst_w = canvas_hw
    K_in = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()

    if crop_roi_xyxy is not None:
        x0, y0, x1, y1 = map(float, crop_roi_xyxy)
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(src_w), x1), min(float(src_h), y1)
        roi_w, roi_h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    else:
        x0, y0, roi_w, roi_h = 0.0, 0.0, float(src_w), float(src_h)

    if mode == "cover":
        scale = max(dst_w / roi_w, dst_h / roi_h)
    elif mode == "contain":
        scale = min(dst_w / roi_w, dst_h / roi_h)
    else:
        raise ValueError(f"Unsupported fit mode: {mode}")

    cx_roi = x0 + 0.5 * roi_w
    cy_roi = y0 + 0.5 * roi_h
    tx = 0.5 * dst_w - scale * cx_roi
    ty = 0.5 * dst_h - scale * cy_roi

    M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    canvas = cv2.warpAffine(
        image_rgb,
        M,
        (dst_w, dst_h),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(int(c) for c in bg_color),
    )

    A = np.array([[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_out = A @ K_in
    return canvas, K_out


def orbit_camera_transform(
    centroid_cam: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    zoom: float = 1.0,
) -> np.ndarray:
    """Build 4x4 T_virt_orig moving a virtual camera around centroid_cam.

    OpenCV camera frame: +X right, +Y down, +Z forward.
    At (yaw=0, pitch=0, zoom=1), returns exact identity so the view matches the real photo.
    """
    c = np.asarray(centroid_cam, dtype=np.float64).reshape(3)
    radius = float(np.linalg.norm(c))
    if radius < 1e-6:
        return np.eye(4, dtype=np.float64)

    # Local right-handed OpenCV basis (+X right, +Y down, +Z toward centroid).
    z_orig = c / radius
    up_hint = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_orig, up_hint))) > 0.98:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_orig = np.cross(z_orig, up_hint)
    x_orig /= np.linalg.norm(x_orig)
    y_orig = np.cross(z_orig, x_orig)  # points roughly downward (+Y in OpenCV)

    # Rotate camera position around centroid using yaw (around -y_orig) and pitch (around x_orig).
    yaw = np.deg2rad(float(yaw_deg))
    pitch = np.deg2rad(float(pitch_deg))
    r_new = radius / max(0.25, float(zoom))

    # Direction from centroid toward virtual camera in local (x_orig, y_orig, z_orig) coords:
    # At yaw=0, pitch=0, dir = -z_orig (camera sits at origin).
    # Positive pitch lifts the camera upward (-y_orig); positive yaw moves camera right (+x_orig).
    cos_p, sin_p = np.cos(pitch), np.sin(pitch)
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    cam_dir = (
        (cos_p * sin_y) * x_orig
        + (-sin_p) * y_orig
        + (-cos_p * cos_y) * z_orig
    )
    cam_pos = c + r_new * cam_dir

    # Construct virtual camera orientation looking from cam_pos back to c.
    z_virt = c - cam_pos
    z_virt /= np.linalg.norm(z_virt)
    # Keep horizon aligned with original camera's -Y up axis (smooth at yaw=0, pitch=0).
    orig_up = -y_orig
    x_virt = np.cross(z_virt, orig_up)
    if np.linalg.norm(x_virt) < 1e-6:
        x_virt = x_orig.copy()
    else:
        x_virt /= np.linalg.norm(x_virt)
    y_virt = np.cross(z_virt, x_virt)

    # Wait: ensure exact identity when yaw=0 and pitch=0 even if c is off the principal axis!
    # Above basis had z_orig pointing to c instead of [0,0,1]. Compose a pure rotation R_rel
    # around c that maps original camera frame cleanly when yaw=pitch=0:
    if abs(yaw_deg) < 1e-9 and abs(pitch_deg) < 1e-9 and abs(zoom - 1.0) < 1e-9:
        return np.eye(4, dtype=np.float64)

    # Compute incremental rotation from initial basis (x_orig, y_orig, z_orig) to (x_virt, y_virt, z_virt)
    # so that off-axis principal point alignment is seamlessly preserved!
    B0 = np.stack([x_orig, y_orig, z_orig], axis=1)        # columns = basis vectors in orig cam
    B1 = np.stack([x_virt, y_virt, z_virt], axis=1)
    # R_world_orbit maps orig-cam coordinates into virtual-cam coordinates cleanly:
    R_vo = B0 @ B1.T  # equals I when B1 == B0!
    # Verify: camera origin in virtual frame is 0; centroid c in virtual frame stays along original ray
    # at distance r_new:
    t_vo = (r_new / radius) * c - R_vo @ c
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_vo
    T[:3, 3] = t_vo
    return T


def transform_objects(objects: list[SceneObject], T_virt_orig: np.ndarray) -> list[SceneObject]:
    """Transform SceneObjects from original camera coordinates into a virtual camera frame."""
    Rv = np.asarray(T_virt_orig[:3, :3], dtype=np.float64)
    tv = np.asarray(T_virt_orig[:3, 3], dtype=np.float64)
    out = []
    for obj in objects:
        out.append(
            SceneObject(
                obj_id=obj.obj_id,
                R=Rv @ np.asarray(obj.R, dtype=np.float64).reshape(3, 3),
                t=Rv @ np.asarray(obj.t, dtype=np.float64).reshape(3) + tv,
                score=obj.score,
                color=obj.color,
                label=obj.label,
                track_id=obj.track_id,
                bbox_xyxy=None,
            )
        )
    return out


def compute_scene_centroid(
    meshes: dict[int, MeshAsset], objects: list[SceneObject]
) -> np.ndarray:
    """Compute robust 3D centroid of all posed objects in camera space (mm)."""
    pts = []
    for obj in objects:
        if obj.obj_id not in meshes:
            continue
        verts = meshes[obj.obj_id].vertices.detach().cpu().numpy()
        if len(verts) > 256:
            verts = verts[np.linspace(0, len(verts) - 1, 256).round().astype(int)]
        R = np.asarray(obj.R, dtype=np.float64).reshape(3, 3)
        t = np.asarray(obj.t, dtype=np.float64).reshape(3)
        pts.append(verts @ R.T + t[None, :])
    if not pts:
        return np.array([0.0, 0.0, 800.0], dtype=np.float64)
    all_pts = np.concatenate(pts, axis=0)
    return all_pts.mean(axis=0)


@torch.inference_mode()
def render_scene_composite(
    renderer: BatchMeshRenderer,
    meshes: dict[int, MeshAsset],
    objects: list[SceneObject],
    K: np.ndarray,
    out_hw: tuple[int, int],
    *,
    normal_edge_thresh: float = 0.26,
    depth_edge_ratio: float = 0.012,
    batch_chunk: int = 24,
) -> CompositeFrame:
    """Render all objects with exact per-pixel GPU Z-buffering and extract crisp CAD edges."""
    h, w = out_hw
    device = next(iter(meshes.values())).vertices.device if meshes else torch.device("cpu")

    best_depth = torch.full((h, w), float("inf"), device=device, dtype=torch.float32)
    best_normal = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
    best_albedo = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
    best_inst = torch.full((h, w), -1, device=device, dtype=torch.int32)

    by_obj: dict[int, list[int]] = defaultdict(list)
    for idx, obj in enumerate(objects):
        if obj.obj_id in meshes:
            by_obj[obj.obj_id].append(idx)

    K_t = torch.as_tensor(np.asarray(K, dtype=np.float32).reshape(1, 3, 3), device=device)

    for obj_id, indices in by_obj.items():
        mesh = meshes[obj_id]
        for start in range(0, len(indices), batch_chunk):
            chunk_idx = indices[start : start + batch_chunk]
            Rs = torch.as_tensor(
                np.stack([np.asarray(objects[i].R, dtype=np.float32).reshape(3, 3) for i in chunk_idx]),
                device=device,
            )
            ts = torch.as_tensor(
                np.stack([np.asarray(objects[i].t, dtype=np.float32).reshape(3) for i in chunk_idx]),
                device=device,
            )
            buf = renderer.render_batch(mesh, Rs, ts, K_t, (h, w))
            depth = buf["depth"][:, 0]                    # (B, H, W)
            mask = buf["mask"][:, 0]                      # (B, H, W) bool
            normals = buf["normal_cam"].permute(0, 2, 3, 1)  # (B, H, W, 3)
            # Recover approximate unlit albedo from renderer's diffuse shading (0.3 + 0.7 * max(0, -nz))
            shade = (0.3 + 0.7 * (-normals[..., 2:]).clamp_min(0.0)).clamp_min(0.3)
            albedo = (buf["rgb"].permute(0, 2, 3, 1) / shade).clamp(0.0, 1.0)

            inf_depth = torch.where(mask & (depth > 1e-3), depth, torch.full_like(depth, float("inf")))
            min_d, min_b = inf_depth.min(dim=0)           # (H, W)
            closer = min_d < best_depth
            if closer.any():
                ys, xs = closer.nonzero(as_tuple=True)
                bs = min_b[ys, xs]
                best_depth[ys, xs] = min_d[ys, xs]
                best_normal[ys, xs] = normals[bs, ys, xs]
                best_albedo[ys, xs] = albedo[bs, ys, xs]
                idx_lut = torch.as_tensor(chunk_idx, device=device, dtype=torch.int32)
                best_inst[ys, xs] = idx_lut[bs]

    fg = best_inst >= 0
    depth_clean = torch.where(fg, best_depth, torch.zeros_like(best_depth))

    # 1. Outer & inter-instance boundaries (where neighbor pixel belongs to a different instance/bg)
    inst_pad = F.pad(best_inst[None, None].float(), (1, 1, 1, 1), mode="replicate")[0, 0]
    diff_inst = (
        (inst_pad[1:-1, 1:-1] != inst_pad[:-2, 1:-1])
        | (inst_pad[1:-1, 1:-1] != inst_pad[2:, 1:-1])
        | (inst_pad[1:-1, 1:-1] != inst_pad[1:-1, :-2])
        | (inst_pad[1:-1, 1:-1] != inst_pad[1:-1, 2:])
    )
    outer_edge = fg & diff_inst

    # 2. Internal sharp CAD geometric crease & self-occlusion depth edges (Sobel)
    sobel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device) / 8.0
    kernels = torch.stack((sobel, sobel.T)).unsqueeze(1)  # (2, 1, 3, 3)
    fields = torch.cat((depth_clean[None, None], best_normal.permute(2, 0, 1)[None]), dim=1)  # (1, 4, H, W)
    deriv = F.conv2d(fields.reshape(4, 1, h, w), kernels, padding=1).reshape(4, 2, h, w)
    mag = deriv.square().sum(dim=1)  # (4, H, W)
    sharp_depth = mag[0] > (depth_edge_ratio * depth_clean).square()
    sharp_normal = mag[1:].sum(dim=0) > (normal_edge_thresh ** 2)
    edge_mask = outer_edge | (fg & (sharp_depth | sharp_normal))

    return CompositeFrame(
        depth=depth_clean.cpu().numpy(),
        normal_cam=best_normal.cpu().numpy(),
        albedo=best_albedo.cpu().numpy(),
        instance_id=best_inst.cpu().numpy(),
        edge_mask=edge_mask.cpu().numpy(),
        outer_edge=outer_edge.cpu().numpy(),
    )


def _instance_color_lut(
    objects: list[SceneObject],
    palette: tuple[tuple[int, int, int], ...],
    use_obj_color: bool = True,
) -> np.ndarray:
    lut = np.zeros((max(1, len(objects)), 3), dtype=np.float32)
    for i, obj in enumerate(objects):
        c = obj.color if (use_obj_color and obj.color is not None) else palette[i % len(palette)]
        lut[i] = np.asarray(c, dtype=np.float32) / 255.0
    return lut


def shade_studio(
    composite: CompositeFrame,
    objects: list[SceneObject],
    *,
    mode: str = "studio_indigo",
) -> np.ndarray:
    """Apply cinema 3-point + Blinn-Phong specular + Fresnel rim lighting."""
    h, w = composite.instance_id.shape
    fg = composite.instance_id >= 0
    out = np.zeros((h, w, 3), dtype=np.float32)
    if not fg.any():
        return np.zeros((h, w, 3), dtype=np.uint8)

    n = composite.normal_cam[fg]  # (M, 3)
    n_norm = np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-6)
    n = n / n_norm

    if mode == "studio_indigo":
        lut = _instance_color_lut(objects, STUDIO_INDIGO_PALETTE, use_obj_color=False)
        base = lut[composite.instance_id[fg]]
    elif mode == "per_instance":
        lut = _instance_color_lut(objects, DEMO_PALETTE, use_obj_color=True)
        base = lut[composite.instance_id[fg]]
    elif mode == "cad_color":
        base = composite.albedo[fg]
        # Lift very dark metallic albedo slightly so geometry remains crisp
        base = np.clip(0.18 + 0.82 * base, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown shade mode: {mode}")

    # Camera looks along +Z, so surface-to-camera view vector is (0, 0, -1).
    v = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    # Key light: upper-left-front; Fill light: soft cool right; Rim light: back-top.
    l_key = np.array([-0.42, -0.52, -0.74], dtype=np.float32)
    l_key /= np.linalg.norm(l_key)
    l_fill = np.array([0.65, 0.25, -0.72], dtype=np.float32)
    l_fill /= np.linalg.norm(l_fill)

    ndotk = np.clip((n * l_key).sum(axis=-1, keepdims=True), 0.0, 1.0)
    ndotf = np.clip((n * l_fill).sum(axis=-1, keepdims=True), 0.0, 1.0)
    ndotv = np.clip(np.abs((n * v).sum(axis=-1, keepdims=True)), 0.0, 1.0)

    # Hemisphere ambient (brighter on upward-facing surfaces, -Y is up in OpenCV)
    hemi = 0.28 + 0.14 * np.clip(-n[:, 1:2], -1.0, 1.0)

    # Blinn-Phong specular from key light
    h_vec = l_key + v
    h_vec /= np.linalg.norm(h_vec)
    spec = np.power(np.clip((n * h_vec).sum(axis=-1, keepdims=True), 0.0, 1.0), 36.0)

    # Fresnel rim glow for crisp 3D silhouettes in studio digital-twin renders
    rim = np.power(1.0 - ndotv, 2.6)

    key_col = np.array([1.00, 0.99, 0.97], dtype=np.float32)
    fill_col = np.array([0.74, 0.86, 1.00], dtype=np.float32)
    rim_col = np.array([0.52, 0.82, 1.00], dtype=np.float32)

    lit = (
        base * (hemi + 0.68 * ndotk * key_col + 0.28 * ndotf * fill_col)
        + 0.26 * spec * key_col
        + 0.34 * rim * rim_col
    )
    out[fg] = np.clip(lit, 0.0, 1.0)
    return np.rint(out * 255.0).astype(np.uint8)


def _draw_corner_box(
    canvas: np.ndarray,
    box: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = canvas.shape[:2]
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    # Subtle full rectangle + bold architectural corner brackets
    sub = canvas[y1 : y2 + 1, x1 : x2 + 1]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    L = max(8, min(24, int(0.22 * min(x2 - x1, y2 - y1))))
    c = tuple(int(v) for v in color)
    for px, py, dx, dy in (
        (x1, y1, L, L),
        (x2, y1, -L, L),
        (x1, y2, L, -L),
        (x2, y2, -L, -L),
    ):
        cv2.line(canvas, (px, py), (px + dx, py), c, thickness + 1, cv2.LINE_AA)
        cv2.line(canvas, (px, py), (px, py + dy), c, thickness + 1, cv2.LINE_AA)


def compose_detection_seg(
    rgb: np.ndarray,
    objects: list[SceneObject],
    composite: CompositeFrame,
    *,
    mask_alpha: float = 0.42,
    draw_boxes: bool = True,
) -> np.ndarray:
    """Render Detection & Segmentation layer (translucent masks + crisp boxes)."""
    out = rgb.copy().astype(np.float32)
    fg = composite.instance_id >= 0
    if not fg.any():
        return rgb.copy()

    lut = _instance_color_lut(objects, DEMO_PALETTE, use_obj_color=True) * 255.0
    col_map = lut[np.maximum(composite.instance_id, 0)]
    out[fg] = (1.0 - mask_alpha) * out[fg] + mask_alpha * col_map[fg]

    # Crisp 2px outer silhouette contour
    edge = cv2.dilate(composite.outer_edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    edge_col = np.clip(col_map * 1.25 + 45.0, 0.0, 255.0)
    out[edge] = 0.2 * out[edge] + 0.8 * edge_col[edge]
    res = np.clip(np.rint(out), 0, 255).astype(np.uint8)

    if draw_boxes:
        for i, obj in enumerate(objects):
            color = tuple(int(v) for v in lut[i])
            if obj.bbox_xyxy is not None:
                box = obj.bbox_xyxy
            else:
                ys, xs = np.where(composite.instance_id == i)
                if len(xs) < 12:
                    continue
                box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
            _draw_corner_box(res, box, color, thickness=2)
    return res


def _draw_3d_axes(
    canvas: np.ndarray,
    objects: list[SceneObject],
    meshes: dict[int, MeshAsset],
    K: np.ndarray,
    *,
    axis_scale: float = 0.24,
    thickness: int = 3,
) -> None:
    """Draw clean 3D RGB coordinate triads (X=coral, Y=emerald, Z=cyan) at object centers."""
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    h, w = canvas.shape[:2]
    axis_colors = ((255, 76, 98), (64, 245, 148), (48, 210, 255))

    # Draw back-to-front by camera Z depth
    order = sorted(range(len(objects)), key=lambda i: -float(np.asarray(objects[i].t).reshape(3)[2]))
    for i in order:
        obj = objects[i]
        R = np.asarray(obj.R, dtype=np.float64).reshape(3, 3)
        t = np.asarray(obj.t, dtype=np.float64).reshape(3)
        if t[2] <= 10.0:
            continue
        diam = meshes[obj.obj_id].diameter if obj.obj_id in meshes else 80.0
        L = float(np.clip(diam * axis_scale, 22.0, 72.0))
        pts_obj = np.array([[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]])
        pts_cam = pts_obj @ R.T + t[None, :]
        if (pts_cam[:, 2] <= 1e-3).any():
            continue
        uv = (pts_cam @ K_mat.T)
        uv = uv[:, :2] / uv[:, 2:3]
        p0 = (int(round(uv[0, 0])), int(round(uv[0, 1])))
        if not (-200 <= p0[0] <= w + 200 and -200 <= p0[1] <= h + 200):
            continue
        # Subtle dark halo for readability over bright textures + crisp axis tips
        for a in range(3):
            p1 = (int(round(uv[a + 1, 0])), int(round(uv[a + 1, 1])))
            cv2.line(canvas, p0, p1, (10, 14, 22), thickness + 3, cv2.LINE_AA)
            cv2.line(canvas, p0, p1, axis_colors[a], thickness, cv2.LINE_AA)
            cv2.circle(canvas, p1, thickness + 1, axis_colors[a], -1, cv2.LINE_AA)
        cv2.circle(canvas, p0, thickness + 2, (12, 16, 26), -1, cv2.LINE_AA)
        cv2.circle(canvas, p0, thickness, (245, 250, 255), -1, cv2.LINE_AA)


def compose_pose_overlay(
    rgb: np.ndarray,
    objects: list[SceneObject],
    composite: CompositeFrame,
    *,
    fill_alpha: float = 0.24,
    edge_alpha: float = 0.96,
    edge_glow: bool = True,
    edge_thickness: int = 2,
    uniform_edge_color: tuple[int, int, int] | None = None,
    shade_mode: str = "per_instance",
    draw_axes: bool = False,
    meshes: dict[int, MeshAsset] | None = None,
    K: np.ndarray | None = None,
) -> np.ndarray:
    """Overlay shaded 3D CAD + glowing anti-aliased CAD edges + optional 3D axes onto RGB."""
    out = rgb.copy().astype(np.float32)
    fg = composite.instance_id >= 0
    if not fg.any():
        return rgb.copy()

    if fill_alpha > 0.0:
        shaded = shade_studio(composite, objects, mode=shade_mode).astype(np.float32)
        out[fg] = (1.0 - fill_alpha) * out[fg] + fill_alpha * shaded[fg]

    # Build per-pixel edge color
    if uniform_edge_color is not None:
        edge_col = np.broadcast_to(np.asarray(uniform_edge_color, dtype=np.float32), out.shape)
    else:
        palette = STUDIO_INDIGO_PALETTE if shade_mode == "studio_indigo" else DEMO_PALETTE
        lut = _instance_color_lut(objects, palette, use_obj_color=(shade_mode != "studio_indigo")) * 255.0
        col_map = lut[np.maximum(composite.instance_id, 0)]
        edge_col = np.clip(col_map * 1.18 + 55.0, 0.0, 255.0)

    e_bin = composite.edge_mask.astype(np.uint8)
    if edge_thickness > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_thickness, edge_thickness))
        e_thick = cv2.dilate(e_bin, k)
    else:
        e_thick = e_bin

    if edge_glow:
        glow_w = cv2.GaussianBlur(e_thick.astype(np.float32), (0, 0), sigmaX=2.6)
        glow_w = np.clip(glow_w * 1.35, 0.0, 0.65)[..., None]
        # Additive-like soft neon halo
        out = np.clip(out + glow_w * edge_col * 0.55, 0.0, 255.0)

    # Crisp antialiased edge line
    e_soft = cv2.GaussianBlur(e_thick.astype(np.float32), (3, 3), sigmaX=0.65)
    e_soft = np.clip(e_soft * 1.4, 0.0, 1.0)[..., None] * edge_alpha
    out = out * (1.0 - e_soft) + edge_col * e_soft
    res = np.clip(np.rint(out), 0, 255).astype(np.uint8)

    if draw_axes and meshes is not None and K is not None:
        _draw_3d_axes(res, objects, meshes, K)
    return res


def _obsidian_studio_bg(hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - 0.5 * w) / (0.65 * w)
    ny = (yy - 0.45 * h) / (0.65 * h)
    r2 = np.clip(nx * nx + ny * ny, 0.0, 1.5)
    # Deep obsidian radial vignette: subtle cool navy glow in center, pure deep black at corners
    c_center = np.array([20.0, 27.0, 44.0], dtype=np.float32)
    c_edge = np.array([5.0, 7.0, 12.0], dtype=np.float32)
    t = np.clip(r2 / 1.35, 0.0, 1.0)[..., None]
    bg = c_center * (1.0 - t) + c_edge * t
    return np.rint(bg).astype(np.uint8)


def _draw_studio_floor_grid(
    canvas: np.ndarray,
    centroid_orig: np.ndarray,
    T_virt_orig: np.ndarray,
    K: np.ndarray,
    *,
    grid_extent_mm: float = 420.0,
    step_mm: float = 40.0,
    y_offset_mm: float = 95.0,
) -> None:
    """Draw a subtle 3D circular turntable floor grid perpendicular to the vertical orbit axis."""
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    Rv = np.asarray(T_virt_orig[:3, :3], dtype=np.float64)
    tv = np.asarray(T_virt_orig[:3, 3], dtype=np.float64)
    c = np.asarray(centroid_orig, dtype=np.float64).reshape(3)

    # Align turntable plane with the horizontal XZ plane of the orbit basis (perpendicular to y_orig).
    radius = float(np.linalg.norm(c))
    if radius < 1e-6:
        return
    z_orig = c / radius
    up_hint = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_orig, up_hint))) > 0.98:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_orig = np.cross(z_orig, up_hint)
    x_orig /= np.linalg.norm(x_orig)
    y_orig = np.cross(z_orig, x_orig)

    plane_origin = c + y_offset_mm * y_orig
    overlay = canvas.copy()

    def project_polyline(pts_orig: np.ndarray) -> np.ndarray | None:
        pts_v = pts_orig @ Rv.T + tv[None, :]
        if (pts_v[:, 2] <= 40.0).any():
            return None
        uv = pts_v @ K_mat.T
        uv = uv[:, :2] / uv[:, 2:3]
        return np.rint(uv).astype(np.int32)

    # Subtle concentric turntable rings + radial spokes
    n_seg = 72
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg + 1)
    ring_radii = np.linspace(grid_extent_mm * 0.25, grid_extent_mm, 4)
    for r_idx, rad in enumerate(ring_radii):
        pts = (
            plane_origin[None, :]
            + (rad * np.cos(angles))[:, None] * x_orig[None, :]
            + (rad * np.sin(angles))[:, None] * z_orig[None, :]
        )
        poly = project_polyline(pts)
        if poly is not None:
            col = (46, 66, 98) if r_idx in (1, 3) else (26, 38, 58)
            cv2.polylines(overlay, [poly], isClosed=True, color=col, thickness=1, lineType=cv2.LINE_AA)

    for deg in range(0, 180, 30):
        ang = np.deg2rad(float(deg))
        axis_dir = np.cos(ang) * x_orig + np.sin(ang) * z_orig
        pts = np.stack(
            [plane_origin - grid_extent_mm * axis_dir, plane_origin + grid_extent_mm * axis_dir],
            axis=0,
        )
        poly = project_polyline(pts)
        if poly is not None:
            col = (42, 60, 88) if deg in (0, 90) else (24, 34, 52)
            cv2.line(overlay, tuple(poly[0]), tuple(poly[1]), col, 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.52, canvas, 0.48, 0, dst=canvas)


def compose_studio_3d(
    objects: list[SceneObject],
    composite: CompositeFrame,
    K: np.ndarray,
    *,
    centroid_orig: np.ndarray | None = None,
    T_virt_orig: np.ndarray | None = None,
    shade_mode: str = "studio_indigo",
    edge_tint: tuple[int, int, int] = (178, 224, 255),
    edge_alpha: float = 0.72,
    draw_grid: bool = True,
    grid_extent_mm: float = 360.0,
    grid_y_offset_mm: float = 95.0,
) -> np.ndarray:
    """Render pure dark-studio 3D reconstructed CAD scene with crisp glowing edges."""
    h, w = composite.instance_id.shape
    canvas = _obsidian_studio_bg((h, w))
    if draw_grid and centroid_orig is not None and T_virt_orig is not None:
        _draw_studio_floor_grid(
            canvas,
            centroid_orig,
            T_virt_orig,
            K,
            grid_extent_mm=grid_extent_mm,
            y_offset_mm=grid_y_offset_mm,
        )

    fg = composite.instance_id >= 0
    if not fg.any():
        return canvas

    shaded = shade_studio(composite, objects, mode=shade_mode)
    out = canvas.astype(np.float32)
    out[fg] = shaded[fg].astype(np.float32)

    # Crisp rim / CAD crease edge highlight
    e_soft = cv2.GaussianBlur(composite.edge_mask.astype(np.float32), (3, 3), sigmaX=0.6)
    e_soft = np.clip(e_soft * 1.35, 0.0, 1.0)[..., None] * edge_alpha
    ec = np.asarray(edge_tint, dtype=np.float32)
    out = out * (1.0 - e_soft) + ec * e_soft
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def compose_split_wipe(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    progress: float,
    *,
    angle_deg: float = 8.0,
    line_color: tuple[int, int, int] = (0, 232, 255),
) -> np.ndarray:
    """Smooth angled split-wipe transitioning from left_rgb (progress=0) to right_rgb (progress=1)."""
    h, w = left_rgb.shape[:2]
    p = float(np.clip(progress, 0.0, 1.0))
    if p <= 0.0:
        return left_rgb.copy()
    if p >= 1.0:
        return right_rgb.copy()

    slope = np.tan(np.deg2rad(angle_deg))
    margin = abs(slope) * h * 0.5 + 16.0
    x_line = -margin + p * (w + 2.0 * margin)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    signed_dist = xx - (x_line + slope * (yy - 0.5 * h))

    # Right image reveals from the left side as progress sweeps 0 -> 1
    alpha_r = np.clip((-signed_dist + 1.5) / 3.0, 0.0, 1.0)[..., None]
    out = left_rgb.astype(np.float32) * (1.0 - alpha_r) + right_rgb.astype(np.float32) * alpha_r

    # Subtle cyan laser scanline on the boundary
    glow = np.exp(-0.5 * (signed_dist / 4.5) ** 2)[..., None] * 0.55
    core = np.exp(-0.5 * (signed_dist / 1.1) ** 2)[..., None] * 0.92
    lc = np.asarray(line_color, dtype=np.float32)
    out = np.clip(out + glow * lc, 0.0, 255.0)
    out = out * (1.0 - core) + np.array([230.0, 252.0, 255.0]) * core
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


@torch.inference_mode()
def render_cad_turntable_card(
    renderer: BatchMeshRenderer,
    mesh: MeshAsset,
    *,
    size: int = 240,
    R_pose: np.ndarray | None = None,
    yaw_deg: float = 0.0,
    pitch_deg: float = 22.0,
    shade_mode: str = "cad_color",
    tint_color: tuple[int, int, int] = (0, 229, 255),
) -> np.ndarray:
    """Render a clean square CAD preview card (either live-tracked pose or spinning prompt)."""
    verts = mesh.vertices.detach().cpu().numpy()
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    diam = max(1e-3, float(mesh.diameter))

    if R_pose is not None:
        R = np.asarray(R_pose, dtype=np.float64).reshape(3, 3)
    else:
        cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
        cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        R = Rx @ Ry

    f = float(size) * 1.45
    K = np.array([[f, 0.0, 0.5 * size], [0.0, f, 0.5 * size], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = diam * 1.95
    t = np.array([0.0, 0.0, dist], dtype=np.float64) - R @ center

    obj = SceneObject(obj_id=0, R=R, t=t, color=tint_color)
    comp = render_scene_composite(renderer, {0: mesh}, [obj], K, (size, size))
    return compose_studio_3d(
        [obj],
        comp,
        K,
        shade_mode=shade_mode,
        edge_tint=tint_color,
        edge_alpha=0.55,
        draw_grid=False,
    )


class VideoWriter:
    """Stream RGB uint8 frames directly to ffmpeg (H.264, yuv420p, faststart)."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float = 30.0,
        crf: int = 17,
        preset: str = "medium",
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.frame_count = 0
        self._proc: subprocess.Popen | None = None
        self._cv_writer = None

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is not None:
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}",
                "-r", f"{self.fps:.6g}",
                "-i", "-",
                "-an",
                "-vcodec", "libx264",
                "-preset", preset,
                "-crf", str(int(crf)),
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(self.output_path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height))

    def write(self, frame_rgb: np.ndarray) -> None:
        if frame_rgb.shape[:2] != (self.height, self.width):
            frame_rgb = cv2.resize(frame_rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if frame_rgb.dtype != np.uint8:
            frame_rgb = np.clip(np.rint(frame_rgb), 0, 255).astype(np.uint8)
        frame_rgb = np.ascontiguousarray(frame_rgb)
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.write(frame_rgb.tobytes())
        else:
            self._cv_writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        self.frame_count += 1

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                rc = self._proc.wait(timeout=60)
                if rc != 0:
                    raise RuntimeError(f"ffmpeg exited with status {rc}")
            finally:
                self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
