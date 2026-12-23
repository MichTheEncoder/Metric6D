"""Metric6D 6DoF video demo CLI: custom monocular RGB video tracking and 3D orbit reveal.

Examples:
  # 1. Track small objects in your own video (.mp4 or image folder) with CAD meshes
  python tools/video_demo.py track \\
    --video my_desk.mp4 --meshes part_a.ply part_b.obj \\
    --weights weights/Metric6D.pt \\
    --fov-deg 62 --output result/demo/my_track.mp4

  # 2. Render a 3D Orbit Reveal video from a BOP scene (using cached predictions or live inference)
  python tools/video_demo.py orbit \\
    --bop-dataset xyzibd --split val --scene 10 --im-id 20 \\
    --preds-csv result/Metric6D_xyzibd-val.csv --output result/demo/xyzibd_orbit.mp4

  # 3. Render a 3D Orbit Reveal video from your own photo + CAD meshes (live zero-shot Metric6D)
  python tools/video_demo.py orbit \\
    --image desk.jpg --meshes part_a.ply --fov-deg 60 \\
    --weights weights/Metric6D.pt \\
    --output result/demo/desk_orbit.mp4

"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from metric6d.demo import (
    DEMO_PALETTE,
    SceneObject,
    VideoPoseTracker,
    VideoWriter,
    compose_detection_seg,
    compose_pose_overlay,
    compose_split_wipe,
    compose_studio_3d,
    draw_cad_pip_card,
    draw_glass_pill,
    draw_stage_caption,
    draw_telemetry_hud,
    estimate_intrinsics,
    fit_to_canvas,
    iter_video_frames,
    load_demo_mesh,
    load_refiner_checkpoint,
    orbit_camera_transform,
    render_cad_turntable_card,
    render_scene_composite,
    render_title_card,
    smoothstep,
)
from metric6d.demo.renderer import _draw_3d_axes, compute_scene_centroid, transform_objects
from metric6d.demo.tracker import load_tracks_json, save_tracks_json
from metric6d.detector import EVERYDAY_EXPANDED_PROMPTS, EVERYDAY_PROMPTS, INDUSTRIAL_PROMPTS
from metric6d.eval import load_bop_models
from metric6d.eval.bop_dataset import REFERENCE_CAMERA
from metric6d.renderer import BatchMeshRenderer, MeshAsset
from metric6d.utils import get_paths, resolve_default_weights


def _default_refiner_ckpt() -> Path:
    return resolve_default_weights()


def _load_bop_scene_frame(
    dataset: str,
    split: str,
    scene_id: int,
    im_id: int,
    camera: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict], str]:
    """Load RGB image, pinhole K, and BOP model metadata for a specific (dataset, scene, im_id)."""
    ds_root = get_paths()["datasets_dir"]
    root = ds_root / dataset if (ds_root / dataset).is_dir() else (ds_root / "bop_eval" / dataset)
    models = load_bop_models(root)
    sc_dir = root / split / f"{scene_id:06d}"
    cam = camera or REFERENCE_CAMERA.get(dataset.lower())

    cam_file = sc_dir / (f"scene_camera_{cam}.json" if cam else "scene_camera.json")
    if not cam_file.is_file():
        cam_file = sc_dir / "scene_camera.json"
    cam_all = json.loads(cam_file.read_text())
    cam_data = cam_all.get(str(im_id), next(iter(cam_all.values())))
    K = np.asarray(cam_data["cam_K"], dtype=np.float64).reshape(3, 3)

    img_dirs = []
    if cam:
        img_dirs.extend([f"rgb_{cam}", f"gray_{cam}"])
    img_dirs.extend(["rgb", "gray"])
    img_path = None
    for sub in img_dirs:
        for ext in (".png", ".jpg", ".tif"):
            p = sc_dir / sub / f"{im_id:06d}{ext}"
            if p.is_file():
                img_path = p
                break
        if img_path is not None:
            break
    if img_path is None:
        raise FileNotFoundError(f"Could not find image {im_id} under {sc_dir}")
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, K, models, cam or "rgb"


def _load_preds_from_csv(
    csv_path: str | Path,
    scene_id: int,
    im_id: int,
    *,
    min_score: float = 0.45,
    max_objects: int = 80,
) -> list[SceneObject]:
    objs: list[SceneObject] = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if int(row["scene_id"]) != scene_id or int(row["im_id"]) != im_id:
                continue
            score = float(row["score"])
            if score < min_score:
                continue
            R = np.fromstring(row["R"], sep=" ").reshape(3, 3)
            t = np.fromstring(row["t"], sep=" ").reshape(3)
            oid = int(row["obj_id"])
            objs.append(SceneObject(obj_id=oid, R=R, t=t, score=score))
    objs.sort(key=lambda o: -o.score)
    objs = objs[:max_objects]
    for i, o in enumerate(objs):
        o.color = DEMO_PALETTE[i % len(DEMO_PALETTE)]
    return objs


def _compute_tight_roi(
    meshes: dict[int, MeshAsset],
    objects: list[SceneObject],
    K: np.ndarray,
    img_hw: tuple[int, int],
    *,
    pad_frac: float = 0.16,
    aspect: float = 16.0 / 9.0,
) -> tuple[float, float, float, float]:
    """Compute a clean 16:9 crop ROI centered on the posed objects."""
    h, w = img_hw
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    uvs = []
    for obj in objects:
        if obj.obj_id not in meshes:
            continue
        verts = meshes[obj.obj_id].vertices.detach().cpu().numpy()
        if len(verts) > 256:
            verts = verts[np.linspace(0, len(verts) - 1, 256).round().astype(int)]
        pts = verts @ obj.R.T + obj.t[None, :]
        pts = pts[pts[:, 2] > 10.0]
        if not len(pts):
            continue
        p = pts @ K_mat.T
        uvs.append(p[:, :2] / p[:, 2:3])
    if not uvs:
        return (0.0, 0.0, float(w), float(h))
    all_uv = np.concatenate(uvs, axis=0)
    x0, y0 = float(all_uv[:, 0].min()), float(all_uv[:, 1].min())
    x1, y1 = float(all_uv[:, 0].max()), float(all_uv[:, 1].max())
    bw, bh = max(64.0, x1 - x0), max(64.0, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    bw *= 1.0 + 2.0 * pad_frac
    bh *= 1.0 + 2.0 * pad_frac
    if bw / bh < aspect:
        bw = bh * aspect
    else:
        bh = bw / aspect
    # Keep inside image bounds while preserving aspect if possible
    bw = min(bw, float(w))
    bh = min(bh, float(h))
    if bw / bh > aspect:
        bw = bh * aspect
    else:
        bh = bw / aspect
    rx0 = np.clip(cx - 0.5 * bw, 0.0, max(0.0, w - bw))
    ry0 = np.clip(cy - 0.5 * bh, 0.0, max(0.0, h - bh))
    return (float(rx0), float(ry0), float(rx0 + bw), float(ry0 + bh))


def render_orbit_reveal_clip(
    writer: VideoWriter,
    renderer: BatchMeshRenderer,
    meshes: dict[int, MeshAsset],
    rgb_canvas: np.ndarray,
    K_canvas: np.ndarray,
    objects: list[SceneObject],
    *,
    fps: float = 30.0,
    scene_tag: str = "INDUSTRIAL BIN",
    subtitle_metric: str = "",
    shade_mode: str = "studio_indigo",
    yaw_max_deg: float = 360.0,
    pitch_max_deg: float = 20.0,
    zoom_max: float = 0.90,
    orbit_mode: str = "full360",
    duration_scale: float = 1.0,
    show_seg_phase: bool = True,
    pip_obj_id: int | None = None,
    fade_io_frames: int = 0,
    raw_subtitle: str = "Depth-Free · Unseen CAD Model Prompt",
) -> None:
    """Render a Metric6D Depth-Free 3D Orbit Reveal clip straight into writer."""
    h, w = rgb_canvas.shape[:2]
    centroid = compute_scene_centroid(meshes, objects)
    # Compute adaptive turntable floor offset and radius from the 3D scene bounding sphere
    scene_pts = []
    for obj in objects:
        if obj.obj_id in meshes:
            v = meshes[obj.obj_id].vertices.detach().cpu().numpy()
            if len(v) > 256:
                v = v[np.linspace(0, len(v) - 1, 256).round().astype(int)]
            scene_pts.append(v @ np.asarray(obj.R, dtype=np.float64).T + np.asarray(obj.t, dtype=np.float64)[None, :])
    if scene_pts:
        all_p = np.concatenate(scene_pts, axis=0)
        rel = all_p - centroid[None, :]
        scene_rad = float(np.percentile(np.linalg.norm(rel, axis=1), 98))
        grid_extent = float(np.clip(scene_rad * 1.25, 160.0, 560.0))
        grid_y_off = float(np.clip(np.percentile(rel[:, 1], 98) + max(18.0, 0.08 * scene_rad), 45.0, 320.0))
    else:
        grid_extent, grid_y_off = 320.0, 95.0

    # Precompute static camera buffers once
    comp0 = render_scene_composite(renderer, meshes, objects, K_canvas, (h, w))
    seg_img = compose_detection_seg(rgb_canvas, objects, comp0, mask_alpha=0.40, draw_boxes=True)
    outline_img = compose_pose_overlay(
        rgb_canvas,
        objects,
        comp0,
        fill_alpha=0.14,
        edge_glow=True,
        edge_thickness=2,
        uniform_edge_color=(225, 246, 255) if shade_mode == "studio_indigo" else None,
        shade_mode=shade_mode,
        draw_axes=(len(objects) <= 10),
        meshes=meshes,
        K=K_canvas,
    )
    studio0 = compose_studio_3d(
        objects,
        comp0,
        K_canvas,
        centroid_orig=centroid,
        T_virt_orig=np.eye(4),
        shade_mode=shade_mode,
        grid_extent_mm=grid_extent,
        grid_y_offset_mm=grid_y_off,
    )

    # Phase durations (in frames)
    n_raw = max(6, int(round(0.8 * fps * duration_scale)))
    n_seg = max(10, int(round(1.2 * fps * duration_scale))) if show_seg_phase else 0
    n_out = max(12, int(round(1.3 * fps * duration_scale)))
    n_fade_in_3d = max(12, int(round(0.85 * fps * duration_scale)))
    orbit_base_s = 7.4 if orbit_mode == "full360" else 4.6
    n_orbit = max(45, int(round(orbit_base_s * fps * duration_scale)))
    n_fade_out_3d = max(12, int(round(0.85 * fps * duration_scale)))
    n_hold_end = max(10, int(round(0.75 * fps * duration_scale)))
    total = n_raw + n_seg + n_out + n_fade_in_3d + n_orbit + n_fade_out_3d + n_hold_end

    metrics_base = [
        ("OBJECTS", f"{len(objects):02d}"),
        ("INPUT", "RGB ONLY"),
    ]
    if subtitle_metric:
        metrics_base.append(("PRECISION", subtitle_metric))

    step = 0

    def emit(frame: np.ndarray, mode_tag: str, caption: str, sub: str, accent: tuple[int, int, int]) -> None:
        nonlocal step
        out = frame.copy()
        if pip_obj_id is not None and pip_obj_id in meshes:
            pip = render_cad_turntable_card(
                renderer,
                meshes[pip_obj_id],
                size=200,
                yaw_deg=(step * 1.8) % 360.0,
                pitch_deg=24.0,
                shade_mode=shade_mode,
                tint_color=accent,
            )
            draw_cad_pip_card(out, pip, title="3D CAD PROMPT", corner="bottom_right", accent=accent)
        draw_telemetry_hud(
            out,
            scene_tag=scene_tag,
            mode_tag=mode_tag,
            accent=accent,
            metrics=metrics_base,
            progress=(step + 1) / max(1, total),
        )
        draw_stage_caption(out, caption, sub, accent=accent)
        if fade_io_frames > 0:
            fade = 1.0
            if step < fade_io_frames:
                fade = (step + 1) / float(fade_io_frames + 1)
            elif step >= total - fade_io_frames:
                fade = (total - step) / float(fade_io_frames + 1)
            if fade < 0.999:
                out = np.clip(np.rint(out.astype(np.float32) * max(0.0, fade)), 0, 255).astype(np.uint8)
        writer.write(out)
        step += 1

    # Phase 1: Raw RGB input
    for _ in range(n_raw):
        emit(rgb_canvas, "RAW INPUT", "Input RGB Observation", raw_subtitle, (148, 178, 214))

    # Phase 2: Detection & Segmentation wipe-in
    if n_seg > 0:
        for i in range(n_seg):
            u = smoothstep(min(1.0, i / max(1, int(n_seg * 0.55))))
            frame = compose_split_wipe(rgb_canvas, seg_img, u, angle_deg=9.0, line_color=(0, 229, 255))
            emit(frame, "DETECTION & SEG", "Zero-Shot 2D Detection & Segmentation", "SAM 3 + DINOv3 CAD-Conditioned Matching", (0, 229, 255))

    # Phase 3: 6D Pose Outlines lock-on
    src_prev = seg_img if n_seg > 0 else rgb_canvas
    for i in range(n_out):
        u = smoothstep(min(1.0, i / max(1, int(n_out * 0.45))))
        frame = cv2.addWeighted(outline_img, u, src_prev, 1.0 - u, 0.0)
        emit(frame, "6DoF POSE", "6D Pose Outlines Locked", "Iterative Metric6D Pose Refinement", (56, 255, 148))

    # Phase 4: Cross-fade real background to dark 3D studio
    for i in range(n_fade_in_3d):
        u = smoothstep((i + 1) / n_fade_in_3d)
        frame = cv2.addWeighted(studio0, u, outline_img, 1.0 - u, 0.0)
        emit(frame, "3D RECONSTRUCTION", "Depth-Free 3D Scene Reconstruction", "Transitioning to Virtual 3D Camera", (148, 142, 255))

    # Phase 5: Smooth 3D Virtual Camera Orbit around centroid
    for i in range(n_orbit):
        u = i / max(1, n_orbit - 1)
        env = np.sin(np.pi * u) ** 1.25
        if orbit_mode == "full360":
            # Full smooth 360-degree horizontal revolution returning seamlessly to exact origin
            yaw = float(yaw_max_deg) * smoothstep(u)
            pitch = float(pitch_max_deg) * env
            zoom = 1.0 + (float(zoom_max) - 1.0) * env
            hud_orbit = f"360° ORBIT  {yaw:05.1f}°"
        else:
            yaw = float(yaw_max_deg) * np.sin(2.0 * np.pi * u) * (np.sin(np.pi * u) ** 0.45)
            pitch = float(pitch_max_deg) * env
            zoom = 1.0 + (float(zoom_max) - 1.0) * env
            hud_orbit = f"3D ORBIT  {yaw:+05.1f}°"

        T_vo = orbit_camera_transform(centroid, yaw_deg=float(yaw), pitch_deg=float(pitch), zoom=float(zoom))
        objs_v = transform_objects(objects, T_vo)
        comp_v = render_scene_composite(renderer, meshes, objs_v, K_canvas, (h, w))
        frame = compose_studio_3d(
            objs_v,
            comp_v,
            K_canvas,
            centroid_orig=centroid,
            T_virt_orig=T_vo,
            shade_mode=shade_mode,
            grid_extent_mm=grid_extent,
            grid_y_offset_mm=grid_y_off,
        )
        emit(
            frame,
            hud_orbit,
            "Rendered 6DoF Pose Estimations",
            "True Metric 3D Geometry Recovered from RGB Only",
            (148, 142, 255),
        )

    # Phase 6: Cross-fade back onto real RGB photo
    for i in range(n_fade_out_3d):
        u = smoothstep((i + 1) / n_fade_out_3d)
        frame = cv2.addWeighted(outline_img, u, studio0, 1.0 - u, 0.0)
        emit(frame, "REALITY LOCK", "Pixel-Aligned CAD Verification", "Returning to Real Camera Viewpoint", (56, 255, 148))

    for _ in range(n_hold_end):
        emit(outline_img, "REALITY LOCK", "Pixel-Aligned CAD Verification", "Zero-Shot · Depth-Free RGB 6DoF", (56, 255, 148))


def render_tracking_clip(
    writer: VideoWriter,
    renderer: BatchMeshRenderer,
    meshes: dict[int, MeshAsset],
    frames: list[tuple[int, np.ndarray]],
    tracks_payload: dict,
    *,
    canvas_hw: tuple[int, int] = (1080, 1920),
    scene_tag: str = "LIVE VIDEO TRACKING",
    subtitle_info: str = "Frame 0 Zero-Shot Detection  ·  Subsequent Frames Metric6D Only",
    accent: tuple[int, int, int] = (56, 255, 148),
    draw_axes: bool = True,
    pip_first_obj: bool = True,
    pip_obj_id: int | None = None,
    min_init_score: float = 0.0,
    detect_hold_frames: int = 18,
) -> None:
    """Render a tracked video sequence with glowing CAD wireframes, 3D axes, and live HUD."""
    K_src = np.asarray(tracks_payload["K"], dtype=np.float64).reshape(3, 3)
    records = tracks_payload["frames"][: len(frames)]
    keep_tids: set[int] | None = None
    if min_init_score > 0.0 and records:
        keep_tids = {
            int(item["track_id"])
            for item in records[0]["objects"]
            if float(item["score"]) >= min_init_score
        }
    total_out = len(frames) + detect_hold_frames
    step = 0

    for idx, ((frame_idx, rgb), rec) in enumerate(zip(frames, records)):
        canvas, K_c = fit_to_canvas(rgb, K_src, canvas_hw, mode="cover")
        objs = []
        for item in rec["objects"]:
            tid = int(item.get("track_id", item["obj_id"]))
            if keep_tids is not None and tid not in keep_tids:
                continue
            oid = int(item["obj_id"])
            objs.append(
                SceneObject(
                    obj_id=oid,
                    R=np.asarray(item["R"], dtype=np.float64).reshape(3, 3),
                    t=np.asarray(item["t"], dtype=np.float64).reshape(3),
                    score=float(item["score"]),
                    color=DEMO_PALETTE[(tid - 1) % len(DEMO_PALETTE)],
                    label=str(item.get("label", f"OBJ-{oid:02d}")),
                    track_id=tid,
                )
            )

        comp = render_scene_composite(renderer, meshes, objs, K_c, canvas_hw)
        avg_score = float(np.mean([o.score for o in objs])) if objs else 0.0
        ms = float(rec.get("elapsed_ms", 0.0))
        per_obj_ms = ms / max(1, len(objs)) if ms > 0 else 0.0

        def _pick_pip_obj():
            if not objs:
                return None
            if pip_obj_id is not None:
                for o in objs:
                    if o.obj_id == pip_obj_id:
                        return o
            return objs[0]

        pip_target = _pick_pip_obj()

        # On Frame 0, briefly flash the Zero-Shot Detection & Segmentation lock-on before tracking starts
        if idx == 0 and detect_hold_frames > 0:
            seg0 = compose_detection_seg(canvas, objs, comp, mask_alpha=0.38, draw_boxes=True)
            pose0 = compose_pose_overlay(
                canvas,
                objs,
                comp,
                fill_alpha=0.18,
                edge_glow=True,
                edge_thickness=2,
                shade_mode="per_instance",
                draw_axes=draw_axes,
                meshes=meshes,
                K=K_c,
            )
            for h_i in range(detect_hold_frames):
                u = smoothstep(h_i / max(1, detect_hold_frames - 1))
                blended = cv2.addWeighted(pose0, u, seg0, 1.0 - u, 0.0)
                if pip_first_obj and pip_target is not None:
                    pip = render_cad_turntable_card(
                        renderer, meshes[pip_target.obj_id], size=196, R_pose=pip_target.R,
                        shade_mode="cad_color", tint_color=pip_target.color or accent,
                    )
                    draw_cad_pip_card(blended, pip, title="LIVE 3D ORIENTATION", corner="bottom_right", accent=(0, 229, 255))
                draw_telemetry_hud(
                    blended,
                    scene_tag=scene_tag,
                    mode_tag="FRAME 0 · ZERO-SHOT DETECT",
                    accent=(0, 229, 255),
                    metrics=[("TRACKS", f"{len(objs):02d}"), ("CONF", f"{avg_score:.2f}"), ("STAGE", "Metric6D")],
                    progress=(step + 1) / max(1, total_out),
                )
                draw_stage_caption(blended, "Zero-Shot Initialization (Frame 0)", "Detecting Unseen Objects from 3D CAD Prompts", accent=(0, 229, 255))
                writer.write(blended)
                step += 1

        frame = compose_pose_overlay(
            canvas,
            objs,
            comp,
            fill_alpha=0.16,
            edge_glow=True,
            edge_thickness=2,
            shade_mode="per_instance",
            draw_axes=draw_axes,
            meshes=meshes,
            K=K_c,
        )
        if pip_first_obj and pip_target is not None:
            pip = render_cad_turntable_card(
                renderer,
                meshes[pip_target.obj_id],
                size=196,
                R_pose=pip_target.R,
                shade_mode="cad_color",
                tint_color=pip_target.color or accent,
            )
            draw_cad_pip_card(frame, pip, title="LIVE 3D POSE", corner="bottom_right", accent=accent)

        mode_str = "METRIC6D TRACKING" if rec["mode"] == "track" else f"METRIC6D ({rec['mode'].upper()})"
        metrics = [
            ("TRACKS", f"{len(objs):02d}"),
            ("CONF", f"{avg_score:.2f}"),
            ("TRACK", f"{per_obj_ms:3.0f} ms/obj" if rec["mode"] == "track" else "INIT"),
        ]
        draw_telemetry_hud(
            frame,
            scene_tag=scene_tag,
            mode_tag=mode_str,
            accent=accent,
            metrics=metrics,
            progress=(step + 1) / max(1, total_out),
        )
        draw_stage_caption(frame, "Continuous 6DoF Detect-and-Track", subtitle_info, accent=accent)
        writer.write(frame)
        step += 1


def render_montage_card_clip(
    writer: VideoWriter,
    renderer: BatchMeshRenderer,
    meshes: dict[int, MeshAsset],
    rgb_canvas: np.ndarray,
    K_canvas: np.ndarray,
    objects: list[SceneObject],
    *,
    fps: float = 30.0,
    duration_s: float = 2.6,
    scene_tag: str = "ONE-SHOT",
    caption: str = "Zero-Shot Cross-Domain Generalization",
    subtitle: str = "",
    shade_mode: str = "per_instance",
    precision_str: str = "",
) -> None:
    """Render a crisp 2.6s split-wipe card transitioning from Detection+Seg to 6D CAD Pose."""
    h, w = rgb_canvas.shape[:2]
    comp = render_scene_composite(renderer, meshes, objects, K_canvas, (h, w))
    seg_img = compose_detection_seg(rgb_canvas, objects, comp, mask_alpha=0.42, draw_boxes=True)
    pose_img = compose_pose_overlay(
        rgb_canvas,
        objects,
        comp,
        fill_alpha=0.28,
        edge_glow=True,
        edge_thickness=2,
        shade_mode=shade_mode,
        draw_axes=(len(objects) <= 12),
        meshes=meshes,
        K=K_canvas,
    )
    n_frames = max(18, int(round(duration_s * fps)))
    metrics = [("OBJECTS", f"{len(objects):02d}"), ("MODE", "ZERO-SHOT")]
    if precision_str:
        metrics.append(("MSSD", precision_str))

    for i in range(n_frames):
        u = i / max(1, n_frames - 1)
        # Hold seg briefly (0..0.22), wipe across (0.22..0.72), hold 6D pose (0.72..1.0)
        if u < 0.22:
            wp = 0.0
            mode_tag, accent = "2D DETECTION & SEG", (0, 229, 255)
        elif u < 0.72:
            wp = smoothstep((u - 0.22) / 0.50)
            mode_tag, accent = "SEG  ->  6DoF POSE", (56, 255, 148)
        else:
            wp = 1.0
            mode_tag, accent = "6DoF POSE LOCKED", (56, 255, 148)
        frame = compose_split_wipe(seg_img, pose_img, wp, angle_deg=11.0, line_color=(0, 229, 255))
        draw_telemetry_hud(frame, scene_tag=scene_tag, mode_tag=mode_tag, accent=accent, metrics=metrics, progress=u)
        draw_stage_caption(frame, caption, subtitle, accent=accent)
        writer.write(frame)


def render_dual_twin_clip(
    writer: VideoWriter,
    renderer: BatchMeshRenderer,
    meshes: dict[int, MeshAsset],
    frames: list[tuple[int, np.ndarray]],
    tracks_payload: dict,
    *,
    canvas_hw: tuple[int, int] = (1080, 1920),
    fps: float = 30.0,
    scene_tag: str = "REAL OBJECT 6DoF",
    draw_axes: bool = True,
    detect_hold_frames: int = 18,
) -> None:
    """Render side-by-side Real RGB AR (left) + Live 3D Digital Twin Studio (right)."""
    from scipy.spatial.transform import Rotation

    h, w = canvas_hw
    src_h, src_w = frames[0][1].shape[:2]
    # Portrait phone feeds take exact height-matched width (~608px on 1080p); landscape feeds split 50/50.
    left_w = int(round(h * (src_w / max(1, src_h)))) if src_h > src_w else (w // 2)
    left_w = max(480, min(w - 640, left_w))
    left_w -= left_w % 2
    right_w = w - left_w

    K_src = np.asarray(tracks_payload["K"], dtype=np.float64).reshape(3, 3)
    records = tracks_payload["frames"][: len(frames)]
    all_ts = [np.asarray(o["t"], dtype=np.float64) for r in records for o in r["objects"]]
    t_med = np.median(np.stack(all_ts, axis=0), axis=0) if all_ts else np.array([0.0, 0.0, 400.0])

    max_diam = max((m.diameter for m in meshes.values()), default=150.0)
    f_r = float(h) * 0.98
    K_right = np.array([[f_r, 0.0, 0.5 * right_w], [0.0, f_r, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_studio = orbit_camera_transform(t_med, yaw_deg=-22.0, pitch_deg=15.0, zoom=0.72)

    total_frames = len(frames) + detect_hold_frames
    step = 0
    prev_R: np.ndarray | None = None

    for idx, ((_, rgb), rec) in enumerate(zip(frames, records)):
        left_rgb, K_left = fit_to_canvas(rgb, K_src, (h, left_w), mode="cover")
        objs = [
            SceneObject(
                obj_id=int(o["obj_id"]),
                R=np.asarray(o["R"], dtype=np.float64).reshape(3, 3),
                t=np.asarray(o["t"], dtype=np.float64).reshape(3),
                score=float(o["score"]),
                color=(56, 255, 148) if len(rec["objects"]) == 1 else DEMO_PALETTE[(int(o.get("track_id", i + 1)) - 1) % len(DEMO_PALETTE)],
                label=str(o.get("label", "")),
                track_id=int(o.get("track_id", i + 1)),
            )
            for i, o in enumerate(rec["objects"])
        ]
        comp_l = render_scene_composite(renderer, meshes, objs, K_left, (h, left_w))
        left_pose = compose_pose_overlay(
            left_rgb, objs, comp_l,
            fill_alpha=0.16, edge_glow=True, edge_thickness=2,
            uniform_edge_color=(64, 255, 158) if len(objs) == 1 else None,
            shade_mode="cad_color", draw_axes=draw_axes, meshes=meshes, K=K_left,
        )

        objs_twin = transform_objects(objs, T_studio)
        comp_r = render_scene_composite(renderer, meshes, objs_twin, K_right, (h, right_w))
        right_studio = compose_studio_3d(
            objs_twin, comp_r, K_right,
            centroid_orig=t_med, T_virt_orig=T_studio,
            shade_mode="cad_color", edge_tint=(92, 240, 198), edge_alpha=0.52,
            draw_grid=True, grid_extent_mm=max(180.0, max_diam * 1.05), grid_y_offset_mm=max(90.0, max_diam * 0.58),
        )
        if draw_axes and objs_twin:
            _draw_3d_axes(right_studio, objs_twin, meshes, K_right, axis_scale=0.30, thickness=3)

        lead = objs[0] if objs else None
        if lead is not None:
            ang_vel = 0.0 if prev_R is None else float(np.degrees(np.linalg.norm(Rotation.from_matrix(prev_R.T @ lead.R).as_rotvec()))) * fps
            prev_R = lead.R
            metrics = [
                ("X / Y / Z", f"{lead.t[0]:+05.0f} {lead.t[1]:+05.0f} {lead.t[2]:03.0f}mm"),
                ("SPIN VEL", f"{ang_vel:4.0f} °/s"),
                ("CONF", f"{lead.score:.2f}"),
            ]
        else:
            metrics = [("TRACKS", "00"), ("CONF", "0.00")]

        def _compose(left_im: np.ndarray, mode_tag: str, cap: str, sub: str, accent: tuple[int, int, int], prog: float) -> np.ndarray:
            right_im = right_studio.copy()
            draw_telemetry_hud(right_im, scene_tag="LIVE 3D DIGITAL TWIN", mode_tag=mode_tag, accent=accent, metrics=metrics, progress=None)
            draw_stage_caption(right_im, cap, sub, accent=accent, bottom_margin=32)
            lp = left_im.copy()
            draw_glass_pill(lp, f"REAL RGB  ·  {scene_tag}", (22, 26), font_size=18, dot_color=accent, border_color=accent)
            canvas = np.hstack([lp, right_im])
            canvas[:, left_w - 1 : left_w + 2] = (32, 86, 112)
            canvas[-4:, :] = (16, 22, 34)
            fw = int(round(np.clip(prog, 0.0, 1.0) * w))
            if fw > 0:
                canvas[-4:, :fw] = accent
            return canvas

        if idx == 0 and detect_hold_frames > 0:
            left_seg = compose_detection_seg(left_rgb, objs, comp_l, mask_alpha=0.38, draw_boxes=True)
            for h_i in range(detect_hold_frames):
                u = smoothstep(h_i / max(1, detect_hold_frames - 1))
                writer.write(_compose(
                    cv2.addWeighted(left_pose, u, left_seg, 1.0 - u, 0.0),
                    "FRAME 0 · ZERO-SHOT INIT",
                    "Zero-Shot Monocular RGB 6DoF Initialization",
                    "SAM 3 + Metric6D (Depth-Free · Custom 3D CAD Mesh)",
                    (0, 229, 255), (step + 1) / max(1, total_frames),
                ))
                step += 1

        writer.write(_compose(
            left_pose, "METRIC6D TRACKING",
            f"Monocular RGB 6DoF Tracking · {scene_tag}",
            "Real-Time 3D Pose Synchronization (No Depth Sensor)",
            (56, 255, 148), (step + 1) / max(1, total_frames),
        ))
        step += 1


def render_vertical_ar_clip(
    writer: VideoWriter,
    renderer: BatchMeshRenderer,
    meshes: dict[int, MeshAsset],
    frames: list[tuple[int, np.ndarray]],
    tracks_payload: dict,
    *,
    canvas_hw: tuple[int, int] = (1280, 720),
    fps: float = 30.0,
    scene_tag: str = "Metric6D 6DoF",
    draw_axes: bool = True,
    detect_hold_frames: int = 18,
) -> None:
    """Render a native portrait phone AR video with glowing wireframes, 3D axes, and compact HUD."""
    from scipy.spatial.transform import Rotation

    K_src = np.asarray(tracks_payload["K"], dtype=np.float64).reshape(3, 3)
    records = tracks_payload["frames"][: len(frames)]
    prev_R: np.ndarray | None = None

    for idx, ((_, rgb), rec) in enumerate(zip(frames, records)):
        v_rgb, K_v = fit_to_canvas(rgb, K_src, canvas_hw, mode="cover")
        objs = [
            SceneObject(
                obj_id=int(o["obj_id"]),
                R=np.asarray(o["R"], dtype=np.float64).reshape(3, 3),
                t=np.asarray(o["t"], dtype=np.float64).reshape(3),
                score=float(o["score"]),
                color=(56, 255, 148) if len(rec["objects"]) == 1 else DEMO_PALETTE[(int(o.get("track_id", i + 1)) - 1) % len(DEMO_PALETTE)],
                track_id=int(o.get("track_id", i + 1)),
            )
            for i, o in enumerate(rec["objects"])
        ]
        comp_v = render_scene_composite(renderer, meshes, objs, K_v, canvas_hw)
        v_pose = compose_pose_overlay(
            v_rgb, objs, comp_v,
            fill_alpha=0.16, edge_glow=True, edge_thickness=2,
            uniform_edge_color=(64, 255, 158) if len(objs) == 1 else None,
            shade_mode="cad_color", draw_axes=draw_axes, meshes=meshes, K=K_v,
        )
        lead = objs[0] if objs else None
        if lead is not None:
            rpy = Rotation.from_matrix(lead.R).as_euler("xyz", degrees=True)
            ang_vel = 0.0 if prev_R is None else float(np.degrees(np.linalg.norm(Rotation.from_matrix(prev_R.T @ lead.R).as_rotvec()))) * fps
            prev_R = lead.R
            top_txt = f"{scene_tag}  |  {ang_vel:3.0f}°/s  |  {lead.score:.2f}"
            sub_txt = f"Z={lead.t[2]:.0f}mm  R {rpy[0]:+.0f}°  P {rpy[1]:+.0f}°  Y {rpy[2]:+.0f}°"
        else:
            top_txt, sub_txt = f"{scene_tag}  |  SEARCHING", "Waiting for object..."

        if idx == 0 and detect_hold_frames > 0:
            v_seg = compose_detection_seg(v_rgb, objs, comp_v, mask_alpha=0.38, draw_boxes=True)
            for h_i in range(detect_hold_frames):
                u = smoothstep(h_i / max(1, detect_hold_frames - 1))
                vb = cv2.addWeighted(v_pose, u, v_seg, 1.0 - u, 0.0)
                draw_glass_pill(vb, "METRIC6D · ZERO-SHOT INIT", (20, 26), font_size=19, dot_color=(0, 229, 255), border_color=(0, 229, 255))
                draw_stage_caption(vb, f"{scene_tag} · Locked", sub_txt, accent=(0, 229, 255), bottom_margin=34)
                writer.write(vb)

        vo = v_pose.copy()
        draw_glass_pill(vo, top_txt, (20, 26), font_size=19, dot_color=(56, 255, 148), border_color=(56, 255, 148))
        draw_stage_caption(vo, scene_tag, sub_txt, accent=(56, 255, 148), bottom_margin=34)
        writer.write(vo)


def cmd_track(args: argparse.Namespace) -> None:
    """Run Detect-and-Track on any custom video/image folder + CAD meshes and export MP4."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    frames = list(iter_video_frames(args.video, start=args.start_frame, max_frames=args.max_frames, stride=args.stride))
    if not frames:
        raise ValueError(f"No frames loaded from {args.video}")
    h0, w0 = frames[0][1].shape[:2]
    K = estimate_intrinsics(w0, h0, K=args.K, fov_deg=args.fov_deg)

    meshes: dict[int, MeshAsset] = {}
    labels: dict[int, str] = {}
    for idx, mesh_path in enumerate(args.meshes, start=1):
        p = Path(mesh_path)
        meshes[idx] = load_demo_mesh(p, device, scale=args.mesh_scale, center=args.center_mesh)
        labels[idx] = p.stem

    renderer = BatchMeshRenderer(device)
    tracks_json = Path(args.tracks_json) if args.tracks_json else Path(args.output).with_suffix(".tracks.json")

    if args.reuse_tracks and tracks_json.is_file():
        payload = load_tracks_json(tracks_json)
        print(f"Loaded cached tracks from {tracks_json} ({len(payload['frames'])} frames)")
    else:
        refiner, cfg = load_refiner_checkpoint(args.refiner or _default_refiner_ckpt(), device)
        if args.prompts:
            prompts = tuple(args.prompts)
        elif args.prompt_domain == "industrial":
            prompts = INDUSTRIAL_PROMPTS
        elif args.prompt_domain == "everyday_expanded":
            prompts = EVERYDAY_EXPANDED_PROMPTS
        else:
            prompts = EVERYDAY_PROMPTS
        sym_axis = None
        if args.symmetry_axis:
            vals = [float(x) for x in str(args.symmetry_axis).replace(";", ",").split(",") if x.strip()]
            if len(vals) != 3:
                raise ValueError(f"Expected 3 floats for --symmetry-axis (e.g. '0,1,0'), got: {args.symmetry_axis!r}")
            sym_axis = tuple(vals)
        tracker = VideoPoseTracker(
            refiner,
            renderer,
            meshes,
            crop_size=cfg.get("crop_size", 256),
            num_templates=args.num_templates,
            prompts=prompts,
            sam3_weights=args.sam3_weights,
            smooth=not args.no_smooth,
            symmetry_axis=sym_axis,
        )
        payload = tracker.run_sequence(
            frames,
            K,
            num_track_iters=args.track_iters,
            min_detect_score=args.min_score,
            max_per_obj=args.max_per_obj,
            redetect_interval=args.redetect_interval,
            dark_lift=(args.prompt_domain == "industrial"),
            fast_motion=args.fast_motion,
            realtime=args.realtime,
            labels=labels,
        )
        save_tracks_json(tracks_json, payload)
        print(f"Saved tracks to {tracks_json}")

    out_w, out_h = args.width, args.height
    if args.layout == "vertical_ar" and out_w > out_h:
        out_w, out_h = 720, 1280
    with VideoWriter(args.output, out_w, out_h, fps=args.fps) as writer:
        if args.layout == "dual_twin":
            render_dual_twin_clip(
                writer,
                renderer,
                meshes,
                frames,
                payload,
                canvas_hw=(out_h, out_w),
                fps=args.fps,
                scene_tag=args.scene_tag,
                draw_axes=not args.no_axes,
            )
        elif args.layout == "vertical_ar":
            render_vertical_ar_clip(
                writer,
                renderer,
                meshes,
                frames,
                payload,
                canvas_hw=(out_h, out_w),
                fps=args.fps,
                scene_tag=args.scene_tag,
                draw_axes=not args.no_axes,
            )
        else:
            render_tracking_clip(
                writer,
                renderer,
                meshes,
                frames,
                payload,
                canvas_hw=(out_h, out_w),
                scene_tag=args.scene_tag,
                draw_axes=not args.no_axes,
                pip_first_obj=not args.no_pip,
            )
    print(f"Wrote tracking video ({args.layout}, {out_w}x{out_h}) -> {args.output}")


def cmd_orbit(args: argparse.Namespace) -> None:
    """Render a Depth-Free 3D Orbit Reveal video from a BOP scene or a custom photo + CAD meshes."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    renderer = BatchMeshRenderer(device)

    if args.bop_dataset:
        rgb, K, models, _ = _load_bop_scene_frame(args.bop_dataset, args.split, args.scene, args.im_id, args.camera)
        if args.preds_csv:
            objects = _load_preds_from_csv(args.preds_csv, args.scene, args.im_id, min_score=args.min_score)
        else:
            raise ValueError("For --bop-dataset orbit mode, provide --preds-csv (or use custom --image + --meshes)")
        used_ids = sorted({o.obj_id for o in objects})
        meshes = {
            oid: load_demo_mesh(models[oid].get("render_mesh_path", models[oid]["mesh_path"]), device, diameter=models[oid]["diameter"])
            for oid in used_ids
        }
        scene_tag = args.scene_tag or f"{args.bop_dataset.upper()} · SCENE {args.scene:02d}"
    else:
        if not args.image:
            raise ValueError("Provide either --bop-dataset or --image for orbit mode")
        if not args.meshes:
            raise ValueError("Provide at least one CAD mesh via --meshes when using --image in orbit mode")
        bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        K = estimate_intrinsics(rgb.shape[1], rgb.shape[0], K=args.K, fov_deg=args.fov_deg)
        meshes = {
            idx: load_demo_mesh(p, device, scale=args.mesh_scale, center=args.center_mesh)
            for idx, p in enumerate(args.meshes, start=1)
        }
        refiner, cfg = load_refiner_checkpoint(args.refiner or _default_refiner_ckpt(), device)
        prompts = INDUSTRIAL_PROMPTS if args.prompt_domain == "industrial" else EVERYDAY_PROMPTS
        tracker = VideoPoseTracker(
            refiner,
            renderer,
            meshes,
            crop_size=cfg.get("crop_size", 256),
            prompts=prompts,
            sam3_weights=args.sam3_weights,
        )
        tracks, _ = tracker.detect_frame(rgb, K, min_score=args.min_score, max_per_obj=args.max_per_obj)
        objects = [
            SceneObject(obj_id=tr.obj_id, R=tr.R, t=tr.t, score=tr.score, color=DEMO_PALETTE[i % len(DEMO_PALETTE)], label=tr.label)
            for i, tr in enumerate(tracks)
        ]
        scene_tag = args.scene_tag or "CUSTOM SCENE"

    roi = _compute_tight_roi(meshes, objects, K, rgb.shape[:2], pad_frac=args.roi_pad) if args.tight_crop else None
    canvas_hw = (args.height, args.width)
    rgb_c, K_c = fit_to_canvas(rgb, K, canvas_hw, crop_roi_xyxy=roi, mode="cover")

    with VideoWriter(args.output, args.width, args.height, fps=args.fps) as writer:
        render_orbit_reveal_clip(
            writer,
            renderer,
            meshes,
            rgb_c,
            K_c,
            objects,
            fps=args.fps,
            scene_tag=scene_tag,
            subtitle_metric=args.metric_tag,
            shade_mode=args.shade_mode,
            yaw_max_deg=args.yaw_deg,
            pitch_max_deg=args.pitch_deg,
            zoom_max=args.orbit_zoom,
            orbit_mode=args.orbit_mode,
            pip_obj_id=objects[0].obj_id if (objects and not args.no_pip) else None,
        )
    print(f"Wrote 3D orbit reveal video -> {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Metric6D 6DoF Video Tracking & 3D Orbit Demo CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand: track
    p_trk = sub.add_parser("track", help="Run zero-shot Detect-and-Track on any custom RGB video + CAD meshes")
    p_trk.add_argument("--video", required=True, help="Path to .mp4/.mov/.avi video or directory of RGB frames")
    p_trk.add_argument("--meshes", nargs="+", required=True, help="One or more 3D CAD mesh files (.ply/.obj/.glb/.stl)")
    p_trk.add_argument("--output", required=True, help="Output .mp4 path")
    p_trk.add_argument("--weights", "--refiner", dest="refiner", default=None, help="Path to Metric6D checkpoint (.pt)")
    p_trk.add_argument("--sam3-weights", default=None, help="Optional SAM 3 weights directory (defaults to pretrained/sam3 or METRIC6D_SAM3_DIR)")
    p_trk.add_argument("--K", default=None, help="Camera intrinsics: 'fx,fy,cx,cy', 9 comma floats, or JSON file")
    p_trk.add_argument("--fov-deg", type=float, default=60.0, help="Horizontal FOV (deg) used if --K is omitted")
    p_trk.add_argument("--mesh-scale", type=float, default=1.0, help="Scale mesh vertices (use 1000 for meter-unit meshes)")
    p_trk.add_argument("--center-mesh", action="store_true", help="Center mesh bounding box at origin before tracking")
    p_trk.add_argument("--prompt-domain", choices=("everyday", "everyday_expanded", "industrial"), default="everyday")
    p_trk.add_argument("--prompts", nargs="+", default=None, help="Optional custom SAM 3 text prompts (e.g. bottle 'tea bottle')")
    p_trk.add_argument("--fast-motion", action="store_true", help="Enable fast-spin mode (3 kinematic seeds + continuous local SO(3) burst + auto recovery)")
    p_trk.add_argument("--realtime", action="store_true", help="Enable batched 1-iter cross-object real-time tracking with LM-first PnP and on-demand fallback")
    p_trk.add_argument("--layout", choices=("overlay", "dual_twin", "vertical_ar"), default="overlay", help="Output video layout")
    p_trk.add_argument("--start-frame", type=int, default=0)
    p_trk.add_argument("--max-frames", type=int, default=None)
    p_trk.add_argument("--stride", type=int, default=1)
    p_trk.add_argument("--num-templates", type=int, default=600)
    p_trk.add_argument("--track-iters", type=int, default=2)
    p_trk.add_argument("--min-score", type=float, default=0.45)
    p_trk.add_argument("--max-per-obj", type=int, default=1)
    p_trk.add_argument("--redetect-interval", type=int, default=0, help="Optional periodic re-detection interval (frames)")
    p_trk.add_argument("--tracks-json", default=None, help="Optional path to save/load tracks JSON")
    p_trk.add_argument("--reuse-tracks", action="store_true", help="Skip GPU inference and re-render from cached tracks JSON")
    p_trk.add_argument("--no-smooth", action="store_true", help="Disable SE(3) temporal smoothing")
    p_trk.add_argument(
        "--symmetry-axis",
        default=None,
        help="Optional object-frame axial symmetry vector (e.g. '0,1,0' for Y-up bottles) to enable anisotropic yaw damping and stationary yaw lock",
    )
    p_trk.add_argument("--no-axes", action="store_true", help="Hide 3D RGB coordinate axes")
    p_trk.add_argument("--no-pip", action="store_true", help="Hide Picture-in-Picture 3D CAD card")
    p_trk.add_argument("--scene-tag", default="CUSTOM VIDEO TRACKING")
    p_trk.add_argument("--width", type=int, default=1920)
    p_trk.add_argument("--height", type=int, default=1080)
    p_trk.add_argument("--fps", type=float, default=30.0)
    p_trk.add_argument("--device", default="cuda")
    p_trk.set_defaults(func=cmd_track)

    # Subcommand: orbit
    p_orb = sub.add_parser("orbit", help="Render a Depth-Free 3D Orbit Reveal video from BOP or custom photo")
    p_orb.add_argument("--output", required=True, help="Output .mp4 path")
    p_orb.add_argument("--bop-dataset", default=None, help="BOP dataset name (e.g. xyzibd, ipd, itoddmv, tless)")
    p_orb.add_argument("--split", default="val")
    p_orb.add_argument("--scene", type=int, default=10)
    p_orb.add_argument("--im-id", type=int, default=20)
    p_orb.add_argument("--camera", default=None)
    p_orb.add_argument("--preds-csv", default=None, help="BOP predictions CSV for --bop-dataset")
    p_orb.add_argument("--image", default=None, help="Custom photo path (if not using --bop-dataset)")
    p_orb.add_argument("--meshes", nargs="*", default=[], help="Custom CAD meshes (if using --image)")
    p_orb.add_argument("--weights", "--refiner", dest="refiner", default=None, help="Path to Metric6D checkpoint (.pt)")
    p_orb.add_argument("--sam3-weights", default=None, help="Optional SAM 3 weights directory (defaults to pretrained/sam3 or METRIC6D_SAM3_DIR)")
    p_orb.add_argument("--K", default=None)
    p_orb.add_argument("--fov-deg", type=float, default=60.0)
    p_orb.add_argument("--mesh-scale", type=float, default=1.0)
    p_orb.add_argument("--center-mesh", action="store_true")
    p_orb.add_argument("--prompt-domain", choices=("industrial", "everyday"), default="industrial")
    p_orb.add_argument("--min-score", type=float, default=0.45)
    p_orb.add_argument("--max-per-obj", type=int, default=40)
    p_orb.add_argument("--shade-mode", choices=("studio_indigo", "per_instance", "cad_color"), default="studio_indigo")
    p_orb.add_argument("--orbit-mode", choices=("full360", "swing"), default="full360")
    p_orb.add_argument("--yaw-deg", type=float, default=360.0)
    p_orb.add_argument("--pitch-deg", type=float, default=20.0)
    p_orb.add_argument("--orbit-zoom", type=float, default=0.88)
    p_orb.add_argument("--tight-crop", action="store_true")
    p_orb.add_argument("--roi-pad", type=float, default=0.15)
    p_orb.add_argument("--no-pip", action="store_true")
    p_orb.add_argument("--scene-tag", default=None)
    p_orb.add_argument("--metric-tag", default="")
    p_orb.add_argument("--width", type=int, default=1920)
    p_orb.add_argument("--height", type=int, default=1080)
    p_orb.add_argument("--fps", type=float, default=30.0)
    p_orb.add_argument("--device", default="cuda")
    p_orb.set_defaults(func=cmd_orbit)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
