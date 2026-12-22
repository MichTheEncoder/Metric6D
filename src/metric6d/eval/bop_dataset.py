"""BOP scene groups and CAD metadata. All lengths are in millimeters."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

REFERENCE_CAMERA = {"ipd": "photoneo", "xyzibd": "xyz", "itoddmv": "3dlong"}


def load_bop_rgb_image(path: str | Path) -> np.ndarray:
    """Load a BOP RGB or monochrome image as uint8 RGB, preserving 12-bit uint16 TIFF range.

    Industrial cameras such as ITODD-MV ``cam0/cam1/cam2`` store 12-bit (0..4095) pixels inside
    ``uint16`` TIFFs. Plain ``cv2.imread(..., cv2.IMREAD_COLOR)`` assumes full 16-bit (0..65535)
    and right-shifts by 8, crushing 12-bit images into [0..15]. Scaling by ``255/4095`` when
    ``raw.max() <= 4095`` recovers the true 8-bit exposure while leaving standard 8-bit and true
    16-bit images exact.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Missing RGB/gray image: {path}")
    if raw.dtype == np.uint16:
        scale = 4095.0 if int(raw.max()) <= 4095 else 65535.0
        raw = np.clip(raw.astype(np.float32) * (255.0 / scale), 0.0, 255.0).astype(np.uint8)
    elif raw.dtype != np.uint8:
        mx = float(raw.max()) if raw.size else 1.0
        scale = 255.0 / mx if mx > 1.0 else 255.0
        raw = np.clip(raw.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
    if raw.ndim == 3 and raw.shape[2] == 4:
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)


def symmetry_transforms(info: dict, steps: int = 360) -> np.ndarray:
    """BOP continuous-after-discrete composition, including identity and axis offsets."""
    if steps < 1:
        raise ValueError("Expected a positive number of rotation samples")
    discrete = [np.eye(4)]
    for matrix in info.get("symmetries_discrete", []):
        discrete.append(np.asarray(matrix, float).reshape(4, 4))
    continuous = []
    for symmetry in info.get("symmetries_continuous", []):
        axis = np.asarray(symmetry["axis"], float)
        offset = np.asarray(symmetry.get("offset", [0, 0, 0]), float)
        angles = np.arange(steps) * (2 * np.pi / steps)
        R = Rotation.from_rotvec(angles[:, None] * axis / np.linalg.norm(axis)).as_matrix()
        matrices = np.tile(np.eye(4), (steps, 1, 1))
        matrices[:, :3, :3] = R
        matrices[:, :3, 3] = offset - R @ offset
        continuous.append(matrices)
    if not continuous:
        return np.asarray(discrete)
    return (np.concatenate(continuous)[:, None] @ np.asarray(discrete)).reshape(-1, 4, 4)


def _normalize_model_units(info: dict) -> dict:
    """Convert meter-unit BOP models_info entries (e.g. HOT-3D) to millimeters."""
    diameter = float(info.get("diameter", 0.0))
    sizes = [float(info.get(k, 0.0)) for k in ("size_x", "size_y", "size_z")]
    if not (0.0 < diameter < 2.0 and max(sizes) > 0.0 and max(sizes) < 2.0):
        return info
    scaled = dict(info)
    for key in ("diameter", "min_x", "min_y", "min_z", "size_x", "size_y", "size_z"):
        if key in scaled:
            scaled[key] = float(scaled[key]) * 1000.0
    if "symmetries_discrete" in scaled:
        mats = []
        for mat in scaled["symmetries_discrete"]:
            arr = np.asarray(mat, float).reshape(4, 4).copy()
            arr[:3, 3] *= 1000.0
            mats.append(arr.ravel().tolist())
        scaled["symmetries_discrete"] = mats
    if "symmetries_continuous" in scaled:
        cont = []
        for sym in scaled["symmetries_continuous"]:
            item = dict(sym)
            if "offset" in item:
                item["offset"] = (np.asarray(item["offset"], float) * 1000.0).tolist()
            cont.append(item)
        scaled["symmetries_continuous"] = cont
    return scaled


def load_bop_models(dataset_dir: str | Path) -> dict[int, dict]:
    """Use models_eval for MSSD/MSPD vertices and textured models/ for rendering."""
    root = Path(dataset_dir)
    folders = [root / name for name in ("models_eval", "models", "models_cad", "models_reconst")]
    folder = next((p for p in folders if (p / "models_info.json").is_file()), None)
    if folder is None:
        raise FileNotFoundError(f"No models_info.json under {root}")
    render_candidates = [root / name for name in ("models", "models_cad", "models_reconst", "models_eval")]
    models = {}
    for key, raw_info in json.loads((folder / "models_info.json").read_text()).items():
        filename = f"obj_{int(key):06d}.ply"
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        render_path = next((d / filename for d in render_candidates if (d / filename).is_file()), path)
        info = _normalize_model_units(raw_info)
        models[int(key)] = dict(
            info, mesh_path=path, render_mesh_path=render_path,
            symmetries=symmetry_transforms(info),
        )
    return models


def _annotations(scene, camera_file, name):
    suffix = camera_file.stem.removeprefix("scene_camera")
    for filename in dict.fromkeys([name + suffix + ".json", name + ".json"]):
        for parent in (camera_file.parent, scene):
            path = parent / filename
            if path.is_file():
                return json.loads(path.read_text())
    return {}


def _records(cameras, suffix):
    """Yield original annotation key, synchronized frame id, camera id, calibration."""
    items = enumerate(cameras) if isinstance(cameras, list) else cameras.items()
    for key, entry in items:
        if isinstance(entry, list):
            views = enumerate(entry)
        elif "cam_K" in entry:
            views = [(suffix, entry)]
        else:
            views = entry.items()
        for sensor, camera in views:
            yield str(key), int(camera.get("im_id", key)), str(camera.get("cam_id", sensor)), camera


def _select(annotations, key, im_id, sensor):
    rows = annotations.get(key, annotations.get(str(im_id), []))
    if isinstance(rows, dict):
        return rows.get(sensor, [])
    return [row for row in rows if str(row.get("cam_id", sensor)) == sensor]


def _image_path(scene, parent, sensor, im_id, key):
    names = [sensor]
    if sensor.isdigit():
        names.append("cam" + sensor)
    folders = [scene / f"{kind}_{name}" for name in names if name for kind in ("rgb", "gray")]
    if parent != scene:
        folders.append(parent)
    # Sensor-specific folders generally number frames by synchronized id.
    # In a shared image folder, the original JSON keys distinguish the cameras.
    original = int(key) if key.isdigit() else im_id
    shared = [scene / "rgb", scene / "gray"]
    for folder in folders + shared:
        if not folder.is_dir():
            continue
        indices = (original, im_id) if folder in shared else (im_id, original)
        for index in dict.fromkeys(indices):
            for ext in ("png", "jpg", "tif", "tiff", "jpeg"):
                path = folder / f"{index:06d}.{ext}"
                if path.is_file():
                    return path
    return None  # Metadata-only or hidden evaluation split.


def _depth_path(scene, parent, sensor, im_id, key):
    names = [sensor]
    if sensor.isdigit():
        names.append("cam" + sensor)
    folders = [scene / f"depth_{name}" for name in names if name]
    if parent != scene:
        depth_sibling = parent.parent / f"depth_{parent.name.split('_', 1)[-1]}"
        if depth_sibling != parent:
            folders.append(depth_sibling)
    original = int(key) if key.isdigit() else im_id
    shared = [scene / "depth"]
    for folder in folders + shared:
        if not folder.is_dir():
            continue
        indices = (original, im_id) if folder in shared else (im_id, original)
        for index in dict.fromkeys(indices):
            for ext in ("png", "tif", "tiff", "exr"):
                path = folder / f"{index:06d}.{ext}"
                if path.is_file():
                    return path
    return None


def resolve_split_dir(dataset_dir: str | Path, split: str) -> Path:
    root = Path(dataset_dir)
    folder = root / split
    if folder.is_dir():
        return folder
    fallbacks = {"val": ("val_primesense", "val_realsense"), "test": ("test_primesense",)}
    for name in fallbacks.get(split, ()):
        candidate = root / name
        if candidate.is_dir():
            return candidate
    return folder


def _load_multiview_targets(root: Path, split: str) -> dict[int, list[list[tuple[str, int]]]]:
    if split != "test":
        return {}
    path = root / "test_targets_multiview_bop25.json"
    if not path.is_file():
        return {}
    by_scene: dict[int, list[list[tuple[str, int]]]] = defaultdict(list)
    seen_refs: set[tuple[int, str, int]] = set()
    for row in json.loads(path.read_text()):
        pairs = [(str(cam), int(im)) for cam, im in row.get("im_id", [])]
        if not pairs:
            continue
        scene_id = int(row["scene_id"])
        ref_key = (scene_id, pairs[0][0], pairs[0][1])
        if ref_key in seen_refs:
            continue
        seen_refs.add(ref_key)
        by_scene[scene_id].append(pairs)
    return by_scene


def _load_singleview_targets(root: Path, split: str) -> dict[int, set[int]]:
    if split != "test":
        return {}
    for name in ("test_targets_bop24.json", "test_targets_bop19.json"):
        path = root / name
        if not path.is_file():
            continue
        by_scene: dict[int, set[int]] = defaultdict(set)
        for row in json.loads(path.read_text()):
            im_val = row.get("im_id")
            if isinstance(im_val, int):
                by_scene[int(row["scene_id"])].add(im_val)
        if by_scene:
            return by_scene
    return {}


def _select_wide_baseline(groups: dict[int, dict], sensor: str, ref_im: int, k: int = 5) -> list[int]:
    """Greedy farthest-point selection on camera centers in a static scene."""
    centers = {}
    for im, views in groups.items():
        v = views.get(sensor)
        if v is not None and v["T_cw"] is not None and v["image_path"] is not None:
            T = v["T_cw"]
            centers[im] = -T[:3, :3].T @ T[:3, 3]
    if ref_im not in centers:
        return [ref_im]
    chosen = [ref_im]
    candidates = sorted(centers)
    while len(chosen) < min(k, len(candidates)):
        best = max(candidates, key=lambda im: min(float(np.linalg.norm(centers[im] - centers[c])) for c in chosen))
        if best in chosen:
            break
        chosen.append(best)
    return chosen


def iter_bop_scenes(dataset_dir: str | Path, split: str) -> Iterator[dict]:
    """Yield one {scene_id, im_id, views} per synchronized frame.

    views maps sensor names ("" for classic) to K, T_cw, camera, image_path,
    gt and gt_info. T_cw is None when calibration lacks rig extrinsics.
    For test splits with official target files (test_targets_multiview_bop25.json,
    test_targets_bop24.json, or test_targets_bop19.json), yields only the unique
    official target frames in target order/view structure.
    """
    root = Path(dataset_dir)
    base = resolve_split_dir(root, split)
    is_xyzibd = root.name.lower() == "xyzibd"
    mv_targets = _load_multiview_targets(root, split)
    sv_targets = {} if mv_targets else _load_singleview_targets(root, split)
    for scene in sorted(p for p in base.iterdir() if p.is_dir() and p.name.isdigit()):
        scene_id = int(scene.name)
        if mv_targets and scene_id not in mv_targets:
            continue
        if sv_targets and scene_id not in sv_targets:
            continue
        groups = defaultdict(dict)
        files = sorted([*scene.glob("scene_camera*.json"), *scene.glob("*/scene_camera*.json")])
        if not files:
            raise FileNotFoundError(f"No scene camera metadata in {scene}")
        for file in files:
            suffix = file.stem.removeprefix("scene_camera").lstrip("_")
            if not suffix and file.parent != scene:
                suffix = file.parent.name.split("_", 1)[-1]
            gt = _annotations(scene, file, "scene_gt")
            info = _annotations(scene, file, "scene_gt_info")
            for key, im, sensor, cam in _records(json.loads(file.read_text()), suffix):
                if sensor in groups[im]:
                    raise ValueError(f"Repeated camera {sensor} in {scene.name}, frame {im}")
                T = None
                if "cam_R_w2c" in cam and "cam_t_w2c" in cam:
                    T = np.eye(4)
                    T[:3, :3] = np.reshape(cam["cam_R_w2c"], (3, 3))
                    T[:3, 3] = np.reshape(cam["cam_t_w2c"], 3)
                elif "R_w2c" in cam and "t_w2c" in cam:
                    T = np.eye(4)
                    T[:3, :3] = np.reshape(cam["R_w2c"], (3, 3))
                    T[:3, 3] = np.reshape(cam["t_w2c"], 3)
                groups[im][sensor] = {
                    "cam_id": sensor,
                    "source_cam_id": sensor,
                    "source_im_id": im,
                    "camera": cam,
                    "K": np.asarray(cam["cam_K"], float).reshape(3, 3),
                    "T_cw": T,
                    "image_path": _image_path(scene, file.parent, sensor, im, key),
                    "depth_path": _depth_path(scene, file.parent, sensor, im, key),
                    "depth_scale": float(cam.get("depth_scale", 1.0)),
                    "gt": _select(gt, key, im, sensor),
                    "gt_info": _select(info, key, im, sensor),
                }
        if mv_targets:
            for pairs in mv_targets[scene_id]:
                ref_cam, ref_im = pairs[0]
                if ref_im not in groups or ref_cam not in groups[ref_im]:
                    continue
                views = {ref_cam: dict(groups[ref_im][ref_cam])}
                seen = {(ref_cam, ref_im)}
                idx = 1
                for cam_k, im_k in pairs[1:]:
                    if (cam_k, im_k) in seen or im_k not in groups or cam_k not in groups[im_k]:
                        continue
                    seen.add((cam_k, im_k))
                    key_name = cam_k if cam_k not in views else f"{cam_k}_v{idx}"
                    views[key_name] = dict(groups[im_k][cam_k], cam_id=key_name)
                    idx += 1
                if views[ref_cam]["T_cw"] is None and any(
                    v["T_cw"] is not None for k, v in views.items() if k != ref_cam
                ):
                    views[ref_cam]["T_cw"] = np.eye(4)
                yield {"scene_id": scene_id, "im_id": ref_im, "views": views}
            continue
        if is_xyzibd:
            xyz_ims = [im for im in sorted(groups) if "xyz" in groups[im]]
            if xyz_ims:
                for ref_im in xyz_ims:
                    chosen = _select_wide_baseline(groups, "xyz", ref_im, k=5)
                    if len(chosen) == 1:
                        # A single capture can still have a calibrated camera rig.
                        yield {"scene_id": scene_id, "im_id": ref_im, "views": groups[ref_im]}
                        continue
                    views = {"xyz": groups[ref_im]["xyz"]}
                    for idx, im_k in enumerate(chosen[1:], 1):
                        key_name = f"xyz_v{idx}"
                        views[key_name] = dict(groups[im_k]["xyz"], cam_id=key_name)
                    yield {"scene_id": scene_id, "im_id": ref_im, "views": views}
                continue
        allowed = sv_targets.get(scene_id) if sv_targets else None
        for im, views in sorted(groups.items()):
            if allowed is not None and im not in allowed:
                continue
            yield {"scene_id": scene_id, "im_id": im, "views": views}
