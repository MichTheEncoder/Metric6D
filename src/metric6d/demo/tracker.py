"""Zero-shot video Detect-and-Track 6DoF pose engine (SAM 3 + Metric6D)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterator

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from scipy.special import expit

from metric6d.detector import (
    EVERYDAY_PROMPTS,
    INDUSTRIAL_PROMPTS,
    SAM3DINOv3Frontend,
    nms_3d_cross_object,
)
from metric6d.pipeline import Metric6DPipeline
from metric6d.refiner import Metric6D, load_metric6d, refine_object_multiview
from metric6d.renderer import BatchMeshRenderer, MeshAsset


def load_refiner_checkpoint(path: str | Path, device: str | torch.device = "cuda") -> tuple[Metric6D, dict]:
    """Load a Metric6D checkpoint onto device in eval mode."""
    model, cfg, _ = load_metric6d(path, device=device)
    return model, cfg


def estimate_intrinsics(
    width: int,
    height: int,
    *,
    K: np.ndarray | list[float] | str | Path | None = None,
    fov_deg: float = 60.0,
) -> np.ndarray:
    """Resolve 3x3 pinhole intrinsics from explicit K, JSON file, or horizontal FOV."""
    if K is not None:
        if isinstance(K, (str, Path)):
            p = Path(K)
            if p.is_file():
                data = json.loads(p.read_text())
                if isinstance(data, dict) and "cam_K" in data:
                    arr = np.asarray(data["cam_K"], dtype=np.float64)
                elif isinstance(data, dict) and all(k in data for k in ("fx", "fy", "cx", "cy")):
                    arr = np.array(
                        [[data["fx"], 0.0, data["cx"]], [0.0, data["fy"], data["cy"]], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
                else:
                    arr = np.asarray(data, dtype=np.float64)
                return arr.reshape(3, 3)
            vals = [float(x) for x in str(K).replace(";", ",").split(",") if x.strip()]
            if len(vals) == 4:
                fx, fy, cx, cy = vals
                return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            if len(vals) == 9:
                return np.asarray(vals, dtype=np.float64).reshape(3, 3)
            raise ValueError(f"Expected 4 (fx,fy,cx,cy) or 9 values for K, got: {K!r}")
        arr = np.asarray(K, dtype=np.float64)
        if arr.size == 4:
            fx, fy, cx, cy = arr.ravel()
            return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        return arr.reshape(3, 3)

    f = 0.5 * float(width) / np.tan(0.5 * np.deg2rad(float(fov_deg)))
    return np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]], dtype=np.float64)


def iter_video_frames(
    source: str | Path,
    *,
    start: int = 0,
    max_frames: int | None = None,
    stride: int = 1,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, rgb_uint8) from a video file (.mp4/.mov/.avi) or image folder."""
    path = Path(source)
    if path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        files = sorted(f for f in path.iterdir() if f.suffix.lower() in exts)
        selected = files[start :: max(1, stride)]
        if max_frames is not None:
            selected = selected[:max_frames]
        for idx, img_path in enumerate(selected):
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            yield start + idx * max(1, stride), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {path}")
    try:
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        raw_idx = start
        yielded = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if (raw_idx - start) % max(1, stride) == 0:
                yield raw_idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            raw_idx += 1
    finally:
        cap.release()


def _orthonormalize(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    out = U @ Vt
    if np.linalg.det(out) < 0:
        U[:, -1] *= -1.0
        out = U @ Vt
    return out


def decompose_swing_twist(
    R_rel: np.ndarray, axis: tuple[float, float, float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Decompose R_rel = R_swing @ R_twist around a unit object-frame symmetry axis.

    Returns (R_swing, R_twist, swing_deg, twist_deg):
    - R_twist is a pure rotation around `axis` by signed angle `twist_deg` in [-180, 180].
    - R_swing is the shortest geodesic rotation taking `axis` to `R_rel @ axis` by `swing_deg` in [0, 180].
    """
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    norm_a = float(np.linalg.norm(a))
    if norm_a < 1e-8:
        raise ValueError("Symmetry axis must be non-zero")
    a = a / norm_a

    R_m = _orthonormalize(R_rel)
    q = Rotation.from_matrix(R_m).as_quat()  # (x, y, z, w)
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    w = float(q[3])

    proj = float(np.dot(v, a)) * a
    qt = np.array([proj[0], proj[1], proj[2], w], dtype=np.float64)
    qt_norm = float(np.linalg.norm(qt))
    if qt_norm < 1e-8:
        # Pure 180-deg swing flipping `axis` to `-axis`: zero twist.
        R_twist = np.eye(3, dtype=np.float64)
        twist_deg = 0.0
    else:
        qt /= qt_norm
        R_twist = Rotation.from_quat(qt).as_matrix()
        twist_rad = 2.0 * float(np.arctan2(np.dot(qt[:3], a), qt[3]))
        twist_deg = float(np.degrees(np.arctan2(np.sin(twist_rad), np.cos(twist_rad))))

    R_swing = _orthonormalize(R_m @ R_twist.T)
    cos_s = float(np.clip(np.dot(a, R_swing @ a), -1.0, 1.0))
    swing_deg = float(np.degrees(np.arccos(cos_s)))
    return R_swing, R_twist, swing_deg, twist_deg


def align_twist_to_prior(
    R_meas: np.ndarray,
    R_prior: np.ndarray,
    axis: tuple[float, float, float] | np.ndarray,
) -> np.ndarray:
    """Keep R_meas's symmetry axis direction while preserving R_prior's axial twist (yaw)."""
    R_p = _orthonormalize(R_prior)
    R_m = _orthonormalize(R_meas)
    R_swing, _, _, _ = decompose_swing_twist(R_p.T @ R_m, axis)
    return _orthonormalize(R_p @ R_swing)


class SE3Smoother:
    """Motion-adaptive SE(3) exponential filter with optional axial symmetry yaw damping/lock."""

    def __init__(
        self,
        min_alpha: float = 0.42,
        max_alpha: float = 0.88,
        trans_ref_mm: float = 12.0,
        rot_ref_deg: float = 6.0,
        *,
        symmetry_axis: tuple[float, float, float] | np.ndarray | None = None,
        static_trans_mm: float = 7.5,
        static_swing_deg: float = 2.5,
        static_twist_alpha: float = 0.0,
        static_unlock_logit_gain: float = 0.60,
        static_unlock_min_logit: float = -0.60,
        static_max_twist_deg: float = 25.0,
        moving_twist_alpha_range: tuple[float, float] = (0.14, 0.72),
        moving_max_twist_deg: float = 65.0,
    ) -> None:
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.trans_ref_mm = float(trans_ref_mm)
        self.rot_ref_deg = float(rot_ref_deg)
        if symmetry_axis is not None:
            a = np.asarray(symmetry_axis, dtype=np.float64).reshape(3)
            self.symmetry_axis: np.ndarray | None = a / max(1e-8, float(np.linalg.norm(a)))
        else:
            self.symmetry_axis = None
        self.static_trans_mm = float(static_trans_mm)
        self.static_swing_deg = float(static_swing_deg)
        self.static_twist_alpha = float(static_twist_alpha)
        self.static_unlock_logit_gain = float(static_unlock_logit_gain)
        self.static_unlock_min_logit = float(static_unlock_min_logit)
        self.static_max_twist_deg = float(static_max_twist_deg)
        self.moving_twist_alpha_range = (
            float(moving_twist_alpha_range[0]),
            float(moving_twist_alpha_range[1]),
        )
        self.moving_max_twist_deg = float(moving_max_twist_deg)
        self._state: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._logit_ema: dict[int, float] = {}

    def reset(self, track_id: int | None = None) -> None:
        if track_id is None:
            self._state.clear()
            self._logit_ema.clear()
        else:
            self._state.pop(track_id, None)
            self._logit_ema.pop(track_id, None)

    def update(
        self,
        track_id: int,
        R_meas: np.ndarray,
        t_meas: np.ndarray,
        *,
        logit: float | None = None,
        cam_delta: tuple[np.ndarray, np.ndarray] | None = None,
        is_manipulated: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        R_m = _orthonormalize(R_meas)
        t_m = np.asarray(t_meas, dtype=np.float64).reshape(3)
        if track_id not in self._state:
            self._state[track_id] = (R_m, t_m.copy())
            if logit is not None and np.isfinite(logit):
                self._logit_ema[track_id] = float(logit)
            return R_m, t_m.copy()

        R_prev, t_prev = self._state[track_id]
        dt_cam = float(np.linalg.norm(t_m - t_prev))

        if self.symmetry_axis is None:
            cos_a = float(np.clip((np.trace(R_prev.T @ R_m) - 1.0) * 0.5, -1.0, 1.0))
            drot = float(np.degrees(np.arccos(cos_a)))
            motion = max(dt_cam / max(1e-3, self.trans_ref_mm), drot / max(1e-3, self.rot_ref_deg))
            alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * float(np.clip(motion, 0.0, 1.0))

            t_new = (1.0 - alpha) * t_prev + alpha * t_m
            slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R_prev, R_m])))
            R_new = slerp([alpha]).as_matrix()[0]
            self._state[track_id] = (R_new, t_new)
            return R_new, t_new

        # Anisotropic swing-twist filtering around `self.symmetry_axis`
        if cam_delta is not None:
            dR_c = _orthonormalize(cam_delta[0])
            dt_c = np.asarray(cam_delta[1], dtype=np.float64).reshape(3)
            R_base = _orthonormalize(dR_c @ R_prev)
            t_base = dR_c @ t_prev + dt_c
        else:
            R_base = R_prev
            t_base = t_prev

        dt_obj = float(np.linalg.norm(t_m - t_base))
        R_swing, _, swing_deg, twist_deg = decompose_swing_twist(R_base.T @ R_m, self.symmetry_axis)

        # Keep translation and symmetry-axis swing fully responsive (zero tilt/position lag).
        motion_t = max(dt_cam / max(1e-3, self.trans_ref_mm), swing_deg / max(1e-3, self.rot_ref_deg))
        alpha_t = self.min_alpha + (self.max_alpha - self.min_alpha) * float(np.clip(motion_t, 0.0, 1.0))
        t_new = (1.0 - alpha_t) * t_prev + alpha_t * t_m

        # Swing step smoothly aligns the symmetry axis toward R_m @ axis.
        slerp_sw = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([np.eye(3, dtype=np.float64), R_swing])))
        R_swing_step = slerp_sw([alpha_t]).as_matrix()[0]

        # Decide axial twist gain (yaw around symmetry axis): lock when stationary, damp by confidence when moving.
        prev_ema = self._logit_ema.get(track_id, -1.2)
        is_stationary = (
            (not is_manipulated)
            and (dt_obj < self.static_trans_mm)
            and (swing_deg < self.static_swing_deg)
        )
        if is_stationary:
            if abs(twist_deg) > self.static_max_twist_deg:
                alpha_tw = 0.0
            elif (
                logit is not None
                and np.isfinite(logit)
                and float(logit) >= self.static_unlock_min_logit
                and float(logit) >= prev_ema + self.static_unlock_logit_gain
            ):
                alpha_tw = 0.08
            else:
                alpha_tw = self.static_twist_alpha
        else:
            if abs(twist_deg) > self.moving_max_twist_deg and (logit is None or float(logit) < -1.0):
                alpha_tw = 0.0
            else:
                lo_a, hi_a = self.moving_twist_alpha_range
                if logit is not None and np.isfinite(logit):
                    # Confidence in [-2.2, -0.7] maps smoothly to [lo_a, hi_a]
                    conf_u = float(np.clip((float(logit) + 2.2) / 1.5, 0.0, 1.0))
                    alpha_tw = lo_a + (hi_a - lo_a) * conf_u
                else:
                    alpha_tw = 0.5 * (lo_a + hi_a)

        if abs(alpha_tw) > 1e-6 and abs(twist_deg) > 1e-6:
            R_twist_step = Rotation.from_rotvec(self.symmetry_axis * np.deg2rad(alpha_tw * twist_deg)).as_matrix()
        else:
            R_twist_step = np.eye(3, dtype=np.float64)

        R_new = _orthonormalize(R_base @ R_swing_step @ R_twist_step)
        self._state[track_id] = (R_new, t_new)
        if logit is not None and np.isfinite(logit):
            self._logit_ema[track_id] = 0.85 * prev_ema + 0.15 * float(logit)
        return R_new, t_new


@dataclass
class TrackState:
    """Active tracked 6DoF object instance."""

    track_id: int
    obj_id: int
    R: np.ndarray
    t: np.ndarray
    score: float
    logit: float = 0.0
    R_vel: np.ndarray | None = None
    t_vel: np.ndarray | None = None
    lost_frames: int = 0
    label: str = ""

    def predict_next_pose(self, vel_damp: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
        if self.R_vel is None or self.t_vel is None:
            return self.R.copy(), self.t.copy()
        rotvec = Rotation.from_matrix(self.R_vel).as_rotvec() * float(vel_damp)
        R_pred = Rotation.from_rotvec(rotvec).as_matrix() @ self.R
        t_pred = self.t + self.t_vel * float(vel_damp)
        return _orthonormalize(R_pred), t_pred

    def to_dict(self) -> dict:
        return {
            "track_id": int(self.track_id),
            "obj_id": int(self.obj_id),
            "R": np.asarray(self.R, dtype=float).reshape(3, 3).tolist(),
            "t": np.asarray(self.t, dtype=float).reshape(3).tolist(),
            "score": float(self.score),
            "logit": float(self.logit),
            "label": self.label,
        }


def save_tracks_json(path: str | Path, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2))


def load_tracks_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


class VideoPoseTracker:
    """Zero-shot SAM 3 + Metric6D Detect-and-Track engine for arbitrary monocular RGB videos."""

    def __init__(
        self,
        refiner: Metric6D,
        renderer: BatchMeshRenderer,
        meshes: dict[int, MeshAsset],
        *,
        crop_size: int = 256,
        num_templates: int = 600,
        prompts: tuple[str, ...] = EVERYDAY_PROMPTS,
        dino_backbone: str = "dinov3-vitl16-pretrain-lvd1689m",
        sam3_weights: str | Path | None = None,
        enable_sam3: bool = True,
        smooth: bool = True,
        symmetry_axis: tuple[float, float, float] | None = None,
        ransac_thresh_crop_px: float = 4.0,
    ) -> None:
        self.refiner = refiner.eval()
        self.renderer = renderer
        self.meshes = meshes
        self.device = next(refiner.parameters()).device
        self.crop_size = int(crop_size)
        self.prompts = prompts
        self.ransac_thresh_crop_px = float(ransac_thresh_crop_px)
        self.smoother = SE3Smoother(symmetry_axis=symmetry_axis) if smooth else None

        self.sam3_frontend: SAM3DINOv3Frontend | None = None
        self.sam3_bank = None
        if enable_sam3:
            self.sam3_frontend = SAM3DINOv3Frontend(
                dino_backbone=dino_backbone,
                sam3_weights=sam3_weights,
                device=self.device,
                num_templates=num_templates,
                cls_spatial_weight=0.0,
                rot_spatial_weight=0.35,
                prop_thresh=0.16,
                prop_nms_iou=0.70,
                prop_nms_mode="box",
                max_props=55,
                top2_tie_ratio=0.94,
            )
            self.sam3_bank = self.sam3_frontend.build_cad_bank(renderer, meshes)

        self.pipeline = Metric6DPipeline(
            refiner,
            renderer,
            meshes,
            num_templates=num_templates,
            crop_size=crop_size,
            cross_object_nms_iou=None,
            ransac_thresh_crop_px=ransac_thresh_crop_px,
        )
        self._next_track_id = 1

    @torch.inference_mode()
    def detect_frame(
        self,
        rgb: np.ndarray,
        K: np.ndarray,
        obj_ids: list[int] | None = None,
        *,
        top_k: int = 12,
        screen_k: int = 0,
        num_refine_iters: int = 3,
        min_score: float = 0.45,
        max_per_obj: int = 1,
        dark_lift: bool = False,
        labels: dict[int, str] | None = None,
    ) -> tuple[list[TrackState], float]:
        """Run full zero-shot SAM 3 + Metric6D detection & 6DoF estimation on a keyframe."""
        if self.sam3_frontend is None or self.sam3_bank is None:
            raise RuntimeError("SAM3 frontend is disabled; supply initial poses or enable_sam3=True")
        t0 = perf_counter()
        ids = list(self.meshes.keys()) if obj_ids is None else list(obj_ids)
        vdets, _ = self.sam3_frontend.detect_view(
            rgb,
            self.prompts,
            self.sam3_bank,
            multi_view=False,
            dark_lift=dark_lift,
        )
        preds = self.pipeline.infer_single_view(
            rgb,
            K,
            ids,
            top_k=top_k,
            screen_k=screen_k,
            num_refine_iters=num_refine_iters,
            external_detections=vdets,
            check_180_flips=True,
            post_pnp_rescore=True,
            inject_flips=True,
            prune_ratio=0.5,
            batch_views=True,
            dedup_pnp=True,
            early_stop_logit=-6.0,
        )
        bop_rows = [p.to_bop(0, 0) for p in preds]
        bop_rows = nms_3d_cross_object(
            bop_rows,
            {oid: {"diameter": self.meshes[oid].diameter} for oid in ids},
            ratio=0.30,
        )
        counts: dict[int, int] = {}
        tracks: list[TrackState] = []
        for row in sorted(bop_rows, key=lambda r: -float(r["score"])):
            score = float(row["score"])
            if score < min_score:
                continue
            oid = int(row["obj_id"])
            if max_per_obj > 0 and counts.get(oid, 0) >= max_per_obj:
                continue
            counts[oid] = counts.get(oid, 0) + 1
            tid = self._next_track_id
            self._next_track_id += 1
            R = _orthonormalize(row["R"])
            t = np.asarray(row["t"], dtype=np.float64).reshape(3)
            if self.smoother is not None:
                R, t = self.smoother.update(tid, R, t)
            tracks.append(
                TrackState(
                    track_id=tid,
                    obj_id=oid,
                    R=R,
                    t=t,
                    score=score,
                    logit=float(np.log(np.clip(score, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(score, 1e-4, 1.0 - 1e-4)))),
                    label=(labels or {}).get(oid, f"OBJ-{oid:02d}"),
                )
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return tracks, (perf_counter() - t0) * 1000.0

    @staticmethod
    def _local_so3_burst(R_base: np.ndarray, t_base: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Generate continuous local rotational perturbations (no 90/180 symmetry jumps)."""
        poses: list[tuple[np.ndarray, np.ndarray]] = [(R_base, t_base)]
        deltas = [
            (22, 0, 0), (-22, 0, 0),
            (0, 22, 0), (0, -22, 0),
            (0, 0, 22), (0, 0, -22),
            (0, 42, 0), (0, -42, 0),
            (40, 0, 0), (-40, 0, 0),
        ]
        for euler in deltas:
            dR = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
            poses.append((_orthonormalize(R_base @ dR), t_base.copy()))
        return poses

    @torch.inference_mode()
    def track_frame(
        self,
        rgb: np.ndarray,
        K: np.ndarray,
        tracks: list[TrackState],
        *,
        num_iters: int = 2,
        min_keep_logit: float = -3.0,
        max_lost_frames: int = 8,
        max_jump_diam_ratio: float = 0.85,
        pad_scale: float = 1.45,
        fast_motion: bool = False,
        burst_trigger_logit: float = -0.35,
    ) -> tuple[list[TrackState], float]:
        """Advance all active tracks by one frame using Metric6D refinement only (no detector)."""
        t0 = perf_counter()
        eye4 = np.eye(4, dtype=np.float64)
        updated: list[TrackState] = []
        for tr in tracks:
            mesh = self.meshes[tr.obj_id]
            init_poses: list[tuple[np.ndarray, np.ndarray]] = [(tr.R, tr.t)]
            if fast_motion:
                p1_R, p1_t = tr.predict_next_pose(vel_damp=0.90)
                p2_R, p2_t = tr.predict_next_pose(vel_damp=1.30)
                if tr.R_vel is not None:
                    init_poses.append((p1_R, p1_t))
                    init_poses.append((p2_R, p2_t))
            else:
                pred_R, pred_t = tr.predict_next_pose(vel_damp=0.55)
                if tr.t_vel is not None and float(np.linalg.norm(tr.t_vel)) > 1.5:
                    init_poses.append((pred_R, pred_t))

            res = refine_object_multiview(
                self.refiner,
                self.renderer,
                mesh,
                [rgb],
                [K],
                [eye4],
                init_poses,
                num_iters=num_iters,
                prune_ratio=0.5,
                crop_size=self.crop_size,
                pad_scale=pad_scale,
                ransac_thresh_crop_px=self.ransac_thresh_crop_px,
                post_pnp_rescore=True,
                batch_views=True,
                dedup_pnp=True,
            )
            logit = float(res.best_score) if np.isfinite(res.best_score) else -10.0

            # Fast-spin continuous local SO(3) recovery burst if score dips (no 180-deg symmetry flips!)
            if fast_motion and logit < burst_trigger_logit:
                anchor_R, anchor_t = tr.predict_next_pose(vel_damp=0.80)
                burst_poses = self._local_so3_burst(anchor_R, anchor_t)
                if np.isfinite(res.best_score):
                    burst_poses.insert(0, (_orthonormalize(res.best_R), np.asarray(res.best_t, dtype=np.float64).reshape(3)))
                res_b = refine_object_multiview(
                    self.refiner,
                    self.renderer,
                    mesh,
                    [rgb],
                    [K],
                    [eye4],
                    burst_poses,
                    num_iters=max(num_iters, 3),
                    prune_ratio=0.5,
                    crop_size=self.crop_size,
                    pad_scale=max(pad_scale, 1.65),
                    ransac_thresh_crop_px=self.ransac_thresh_crop_px,
                    screen_to_k=4,
                    check_180_flips=False,
                    post_pnp_rescore=True,
                    batch_views=True,
                    dedup_pnp=True,
                )
                logit_b = float(res_b.best_score) if np.isfinite(res_b.best_score) else -10.0
                if logit_b > logit + 0.25:
                    R_b = _orthonormalize(res_b.best_R)
                    d_ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(anchor_R.T @ R_b).as_rotvec())))
                    if d_ang < 68.0 or logit < -2.0:
                        res, logit = res_b, logit_b

            score = float(expit(np.clip(logit, -20.0, 20.0)))
            R_new = _orthonormalize(res.best_R)
            t_new = np.asarray(res.best_t, dtype=np.float64).reshape(3)

            jump = float(np.linalg.norm(t_new - tr.t))
            jump_limit = max(60.0, mesh.diameter * max_jump_diam_ratio)
            valid = (logit >= min_keep_logit) and (t_new[2] > 30.0) and (jump <= jump_limit)

            if valid:
                # Only update angular/linear velocity on reasonably confident frames so blur spikes don't overshoot
                if score >= 0.30 or not fast_motion:
                    R_vel = R_new @ tr.R.T
                    t_vel = t_new - tr.t
                else:
                    R_vel = tr.R_vel
                    t_vel = tr.t_vel
                if self.smoother is not None:
                    R_out, t_out = self.smoother.update(
                        tr.track_id, R_new, t_new, logit=logit, is_manipulated=fast_motion
                    )
                else:
                    R_out, t_out = R_new, t_new
                updated.append(
                    TrackState(
                        track_id=tr.track_id,
                        obj_id=tr.obj_id,
                        R=R_out,
                        t=t_out,
                        score=score,
                        logit=logit,
                        R_vel=R_vel,
                        t_vel=t_vel,
                        lost_frames=0,
                        label=tr.label,
                    )
                )
            else:
                if tr.lost_frames + 1 <= max_lost_frames:
                    # During fast motion, coast gently on velocity for 1-2 frames if occluded/blurred
                    coast_R, coast_t = tr.predict_next_pose(vel_damp=0.45) if fast_motion else (tr.R.copy(), tr.t.copy())
                    updated.append(
                        TrackState(
                            track_id=tr.track_id,
                            obj_id=tr.obj_id,
                            R=coast_R,
                            t=coast_t,
                            score=max(0.05, tr.score * 0.85),
                            logit=logit,
                            R_vel=None,
                            t_vel=None,
                            lost_frames=tr.lost_frames + 1,
                            label=tr.label,
                        )
                    )
                elif self.smoother is not None:
                    self.smoother.reset(tr.track_id)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return updated, (perf_counter() - t0) * 1000.0

    def run_sequence(
        self,
        frames: list[tuple[int, np.ndarray]],
        K: np.ndarray,
        obj_ids: list[int] | None = None,
        *,
        init_tracks: list[TrackState] | None = None,
        num_track_iters: int = 2,
        min_detect_score: float = 0.45,
        max_per_obj: int = 1,
        redetect_interval: int = 0,
        dark_lift: bool = False,
        fast_motion: bool = False,
        labels: dict[int, str] | None = None,
    ) -> dict:
        """Run full Detect-and-Track over a list of (frame_idx, rgb) frames."""
        if not frames:
            raise ValueError("Expected at least one video frame")

        if fast_motion and self.smoother is not None:
            self.smoother = SE3Smoother(
                min_alpha=0.58,
                max_alpha=0.96,
                trans_ref_mm=10.0,
                rot_ref_deg=8.0,
                symmetry_axis=self.smoother.symmetry_axis,
            )

        det_top_k = 20 if fast_motion else 12
        det_screen_k = 40 if fast_motion else 0
        det_iters = 4 if fast_motion else 3
        track_iters = max(num_track_iters, 3) if fast_motion else num_track_iters
        pad_scale = 1.60 if fast_motion else 1.45
        min_keep = -4.2 if fast_motion else -3.0

        records = []
        active: list[TrackState] = []
        for step, (frame_idx, rgb) in enumerate(frames):
            if step == 0:
                if init_tracks is not None:
                    active = list(init_tracks)
                    mode, ms = "init", 0.0
                else:
                    active, ms = self.detect_frame(
                        rgb,
                        K,
                        obj_ids,
                        top_k=det_top_k,
                        screen_k=det_screen_k,
                        num_refine_iters=det_iters,
                        min_score=min_detect_score,
                        max_per_obj=max_per_obj,
                        dark_lift=dark_lift,
                        labels=labels,
                    )
                    mode = "detect"
            elif redetect_interval > 0 and step % redetect_interval == 0 and self.sam3_frontend is not None:
                # Re-detect to recover any dropped/newly entering objects while preserving IDs where close
                redet, ms_det = self.detect_frame(
                    rgb,
                    K,
                    obj_ids,
                    top_k=det_top_k,
                    screen_k=det_screen_k,
                    num_refine_iters=det_iters,
                    min_score=min_detect_score,
                    max_per_obj=max_per_obj,
                    dark_lift=dark_lift,
                    labels=labels,
                )
                active, ms_trk = self.track_frame(
                    rgb, K, active, num_iters=track_iters, min_keep_logit=min_keep,
                    pad_scale=pad_scale, fast_motion=fast_motion,
                )
                active_objs = {tr.obj_id for tr in active if tr.lost_frames == 0}
                for cand in redet:
                    if cand.obj_id not in active_objs:
                        active.append(cand)
                mode, ms = "redetect", ms_det + ms_trk
            else:
                active, ms = self.track_frame(
                    rgb, K, active, num_iters=track_iters, min_keep_logit=min_keep,
                    pad_scale=pad_scale, fast_motion=fast_motion,
                )
                mode = "track"
                if fast_motion and self.sam3_frontend is not None and (not active or all(tr.lost_frames >= 3 for tr in active)):
                    recov, ms_r = self.detect_frame(
                        rgb, K, obj_ids, top_k=det_top_k, screen_k=det_screen_k,
                        num_refine_iters=det_iters, min_score=min_detect_score,
                        max_per_obj=max_per_obj, dark_lift=dark_lift, labels=labels,
                    )
                    if recov:
                        active = recov
                        ms += ms_r
                        mode = "redetect"

            visible = [tr for tr in active if tr.lost_frames == 0]
            records.append(
                {
                    "step": step,
                    "frame_idx": int(frame_idx),
                    "mode": mode,
                    "elapsed_ms": round(float(ms), 2),
                    "objects": [tr.to_dict() for tr in visible],
                }
            )

        h, w = frames[0][1].shape[:2]
        return {
            "width": w,
            "height": h,
            "K": np.asarray(K, dtype=float).reshape(3, 3).tolist(),
            "frames": records,
        }

