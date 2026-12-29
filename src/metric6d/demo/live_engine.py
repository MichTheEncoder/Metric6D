"""Real-time interactive 6DoF tracking engine for live RGB camera streams.

Supports three lock-on modes for any asset selected from ``AssetLibrary``:
  - ``auto``  : periodic low-frequency SAM 3 (1-2 asset prompts) + DINOv3 + Metric6D lock-on,
                followed by pure Metric6D ``--realtime`` tracking (auto re-acquires if lost).
  - ``click`` : interactive point-click segmentation via ``Sam3TrackerModel`` (~47 ms) +
                single-crop DINOv3 matching (~9 ms) + Metric6D lock-on (~218 ms).
  - ``guide`` : zero-SAM3 AR guide-box lock-on (~80-120 ms, <1.5 GB VRAM for 6 GB laptops).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import threading
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.special import expit
import torch

from metric6d.demo.assets import AssetLibrary, AssetRecord
from metric6d.demo.renderer import load_demo_mesh
from metric6d.demo.tracker import (
    SE3Smoother,
    TrackState,
    VideoPoseTracker,
    estimate_intrinsics,
    load_refiner_checkpoint,
)
from metric6d.detector.sam3_frontend import (
    DINOv3SpatialCADMatcher,
    SAM3DINOv3Frontend,
    is_dark_or_gray_image,
    resolve_sam3_weights,
)
from metric6d.objgen.object_generation import compute_ray_rotation_correction
from metric6d.pipeline import Metric6DPipeline
from metric6d.refiner import refine_object_multiview
from metric6d.renderer import BatchMeshRenderer, MeshAsset
from metric6d.utils import get_paths, resolve_default_weights


# ---------------------------------------------------------------------------
# Exact OpenCV <-> OpenGL/Three.js camera & pose math (tested to <1e-5 px)
# ---------------------------------------------------------------------------

_CV_TO_GL = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def cv_pose_to_gl_matrix(R_cv: np.ndarray, t_cv: np.ndarray) -> np.ndarray:
    """Convert OpenCV (+X right, +Y down, +Z fwd) object-to-camera pose to Three.js (+X right, +Y up, -Z fwd)."""
    R = np.asarray(R_cv, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t_cv, dtype=np.float64).reshape(3)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = _CV_TO_GL @ R
    M[:3, 3] = _CV_TO_GL @ t
    return M


def cv_intrinsics_to_gl_projection(
    K: np.ndarray,
    width: int,
    height: int,
    *,
    near: float = 10.0,
    far: float = 20000.0,
) -> np.ndarray:
    """Build exact 4x4 row-major OpenGL/Three.js projection matrix matching OpenCV pinhole K."""
    K_m = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K_m[0, 0]), float(K_m[1, 1]), float(K_m[0, 2]), float(K_m[1, 2])
    w, h = float(width), float(height)
    n, f = float(near), float(far)
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = 2.0 * fx / w
    P[0, 2] = -(2.0 * cx - w) / w
    P[1, 1] = 2.0 * fy / h
    P[1, 2] = -(h - 2.0 * cy) / h
    P[2, 2] = -(f + n) / (f - n)
    P[2, 3] = -(2.0 * f * n) / (f - n)
    P[3, 2] = -1.0
    return P


def rotation_matrix_to_euler_deg(R: np.ndarray) -> list[float]:
    """Return [roll, pitch, yaw] in degrees (intrinsic XYZ)."""
    angles = Rotation.from_matrix(np.asarray(R, dtype=np.float64).reshape(3, 3)).as_euler("xyz", degrees=True)
    return [round(float(a), 1) for a in angles.tolist()]


def project_vertices_bbox_xyxy(
    verts_sample: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
) -> list[float] | None:
    """Fast 2D projected bounding box [x1, y1, x2, y2] in image pixels."""
    pts = verts_sample @ np.asarray(R, dtype=np.float64).T + np.asarray(t, dtype=np.float64)[None, :]
    pts = pts[pts[:, 2] > 10.0]
    if not len(pts):
        return None
    uv = pts @ np.asarray(K, dtype=np.float64).T
    xy = uv[:, :2] / uv[:, 2:3]
    x1 = float(np.clip(xy[:, 0].min(), 0.0, float(width)))
    y1 = float(np.clip(xy[:, 1].min(), 0.0, float(height)))
    x2 = float(np.clip(xy[:, 0].max(), 0.0, float(width)))
    y2 = float(np.clip(xy[:, 1].max(), 0.0, float(height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def compute_guide_pose(
    diameter_mm: float,
    K: np.ndarray,
    width: int,
    height: int,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 12.0,
    fill_fraction: float = 0.48,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a centered upright OpenCV pose for the Guide-Box zero-SAM3 lock mode."""
    K_m = np.asarray(K, dtype=np.float64).reshape(3, 3)
    f = math.sqrt(max(1.0, float(K_m[0, 0]) * float(K_m[1, 1])))
    diam = max(20.0, float(diameter_mm))
    frac = float(np.clip(fill_fraction, 0.18, 0.80))
    span_px = frac * float(min(width, height))
    z_mm = float(np.clip(f * diam / max(20.0, span_px), max(140.0, diam * 1.4), 3500.0))

    # Flip Y-up glTF object into upright OpenCV camera view (+Y down) then apply user yaw/pitch
    R_upright = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    R_yaw = Rotation.from_euler("y", float(yaw_deg), degrees=True).as_matrix()
    R_pitch = Rotation.from_euler("x", float(pitch_deg), degrees=True).as_matrix()
    R = R_pitch @ R_yaw @ R_upright
    t = np.array([0.0, 0.0, z_mm], dtype=np.float64)
    return R, t


def resolve_refiner_checkpoint(backbone: str = "vitl", explicit_path: str | Path | None = None) -> Path:
    """Resolve the Metric6D checkpoint path (supports ``--weights`` / ``METRIC6D_WEIGHTS``)."""
    if explicit_path is not None:
        return Path(explicit_path).expanduser()
    env_ckpt = os.getenv("METRIC6D_WEIGHTS")
    if env_ckpt:
        return Path(env_ckpt).expanduser()
    paths = get_paths()
    ckpt_dir = paths["checkpoints_dir"]
    if str(backbone).lower() in ("vitb", "vitb16", "fast"):
        for cand in (ckpt_dir / "Metric6D_vitb.pt", ckpt_dir / "Metric6D.pt"):
            if cand.is_file():
                return cand
    return resolve_default_weights()


# ---------------------------------------------------------------------------
# Interactive SAM 3 Point Segmenter (Sam3TrackerModel from local sam3 weights)
# ---------------------------------------------------------------------------


class Sam3PointSegmenter:
    """Single-click interactive mask segmenter reusing the local SAM 3 checkpoint."""

    def __init__(self, device: torch.device, sam3_weights: str | Path | None = None) -> None:
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor

        w_path = resolve_sam3_weights(sam3_weights)
        if not w_path.is_dir():
            raise FileNotFoundError(
                f"SAM 3 weights directory not found at {w_path}. Set METRIC6D_SAM3_DIR."
            )
        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.proc = Sam3TrackerProcessor.from_pretrained(str(w_path), local_files_only=True)
        self.model = Sam3TrackerModel.from_pretrained(
            str(w_path), dtype=self.dtype, local_files_only=True
        ).to(device).eval()
        self._on_gpu = device.type == "cuda"

    def to(self, target: str | torch.device) -> None:
        dev = torch.device(target)
        if dev.type == "cuda" and not self._on_gpu:
            self.model.to(dev)
            self._on_gpu = True
        elif dev.type == "cpu" and self._on_gpu:
            self.model.to("cpu")
            self._on_gpu = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def segment_point(
        self,
        rgb: np.ndarray,
        x_px: float,
        y_px: float,
        *,
        neg_points: list[tuple[float, float]] | None = None,
    ) -> dict[str, Any] | None:
        if self.device.type == "cuda" and not self._on_gpu:
            self.to(self.device)
        h, w = rgb.shape[:2]
        pil = Image.fromarray(rgb)
        pts = [[float(x_px), float(y_px)]]
        lbls = [1]
        if neg_points:
            for nx, ny in neg_points:
                pts.append([float(nx), float(ny)])
                lbls.append(0)
        inp = self.proc(images=pil, input_points=[[pts]], input_labels=[[lbls]], return_tensors="pt").to(self.device)
        if self.dtype == torch.bfloat16:
            for k, v in list(inp.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inp[k] = v.to(self.dtype)
        out = self.model(**inp)
        masks = self.proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0]
        # masks: (1, 3, H, W)
        iou_scores = out.iou_scores.detach().float().cpu().reshape(-1)
        best_idx = int(iou_scores.argmax().item()) if len(iou_scores) else 0
        mask_bool = (masks[0, best_idx].numpy() > 0.0)
        ys, xs = np.nonzero(mask_bool)
        if len(xs) < 24:
            return None
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
        score = float(iou_scores[best_idx].item()) if len(iou_scores) else 0.9

        # Simplified contour polygon for crisp UI flash feedback
        contour_pts: list[list[float]] = []
        cnts, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            biggest = max(cnts, key=cv2.contourArea)
            eps = max(1.5, 0.008 * cv2.arcLength(biggest, True))
            approx = cv2.approxPolyDP(biggest, eps, True).reshape(-1, 2)
            contour_pts = [[round(float(p[0]) / w, 4), round(float(p[1]) / h, 4)] for p in approx[:64]]

        return {
            "xyxy": [x1, y1, x2, y2],
            "score": max(0.5, min(1.0, score)),
            "mask": mask_bool,
            "contour_norm": contour_pts,
        }


# ---------------------------------------------------------------------------
# Live Tracking Session State & Engine
# ---------------------------------------------------------------------------


@dataclass
class LiveConfig:
    mode: str = "auto"  # auto | click | guide
    fov_deg: float = 62.0
    fast_motion: bool = True
    symmetry_lock: bool = False
    max_instances: int = 1
    min_detect_score: float = 0.40
    min_keep_logit: float = -3.2
    max_lost_frames: int = 5
    auto_search_interval_s: float = 0.90
    local_relock_interval_s: float = 0.16
    local_relock_grace_s: float = 2.4
    local_relock_max_age_s: float = 8.0
    local_relock_min_logit: float = -0.35
    guide_search_interval_s: float = 0.28
    guide_yaw_deg: float = 0.0
    guide_pitch_deg: float = 12.0
    guide_fill: float = 0.48
    guide_lock_logit: float = -0.35


class LiveTrackingEngine:
    """Stateful real-time 6DoF tracker bound to ``AssetLibrary`` for interactive WebSocket streaming."""

    def __init__(
        self,
        library: AssetLibrary,
        *,
        device: str = "cuda",
        backbone: str = "vitl",
        refiner_ckpt: str | Path | None = None,
        vram_profile: str = "auto",  # auto | full | low | ultra_low
        compile_model: bool = False,
        dino_backbone: str = "dinov3-vitl16-pretrain-lvd1689m",
        num_templates: int = 600,
    ) -> None:
        self.library = library
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.backbone = backbone
        self.refiner_ckpt = resolve_refiner_checkpoint(backbone, refiner_ckpt)
        self.vram_profile = self._resolve_vram_profile(vram_profile)
        self.compile_model = bool(compile_model)
        self.dino_backbone = dino_backbone
        self.num_templates = int(num_templates)

        self._lock = threading.RLock()
        self.config = LiveConfig(mode="guide" if self.vram_profile == "ultra_low" else "auto")

        # Lazy heavy GPU components (zero VRAM used until tracking starts)
        self._renderer: BatchMeshRenderer | None = None
        self._refiner: Any = None
        self._refiner_cfg: dict[str, Any] = {}
        self._crop_size: int = 256
        self._sam3_frontend: SAM3DINOv3Frontend | None = None
        self._dino_matcher: DINOv3SpatialCADMatcher | None = None
        self._point_segmenter: Sam3PointSegmenter | None = None
        self._frontend_on_gpu: bool = False

        # Active asset & tracking state
        self.state: str = "IDLE"  # IDLE | SEARCHING | TRACKING
        self.asset_record: AssetRecord | None = None
        self._mesh_asset: MeshAsset | None = None
        self._verts_sample: np.ndarray | None = None
        self._asset_bank: dict[str, Any] | None = None
        self._tracker: VideoPoseTracker | None = None
        self._pipeline: Metric6DPipeline | None = None
        self._active_tracks: list[TrackState] = []
        self._next_track_id: int = 1
        self._last_search_ts: float = 0.0
        self._last_good_pose: tuple[np.ndarray, np.ndarray, list[float] | None] | None = None
        self._lost_since_ts: float = 0.0
        self._last_local_search_ts: float = 0.0
        self._last_frame_rgb: np.ndarray | None = None
        self._last_frame_K: np.ndarray | None = None
        self._pending_contour: list[list[float]] | None = None
        self._fps_times: deque[float] = deque(maxlen=25)
        self._last_message: str = ""

    def _resolve_vram_profile(self, profile: str) -> str:
        p = str(profile).lower()
        if p in ("full", "low", "ultra_low"):
            return p
        if self.device.type != "cuda":
            return "low"
        try:
            total_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
            return "full" if total_gb >= 10.0 else "low"
        except Exception:
            return "low"

    # ------------------------------------------------------------------
    # Lazy GPU model loaders & low-VRAM offloading
    # ------------------------------------------------------------------

    def _ensure_core_models(self) -> None:
        if self._renderer is None:
            self._renderer = BatchMeshRenderer(device=self.device)
        if self._refiner is None:
            if not self.refiner_ckpt.is_file():
                raise FileNotFoundError(
                    f"Metric6D refiner checkpoint not found at {self.refiner_ckpt}. "
                    "Set METRIC6D_WEIGHTS or pass --refiner."
                )
            low_vram_cuda = self.device.type == "cuda" and self.vram_profile in ("low", "ultra_low")
            model, cfg = load_refiner_checkpoint(
                self.refiner_ckpt, device="cpu" if low_vram_cuda else self.device
            )
            if low_vram_cuda:
                model = model.to(device=self.device, dtype=torch.bfloat16)
            if self.compile_model and self.device.type == "cuda":
                orig_forward = model.forward_paired_batch
                try:
                    # Populate _ROPE_CACHE in eager mode first, then compile with Triton (no CUDAGraphs
                    # so multi-threaded asyncio.to_thread calls & 8 GB VRAM stay safe).
                    csz = int(cfg.get("crop_size", 256))
                    z_real = torch.zeros((1, 3, csz, csz), device=self.device, dtype=torch.float32)
                    # Match nvdiffrast BatchMeshRenderer's rgb.movedim(-1, 1) channels-last stride
                    z_rend = torch.zeros((1, csz, csz, 3), device=self.device, dtype=torch.float32).movedim(-1, 1)
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        orig_forward(z_real, z_rend)
                    compiled = torch.compile(orig_forward, mode="default")
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        compiled(z_real, z_rend)
                    torch.cuda.synchronize(self.device)
                    model.forward_paired_batch = compiled  # type: ignore[method-assign]
                except Exception as exc:
                    print(f"[LIVE WARN] torch.compile disabled (falling back to eager): {exc}", flush=True)
                    model.forward_paired_batch = orig_forward  # type: ignore[method-assign]
            self._refiner = model
            self._refiner_cfg = cfg
            self._crop_size = int(cfg.get("crop_size", 256))

    def _frontend_dtype(self) -> torch.dtype | None:
        if self.device.type == "cuda" and self.vram_profile in ("low", "ultra_low"):
            return torch.bfloat16
        return None

    def _ensure_dino_matcher(self) -> DINOv3SpatialCADMatcher:
        if self._sam3_frontend is not None:
            self._dino_matcher = self._sam3_frontend.matcher
        if self._dino_matcher is None:
            self._dino_matcher = DINOv3SpatialCADMatcher(
                self.device,
                backbone=self.dino_backbone,
                num_templates=self.num_templates,
                cls_spatial_weight=0.0,
                rot_spatial_weight=0.35,
                dtype=self._frontend_dtype(),
            )
        elif self.device.type == "cuda":
            self._dino_matcher.dino.to(self.device)
        return self._dino_matcher

    def _ensure_sam3_frontend(self) -> SAM3DINOv3Frontend:
        if self.vram_profile == "low" and self._point_segmenter is not None and self._point_segmenter._on_gpu:
            self._point_segmenter.to("cpu")
        if self._sam3_frontend is None:
            self._sam3_frontend = SAM3DINOv3Frontend(
                device=self.device,
                dino_backbone=self.dino_backbone,
                num_templates=self.num_templates,
                cls_spatial_weight=0.0,
                rot_spatial_weight=0.35,
                prop_thresh=0.18,
                prop_nms_iou=0.70,
                prop_nms_mode="box",
                max_props=24,
                top2_tie_ratio=0.0,
                dtype=self._frontend_dtype(),
            )
            self._dino_matcher = self._sam3_frontend.matcher
            self._frontend_on_gpu = self.device.type == "cuda"
        elif self.device.type == "cuda" and not self._frontend_on_gpu:
            self._sam3_frontend.sam3.to(self.device)
            self._sam3_frontend.matcher.dino.to(self.device)
            self._frontend_on_gpu = True
        return self._sam3_frontend

    def _ensure_point_segmenter(self) -> Sam3PointSegmenter:
        if self.vram_profile == "low" and self._sam3_frontend is not None and self._frontend_on_gpu:
            self._sam3_frontend.sam3.to("cpu")
            self._frontend_on_gpu = False
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        if self._point_segmenter is None:
            self._point_segmenter = Sam3PointSegmenter(self.device)
        elif self.device.type == "cuda":
            self._point_segmenter.to(self.device)
        return self._point_segmenter

    def _can_keep_bf16_frontend_resident(self) -> bool:
        """On 8 GB GPUs, BF16 Metric6D + DINOv3 + active SAM 3 fit in ~3.1 GB; avoid PCIe thrashing."""
        if self.device.type != "cuda":
            return False
        try:
            total_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
            return total_gb >= 7.0
        except Exception:
            return False

    def _offload_frontends_if_low_vram(self) -> None:
        if self.vram_profile != "low" or self.device.type != "cuda":
            return
        if self._can_keep_bf16_frontend_resident():
            # Only offload the inactive SAM 3 variant so total stays ~3.1 GB without search stalls
            changed = False
            if self.config.mode == "auto" and self._point_segmenter is not None and self._point_segmenter._on_gpu:
                self._point_segmenter.to("cpu")
                changed = True
            elif self.config.mode == "click" and self._sam3_frontend is not None and self._frontend_on_gpu:
                self._sam3_frontend.sam3.to("cpu")
                self._frontend_on_gpu = False
                changed = True
            if changed:
                torch.cuda.empty_cache()
            return
        changed = False
        if self._sam3_frontend is not None and self._frontend_on_gpu:
            self._sam3_frontend.sam3.to("cpu")
            self._sam3_frontend.matcher.dino.to("cpu")
            self._frontend_on_gpu = False
            changed = True
        elif self._dino_matcher is not None:
            self._dino_matcher.dino.to("cpu")
            changed = True
        if self._point_segmenter is not None:
            self._point_segmenter.to("cpu")
            changed = True
        if changed:
            torch.cuda.empty_cache()

    def _load_or_build_asset_bank(self, asset_id: str) -> dict[str, Any]:
        bp = self.library.bank_path(asset_id, backbone=self.dino_backbone, num_templates=self.num_templates)
        rec = self.library.get(asset_id)
        if bp.is_file() and rec is not None:
            try:
                saved = torch.load(bp, map_location="cpu", weights_only=False)
                if saved.get("mesh_sha256") == rec.mesh_sha256:
                    gf = saved["global_feats"].to(self.device, dtype=torch.float32)
                    sf_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
                    sf = saved["spatial_feats"].to(self.device, dtype=sf_dtype)
                    return {"obj_ids": [1], "global_feats": gf, "spatial_feats": sf}
            except Exception:
                pass

        # Build once using our matcher & persist to disk for instant future switches
        assert self._renderer is not None and self._mesh_asset is not None
        matcher = self._ensure_dino_matcher()
        bank = matcher.build_cad_bank(self._renderer, {1: self._mesh_asset})
        bp.parent.mkdir(parents=True, exist_ok=True)
        tmp_bp = bp.with_suffix(".tmp.pt")
        torch.save(
            {
                "asset_id": asset_id,
                "mesh_sha256": rec.mesh_sha256 if rec is not None else None,
                "backbone": self.dino_backbone,
                "num_templates": self.num_templates,
                "global_feats": bank["global_feats"].cpu(),
                "spatial_feats": bank["spatial_feats"].cpu(),
                "templates": matcher.templates,
            },
            tmp_bp,
        )
        tmp_bp.replace(bp)
        if rec is not None:
            rec.has_template_bank = True
            self.library._save_catalog()
        return bank

    def _rebuild_tracker(self) -> None:
        if self._refiner is None or self._renderer is None or self._mesh_asset is None or self.asset_record is None:
            return
        sym = (
            tuple(float(x) for x in self.asset_record.symmetry_axis)
            if (self.config.symmetry_lock and self.asset_record.symmetry_axis and len(self.asset_record.symmetry_axis) == 3)
            else None
        )
        self._tracker = VideoPoseTracker(
            self._refiner,
            self._renderer,
            {1: self._mesh_asset},
            crop_size=self._crop_size,
            num_templates=self.num_templates,
            enable_sam3=False,
            smooth=True,
            symmetry_axis=sym,
        )
        if self.config.fast_motion and sym is None and self._tracker.smoother is not None:
            self._tracker.smoother = SE3Smoother(min_alpha=0.55, max_alpha=0.94, trans_ref_mm=10.0, rot_ref_deg=8.0)
        self._pipeline = Metric6DPipeline(
            self._refiner,
            self._renderer,
            {1: self._mesh_asset},
            num_templates=self.num_templates,
            crop_size=self._crop_size,
            cross_object_nms_iou=None,
            ransac_thresh_crop_px=4.0,
        )

    # ------------------------------------------------------------------
    # Public control methods
    # ------------------------------------------------------------------

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "vram_profile": self.vram_profile,
                "backbone": self.backbone,
                "device": str(self.device),
                "asset": self.asset_record.to_public_dict() if self.asset_record else None,
                "config": {
                    "mode": self.config.mode,
                    "fov_deg": self.config.fov_deg,
                    "fast_motion": self.config.fast_motion,
                    "symmetry_lock": self.config.symmetry_lock,
                    "max_instances": self.config.max_instances,
                    "guide_yaw_deg": self.config.guide_yaw_deg,
                    "guide_pitch_deg": self.config.guide_pitch_deg,
                    "guide_fill": self.config.guide_fill,
                },
                "num_tracks": len(self._active_tracks),
            }

    def select_asset(self, asset_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self.library.get(asset_id)
            if rec is None:
                raise KeyError(f"Unknown asset_id: {asset_id}")
            t0 = perf_counter()
            self._ensure_core_models()
            glb_path = self.library.ensure_normalized_glb(asset_id)
            rec = self.library.get(asset_id)
            assert rec is not None

            mesh_asset = load_demo_mesh(glb_path, device=self.device, scale=1.0, center=False)
            verts_np = mesh_asset.vertices.detach().cpu().numpy()
            if len(verts_np) > 256:
                verts_np = verts_np[np.linspace(0, len(verts_np) - 1, 256).round().astype(int)]

            self.asset_record = rec
            self._mesh_asset = mesh_asset
            self._verts_sample = verts_np
            self._asset_bank = None
            if self.vram_profile != "ultra_low" and self.config.mode != "guide":
                self._asset_bank = self._load_or_build_asset_bank(asset_id)

            self._active_tracks = []
            self._pending_contour = None
            self._last_search_ts = 0.0
            self._last_good_pose = None
            self._lost_since_ts = 0.0
            self._last_local_search_ts = 0.0
            self._rebuild_tracker()
            self.state = "SEARCHING"
            self._last_message = f"已加载资产「{rec.name_zh or rec.name}」({perf_counter() - t0:.2f}s)"
            return self.status_dict()

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            need_rebuild = False
            mode_changed = False
            for k in (
                "mode",
                "fov_deg",
                "fast_motion",
                "symmetry_lock",
                "max_instances",
                "min_detect_score",
                "guide_yaw_deg",
                "guide_pitch_deg",
                "guide_fill",
            ):
                if k not in patch or patch[k] is None:
                    continue
                v = patch[k]
                if k == "mode":
                    v = str(v).lower()
                    if v not in ("auto", "click", "guide"):
                        continue
                    if self.vram_profile == "ultra_low" and v != "guide":
                        v = "guide"
                    if v != self.config.mode:
                        mode_changed = True
                elif k in ("fov_deg", "min_detect_score", "guide_yaw_deg", "guide_pitch_deg", "guide_fill"):
                    v = float(v)
                elif k in ("fast_motion", "symmetry_lock"):
                    v = bool(v)
                    if v != getattr(self.config, k):
                        need_rebuild = True
                elif k == "max_instances":
                    # Single-object live mode for stable low-latency tracking & zero compile stalls
                    v = 1
                setattr(self.config, k, v)

            if need_rebuild and self.asset_record is not None:
                self._rebuild_tracker()
            if mode_changed and self.asset_record is not None and self.config.mode != "guide" and self._asset_bank is None:
                self._asset_bank = self._load_or_build_asset_bank(self.asset_record.id)
            return self.status_dict()

    def reset_tracks(self) -> dict[str, Any]:
        with self._lock:
            self._active_tracks = []
            self._pending_contour = None
            self._last_search_ts = 0.0
            self._last_good_pose = None
            self._lost_since_ts = 0.0
            self._last_local_search_ts = 0.0
            if self._tracker is not None and self._tracker.smoother is not None:
                self._tracker.smoother.reset()
            if self.asset_record is not None:
                self.state = "SEARCHING"
            else:
                self.state = "IDLE"
            self._last_message = "已重置追踪，正在重新搜索目标"
            return self.status_dict()

    # ------------------------------------------------------------------
    # Lock-on routines (Auto / Click / Guide-Box)
    # ------------------------------------------------------------------

    def _run_pose_init_from_vdets(self, rgb: np.ndarray, K: np.ndarray, vdets: dict[int, dict]) -> list[TrackState]:
        assert self._pipeline is not None and self.asset_record is not None
        if not vdets or 1 not in vdets or len(vdets[1].get("scores", [])) == 0:
            return []
        # Cap candidate proposals so cluttered rooms never stall live interactivity
        det = vdets[1]
        cap_n = 2 if self.config.max_instances <= 1 else max(3, self.config.max_instances + 1)
        if len(det["scores"]) > cap_n:
            top_idx = np.argsort(-det["scores"])[:cap_n]
            det = {
                "bboxes_xyxy": det["bboxes_xyxy"][top_idx],
                "scores": det["scores"][top_idx],
                "rot_dists": det["rot_dists"][top_idx],
            }
            vdets = {1: det}

        preds = self._pipeline.infer_single_view(
            rgb,
            K,
            [1],
            top_k=8 if self.config.max_instances <= 1 else 12,
            screen_k=0,
            num_refine_iters=2 if self.config.max_instances <= 1 else 3,
            external_detections=vdets,
            check_180_flips=True,
            post_pnp_rescore=True,
            inject_flips=True,
            prune_ratio=0.5,
            batch_views=True,
            dedup_pnp=True,
            early_stop_logit=-6.0,
        )
        out: list[TrackState] = []
        label = self.asset_record.name_zh or self.asset_record.name
        for pred in sorted(preds, key=lambda p: -p.score):
            if pred.score < self.config.min_detect_score:
                continue
            if len(out) >= self.config.max_instances:
                break
            # Simple 3D separation guard when tracking multiple identical instances
            t_vec = np.asarray(pred.t, dtype=np.float64).reshape(3)
            diam = float(self._mesh_asset.diameter) if self._mesh_asset is not None else 100.0
            if any(float(np.linalg.norm(t_vec - prev.t)) < 0.35 * diam for prev in out):
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            R_mat = np.asarray(pred.R, dtype=np.float64).reshape(3, 3)
            if self._tracker is not None and self._tracker.smoother is not None:
                R_mat, t_vec = self._tracker.smoother.update(tid, R_mat, t_vec, logit=pred.best_logit)
            out.append(
                TrackState(
                    track_id=tid,
                    obj_id=1,
                    R=R_mat,
                    t=t_vec,
                    score=float(pred.score),
                    logit=float(pred.best_logit),
                    label=label,
                )
            )
        return out

    def _local_dino_rot_seeds(
        self,
        rgb: np.ndarray,
        K: np.ndarray,
        bbox_xyxy: list[float],
        t_ref: np.ndarray,
        *,
        max_k: int = 3,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Fast (~10 ms) DINOv3 local-ROI rotation seeds around lost bbox for 90-180 deg flips."""
        if self._asset_bank is None or self._dino_matcher is None:
            return []
        try:
            # Avoid PCIe swap if DINOv3 was offloaded on ultra-low VRAM
            dino_dev = next(self._dino_matcher.dino.parameters()).device
            if dino_dev != self.device:
                return []
            h, w = rgb.shape[:2]
            x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
            bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            side = max(bw, bh) * 1.25
            ix1, iy1 = int(round(cx - 0.5 * side)), int(round(cy - 0.5 * side))
            ix2, iy2 = int(round(cx + 0.5 * side)), int(round(cy + 0.5 * side))
            px1, py1 = max(0, ix1), max(0, iy1)
            px2, py2 = min(w, ix2), min(h, iy2)
            if px2 - px1 < 16 or py2 - py1 < 16:
                return []
            patch = rgb[py1:py2, px1:px2]
            # Pad to square if clipped by frame border
            pl, pt = px1 - ix1, py1 - iy1
            pr, pb = ix2 - px2, iy2 - py2
            if pl > 0 or pt > 0 or pr > 0 or pb > 0:
                patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            crop_224 = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)
            crop_t = torch.from_numpy(crop_224).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
            mask_t = torch.ones((1, 1, 224, 224), dtype=torch.float32)
            q_g, q_s = self._dino_matcher.encode_batch(crop_t, mask_t)
            g_bank = self._asset_bank["global_feats"][0]  # (T, Dg)
            s_bank = self._asset_bank["spatial_feats"][0]  # (T, Ds)
            g_sim = (q_g[0] @ g_bank.T).float()
            s_sim = (q_s[0].to(s_bank.dtype) @ s_bank.T).float()
            sim = 0.65 * g_sim + 0.35 * s_sim
            order = torch.argsort(sim, descending=True).cpu().numpy()
            R_ray = compute_ray_rotation_correction(cx, cy, K)
            templates = self._dino_matcher.templates
            chosen: list[np.ndarray] = []
            for idx in order[:40]:
                R_cand = R_ray @ templates[int(idx)]
                if all(
                    float(np.degrees(np.arccos(np.clip((np.trace(R_cand.T @ prev) - 1.0) * 0.5, -1.0, 1.0)))) >= 45.0
                    for prev in chosen
                ):
                    chosen.append(R_cand)
                    if len(chosen) >= max_k:
                        break
            return [(R_c, t_ref.copy()) for R_c in chosen]
        except Exception:
            return []

    def _run_local_relock(self, rgb: np.ndarray, K: np.ndarray) -> tuple[list[TrackState], str]:
        """Zero-SAM3 fast local re-acquisition around the last healthy 6DoF pose (~70-200 ms)."""
        assert self._refiner is not None and self._renderer is not None and self._mesh_asset is not None and self.asset_record is not None
        if self._last_good_pose is None:
            return [], "原位找回无历史位姿"
        t0 = perf_counter()
        R_last, t_last, bbox_last = self._last_good_pose
        deltas = [
            (0, 0, 0),
            (0, 40, 0), (0, -40, 0),
            (35, 0, 0), (-35, 0, 0),
        ]
        seeds: list[tuple[np.ndarray, np.ndarray]] = [
            (Rotation.from_euler("xyz", e, degrees=True).as_matrix() @ R_last, t_last.copy())
            for e in deltas
        ]
        if bbox_last is not None:
            seeds.extend(self._local_dino_rot_seeds(rgb, K, bbox_last, t_last, max_k=2))

        res = refine_object_multiview(
            self._refiner,
            self._renderer,
            self._mesh_asset,
            [rgb],
            [K],
            [np.eye(4, dtype=np.float64)],
            seeds,
            num_iters=2,
            prune_ratio=0.5,
            crop_size=self._crop_size,
            pad_scale=1.90,
            ransac_thresh_crop_px=4.0,
            screen_to_k=2,
            screen_min_logit=-3.8,
            iter0_early_stop_logit=-3.2,
            post_pnp_rescore=True,
            batch_views=True,
            dedup_pnp=True,
        )
        dt_ms = (perf_counter() - t0) * 1000.0
        logit = float(res.best_score) if np.isfinite(res.best_score) else -10.0
        t_best = np.asarray(res.best_t, dtype=np.float64).reshape(3)
        if logit < self.config.local_relock_min_logit or t_best[2] <= 30.0:
            return [], f"原位快速找回中（{dt_ms:.0f} ms）..."
        score = float(expit(np.clip(logit, -20.0, 20.0)))
        R_best = np.asarray(res.best_R, dtype=np.float64).reshape(3, 3)
        tid = self._next_track_id
        self._next_track_id += 1
        if self._tracker is not None and self._tracker.smoother is not None:
            self._tracker.smoother.reset()
            R_best, t_best = self._tracker.smoother.update(tid, R_best, t_best, logit=logit)
        tr = TrackState(
            track_id=tid,
            obj_id=1,
            R=R_best,
            t=t_best,
            score=score,
            logit=logit,
            label=self.asset_record.name_zh or self.asset_record.name,
        )
        return [tr], f"原位快速找回成功（{dt_ms:.0f} ms）"

    def _run_auto_detect(self, rgb: np.ndarray, K: np.ndarray) -> tuple[list[TrackState], str]:
        assert self.asset_record is not None
        if self._asset_bank is None:
            self._asset_bank = self._load_or_build_asset_bank(self.asset_record.id)
        fe = self._ensure_sam3_frontend()
        prompts = tuple((self.asset_record.prompts or ["object"])[:2])
        vdets, _ = fe.detect_view(
            rgb,
            prompts,
            self._asset_bank,
            multi_view=False,
            dark_lift=is_dark_or_gray_image(rgb),
        )
        tracks = self._run_pose_init_from_vdets(rgb, K, vdets)
        if tracks:
            self._offload_frontends_if_low_vram()
            return tracks, f"自动锁定 {len(tracks)} 个目标"
        return [], f"自动搜索中（提示词: {', '.join(prompts)}）..."

    def handle_click(
        self,
        x_norm: float,
        y_norm: float,
        *,
        rgb: np.ndarray | None = None,
        K: np.ndarray | None = None,
        replace: bool = True,
    ) -> dict[str, Any]:
        """Interactive single-click lock-on using Sam3TrackerModel + DINOv3 + Metric6D."""
        with self._lock:
            frame = rgb if rgb is not None else self._last_frame_rgb
            if frame is None or self.asset_record is None or self._mesh_asset is None:
                return {"ok": False, "message": "请先选择资产并开启摄像头"}
            h, w = frame.shape[:2]
            K_mat = (
                np.asarray(K, dtype=np.float64).reshape(3, 3)
                if K is not None
                else (self._last_frame_K if self._last_frame_K is not None else estimate_intrinsics(w, h, fov_deg=self.config.fov_deg))
            )

            t0 = perf_counter()
            x_px = float(np.clip(x_norm, 0.0, 1.0)) * float(w - 1)
            y_px = float(np.clip(y_norm, 0.0, 1.0)) * float(h - 1)

            seg = self._ensure_point_segmenter().segment_point(frame, x_px, y_px)
            if seg is None:
                self._last_message = "未在点击处分割到有效物体，请重新点击物体中心"
                return {"ok": False, "message": self._last_message}

            self._pending_contour = seg.get("contour_norm")
            if self._asset_bank is None:
                self._asset_bank = self._load_or_build_asset_bank(self.asset_record.id)
            matcher = self._ensure_dino_matcher()
            crops, masks, scores, xyxy, _ = SAM3DINOv3Frontend._build_dino_crops(
                frame, [seg], dark_lift=is_dark_or_gray_image(frame)
            )
            if not crops:
                self._last_message = "点击区域过小，请靠近摄像头后重试"
                return {"ok": False, "message": self._last_message}

            vdets = matcher.match_crops(
                torch.stack(crops, dim=0),
                torch.stack(masks, dim=0),
                scores,
                xyxy,
                self._asset_bank,
                multi_view=False,
                top2_tie_ratio=0.0,
                min_sim=0.05,
            )
            prev_min = self.config.min_detect_score
            # Explicit user click uses slightly relaxed acceptance threshold
            self.config.min_detect_score = min(prev_min, 0.28)
            try:
                new_tracks = self._run_pose_init_from_vdets(frame, K_mat, vdets)
            finally:
                self.config.min_detect_score = prev_min

            dt_ms = (perf_counter() - t0) * 1000.0
            if not new_tracks:
                self._last_message = f"点击分割成功，但 6DoF 锁姿置信度偏低（{dt_ms:.0f} ms），请调整角度重试"
                return {"ok": False, "message": self._last_message, "contour_norm": self._pending_contour}

            self._active_tracks = new_tracks[:1]
            self.state = "TRACKING"
            self._offload_frontends_if_low_vram()
            self._last_message = f"点击锁姿成功（{dt_ms:.0f} ms）"
            return {"ok": True, "message": self._last_message, "elapsed_ms": round(dt_ms, 1), "contour_norm": self._pending_contour}

    def lock_guide_now(self, rgb: np.ndarray | None = None, K: np.ndarray | None = None) -> dict[str, Any]:
        """Attempt immediate zero-SAM3 Guide-Box 6DoF lock on the latest frame."""
        with self._lock:
            frame = rgb if rgb is not None else self._last_frame_rgb
            if frame is None or self.asset_record is None or self._mesh_asset is None:
                return {"ok": False, "message": "请先选择资产并开启摄像头"}
            h, w = frame.shape[:2]
            K_mat = (
                np.asarray(K, dtype=np.float64).reshape(3, 3)
                if K is not None
                else (self._last_frame_K if self._last_frame_K is not None else estimate_intrinsics(w, h, fov_deg=self.config.fov_deg))
            )
            t0 = perf_counter()
            tracks = self._run_guide_lock(frame, K_mat)
            dt_ms = (perf_counter() - t0) * 1000.0
            if tracks:
                self._active_tracks = tracks
                self.state = "TRACKING"
                self._last_message = f"引导框秒锁成功（{dt_ms:.0f} ms）"
                return {"ok": True, "message": self._last_message, "elapsed_ms": round(dt_ms, 1)}
            self._last_message = "引导框对齐置信度不足，请将物体轮廓对准中央青色线框"
            return {"ok": False, "message": self._last_message, "elapsed_ms": round(dt_ms, 1)}

    def _run_guide_lock(self, rgb: np.ndarray, K: np.ndarray) -> list[TrackState]:
        assert self._refiner is not None and self._renderer is not None and self._mesh_asset is not None and self.asset_record is not None
        h, w = rgb.shape[:2]
        R_g, t_g = compute_guide_pose(
            self._mesh_asset.diameter,
            K,
            w,
            h,
            yaw_deg=self.config.guide_yaw_deg,
            pitch_deg=self.config.guide_pitch_deg,
            fill_fraction=self.config.guide_fill,
        )
        # 7 continuous local perturbations around the guide box pose
        deltas = [(0, 0, 0), (0, 22, 0), (0, -22, 0), (16, 0, 0), (-16, 0, 0), (0, 0, 18), (0, 0, -18)]
        seeds = [(Rotation.from_euler("xyz", e, degrees=True).as_matrix() @ R_g, t_g.copy()) for e in deltas]
        res = refine_object_multiview(
            self._refiner,
            self._renderer,
            self._mesh_asset,
            [rgb],
            [K],
            [np.eye(4, dtype=np.float64)],
            seeds,
            num_iters=2,
            prune_ratio=0.5,
            crop_size=self._crop_size,
            pad_scale=1.50,
            ransac_thresh_crop_px=4.0,
            post_pnp_rescore=True,
            batch_views=True,
            dedup_pnp=True,
        )
        logit = float(res.best_score) if np.isfinite(res.best_score) else -10.0
        if logit < self.config.guide_lock_logit:
            return []
        score = float(expit(np.clip(logit, -20.0, 20.0)))
        R_best = np.asarray(res.best_R, dtype=np.float64).reshape(3, 3)
        t_best = np.asarray(res.best_t, dtype=np.float64).reshape(3)
        tid = self._next_track_id
        self._next_track_id += 1
        if self._tracker is not None and self._tracker.smoother is not None:
            R_best, t_best = self._tracker.smoother.update(tid, R_best, t_best, logit=logit)
        return [
            TrackState(
                track_id=tid,
                obj_id=1,
                R=R_best,
                t=t_best,
                score=score,
                logit=logit,
                label=self.asset_record.name_zh or self.asset_record.name,
            )
        ]

    # ------------------------------------------------------------------
    # Per-frame real-time step
    # ------------------------------------------------------------------

    def process_frame(self, rgb: np.ndarray, *, seq: int = 0, K: np.ndarray | None = None) -> dict[str, Any]:
        """Process one incoming RGB frame (H, W, 3 uint8) and return lightweight 6DoF JSON payload."""
        with self._lock:
            now = perf_counter()
            h, w = rgb.shape[:2]
            K_mat = (
                np.asarray(K, dtype=np.float64).reshape(3, 3)
                if K is not None
                else estimate_intrinsics(w, h, fov_deg=self.config.fov_deg)
            )
            self._last_frame_rgb = rgb
            self._last_frame_K = K_mat

            if self.asset_record is None or self._mesh_asset is None or self._tracker is None:
                return {
                    "type": "pose",
                    "seq": int(seq),
                    "state": "IDLE",
                    "mode": self.config.mode,
                    "asset_id": None,
                    "frame_w": w,
                    "frame_h": h,
                    "K": K_mat.tolist(),
                    "infer_ms": 0.0,
                    "fps": 0.0,
                    "tracks": [],
                    "message": "请先在左侧选择一个 3D 资产",
                }

            t0 = perf_counter()
            was_tracking = bool(self._active_tracks)
            msg = self._last_message

            if self._active_tracks:
                updated, _ = self._tracker.track_frame(
                    rgb,
                    K_mat,
                    self._active_tracks,
                    min_keep_logit=self.config.min_keep_logit,
                    max_lost_frames=self.config.max_lost_frames,
                    pad_scale=1.55 if self.config.fast_motion else 1.40,
                    fast_motion=self.config.fast_motion,
                    realtime=True,
                    fallback_rot_deg=22.0,
                    fallback_trans_ratio=0.35,
                    live_budget=True,
                )
                self._active_tracks = updated
                if self._active_tracks:
                    self.state = "TRACKING"
                    tr0 = self._active_tracks[0]
                    if tr0.lost_frames == 0 and tr0.logit >= -1.6:
                        bb0 = (
                            project_vertices_bbox_xyxy(self._verts_sample, tr0.R, tr0.t, K_mat, w, h)
                            if self._verts_sample is not None
                            else None
                        )
                        self._last_good_pose = (tr0.R.copy(), tr0.t.copy(), bb0)
                else:
                    self.state = "SEARCHING"
                    self._lost_since_ts = now
                    self._last_local_search_ts = 0.0
                    # Give fast local re-lock a grace window before triggering slow full-image SAM 3
                    self._last_search_ts = now if self._last_good_pose is not None else 0.0
                    msg = "目标短暂丢失，原位快速找回中..." if self._last_good_pose is not None else "目标丢失，自动重新搜索中..."
            else:
                self.state = "SEARCHING"
                lost_age = (now - self._lost_since_ts) if self._lost_since_ts > 0.0 else 1e9
                can_local = (
                    self._last_good_pose is not None
                    and self.config.mode != "guide"
                    and lost_age <= self.config.local_relock_max_age_s
                )
                in_local_grace = can_local and (lost_age < self.config.local_relock_grace_s)

                if self.config.mode == "auto":
                    if (not in_local_grace) and (now - self._last_search_ts) >= self.config.auto_search_interval_s:
                        self._last_search_ts = now
                        found, msg = self._run_auto_detect(rgb, K_mat)
                        if found:
                            self._active_tracks = found
                            self.state = "TRACKING"
                    elif can_local and (now - self._last_local_search_ts) >= self.config.local_relock_interval_s:
                        self._last_local_search_ts = now
                        found, msg = self._run_local_relock(rgb, K_mat)
                        if found:
                            self._active_tracks = found
                            self.state = "TRACKING"
                elif self.config.mode == "guide":
                    if (now - self._last_search_ts) >= self.config.guide_search_interval_s:
                        self._last_search_ts = now
                        found = self._run_guide_lock(rgb, K_mat)
                        if found:
                            self._active_tracks = found
                            self.state = "TRACKING"
                            msg = "引导框自动吸锁成功"
                        else:
                            msg = "请将物体对准画面中央青色 3D 线框"
                else:
                    if in_local_grace and (now - self._last_local_search_ts) >= self.config.local_relock_interval_s:
                        self._last_local_search_ts = now
                        found, msg = self._run_local_relock(rgb, K_mat)
                        if found:
                            self._active_tracks = found
                            self.state = "TRACKING"
                    else:
                        msg = "点击模式：请点击画面中的目标物体进行 6DoF 锁姿"

            infer_ms = (perf_counter() - t0) * 1000.0
            self._fps_times.append(perf_counter())
            fps = 0.0
            if len(self._fps_times) >= 2:
                span = self._fps_times[-1] - self._fps_times[0]
                if span > 1e-4:
                    fps = (len(self._fps_times) - 1) / span

            track_payloads: list[dict[str, Any]] = []
            for tr in self._active_tracks:
                bbox = (
                    project_vertices_bbox_xyxy(self._verts_sample, tr.R, tr.t, K_mat, w, h)
                    if self._verts_sample is not None
                    else None
                )
                track_payloads.append(
                    {
                        "track_id": int(tr.track_id),
                        "obj_id": int(tr.obj_id),
                        "R": np.asarray(tr.R, dtype=float).reshape(3, 3).tolist(),
                        "t": [round(float(x), 2) for x in np.asarray(tr.t, dtype=float).reshape(3).tolist()],
                        "euler_deg": rotation_matrix_to_euler_deg(tr.R),
                        "score": round(float(tr.score), 4),
                        "logit": round(float(tr.logit), 3),
                        "lost_frames": int(tr.lost_frames),
                        "bbox_xyxy": bbox,
                        "label": tr.label,
                    }
                )

            guide_pose = None
            if self.config.mode == "guide" and self.state != "TRACKING":
                Rg, tg = compute_guide_pose(
                    self._mesh_asset.diameter,
                    K_mat,
                    w,
                    h,
                    yaw_deg=self.config.guide_yaw_deg,
                    pitch_deg=self.config.guide_pitch_deg,
                    fill_fraction=self.config.guide_fill,
                )
                guide_pose = {"R": Rg.tolist(), "t": [round(float(x), 2) for x in tg.tolist()]}

            contour = self._pending_contour
            self._pending_contour = None
            self._last_message = msg

            return {
                "type": "pose",
                "seq": int(seq),
                "state": self.state,
                "mode": self.config.mode,
                "asset_id": self.asset_record.id,
                "frame_w": w,
                "frame_h": h,
                "K": K_mat.tolist(),
                "infer_ms": round(infer_ms, 2),
                "fps": round(fps, 1),
                "fallback_used": bool(was_tracking and infer_ms > 45.0),
                "tracks": track_payloads,
                "guide_pose": guide_pose,
                "click_contour": contour,
                "message": msg,
            }
