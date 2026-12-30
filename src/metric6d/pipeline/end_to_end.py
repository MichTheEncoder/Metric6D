"""Zero-shot 6DoF geometric instance generation and iterative refinement pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from metric6d.objgen import (
    Detections,
    augment_rotations_for_screening,
    inject_principal_flips,
    multi_view_generate,
    sample_so3_templates,
    single_view_generate,
)
from metric6d.refiner import Metric6D, refine_object_multiview
from metric6d.refiner.matching import _crop, _project_box
from metric6d.refiner.model import RealImageFeatures
from metric6d.renderer import BatchMeshRenderer, MeshAsset, compute_crop_intrinsics
from .tracking import CompiledPairs, TrackSeed, TrackedPose, track_poses


def _numpy(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _rgb(image, device):
    """Transfer and normalize once per camera, shared by all objects."""
    image = torch.as_tensor(image, device=device)
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim == 3 and image.shape[-1] in (1, 3):
        image = image.movedim(-1, 0)
    if image.ndim != 3 or image.shape[0] not in (1, 3):
        raise ValueError("Expected a gray or RGB image")
    if image.dtype == torch.uint8:
        image = image.float() / 255
    return image.float().expand(3, -1, -1)


@dataclass
class PosePrediction:
    """Object-to-camera (single) or object-to-world (multi) pose in mm.

    Masks are probability maps in final crop coordinates. crops_xyxy maps
    their extents into each original image. Timings are shared by the frame.
    """

    obj_id: int
    R: np.ndarray
    t: np.ndarray
    score: float
    masks_per_view: list[torch.Tensor]
    crops_xyxy: list[list[float]]
    boxes_xyxy: list[np.ndarray | None]
    timing: dict[str, float]
    history: list[dict]
    seed_index: int = 0
    initial_pose: tuple | None = None
    initial_score: float = 1.
    prop_mask: np.ndarray | None = None
    candidate_poses: list[dict] = field(default_factory=list)
    best_logit: float = 0.0

    def to_bop(self, scene_id, im_id, T_cw=None, view_index=0):
        """Return a row for evaluate_pose_ap and write_bop_pose_csv."""
        T = np.eye(4) if T_cw is None else _numpy(T_cw)
        row = dict(scene_id=scene_id, im_id=im_id, obj_id=self.obj_id, score=self.score,
                   R=T[:3, :3] @ self.R, t=T[:3, :3] @ self.t + T[:3, 3],
                   time=self.timing["total_s"])
        box = self.boxes_xyxy[view_index]
        if box is not None:
            x, y, r, b = box
            row["bbox"] = [x, y, r - x, b - y]
        return row


def _cross_object_nms(
    detections: dict[int, Detections], iou_thresh: float
) -> dict[int, Detections]:
    """Suppress overlapping boxes across different query objects (3PT Sec. 3.1)."""
    if len(detections) <= 1:
        return detections
    boxes_list, scores_list, owners, indices = [], [], [], []
    for obj, data in detections.items():
        n = len(data["scores"])
        if not n:
            continue
        boxes_list.append(np.asarray(data["bboxes_xyxy"], np.float64).reshape(n, 4))
        scores_list.append(np.asarray(data["scores"], np.float64).reshape(n))
        owners.extend([obj] * n)
        indices.extend(range(n))
    if not boxes_list:
        return detections
    boxes = np.concatenate(boxes_list, axis=0)
    scores = np.concatenate(scores_list, axis=0)
    order = np.argsort(-scores, kind="mergesort")
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    kept_by_obj: dict[int, list[int]] = {obj: [] for obj in detections}
    while len(order):
        i = int(order[0])
        kept_by_obj[owners[i]].append(indices[i])
        rest = order[1:]
        if not len(rest):
            break
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(areas[i] + areas[rest] - inter, 1e-12)
        order = rest[(inter / union) <= iou_thresh]
    result: dict[int, Detections] = {}
    for obj, data in detections.items():
        keep = kept_by_obj[obj]
        item = Detections(
            bboxes_xyxy=data["bboxes_xyxy"][keep],
            scores=data["scores"][keep],
            rot_dists=data["rot_dists"][keep],
        )
        if "init_ts" in data and data["init_ts"] is not None:
            item["init_ts"] = data["init_ts"][keep]
        result[obj] = item
    return result


class Metric6DPipeline:
    """Single- and calibrated multi-view 6DoF inference with reusable CAD assets.

    Detections are ``{obj_id: {bboxes_xyxy, scores, optional rot_dists}}``
    for one view, or a sequence of these mappings in camera order. Rotation
    distributions index the SO(3) template bank; omitting them gives uniform
    weights without accessing ground-truth poses.
    """

    def __init__(
        self,
        refiner: Metric6D,
        renderer: BatchMeshRenderer,
        meshes: dict[int, MeshAsset],
        *,
        num_templates: int = 600,
        view_size: int = 224,
        crop_size: int = 256,
        score_thresh: float = 0.1,
        max_detections: int = 100,
        cross_object_nms_iou: float | None = 0.5,
        ransac_thresh_crop_px: float | None = None,
        compile_tracking: bool = False,
        min_pnp_views: int = 1,
    ):
        self.refiner, self.renderer = refiner.eval(), renderer
        self.meshes = meshes
        self.templates = sample_so3_templates(num_templates)
        self.view_size, self.crop_size = view_size, crop_size
        self.score_thresh, self.max_detections = score_thresh, max_detections
        self.cross_object_nms_iou = cross_object_nms_iou
        self.ransac_thresh_crop_px = ransac_thresh_crop_px
        self.min_pnp_views = min_pnp_views
        self.device = next(refiner.parameters()).device
        self.compiled_pairs = (CompiledPairs(refiner.forward_paired_batch)
                               if compile_tracking and self.device.type == "cuda" else None)
        self.last_timing = {}
        self.last_detections: list[dict[int, Detections]] = []

    def track_poses(self, views_rgb, views_K, views_T_cw, seeds: list[TrackSeed], *,
                    batch_chunk: int = 16, min_view_logit: float = 0.) -> list[TrackedPose | None]:
        """Track a single prior per instance. Preserve seed order, including failed measurements."""
        return track_poses(self, views_rgb, views_K, views_T_cw, seeds,
                           batch_chunk=batch_chunk, min_view_logit=min_view_logit)

    def _clock(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return perf_counter()

    def infer_single_view(self, image_rgb, K, obj_ids, num_scales=3, top_k=5,
                          num_refine_iters=3, external_detections=None,
                          *, screen_k: int = 0, screen_min_logit: float | None = None,
                          check_180_flips: bool = False, post_pnp_rescore: bool = False,
                          inject_flips: bool = False, prune_ratio: float = 0.5,
                          batch_views: bool = False, dedup_pnp: bool = False,
                          early_stop_logit: float | None = None,
                          iter0_early_stop_logit: float | None = None,
                          flip_min_logit: float | None = None,
                          depth_refiner=None, depth_logit_weight: float = 0.0,
                          depth_snap_pnp: bool = False,
                          init_t_guard_range: tuple[float, float] | None = None) -> list[PosePrediction]:
        external = None if external_detections is None else [external_detections]
        return self._infer([image_rgb], [K], [np.eye(4)], obj_ids, num_scales, top_k, 1,
                           num_refine_iters, external, screen_k=screen_k,
                           screen_min_logit=screen_min_logit, check_180_flips=check_180_flips,
                           post_pnp_rescore=post_pnp_rescore, inject_flips=inject_flips,
                           prune_ratio=prune_ratio, batch_views=batch_views,
                           dedup_pnp=dedup_pnp, early_stop_logit=early_stop_logit,
                           iter0_early_stop_logit=iter0_early_stop_logit,
                           flip_min_logit=flip_min_logit,
                           depth_refiner=depth_refiner, depth_logit_weight=depth_logit_weight,
                           depth_snap_pnp=depth_snap_pnp,
                           init_t_guard_range=init_t_guard_range)

    def infer_multi_view(self, views_rgb, views_K, views_T_cw, obj_ids, num_scales=3, top_k=8,
                         min_views=3, num_refine_iters=3,
                         external_detections=None,
                         fallback_two_view_cap: int = 0,
                         *, screen_k: int = 0, screen_min_logit: float | None = None,
                         check_180_flips: bool = False, post_pnp_rescore: bool = False,
                         inject_flips: bool = False, fallback_top_k: int = 0,
                         prune_ratio: float = 0.5, batch_views: bool = False,
                         dedup_pnp: bool = False,
                         early_stop_logit: float | None = None,
                         min_view_logit: float | None = None,
                         objgen_ray_dist_ratio: float = 0.5,
                         objgen_nms_3d_ratio: float = 0.25) -> list[PosePrediction]:
        if len(views_rgb) < 2:
            raise ValueError("Use infer_single_view for one camera")
        return self._infer(views_rgb, views_K, views_T_cw, obj_ids, num_scales, top_k,
                           min_views, num_refine_iters, external_detections,
                           fallback_two_view_cap=fallback_two_view_cap, screen_k=screen_k,
                           screen_min_logit=screen_min_logit, check_180_flips=check_180_flips,
                           post_pnp_rescore=post_pnp_rescore, inject_flips=inject_flips,
                           fallback_top_k=fallback_top_k, prune_ratio=prune_ratio,
                           batch_views=batch_views, dedup_pnp=dedup_pnp,
                           early_stop_logit=early_stop_logit,
                           min_view_logit=min_view_logit,
                           objgen_ray_dist_ratio=objgen_ray_dist_ratio,
                           objgen_nms_3d_ratio=objgen_nms_3d_ratio)

    @staticmethod
    def _external(data, count):
        boxes = _numpy(data.get("bboxes_xyxy", [])).reshape(-1, 4)
        scores = _numpy(data.get("scores", [])).reshape(-1)
        weights = (_numpy(data["rot_dists"]) if "rot_dists" in data
                   else np.ones((len(boxes), count), np.float32))
        if len(scores) != len(boxes) or weights.shape != (len(boxes), count):
            raise ValueError("External boxes, scores or rotation bank sizes disagree")
        if not all(np.isfinite(a).all() for a in (boxes, scores, weights)):
            raise ValueError("Non-finite external detection")
        det = Detections(bboxes_xyxy=boxes, scores=scores, rot_dists=weights)
        if "init_ts" in data and data["init_ts"] is not None:
            init_ts = _numpy(data["init_ts"]).reshape(-1, 3)
            if len(init_ts) != len(boxes) or not np.isfinite(init_ts).all():
                raise ValueError("External init_ts shape or values invalid")
            det["init_ts"] = init_ts
        if "prop_masks" in data and data["prop_masks"] is not None:
            pm_list = list(data["prop_masks"])
            if len(pm_list) != len(boxes):
                raise ValueError("External prop_masks length disagrees with boxes")
            det["prop_masks"] = pm_list
        if "k_caps" in data and data["k_caps"] is not None:
            k_caps = _numpy(data["k_caps"]).reshape(-1).astype(np.int32)
            if len(k_caps) != len(boxes):
                raise ValueError("External k_caps length disagrees with boxes")
            det["k_caps"] = k_caps
        return det

    @torch.inference_mode()
    def _infer(self, images, Ks, Ts, obj_ids, scales, k, minimum, iters, external,
               *, fallback_two_view_cap: int = 0, screen_k: int = 0,
               screen_min_logit: float | None = None, check_180_flips: bool = False,
               post_pnp_rescore: bool = False, inject_flips: bool = False,
               fallback_top_k: int = 0, prune_ratio: float = 0.5,
               batch_views: bool = False, dedup_pnp: bool = False,
               early_stop_logit: float | None = None,
               iter0_early_stop_logit: float | None = None,
               flip_min_logit: float | None = None,
               min_view_logit: float | None = None,
               objgen_ray_dist_ratio: float = 0.5,
               objgen_nms_3d_ratio: float = 0.25,
               depth_refiner=None, depth_logit_weight: float = 0.0,
               depth_snap_pnp: bool = False,
               init_t_guard_range: tuple[float, float] | None = None):
        n = len(images)
        if external is None:
            raise ValueError("Supply frontend or external detections for Metric6DPipeline inference")
        if len(Ks) != n or len(Ts) != n or len(external) != n:
            raise ValueError("Expected matching camera, image and detection counts")
        if min(k, scales, iters) < 1:
            raise ValueError("Hypothesis, scale and iteration counts must be positive")
        start = self._clock()
        objects = list(dict.fromkeys(map(int, obj_ids)))
        cached = self._clock()
        Ks, Ts = list(map(_numpy, Ks)), list(map(_numpy, Ts))
        images = [_rgb(im, self.device) for im in images]
        banks = {}
        self.last_detections = [{} for _ in images]
        for obj in objects:
            banks[obj] = self.templates
            if all("rot_dists" not in view.get(obj, {}) for view in external):
                # Stable top-k on tied scores would take a narrow prefix of the
                # Super-Fibonacci spiral. Spread box-only proposals over SO(3).
                banks[obj] = np.random.default_rng(0).permutation(banks[obj])
            if not np.isfinite(banks[obj]).all():
                raise ValueError("Pose generation requires calibrated template rotations")
            for v in range(n):
                data = self._external(external[v].get(obj, {}), len(banks[obj]))
                self.last_detections[v][obj] = data
        detected = self._clock()
        use_screen = screen_k > k
        k_gen = max(k, screen_k // 2) if use_screen else k
        rot_angle = 32.0 if use_screen else (38.0 if inject_flips else 45.0)
        seeds = []
        for obj in objects:
            detections = [view[obj] for view in self.last_detections]
            det_prop_masks = [d.get("prop_masks") for d in detections]
            det_k_caps = [d.get("k_caps") for d in detections]
            det_clean = [{kk: vv for kk, vv in d.items() if kk not in ("prop_masks", "k_caps")} for d in detections]
            diameter = self.meshes[obj].diameter
            if n == 1:
                instances = single_view_generate(
                    **det_clean[0], template_rotations=banks[obj],
                    K=Ks[0], cad_diameter=diameter, k=k_gen, min_angle_deg=rot_angle,
                    init_t_guard_range=init_t_guard_range,
                )
            else:
                instances = multi_view_generate(
                    det_clean, Ks, Ts, banks[obj], diameter,
                    k=k_gen, min_views=minimum, min_angle_deg=rot_angle,
                    ray_dist_ratio=objgen_ray_dist_ratio,
                    nms_3d_ratio=objgen_nms_3d_ratio,
                )
                if fallback_two_view_cap > 0 and minimum >= 3 and n >= 3:
                    claimed = {pair for inst in instances for pair in inst["matches"]}
                    residual = []
                    for v_idx, det in enumerate(det_clean):
                        keep_i = [i for i in range(len(det["scores"])) if (v_idx, i) not in claimed]
                        if keep_i:
                            residual.append(Detections(
                                bboxes_xyxy=det["bboxes_xyxy"][keep_i],
                                scores=det["scores"][keep_i],
                                rot_dists=det["rot_dists"][keep_i],
                            ))
                        else:
                            residual.append(Detections(
                                bboxes_xyxy=np.zeros((0, 4), np.float32),
                                scores=np.zeros((0,), np.float32),
                                rot_dists=np.zeros((0, len(banks[obj])), np.float32),
                            ))
                    k_fb = fallback_top_k if fallback_top_k > 0 else k
                    k_fb_gen = max(k_fb, screen_k // 2) if use_screen else k_fb
                    extra = multi_view_generate(
                        residual, Ks, Ts, banks[obj], diameter,
                        k=k_fb_gen, min_views=2, min_angle_deg=rot_angle,
                        ray_dist_ratio=objgen_ray_dist_ratio,
                        nms_3d_ratio=objgen_nms_3d_ratio,
                    )[:fallback_two_view_cap]
                    for inst in extra:
                        boxes = [None] * n
                        for v, index in inst["matches"]:
                            boxes[v] = residual[v]["bboxes_xyxy"][index]
                        if use_screen:
                            rots = augment_rotations_for_screening(inst["rotations"], screen_k)
                        elif inject_flips:
                            rots = inject_principal_flips(inst["rotations"], k_fb, n_flip_seeds=1 if k_fb <= 6 else 2)
                        else:
                            rots = inst["rotations"]
                        poses = [(R, inst["t"]) for R in rots]
                        seeds.append((obj, poses, boxes, float(inst["score"]) * 0.85, None))
            for instance in instances:
                boxes = [None] * n
                prop_mask = None
                k_cap = 0
                for v, index in instance["matches"]:
                    boxes[v] = detections[v]["bboxes_xyxy"][index]
                    if v == 0 and det_prop_masks[0] is not None:
                        prop_mask = det_prop_masks[0][index]
                    if v == 0 and n == 1 and det_k_caps[0] is not None:
                        k_cap = int(det_k_caps[0][index])
                k_eff = min(k, k_cap) if (k_cap > 0 and k_cap < k) else k
                if use_screen:
                    rots = augment_rotations_for_screening(instance["rotations"], screen_k)
                elif inject_flips:
                    rots = inject_principal_flips(
                        instance["rotations"][:k_eff], k_eff, n_flip_seeds=1 if k_eff <= 6 else 2
                    )
                else:
                    rots = instance["rotations"][:k_eff]
                poses = [(R, instance["t"]) for R in rots]
                seeds.append((obj, poses, boxes, instance["score"], prop_mask))
        generated = self._clock()
        timing = dict(cache_s=cached - start, detection_s=detected - cached,
                      generation_s=generated - detected)
        return self._refine(
            images, Ks, Ts, seeds, iters, timing, start, generated,
            min_view_logit=min_view_logit,
            screen_to_k=k if use_screen else None,
            screen_min_logit=screen_min_logit if use_screen else None,
            check_180_flips=check_180_flips,
            post_pnp_rescore=post_pnp_rescore,
            prune_ratio=prune_ratio,
            batch_views=batch_views,
            dedup_pnp=dedup_pnp,
            early_stop_logit=early_stop_logit,
            iter0_early_stop_logit=iter0_early_stop_logit,
            flip_min_logit=flip_min_logit,
            depth_refiner=depth_refiner,
            depth_logit_weight=depth_logit_weight,
            depth_snap_pnp=depth_snap_pnp,
        )

    @torch.inference_mode()
    def refine_poses(self, views_rgb, views_K, views_T_cw, seeds, num_refine_iters=3,
                     *, screen_to_k: int | None = None, screen_min_logit: float | None = None,
                     prefer_init_lm: bool = False, min_view_logit: float | None = None,
                     check_180_flips: bool = False, post_pnp_rescore: bool = False,
                     prune_ratio: float = 0.5, batch_views: bool = False,
                     dedup_pnp: bool = False, early_stop_logit: float | None = None,
                     iter0_early_stop_logit: float | None = None,
                     flip_min_logit: float | None = None,
                     depth_refiner=None, depth_logit_weight: float = 0.0,
                     depth_snap_pnp: bool = False):
        """Refine explicit world-frame hypotheses, optionally starting LM from a tracking prior.

        Each seed is (obj_id, [(R,t), ...], boxes_xyxy_per_view, confidence).
        Missing boxes may be None, in which case refinement uses projection.
        min_view_logit excludes low-scoring views before the final joint PnP solve.
        Per-hypothesis view_logits and view_inliers follow input camera order.
        """
        start = self._clock()
        views_rgb = [_rgb(im, self.device) for im in views_rgb]
        self.last_detections = [{} for _ in views_rgb]
        timing = dict(cache_s=0., detection_s=0., generation_s=0.)
        return self._refine(
            views_rgb, views_K, views_T_cw, seeds, num_refine_iters, timing, start, start,
            prefer_init_lm=prefer_init_lm, min_view_logit=min_view_logit,
            screen_to_k=screen_to_k, screen_min_logit=screen_min_logit,
            check_180_flips=check_180_flips, post_pnp_rescore=post_pnp_rescore,
            prune_ratio=prune_ratio, batch_views=batch_views, dedup_pnp=dedup_pnp,
            early_stop_logit=early_stop_logit,
            iter0_early_stop_logit=iter0_early_stop_logit,
            flip_min_logit=flip_min_logit,
            depth_refiner=depth_refiner, depth_logit_weight=depth_logit_weight,
            depth_snap_pnp=depth_snap_pnp,
        )

    def _prebatch_iter0_caches(self, images, Ks, Ts, seeds, pad_scale: float = 1.4, chunk: int = 24):
        """Encode iteration-0 real crops across a group of seeds in coalesced GPU batches."""
        V = len(images)
        Ks_t = [torch.as_tensor(K, device=self.device, dtype=torch.float32) for K in Ks]
        Ts_t = [torch.as_tensor(T, device=self.device, dtype=torch.float32) for T in Ts]
        K_crops_all, crop_all, raw_all = [], [], []
        for seed in seeds:
            obj, poses, boxes = seed[0], seed[1], seed[2]
            verts = self.meshes[obj].vertices
            rots = torch.stack([torch.as_tensor(p[0], device=self.device, dtype=verts.dtype).reshape(3, 3) for p in poses])
            trans = torch.stack([torch.as_tensor(p[1], device=self.device, dtype=verts.dtype).reshape(3) for p in poses])
            for v in range(V):
                box = boxes[v] if boxes is not None else None
                if box is None:
                    R_v = Ts_t[v][:3, :3] @ rots
                    t_v = trans @ Ts_t[v][:3, :3].T + Ts_t[v][:3, 3]
                    box = _project_box(verts, R_v, t_v, Ks_t[v], images[v])
                K_crop, crop = compute_crop_intrinsics(Ks_t[v], box, self.crop_size, pad_scale)
                K_crops_all.append(K_crop)
                crop_all.append(crop)
                raw_all.append(_crop(images[v], crop, self.crop_size))
        if not raw_all:
            return []
        encoded_items: list[object] = []
        total = len(raw_all)
        for s in range(0, total, chunk):
            e = min(s + chunk, total)
            batch_img = torch.cat(raw_all[s:e], dim=0)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                enc = self.refiner.encode_image(batch_img)
            if isinstance(enc, RealImageFeatures):
                encoded_items.extend(enc.slice(i) for i in range(e - s))
            else:
                encoded_items.extend(enc[i : i + 1] for i in range(e - s))
        per_seed = []
        for si in range(len(seeds)):
            base = si * V
            per_seed.append([(K_crops_all[base + v], crop_all[base + v], encoded_items[base + v]) for v in range(V)])
        return per_seed

    def _refine(self, images, Ks, Ts, seeds, iters, timing, start, generated,
                *, screen_to_k: int | None = None, screen_min_logit: float | None = None,
                prefer_init_lm: bool = False, min_view_logit: float | None = None,
                check_180_flips: bool = False, post_pnp_rescore: bool = False,
                prune_ratio: float = 0.5, batch_views: bool = False,
                dedup_pnp: bool = False, early_stop_logit: float | None = None,
                iter0_early_stop_logit: float | None = None,
                flip_min_logit: float | None = None,
                depth_refiner=None, depth_logit_weight: float = 0.0,
                depth_snap_pnp: bool = False):
        seeds = list(seeds)
        predictions = []
        # Process in outer chunks of 32 seeds so pre-batched iter-0 feature caches stay compact (<300 MB).
        seed_group = 32 if batch_views and len(seeds) > 1 else max(1, len(seeds))
        for g_start in range(0, len(seeds), max(1, seed_group)):
            sub_seeds = seeds[g_start : g_start + seed_group]
            pre_caches = (
                self._prebatch_iter0_caches(images, Ks, Ts, sub_seeds)
                if batch_views and sub_seeds else [None] * len(sub_seeds)
            )
            for local_i, seed in enumerate(sub_seeds):
                obj, poses, boxes, confidence = seed[0], seed[1], seed[2], seed[3]
                prop_mask = seed[4] if len(seed) > 4 else None
                seed_index = g_start + local_i
                result = refine_object_multiview(
                    self.refiner, self.renderer, self.meshes[obj], images, Ks, Ts, poses,
                    views_bboxes=boxes, num_iters=iters, prune_ratio=prune_ratio,
                    crop_size=self.crop_size, ransac_thresh_crop_px=self.ransac_thresh_crop_px,
                    screen_to_k=screen_to_k,
                    screen_min_logit=screen_min_logit, check_180_flips=check_180_flips,
                    post_pnp_rescore=post_pnp_rescore, batch_views=batch_views,
                    dedup_pnp=dedup_pnp, early_stop_logit=early_stop_logit,
                    iter0_early_stop_logit=iter0_early_stop_logit,
                    flip_min_logit=flip_min_logit,
                    precomputed_iter0_caches=pre_caches[local_i],
                    prefer_init_lm=prefer_init_lm, min_view_logit=min_view_logit,
                    min_pnp_views=self.min_pnp_views,
                    depth_refiner=depth_refiner,
                    depth_logit_weight=depth_logit_weight,
                    depth_snap_pnp=depth_snap_pnp)
                # Trace the winning hypothesis through each round of pruning (and optional screen).
                winner = 0
                for iteration in reversed(result.history):
                    if winner < len(iteration["kept_indices"]):
                        winner = iteration["kept_indices"][winner]
                    else:
                        winner = 0
                init_p = poses[winner] if winner < len(poses) else poses[0]
                predictions.append(PosePrediction(
                    obj, result.best_R, result.best_t, float(confidence * expit(result.best_score)),
                    result.masks_per_view, result.history[-1]["crops"], boxes, timing, result.history,
                    seed_index, init_p, float(confidence), prop_mask, result.candidate_poses,
                    float(result.best_score)))
        end = self._clock()
        timing.update(refinement_s=end - generated, total_s=end - start)
        self.last_timing = timing
        return sorted(predictions, key=lambda p: -p.score)
