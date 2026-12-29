"""Evaluate Metric6D on BOP benchmarks (single-view RGB, multi-view RGB, or zero-training RGB-D).

Examples:
  # Official BOP-Classic-Core #1 Pure RGB (72.2 AP_Core)
  python tools/eval_bop.py --preset configs/bop_classic_rgb.yaml --dataset lmo --split test --run-name Metric6D_lmo-test

  # Official BOP-Industrial #2 Overall (88.6 AP) / #1 XYZ-IBD (91.0 AP)
  python tools/eval_bop.py --preset configs/bop_industrial_rgb.yaml --dataset xyzibd --split test --run-name Metric6D_xyzibd-test

  # Zero-Training RGB-D extension (--use-depth, same pure-RGB Metric6D.pt weights)
  python tools/eval_bop.py --preset configs/bop_classic_rgbd.yaml --dataset ycbv --split test --run-name Metric6D-RGBD_ycbv-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from time import perf_counter
from collections import defaultdict
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from scipy.special import expit

from metric6d.detector import (
    SAM3DINOv3Frontend, nms_3d_cross_object, resolve_sam3_prompts,
)
from metric6d.eval import (
    detection_ap, evaluate_pose_ap, iter_bop_scenes, load_bop_models,
    load_bop_rgb_image, write_bop_pose_csv,
)
from metric6d.eval.bop_dataset import REFERENCE_CAMERA
from metric6d.pipeline import Metric6DPipeline
from metric6d.refiner import (
    FinalPoseVerifier, Metric6D, RGBDPoseRefiner, load_metric6d,
    sample_pose_perturbation, seg_prob_to_full_mask,
)
from metric6d.renderer import BatchMeshRenderer, load_mesh_asset
from metric6d.utils import get_paths, resolve_default_weights


def _load(path, cls=Metric6D, device="cuda", *, sha256=None):
    return load_metric6d(path, device=device, sha256=sha256)


def _resolve_dataset_dir(dataset: str, datasets_dir: Path) -> Path:
    root = Path(dataset).expanduser()
    if root.is_dir():
        return root
    for candidate in (datasets_dir / dataset, datasets_dir / "bop_eval" / dataset):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"BOP dataset {dataset!r} not found under {datasets_dir} or {datasets_dir / 'bop_eval'}. "
        "Pass an explicit directory to --dataset or set METRIC6D_DATASETS_DIR."
    )


def _apply_preset(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    """Apply YAML preset defaults + per-dataset overrides while letting explicit CLI flags win."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", type=Path, default=None)
    pre.add_argument("--dataset", "--dataset-dir", default=None)
    pre.add_argument("--external-detections", type=Path, default=None)
    pre.add_argument("--perturbed-gt", action="store_true")
    known, _ = pre.parse_known_args(argv)
    if known.preset is not None:
        preset_path = known.preset.expanduser()
        if not preset_path.is_file():
            alt = get_paths()["repo_root"] / preset_path
            if alt.is_file():
                preset_path = alt
        data = yaml.safe_load(preset_path.read_text(encoding="utf-8")) or {}
        merged = dict(data.get("defaults") or {})
        ds_overrides = data.get("datasets") or {}
        if known.dataset:
            ds_key = Path(known.dataset).name.lower()
            if ds_key in ds_overrides and isinstance(ds_overrides[ds_key], dict):
                merged.update(ds_overrides[ds_key])
        valid_dests = {a.dest for a in parser._actions}
        unknown = sorted(set(merged) - valid_dests)
        if unknown:
            raise ValueError(f"Unknown preset keys in {preset_path}: {unknown}")
        if known.external_detections is not None or known.perturbed_gt:
            for key in ("sam3_frontend", "sam3_same_class_nms", "sam3_polish_size", "sam3_dice_score"):
                merged.pop(key, None)
        parser.set_defaults(**merged)
    return parser.parse_args(argv)


def _external(path):
    grouped = defaultdict(lambda: defaultdict(list))
    sensors = set()
    for row in json.loads(path.read_text()):
        sensor = str(row.get("cam_id", ""))
        sensors.add(sensor)
        key = (int(row["scene_id"]), int(row.get("image_id", row.get("im_id"))), sensor)
        obj = int(row.get("category_id", row.get("obj_id")))
        grouped[key][obj].append(row)
    if "" in sensors and len(sensors) > 1:
        raise ValueError("Specify cam_id on every row for multi-view detections")
    return grouped, sensors


def _view_detections(group, count):
    result = {}
    for obj, rows in group.items():
        xywh = np.asarray([r["bbox"] for r in rows], float)
        xywh[:, 2:] += xywh[:, :2]
        data = dict(bboxes_xyxy=xywh, scores=np.array([float(r["score"]) for r in rows]))
        if any("rot_dists" in r for r in rows):
            data["rot_dists"] = np.array([r.get("rot_dists", np.ones(count)) for r in rows])
        result[obj] = data
    return result


def _external_group(external, scene, im, name, view):
    """Resolve physical frame IDs first, retaining legacy per-group camera aliases."""
    source = (scene, view["source_im_id"], view["source_cam_id"])
    return external.get(source, external.get((scene, im, name), {}))


def _targets(frame, ref, ids, min_visib):
    view = frame["views"][ref]
    for i, pose in enumerate(view["gt"]):
        obj = int(pose["obj_id"])
        info = view["gt_info"][i] if view["gt_info"] else {}
        if obj not in ids:
            continue
        # Barely visible instances stay as "ignore" rows: as in the BOP toolkit,
        # finding one is neither a true nor a false positive.
        row = dict(scene_id=frame["scene_id"], im_id=frame["im_id"], obj_id=obj,
                   R=np.reshape(pose["cam_R_m2c"], (3, 3)), t=np.reshape(pose["cam_t_m2c"], 3),
                   ignore=info.get("visib_fract", 1) < min_visib)
        box = info.get("bbox_visib", info.get("bbox_obj"))
        if box and min(box[2:]) > 0:
            row["bbox"] = box
        yield row


def _gt_seeds(targets, models, Ts, k, rng):
    """Perturb in the reference camera, then invert T_cw once per hypothesis."""
    inv = Ts[0][:3, :3].T
    for row in targets:
        obj = row["obj_id"]
        poses = []
        for _ in range(k):
            R, t = sample_pose_perturbation(row["R"], row["t"], models[obj]["diameter"],
                                            rng, "coarse")
            poses.append((inv @ R, inv @ (t - Ts[0][:3, 3])))
        boxes = [None] * len(Ts)
        if "bbox" in row:
            x, y, w, h = row["bbox"]
            boxes[0] = np.array([x, y, x + w, y + h])
        yield obj, poses, boxes, 1.


def _image(view):
    path = view["image_path"]
    if not path:
        raise FileNotFoundError(f"Missing RGB/gray image for {view['cam_id']!r}: {path}")
    return load_bop_rgb_image(path)


def _depth_mm(view) -> np.ndarray | None:
    path = view.get("depth_path")
    if not path:
        return None
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[..., 0]
    return raw.astype(np.float32) * float(view.get("depth_scale", 1.0))


def _resolve_depth_options(args, multi: bool) -> dict:
    """Resolve strictly opt-in Phase 1/2 RGB-D options (pure RGB stays 100% untouched by default)."""
    use_depth = bool(getattr(args, "use_depth", False))
    depth_init_arg = getattr(args, "depth_init", None)
    depth_scale_arg = getattr(args, "depth_scale_prior", None)
    depth_icp_arg = getattr(args, "depth_icp", None)
    depth_beta_arg = getattr(args, "depth_score_beta", None)
    depth_flips = bool(getattr(args, "depth_icp_flips", False))
    depth_guided_arg = getattr(args, "depth_guided_refine", None)
    depth_logit_w_arg = getattr(args, "depth_logit_weight", None)
    depth_snap_pnp_arg = getattr(args, "depth_snap_pnp", None)
    depth_obs_rec_arg = getattr(args, "depth_obs_recall_weight", None)
    depth_det_gamma_arg = getattr(args, "depth_det_gamma", None)
    depth_logit_temp_arg = getattr(args, "depth_logit_temp", None)
    depth_logit_shift_arg = getattr(args, "depth_logit_shift", None)
    depth_surface_nms_arg = getattr(args, "depth_surface_nms", None)
    depth_init_mode_arg = getattr(args, "depth_init_mode", None)
    depth_bg_filter_arg = getattr(args, "depth_bg_filter", None)
    depth_rescue_flips_arg = getattr(args, "depth_rescue_flips", None)
    depth_normal_rot_w_arg = getattr(args, "depth_normal_rot_weight", None)
    depth_icp_anneal_arg = getattr(args, "depth_icp_anneal", None)
    depth_fast_prune_arg = getattr(args, "depth_fast_prune", None)
    depth_multi_hyp_arg = getattr(args, "depth_multi_hyp", None)
    depth_multi_hyp_w_arg = getattr(args, "depth_multi_hyp_weight", None)
    if not use_depth:
        return dict(
            use_depth=False,
            depth_init=False,
            depth_init_mode="off",
            depth_scale_prior=False,
            depth_bg_filter=False,
            depth_normal_rot_weight=0.0,
            depth_icp=False,
            depth_icp_anneal=False,
            depth_fast_prune=False,
            depth_score_beta=0.0,
            depth_icp_flips=False,
            depth_rescue_flips=False,
            depth_guided_refine=False,
            depth_logit_weight=0.0,
            depth_snap_pnp=False,
            depth_obs_recall_weight=0.0,
            depth_det_gamma=1.0,
            depth_logit_temp=1.0,
            depth_logit_shift=0.0,
            depth_surface_nms=False,
            depth_multi_hyp=False,
            depth_multi_hyp_weight=0.0,
        )
    guided = bool(depth_guided_arg) if depth_guided_arg is not None else False
    multi_hyp = bool(depth_multi_hyp_arg) if depth_multi_hyp_arg is not None else False
    if depth_init_mode_arg is not None:
        init_mode = str(depth_init_mode_arg)
    elif depth_init_arg is not None:
        init_mode = "always" if bool(depth_init_arg) else "off"
    else:
        init_mode = "guarded" if not multi else "off"
    return dict(
        use_depth=True,
        depth_init=(init_mode != "off"),
        depth_init_mode=init_mode,
        depth_scale_prior=bool(depth_scale_arg) if depth_scale_arg is not None else False,
        depth_bg_filter=bool(depth_bg_filter_arg) if depth_bg_filter_arg is not None else True,
        depth_normal_rot_weight=(
            float(depth_normal_rot_w_arg) if depth_normal_rot_w_arg is not None else 0.35
        ),
        depth_icp=bool(depth_icp_arg) if depth_icp_arg is not None else True,
        depth_icp_anneal=bool(depth_icp_anneal_arg) if depth_icp_anneal_arg is not None else False,
        depth_fast_prune=bool(depth_fast_prune_arg) if depth_fast_prune_arg is not None else (not multi),
        depth_score_beta=float(depth_beta_arg) if depth_beta_arg is not None else 1.5,
        depth_icp_flips=depth_flips,
        depth_rescue_flips=bool(depth_rescue_flips_arg) if depth_rescue_flips_arg is not None else False,
        depth_guided_refine=guided,
        depth_logit_weight=(
            float(depth_logit_w_arg) if depth_logit_w_arg is not None else (2.5 if guided else 0.0)
        ),
        depth_snap_pnp=(
            bool(depth_snap_pnp_arg) if depth_snap_pnp_arg is not None else guided
        ),
        depth_obs_recall_weight=(
            float(depth_obs_rec_arg) if depth_obs_rec_arg is not None else 0.50
        ),
        depth_det_gamma=(
            float(depth_det_gamma_arg) if depth_det_gamma_arg is not None else 0.50
        ),
        depth_logit_temp=(
            float(depth_logit_temp_arg) if depth_logit_temp_arg is not None else 1.5
        ),
        depth_logit_shift=(
            float(depth_logit_shift_arg) if depth_logit_shift_arg is not None else 1.0
        ),
        depth_surface_nms=(
            bool(depth_surface_nms_arg) if depth_surface_nms_arg is not None else True
        ),
        depth_multi_hyp=multi_hyp,
        depth_multi_hyp_weight=(
            float(depth_multi_hyp_w_arg) if depth_multi_hyp_w_arg is not None else (2.5 if multi_hyp else 0.0)
        ),
    )


def _box_rows(scene, im, detections):
    # Measure raw detections, including false positives rejected by triangulation.
    for obj, data in detections.items():
        for (x, y, r, b), score in zip(data["bboxes_xyxy"], data["scores"], strict=True):
            yield dict(scene_id=int(scene), im_id=int(im), obj_id=int(obj), score=float(score),
                       bbox=[float(x), float(y), float(r - x), float(b - y)])


def _resolve_max_poses_per_image(args, multi: bool) -> int | None:
    """Resolve official BOP per-image estimate cap (100 single-view, 200 dense multi-view; 0 disables)."""
    val = getattr(args, "max_poses_per_image", None)
    if val is not None:
        return None if int(val) == 0 else int(val)
    return 200 if multi else 100


def _finalize_bop_rows(
    bop_rows: list[dict], total_s: float, max_poses_per_image: int | None
) -> list[dict]:
    """Sort by descending score, enforce per-image BOP cap, and sync consistent per-image timing."""
    ordered = sorted(bop_rows, key=lambda row: -float(row["score"]))
    if max_poses_per_image is not None and len(ordered) > max_poses_per_image:
        ordered = ordered[:max_poses_per_image]
    t_val = float(total_s)
    return [dict(row, time=t_val) for row in ordered]


def _resolve_effective_options(args, multi: bool) -> dict:
    """Resolve unified mainline defaults for multi-view SAM 3 without altering single-view or external modes."""
    use_sam3_mv = bool(args.sam3_frontend and multi)
    ray_ratio = (
        float(args.objgen_ray_dist_ratio)
        if args.objgen_ray_dist_ratio is not None
        else (0.25 if use_sam3_mv else 0.5)
    )
    nms_3d_ratio = (
        float(args.objgen_nms_3d_ratio)
        if args.objgen_nms_3d_ratio is not None
        else (0.0 if use_sam3_mv else 0.25)
    )
    same_class_nms = (
        args.sam3_same_class_nms
        if args.sam3_same_class_nms is not None
        else ("oriented" if use_sam3_mv else "diameter")
    )
    if args.sam3_polish_size is not None:
        polish_size = None if args.sam3_polish_size == 0 else int(args.sam3_polish_size)
    elif use_sam3_mv and not args.save_pre_nms:
        polish_size = 320
    else:
        polish_size = None
    if args.sam3_dice_score is not None:
        dice_score = bool(args.sam3_dice_score)
    else:
        dice_score = bool(polish_size is not None and use_sam3_mv and args.sam3_polish_size is None)
    if dice_score and not polish_size:
        raise ValueError("--sam3-dice-score needs a positive --sam3-polish-size")
    return dict(
        objgen_ray_dist_ratio=ray_ratio,
        objgen_nms_3d_ratio=nms_3d_ratio,
        sam3_same_class_nms=same_class_nms,
        sam3_polish_size=polish_size,
        sam3_dice_score=dice_score,
    )


def evaluate(args):
    paths = get_paths()
    if args.sam3_frontend:
        import metric6d

        pkg_root = Path(metric6d.__file__).resolve().parent
        base_root = pkg_root.parent.parent if pkg_root.parent.name == "src" else pkg_root.parent
        code = sorted(pkg_root.rglob("*.py"))
        self_file = Path(__file__).resolve()
        if self_file.is_file() and self_file not in code:
            code = [self_file, *code]
        source_hashes = {}
        for p in code:
            try:
                rel = str(p.relative_to(base_root))
            except ValueError:
                rel = p.name
            source_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    root = _resolve_dataset_dir(args.dataset, paths["datasets_dir"])
    split = args.split or ("test" if root.name in ("lmo", "tless") else "val")
    models = load_bop_models(root)
    ids = sorted(set(args.obj_ids or models))
    device = torch.device(args.device)
    weights_path = args.refiner if args.refiner is not None else resolve_default_weights()
    refiner, cfg, step = _load(weights_path, Metric6D, device, sha256=getattr(args, "sha256", None))
    if args.compile_refiner and device.type == "cuda":
        refiner.backbone = torch.compile(refiner.backbone, dynamic=True)
        for i in range(len(refiner.fusion)):
            refiner.fusion[i] = torch.compile(refiner.fusion[i], dynamic=True)
        refiner.decoder = torch.compile(refiner.decoder, dynamic=True)
        cs = cfg.get("crop_size", 256)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            # Warm up both dynamic multi-batch (B=12) and singleton (B=1) Dynamo guards
            # so single-view / B=1 polish steps never trigger a mid-run recompile.
            for b_real, b_rend in ((12, 12), (1, 12), (1, 1)):
                dr = torch.zeros(b_real, 3, cs, cs, device=device)
                dz = torch.zeros(b_rend, 3, cs, cs, device=device)
                geom_kw = (
                    {"render_geom": torch.zeros(b_rend, 5, cs, cs, device=device)}
                    if getattr(refiner, "use_render_geom", False)
                    else {}
                )
                c = refiner.encode_image(dr)
                refiner.forward_pair(c, dz, **geom_kw)
                refiner.score_renders(c, dz, **geom_kw)
        torch.cuda.synchronize(device)
    external, sensors = None, set()
    sam3_frontend, sam3_bank, sam3_prompts = None, None, None
    if args.sam3_frontend:
        eff_tie_ratio = (
            args.sam3_top2_tie_ratio
            if args.sam3_top2_tie_ratio is not None
            else (0.88 if args.use_depth else None)
        )
        eff_max_cads = (
            int(args.sam3_max_cads_per_prop)
            if args.sam3_max_cads_per_prop is not None
            else (3 if args.use_depth else 2)
        )
        eff_prompt_mode = (
            args.sam3_prompt_mode
            if args.sam3_prompt_mode is not None
            else "unified"
        )
        eff_max_props = (
            int(args.sam3_max_props)
            if args.sam3_max_props is not None
            else (75 if args.use_depth else 120)
        )
        eff_prop_thresh = (
            float(args.sam3_prop_thresh)
            if args.sam3_prop_thresh is not None
            else (0.15 if args.use_depth else 0.14)
        )
        sam3_frontend = SAM3DINOv3Frontend(
            device,
            sam3_weights=args.sam3_weights,
            dino_backbone=args.sam3_dino_backbone,
            num_templates=args.num_templates,
            cls_spatial_weight=args.sam3_cls_spatial_weight,
            rot_spatial_weight=args.sam3_rot_spatial_weight,
            prop_thresh=eff_prop_thresh,
            prop_nms_iou=args.sam3_prop_nms_iou,
            prop_nms_mode=args.sam3_prop_nms_mode,
            max_props=eff_max_props,
            top2_tie_ratio=eff_tie_ratio,
            max_cads_per_prop=eff_max_cads,
            sparse_bg_filter=args.sam3_sparse_bg_filter,
            exemplar_mode=args.sam3_exemplar_mode,
            roi_zoom=args.sam3_roi_zoom,
        )
        sam3_prompts = resolve_sam3_prompts(eff_prompt_mode)
        mode = "sam3_dinov3"
    elif args.external_detections:
        external, sensors = _external(args.external_detections)
        mode = "external"
    else:
        mode = "perturbed_gt"
    meshes = {
        i: load_mesh_asset(models[i].get("render_mesh_path", models[i]["mesh_path"]),
                           device, diameter=models[i]["diameter"])
        for i in ids
    }
    renderer = BatchMeshRenderer(device)
    if sam3_frontend is not None:
        sam3_bank = sam3_frontend.build_cad_bank(
            renderer, meshes,
            include_normals=bool(
                args.use_depth and (args.depth_normal_rot_weight is None or args.depth_normal_rot_weight > 0.0)
            ),
        )
    cross_nms = args.cross_object_nms_iou if args.cross_object_nms_iou > 0 else None
    pipeline = Metric6DPipeline(
        refiner, renderer, meshes, num_templates=args.num_templates,
        view_size=224, crop_size=cfg.get("crop_size", 256),
        score_thresh=args.score_thresh, max_detections=args.max_detections,
        cross_object_nms_iou=None if sam3_frontend is not None else cross_nms,
        ransac_thresh_crop_px=args.ransac_thresh_crop_px)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    cv2.setRNGSeed(int(args.seed))
    poses, boxes, targets, raw_poses = [], [], [], []
    runtime = defaultdict(lambda: defaultdict(float))
    preferred = REFERENCE_CAMERA.get(root.name.lower(), "")
    reported_camera = args.camera
    times = []
    frames = iter_bop_scenes(root, split)
    if args.scene_ids:
        frames = (frame for frame in frames if frame["scene_id"] in args.scene_ids)

    def _has_ref_image(frame):
        views = frame["views"]
        if args.camera is None:
            cam = preferred if preferred in views else sorted(views)[0]
        else:
            if args.camera not in views:
                raise ValueError(
                    f"Reference camera {args.camera!r} missing from scene {frame['scene_id']}, image {frame['im_id']}"
                )
            cam = args.camera
        return views[cam]["image_path"] is not None

    frames = (frame for frame in frames if _has_ref_image(frame))
    if args.balanced_frames:
        by_scene = defaultdict(list)
        for frame in frames:
            by_scene[frame["scene_id"]].append(frame)
        selected_frames = []
        sids = sorted(by_scene)
        idx = 0
        while len(selected_frames) < args.balanced_frames:
            progressed = False
            for sid in sids:
                if idx < len(by_scene[sid]):
                    selected_frames.append(by_scene[sid][idx])
                    progressed = True
                    if len(selected_frames) >= args.balanced_frames:
                        break
            if not progressed:
                break
            idx += 1
        frame_iter = iter(selected_frames)
    else:
        frame_iter = islice(frames, args.max_frames)
    all_selected = list(frame_iter)
    if args.num_shards > 1:
        all_selected = [f for i, f in enumerate(all_selected) if i % args.num_shards == args.shard_index]
    total_shard_frames = len(all_selected)
    effective_opts = None
    effective_depth_opts = None
    for frame_i, frame in enumerate(all_selected):
        scene, im, views = frame["scene_id"], frame["im_id"], frame["views"]
        if args.camera is None:
            camera = preferred if preferred in views else sorted(views)[0]
            if reported_camera is None:
                reported_camera = camera
        else:
            camera = args.camera
            if camera not in views:
                raise ValueError(f"Reference camera {camera!r} missing from scene {scene}, image {im}")
        frame_gt = list(_targets(frame, camera, ids, args.min_visib))
        # Multiple exposures of the same physical camera share cam_id but
        # have distinct image IDs. A file without cam_id is reference-only.
        repeated_camera = any(v["source_cam_id"] == camera and v["source_im_id"] != im
                              for v in views.values())
        single_external = external is not None and (
            not sensors or "" in sensors or (sensors == {camera} and not repeated_camera)
        )
        multi = args.views == "multi" or (args.views == "auto" and len(views) > 1 and not single_external)
        effective = _resolve_effective_options(args, multi)
        depth_opts = _resolve_depth_options(args, multi)
        effective_opts = effective
        effective_depth_opts = depth_opts
        if multi and (len(views) < 2 or single_external or any(v["T_cw"] is None for v in views.values())):
            raise ValueError("Multi-view inference needs calibrated views and per-camera detections")
        names = [camera] + ([s for s in views if s != camera] if multi else [])
        images = [_image(views[s]) for s in names]
        view_depths = [_depth_mm(views[s]) if depth_opts["use_depth"] else None for s in names]
        ref_depth_mm = view_depths[0]
        ref_w = images[0].shape[1]
        for row in frame_gt:
            row["K"] = views[camera]["K"]
            row["image_width"] = ref_w
        targets.extend(frame_gt)
        frame_gt = [row for row in frame_gt if not row["ignore"]]
        Ks = [views[s]["K"] for s in names]
        Ts = [views[s]["T_cw"] for s in names] if multi else [np.eye(4)]
        rgbd_refiner = None
        rgbd_init_s = 0.0
        if depth_opts["use_depth"] and ref_depth_mm is not None and (
            depth_opts["depth_guided_refine"]
            or depth_opts["depth_icp"]
            or depth_opts["depth_score_beta"] > 0.0
            or depth_opts["depth_multi_hyp"]
            or depth_opts["depth_surface_nms"]
        ):
            t_r0 = perf_counter()
            rgbd_refiner = RGBDPoseRefiner(renderer, Ks[0], ref_depth_mm, device=device)
            rgbd_init_s = perf_counter() - t_r0
        in_refine_depth = rgbd_refiner if (depth_opts["depth_guided_refine"] and not multi) else None
        k = args.top_k or (8 if multi else 5)
        if mode == "perturbed_gt":
            seeds = _gt_seeds(frame_gt, models, Ts, k, rng)
            predictions = pipeline.refine_poses(
                images, Ks, Ts, seeds, args.num_refine_iters,
                depth_refiner=in_refine_depth,
                depth_logit_weight=depth_opts["depth_logit_weight"] if in_refine_depth is not None else 0.0,
                depth_snap_pnp=depth_opts["depth_snap_pnp"] if in_refine_depth is not None else False,
            )
            boxes.extend(dict(row, score=1.) for row in frame_gt if "bbox" in row)
        else:
            detections = None
            ext_det_s = 0.0
            if sam3_frontend is not None:
                detections = []
                for s, img, d_mm in zip(names, images, view_depths, strict=True):
                    vdets, dt = sam3_frontend.detect_view(
                        img, sam3_prompts, sam3_bank,
                        cache_key=str(views[s]["image_path"]),
                        multi_view=multi, dark_lift=None,
                        depth_mm=d_mm, K=views[s]["K"], models=models,
                        depth_scale_prior=depth_opts["depth_scale_prior"],
                        depth_init_t=depth_opts["depth_init"] and not multi,
                        depth_init_guarded=(depth_opts["depth_init_mode"] == "guarded") and not multi,
                        depth_bg_filter=depth_opts["depth_bg_filter"],
                        depth_normal_rot_weight=depth_opts["depth_normal_rot_weight"],
                        depth_fast_prune=depth_opts["depth_fast_prune"] and not multi,
                        return_prop_masks=bool(
                            depth_opts["use_depth"] and depth_opts["depth_obs_recall_weight"] > 0.0
                        ),
                    )
                    detections.append(vdets)
                    ext_det_s += dt
            elif external is not None:
                detections = [_view_detections(
                    external.get((scene, im, ""), {}) if "" in sensors else
                    _external_group(external, scene, im, s, views[s]), args.num_templates
                ) for s in names]
            if multi:
                predictions = pipeline.infer_multi_view(
                    images, Ks, Ts, ids, args.num_scales, k, args.min_views,
                    args.num_refine_iters, detections,
                    fallback_two_view_cap=args.fallback_two_view_cap,
                    fallback_top_k=args.fallback_top_k,
                    screen_k=args.screen_k,
                    screen_min_logit=args.screen_min_logit,
                    check_180_flips=args.check_180_flips,
                    post_pnp_rescore=args.post_pnp_rescore,
                    inject_flips=args.inject_flips,
                    prune_ratio=args.prune_ratio,
                    batch_views=args.fast_refine,
                    dedup_pnp=args.fast_refine,
                    early_stop_logit=args.early_stop_logit,
                    objgen_ray_dist_ratio=effective["objgen_ray_dist_ratio"],
                    objgen_nms_3d_ratio=effective["objgen_nms_3d_ratio"])
            else:
                eff_iter1_stop = (
                    max(float(args.early_stop_logit), -3.4)
                    if (depth_opts["depth_fast_prune"] and args.early_stop_logit is not None)
                    else (-3.4 if depth_opts["depth_fast_prune"] else args.early_stop_logit)
                )
                predictions = pipeline.infer_single_view(
                    images[0], Ks[0], ids, args.num_scales, k, args.num_refine_iters,
                    None if detections is None else detections[0],
                    screen_k=args.screen_k,
                    screen_min_logit=args.screen_min_logit,
                    check_180_flips=args.check_180_flips,
                    post_pnp_rescore=args.post_pnp_rescore,
                    inject_flips=args.inject_flips,
                    prune_ratio=args.prune_ratio,
                    batch_views=args.fast_refine,
                    dedup_pnp=args.fast_refine,
                    early_stop_logit=eff_iter1_stop,
                    iter0_early_stop_logit=-4.2 if depth_opts["depth_fast_prune"] else None,
                    flip_min_logit=-3.0 if depth_opts["depth_fast_prune"] else None,
                    depth_refiner=in_refine_depth,
                    depth_logit_weight=depth_opts["depth_logit_weight"] if in_refine_depth is not None else 0.0,
                    depth_snap_pnp=depth_opts["depth_snap_pnp"] if in_refine_depth is not None else False,
                    init_t_guard_range=(0.55, 1.45) if depth_opts["depth_init_mode"] == "guarded" else None)
            if ext_det_s > 0:
                pipeline.last_timing["detection_s"] += ext_det_s
                pipeline.last_timing["total_s"] += ext_det_s
            boxes.extend(_box_rows(scene, im, pipeline.last_detections[0]))
        if rgbd_init_s > 0:
            pipeline.last_timing["refinement_s"] += rgbd_init_s
            pipeline.last_timing["total_s"] += rgbd_init_s
        vis_inlier_by_pred: dict[int, float] = {}
        if rgbd_refiner is not None and predictions and (
            depth_opts["depth_icp"] or depth_opts["depth_score_beta"] > 0.0 or depth_opts["depth_multi_hyp"]
        ):
            rgbd_start = perf_counter()
            R0_w2c, t0_w2c = Ts[0][:3, :3], Ts[0][:3, 3]
            h_d, w_d = ref_depth_mm.shape[:2]
            obs_rec_w = float(depth_opts["depth_obs_recall_weight"])
            det_gamma = float(depth_opts["depth_det_gamma"])
            logit_temp = float(depth_opts["depth_logit_temp"])
            logit_shift = float(depth_opts["depth_logit_shift"])
            prop_mask_cache: dict[int, tuple[torch.Tensor, float] | None] = {}
            for pred in predictions:
                seg_full = None
                if pred.masks_per_view and pred.crops_xyxy:
                    seg_full = seg_prob_to_full_mask(pred.masks_per_view[0], pred.crops_xyxy[0], h_d, w_d)
                pm_info = None
                if obs_rec_w > 0.0 and pred.prop_mask is not None:
                    pm_key = id(pred.prop_mask)
                    if pm_key not in prop_mask_cache:
                        prop_mask_cache[pm_key] = rgbd_refiner.prepare_prop_mask(pred.prop_mask)
                    pm_info = prop_mask_cache[pm_key]
                if depth_opts["depth_multi_hyp"] and len(pred.candidate_poses) > 1:
                    cam_cands = [
                        dict(
                            R=R0_w2c @ c["R"],
                            t=R0_w2c @ c["t"] + t0_w2c,
                            rgb_logit=c["rgb_logit"],
                            is_flip=c.get("is_flip", False),
                        )
                        for c in pred.candidate_poses
                    ]
                    res = rgbd_refiner.refine_multi_hypotheses(
                        meshes[pred.obj_id],
                        cam_cands,
                        seg_mask_full=seg_full,
                        prop_mask_info=pm_info,
                        obs_recall_weight=obs_rec_w,
                        run_icp=depth_opts["depth_icp"],
                        depth_logit_weight=depth_opts["depth_multi_hyp_weight"],
                    )
                    if depth_opts["depth_icp"] or res["winner_idx"] > 0:
                        pred.R = R0_w2c.T @ res["R"]
                        pred.t = R0_w2c.T @ (res["t"] - t0_w2c)
                    rgb_logit = float(res["winner_rgb_logit"])
                else:
                    R_cam = R0_w2c @ pred.R
                    t_cam = R0_w2c @ pred.t + t0_w2c
                    run_pred_icp = bool(depth_opts["depth_icp"]) and (
                        (not depth_opts["depth_fast_prune"]) or float(pred.best_logit) >= -3.5
                    )
                    res = rgbd_refiner.refine_pose(
                        meshes[pred.obj_id],
                        R_cam,
                        t_cam,
                        seg_mask_full=seg_full,
                        prop_mask_info=pm_info,
                        obs_recall_weight=obs_rec_w,
                        run_icp=run_pred_icp,
                        check_flips=depth_opts["depth_icp_flips"],
                        rescue_flips=depth_opts["depth_rescue_flips"],
                        centroid_ray_anneal=depth_opts["depth_icp_anneal"],
                    )
                    if run_pred_icp:
                        pred.R = R0_w2c.T @ res["R"]
                        pred.t = R0_w2c.T @ (res["t"] - t0_w2c)
                    rgb_logit = float(pred.best_logit)
                vis_inlier_by_pred[id(pred)] = float(res["vis_inlier"])
                if det_gamma != 1.0 or logit_temp != 1.0 or logit_shift != 0.0 or (
                    depth_opts["depth_multi_hyp"] and res.get("winner_idx", 0) > 0
                ):
                    base_sc = float(
                        (max(1e-6, pred.initial_score) ** det_gamma)
                        * expit((rgb_logit - logit_shift) / logit_temp)
                    )
                else:
                    base_sc = float(pred.score)
                if depth_opts["depth_score_beta"] > 0.0:
                    pred.score = float(base_sc * (res["depth_score"] ** depth_opts["depth_score_beta"]))
                else:
                    pred.score = base_sc
            predictions.sort(key=lambda p: -p.score)
            rgbd_elapsed = perf_counter() - rgbd_start
            pipeline.last_timing["refinement_s"] += rgbd_elapsed
            pipeline.last_timing["total_s"] += rgbd_elapsed
        bop_rows = [p.to_bop(scene, im, Ts[0]) for p in predictions]
        if args.save_pre_nms:
            raw_poses.extend(bop_rows)
        sam3_needs_nms = sam3_frontend is not None and (
            multi
            or (sam3_frontend.top2_tie_ratio is not None and sam3_frontend.top2_tie_ratio > 0)
            or depth_opts["depth_surface_nms"]
        )
        if sam3_needs_nms:
            if rgbd_refiner is not None and depth_opts["depth_surface_nms"] and bop_rows:
                t_nms0 = perf_counter()
                vi_list = (
                    [vis_inlier_by_pred[id(p)] for p in predictions]
                    if len(vis_inlier_by_pred) == len(predictions)
                    else None
                )
                bop_rows = rgbd_refiner.nms_3d_surface(
                    bop_rows, meshes, models,
                    vis_inliers=vi_list, ratio=0.25, same_class=effective["sam3_same_class_nms"],
                )
                t_nms = perf_counter() - t_nms0
                pipeline.last_timing["refinement_s"] += t_nms
                pipeline.last_timing["total_s"] += t_nms
            elif bop_rows:
                t_nms0 = perf_counter()
                bop_rows = nms_3d_cross_object(bop_rows, models, ratio=0.25,
                                               same_class=effective["sam3_same_class_nms"])
                t_nms = perf_counter() - t_nms0
                pipeline.last_timing["refinement_s"] += t_nms
                pipeline.last_timing["total_s"] += t_nms
        if effective["sam3_polish_size"] and bop_rows:
            start = perf_counter()
            verify = FinalPoseVerifier(refiner, renderer, images, Ks, Ts, effective["sam3_polish_size"])
            polished = []
            for row in bop_rows:
                result = verify(meshes[row["obj_id"]], row["R"], row["t"])
                weight = result["dice"] if effective["sam3_dice_score"] else 1.
                polished.append(dict(row, R=result["R"], t=result["t"], score=row["score"] * weight))
            elapsed = perf_counter() - start
            pipeline.last_timing["refinement_s"] += elapsed
            pipeline.last_timing["total_s"] += elapsed
            bop_rows = polished
        max_poses_per_im = _resolve_max_poses_per_image(args, multi)
        bop_rows = _finalize_bop_rows(bop_rows, pipeline.last_timing["total_s"], max_poses_per_im)
        poses.extend(bop_rows)
        stats = runtime[scene]
        stats["frames"] += 1
        for key, duration in pipeline.last_timing.items():
            stats[key] += duration
        times.append(dict(scene_id=scene, im_id=im, cameras=names, top_k=k, n_gt=len(frame_gt),
                          n_predictions=len(bop_rows), **pipeline.last_timing))
        if (frame_i + 1) % 20 == 0 or (frame_i + 1) == total_shard_frames:
            avg_s = sum(t["total_s"] for t in times) / len(times)
            eta_m = avg_s * (total_shard_frames - frame_i - 1) / 60.0
            print(
                f"[{args.run_name}] {frame_i + 1}/{total_shard_frames} frames "
                f"(avg={avg_s:.1f}s/f, eta={eta_m:.1f}m)",
                flush=True,
            )

    n_gt = sum(not r["ignore"] for r in targets)
    if not times or (mode == "perturbed_gt" and not n_gt):
        raise ValueError("No frames or no eligible ground truth for perturbed GT evaluation")
    gt_boxes = [r for r in targets if "bbox" in r]
    n_gt_boxes = sum(not r["ignore"] for r in gt_boxes)
    report = dict(dataset=root.name, split=split, mode=mode, camera=reported_camera,
                  model_name=cfg.get("model_name", "Metric6D"),
                  refiner_step=step, refiner_stage=cfg.get("stage"),
                  n_frames=len(times), n_predictions=len(poses), n_gt=n_gt,
                  n_detections=len(boxes), n_gt_boxes=n_gt_boxes, obj_ids=ids,
                  min_visib=args.min_visib, max_vertices=args.max_vertices,
                  num_scales=args.num_scales, num_templates=args.num_templates,
                  num_refine_iters=args.num_refine_iters, min_views=args.min_views,
                  top_k=times[0]["top_k"], seed=args.seed, score_thresh=args.score_thresh,
                  cross_object_nms_iou=cross_nms,
                  max_detections=args.max_detections, runtime_by_scene=runtime, frames=times,
                  ap_mm=None, ap_mssd=None, ap_2d=None)
    if n_gt and not args.skip_metrics:
        report.update(evaluate_pose_ap(poses, targets, models, max_vertices=args.max_vertices))
    if n_gt_boxes and not args.skip_metrics:
        report["ap_2d"] = detection_ap(boxes, gt_boxes)
    report["box_source"] = "oracle_gt" if mode == "perturbed_gt" else mode
    if args.num_shards > 1:
        report["shard_index"] = args.shard_index
        report["num_shards"] = args.num_shards
    if sam3_frontend is not None:
        report["source_sha256"] = source_hashes
        sam3_cfg = {key: value for key, value in vars(args).items()
                    if key.startswith("sam3_") and key != "sam3_weights"}
        sam3_cfg["sam3_top2_tie_ratio"] = sam3_frontend.top2_tie_ratio
        sam3_cfg["sam3_max_cads_per_prop"] = sam3_frontend.max_cads_per_prop
        sam3_cfg["sam3_max_props"] = sam3_frontend.max_props
        sam3_cfg["sam3_prop_thresh"] = sam3_frontend.prop_thresh
        sam3_cfg["sam3_prompt_mode"] = eff_prompt_mode
        sam3_cfg["sam3_prompts"] = list(sam3_prompts)
        sam3_cfg["sam3_dark_lift_mode"] = "auto_pixel"
        if effective_opts is not None:
            for key in ("sam3_same_class_nms", "sam3_polish_size", "sam3_dice_score"):
                sam3_cfg[key] = effective_opts[key]
        report["sam3_config"] = sam3_cfg
        report["refiner_backbone"] = cfg["backbone"]
        inf_opts = {key: getattr(args, key) for key in (
            "fallback_two_view_cap", "screen_k", "screen_min_logit", "check_180_flips",
            "post_pnp_rescore", "inject_flips", "fallback_top_k", "prune_ratio",
            "fast_refine", "early_stop_logit", "objgen_ray_dist_ratio", "objgen_nms_3d_ratio",
            "max_poses_per_image")}
        inf_opts["max_poses_per_image"] = _resolve_max_poses_per_image(args, len(times[0]["cameras"]) > 1)
        if effective_opts is not None:
            inf_opts["objgen_ray_dist_ratio"] = effective_opts["objgen_ray_dist_ratio"]
            inf_opts["objgen_nms_3d_ratio"] = effective_opts["objgen_nms_3d_ratio"]
        if effective_depth_opts is not None and effective_depth_opts["use_depth"]:
            inf_opts.update(effective_depth_opts)
        report["inference_options"] = inf_opts
    if effective_depth_opts is not None and effective_depth_opts["use_depth"]:
        report["rgbd_config"] = effective_depth_opts
    output = Path(args.output_dir) if args.output_dir is not None else paths["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    if args.save_pre_nms:
        write_bop_pose_csv(raw_poses, output / f"{args.run_name}_pre_nms.csv")
    if args.save_boxes:
        (output / f"{args.run_name}_boxes.json").write_text(json.dumps(boxes))
    write_bop_pose_csv(poses, output / f"{args.run_name}.csv")
    (output / f"{args.run_name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", type=Path, default=None,
                        help="Optional YAML preset (e.g. configs/bop_classic_rgb.yaml) applied before explicit CLI overrides")
    parser.add_argument("--dataset", "--dataset-dir", required=True)
    parser.add_argument("--split")
    parser.add_argument("--camera")
    parser.add_argument("--views", choices=["auto", "single", "multi"], default="auto")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--weights", "--refiner", "--refiner-checkpoint", dest="refiner",
                        type=Path, default=None,
                        help="Path to Metric6D checkpoint (.pt); defaults to weights/Metric6D.pt or METRIC6D_WEIGHTS")
    parser.add_argument("--sha256", type=Path, default=None,
                        help="Optional .sha256 checksum file or hex digest to verify --weights")
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--sam3-frontend", action="store_true",
                      help="Use zero-shot SAM 3 + DINOv3 Dense-Patch CAD frontend (default when no external/GT mode is set)")
    mode.add_argument("--external-detections", type=Path)
    mode.add_argument("--perturbed-gt", action="store_true")
    parser.add_argument("--sam3-weights", type=Path, default=None)
    parser.add_argument("--sam3-same-class-nms", choices=["diameter", "oriented", "off"],
                        default=None,
                        help="Same-CAD suppression inside final SAM3 3D NMS (default: oriented for multi-view SAM3, diameter otherwise)")
    parser.add_argument("--sam3-polish-size", type=int, choices=[0, 256, 320, 384], default=None,
                        help="Extra multiview refinement crop size after NMS (default: 320 for multi-view SAM3 unless --save-pre-nms; pass 0 to disable)")
    parser.add_argument("--sam3-dice-score", action=argparse.BooleanOptionalAction, default=None,
                        help="Multiply final confidence by pre-polish DPT/render soft Dice (default: enabled with auto 320px multi-view polish)")
    parser.add_argument("--sam3-dino-backbone", default="dinov3-vitl16-pretrain-lvd1689m")
    parser.add_argument("--sam3-max-props", type=int, default=None,
                        help="Max SAM 3 proposals per view (default: 75 with --use-depth, 120 otherwise)")
    parser.add_argument("--sam3-prop-thresh", type=float, default=None,
                        help="SAM 3 proposal score threshold (default: 0.15 with --use-depth, 0.14 otherwise)")
    parser.add_argument("--sam3-prop-nms-iou", type=float, default=0.70)
    parser.add_argument("--sam3-prop-nms-mode", choices=["box", "mask"], default="box")
    parser.add_argument(
        "--sam3-prompt-mode",
        choices=["unified", "default", "expanded", "fast", "industrial", "tless", "everyday", "everyday_expanded"],
        default=None,
        help="SAM 3 text prompt preset (default: unified universal prompt list across all datasets, zero dataset-name branching)",
    )
    parser.add_argument("--sam3-sparse-bg-filter", action="store_true",
                        help="Filter sprawling Swiss-cheese background clutter before proposal cap")
    parser.add_argument("--sam3-exemplar-mode", choices=["off", "only", "union"], default="off",
                        help="Pass-2 zero-shot per-class visual exemplar self-prompting on cached vision_embeds")
    parser.add_argument("--sam3-roi-zoom", action="store_true",
                        help="Zoom SAM 3 onto Pass-1 foreground cluster for dense bins and small parts")
    parser.add_argument("--sam3-cls-spatial-weight", type=float, default=0.20)
    parser.add_argument("--sam3-rot-spatial-weight", type=float, default=0.35)
    parser.add_argument("--sam3-top2-tie-ratio", type=float, default=None,
                        help="Optional ratio (e.g. 0.94, or 0.88 default with --use-depth) to keep top-K look-alike CADs per proposal")
    parser.add_argument("--sam3-max-cads-per-prop", type=int, default=None,
                        help="Max look-alike CADs retained per proposal when tie-ratio is active (default: 3 with --use-depth, 2 otherwise)")
    parser.add_argument("--objgen-ray-dist-ratio", type=float, default=None,
                        help="Multi-view triangulation ray distance tolerance as fraction of CAD diameter (default: 0.25 for multi-view SAM3, 0.5 otherwise)")
    parser.add_argument("--objgen-nms-3d-ratio", type=float, default=None,
                        help="Multi-view objgen internal spherical 3D NMS radius as fraction of CAD diameter (default: 0.0 for multi-view SAM3, 0.25 otherwise)")
    parser.add_argument("--fallback-two-view-cap", type=int, default=0,
                        help="Optional per-object cap of 2-view fallback seeds in multi-view mode")
    parser.add_argument("--fallback-top-k", type=int, default=0,
                        help="Optional smaller hypothesis budget K for 2-view fallback seeds")
    parser.add_argument("--prune-ratio", type=float, default=0.5,
                        help="Fraction of hypotheses pruned after each refinement iteration")
    parser.add_argument("--fast-refine", action="store_true",
                        help="Enable batched multi-view/seed GPU inference, pose dedup, and flip cache reuse")
    parser.add_argument("--compile-refiner", action="store_true",
                        help="Apply torch.compile(dynamic=True) to Metric6D backbone, fusion, and decoder on CUDA")
    parser.add_argument("--early-stop-logit", type=float, default=None,
                        help="Stop refinement after iter 1 if best post-PnP logit is below this threshold")
    parser.add_argument("--screen-k", type=int, default=0,
                        help="Expand initial orientations to screen_k and pre-screen with refiner scorer")
    parser.add_argument("--screen-min-logit", type=float, default=None,
                        help="Skip iterative PnP if best screened scorer logit is below this threshold")
    parser.add_argument("--check-180-flips", action="store_true",
                        help="Verify principal-axis 180/90-deg flips with refiner scorer after PnP")
    parser.add_argument("--post-pnp-rescore", action="store_true",
                        help="Re-score updated post-PnP poses before pruning and revert bad PnP steps")
    parser.add_argument("--inject-flips", action="store_true",
                        help="Inject principal-axis 180-deg flips of top prior modes directly into iter-0 PnP")
    parser.add_argument("--ransac-thresh-crop-px", type=float, default=None,
                        help="Optional crop-normalized MV-PnP RANSAC threshold in crop pixels (e.g. 4.0)")
    parser.add_argument("--use-depth", action="store_true",
                        help="Enable zero-training RGB-D pipeline (4-stage GPU ICP, bidirectional mask coverage, calibrated scoring, 3D surface NMS)")
    parser.add_argument("--depth-init", action=argparse.BooleanOptionalAction, default=None,
                        help="Override unconditional depth-initialized 3D translation in single-view mode (alias for --depth-init-mode always/off)")
    parser.add_argument("--depth-init-mode", choices=["off", "guarded", "always"], default=None,
                        help="Single-view depth translation init mode: guarded (default with --use-depth: occlusion-gated ray-preserving Z snap in [0.28,0.55)U(1.45,2.50] for d>=40mm), always, or off")
    parser.add_argument("--depth-scale-prior", action=argparse.BooleanOptionalAction, default=None,
                        help="Override 3D physical scale compatibility prior in SAM3+DINOv3 matching (default: off; helpful on textureless multi-scale CAD banks like T-LESS)")
    parser.add_argument("--depth-bg-filter", action=argparse.BooleanOptionalAction, default=None,
                        help="Reject background proposals whose 3D depth span exceeds 1.8x the largest CAD diameter (default: on with --use-depth)")
    parser.add_argument("--depth-normal-rot-weight", type=float, default=None,
                        help="Weight in [0, 1] for 7x7 camera-space depth normal spatial template fusion in coarse SO(3) orientation prior (default: 0.35 with --use-depth)")
    parser.add_argument("--depth-icp", action=argparse.BooleanOptionalAction, default=None,
                        help="Override GPU projective point-to-plane ICP refinement (default: on with --use-depth)")
    parser.add_argument("--depth-icp-anneal", action=argparse.BooleanOptionalAction, default=None,
                        help="Experimental: anneal fine-stage ICP ray anchor onto the 3D centroid ray (default: off)")
    parser.add_argument("--depth-fast-prune", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable zero-recall-loss pre-refiner 3D span/tie pruning, adaptive secondary K, and dead-clutter early-stop/ICP-skip (default: on in single-view --use-depth)")
    parser.add_argument("--depth-score-beta", type=float, default=None,
                        help="Exponent on bidirectional depth consistency score (default: 1.5 with --use-depth; 0.0 disables)")
    parser.add_argument("--depth-icp-flips", action="store_true",
                        help="Verify 180-deg principal-axis flips using GPU ICP and depth consistency")
    parser.add_argument("--depth-rescue-flips", action=argparse.BooleanOptionalAction, default=None,
                        help="Strict 180-deg AABB-centered flip rescue only when post-ICP depth_score < 0.62 and flip gains >= +0.15 to >= 0.78 (default: off)")
    parser.add_argument("--depth-guided-refine", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable experimental inside-refiner multi-hypothesis depth guidance (default: off)")
    parser.add_argument("--depth-logit-weight", type=float, default=None,
                        help="Weight on log(depth_score) fused with Metric6D RGB logits inside refine_object_multiview (default: 2.5 with --depth-guided-refine)")
    parser.add_argument("--depth-snap-pnp", action=argparse.BooleanOptionalAction, default=None,
                        help="Snap single-view PnP translations along rays onto observed depth inside refine_object_multiview (default: on with --depth-guided-refine)")
    parser.add_argument("--depth-obs-recall-weight", type=float, default=None,
                        help="Weight in [0, 1] for bidirectional SAM3-mask 3D surface recall in depth_score (default: 0.50 with --use-depth)")
    parser.add_argument("--depth-det-gamma", type=float, default=None,
                        help="Exponent on 2D detector/DINOv3 prior in calibrated RGB-D scoring (default: 0.50 with --use-depth)")
    parser.add_argument("--depth-logit-temp", type=float, default=None,
                        help="Temperature T in unsaturated sigmoid expit((logit - shift) / T) under --use-depth (default: 1.5)")
    parser.add_argument("--depth-logit-shift", type=float, default=None,
                        help="Center shift in unsaturated sigmoid expit((logit - shift) / T) under --use-depth (default: 1.0)")
    parser.add_argument("--depth-surface-nms", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable rigid-body 3D observed-surface exclusion & superset NMS (default: on with --use-depth)")
    parser.add_argument("--depth-multi-hyp", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable experimental post-refinement Top-M + close-flip GPU ICP tournament (default: off)")
    parser.add_argument("--depth-multi-hyp-weight", type=float, default=None,
                        help="Weight on log(depth_score) in post-refinement multi-hypothesis ICP tournament (default: 2.5)")
    parser.add_argument("--obj-ids", type=int, nargs="+")
    parser.add_argument("--scene-ids", type=int, nargs="+", help="Filter scenes before frame sampling")
    parser.add_argument("--num-shards", type=int, default=1, help="Total round-robin frame shards")
    parser.add_argument("--shard-index", type=int, default=0, help="0-indexed shard to evaluate")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output directory (defaults to result/)")
    parser.add_argument("--save-boxes", action="store_true", help="Save raw 2D boxes JSON for shard merging")
    parser.add_argument("--skip-metrics", action="store_true", help="Skip per-shard AP computation (merge later)")
    parser.add_argument("--save-pre-nms", action="store_true", help="Save all poses before final 3D NMS")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--score-thresh", type=float, default=.1)
    parser.add_argument("--cross-object-nms-iou", type=float, default=0.5,
                        help="Cross-object NMS IoU threshold across query CADs (<=0 disables)")
    parser.add_argument("--max-poses-per-image", type=int, default=None,
                        help="Max pose estimates saved per image in BOP CSV (default: 100 single-view, 200 multi-view to match BOP24/25; 0 disables)")
    parser.add_argument("--min-visib", type=float, default=.1)
    parser.add_argument("--max-vertices", type=int, default=0, help="0 uses every evaluation vertex")
    parser.add_argument("--seed", type=int, default=42)
    for name, default in (("num-scales", 3), ("num-templates", 600), ("max-detections", 100),
                          ("num-refine-iters", 3), ("min-views", 3), ("top-k", None),
                          ("max-frames", None), ("balanced-frames", None)):
        parser.add_argument("--" + name, type=int, default=default)
    args = _apply_preset(parser, argv)
    if args.external_detections or args.perturbed_gt:
        args.sam3_frontend = False
    else:
        args.sam3_frontend = True
    if args.sam3_dice_score is True and args.sam3_polish_size == 0:
        parser.error("--sam3-dice-score needs --sam3-polish-size")
    if (
        args.sam3_polish_size is not None
        or args.sam3_dice_score is not None
        or args.sam3_same_class_nms is not None
    ) and not args.sam3_frontend:
        parser.error("SAM3 postprocessing needs --sam3-frontend")
    if args.save_pre_nms and (
        not args.sam3_frontend or (args.sam3_polish_size is not None and args.sam3_polish_size > 0)
    ):
        parser.error("Capture pre-NMS predictions on an unpolished SAM3 run for paired replay")
    if (
        args.depth_init is not None
        or args.depth_init_mode is not None
        or args.depth_scale_prior is not None
        or args.depth_bg_filter is not None
        or args.depth_normal_rot_weight is not None
        or args.depth_icp is not None
        or args.depth_icp_anneal is not None
        or args.depth_fast_prune is not None
        or args.depth_score_beta is not None
        or args.depth_icp_flips
        or args.depth_rescue_flips is not None
        or args.depth_guided_refine is not None
        or args.depth_logit_weight is not None
        or args.depth_snap_pnp is not None
        or args.depth_obs_recall_weight is not None
        or args.depth_det_gamma is not None
        or args.depth_logit_temp is not None
        or args.depth_logit_shift is not None
        or args.depth_surface_nms is not None
        or args.depth_multi_hyp is not None
        or args.depth_multi_hyp_weight is not None
    ) and not args.use_depth:
        parser.error("Depth sub-options require --use-depth")
    if args.depth_score_beta is not None and args.depth_score_beta < 0:
        parser.error("--depth-score-beta must be nonnegative")
    if args.depth_logit_weight is not None and args.depth_logit_weight < 0:
        parser.error("--depth-logit-weight must be nonnegative")
    if args.depth_obs_recall_weight is not None and not 0.0 <= args.depth_obs_recall_weight <= 1.0:
        parser.error("--depth-obs-recall-weight must be in [0, 1]")
    if args.depth_normal_rot_weight is not None and not 0.0 <= args.depth_normal_rot_weight <= 1.0:
        parser.error("--depth-normal-rot-weight must be in [0, 1]")
    if args.depth_det_gamma is not None and args.depth_det_gamma < 0:
        parser.error("--depth-det-gamma must be nonnegative")
    if args.depth_logit_temp is not None and args.depth_logit_temp <= 0:
        parser.error("--depth-logit-temp must be positive")
    if args.depth_multi_hyp_weight is not None and args.depth_multi_hyp_weight < 0:
        parser.error("--depth-multi-hyp-weight must be nonnegative")
    if args.sam3_max_cads_per_prop is not None and args.sam3_max_cads_per_prop < 1:
        parser.error("--sam3-max-cads-per-prop must be positive")
    if args.max_poses_per_image is not None and args.max_poses_per_image < 0:
        parser.error("--max-poses-per-image must be nonnegative")
    if (min(args.num_templates, args.num_refine_iters, args.num_scales, args.max_detections, args.num_shards) < 1
            or not 0 <= args.shard_index < args.num_shards
            or args.min_views < 2 or args.max_vertices < 0 or not 0 <= args.min_visib <= 1
            or any(v is not None and v < 1 for v in (args.top_k, args.max_frames, args.balanced_frames))):
        parser.error("Invalid view, frame, hypothesis, shard or evaluation settings")
    if not args.run_name or Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a file stem")
    report = evaluate(args)
    print(json.dumps({k: v for k, v in report.items() if k not in ("runtime_by_scene", "frames")}))


if __name__ == "__main__":
    main()
