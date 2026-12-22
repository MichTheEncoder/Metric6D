"""Unit tests for Phase 1 zero-training RGB-D utilities and eval pipeline hooks."""

from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from metric6d.detector import SAM3DINOv3Frontend
from metric6d.detector.templates import render_object_views
from metric6d.detector.sam3_frontend import (
    DINOv3SpatialCADMatcher,
    encode_normal_grid_batch,
    extract_obs_normal_grids,
)
from metric6d.eval import iter_bop_scenes
from metric6d.objgen import geodesic_angle_deg, sample_so3_templates, single_view_generate
from metric6d.pipeline import Metric6DPipeline
from metric6d.refiner import (
    RGBDPoseRefiner,
    Metric6D,
    compute_depth_normals,
    depth_init_translation,
    depth_scale_compatibility,
    estimate_mask_depth_stats,
    is_box_occluded_or_truncated,
    refine_object_multiview,
    seg_prob_to_full_mask,
)
from metric6d.renderer import BatchMeshRenderer, compute_crop_intrinsics, load_mesh_asset
from tools.eval_bop import _depth_mm, _resolve_depth_options


def _camera_K(w: int = 320, h: int = 240, f: float = 300.0) -> np.ndarray:
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def test_bop_dataset_loads_depth_path_and_scale(tmp_path):
    scene = tmp_path / "test" / "000001"
    (scene / "rgb").mkdir(parents=True)
    (scene / "depth").mkdir(parents=True)
    cv2.imwrite(str(scene / "rgb" / "000000.png"), np.full((32, 32, 3), 128, dtype=np.uint8))
    cv2.imwrite(str(scene / "depth" / "000000.png"), np.full((32, 32), 6500, dtype=np.uint16))
    cam_meta = {
        "0": {
            "cam_K": [300.0, 0.0, 16.0, 0.0, 300.0, 16.0, 0.0, 0.0, 1.0],
            "depth_scale": 0.1,
        }
    }
    (scene / "scene_camera.json").write_text(json.dumps(cam_meta))
    frames = list(iter_bop_scenes(tmp_path, "test"))
    assert len(frames) == 1
    view = frames[0]["views"][""]
    assert view["depth_path"] == scene / "depth" / "000000.png"
    assert view["depth_scale"] == pytest.approx(0.1)
    d_mm = _depth_mm(view)
    assert d_mm is not None and d_mm.shape == (32, 32)
    np.testing.assert_allclose(d_mm, 650.0, atol=1e-4)


def test_compute_depth_normals_matches_renderer_normal_convention():
    """Observed depth normals must share the exact camera-facing sign convention as BatchMeshRenderer."""
    h, w = 240, 320
    K = _camera_K(w, h, 300.0)
    box = trimesh.creation.box(extents=(120.0, 80.0, 60.0))
    box.unmerge_vertices()
    mesh = load_mesh_asset(box, "cpu", diameter=156.0)
    renderer = BatchMeshRenderer("cpu")
    R_gt = Rotation.from_euler("xyz", [22.0, -30.0, 15.0], degrees=True).as_matrix().astype(np.float32)
    t_gt = np.array([15.0, -10.0, 500.0], dtype=np.float32)

    buf = renderer.render_batch(
        mesh,
        torch.from_numpy(R_gt)[None],
        torch.from_numpy(t_gt)[None],
        torch.from_numpy(K)[None],
        (h, w),
    )
    depth_gt = buf["depth"][0, 0]
    mask_gt = buf["mask"][0, 0] > 0.5
    n_ren = buf["normal_cam"][0]  # (3, H, W)

    xyz_obs, n_obs, valid_d, valid_n = compute_depth_normals(depth_gt, torch.from_numpy(K))
    overlap = mask_gt & valid_d & valid_n
    assert int(overlap.sum()) > 500
    cos = (n_ren[:, overlap] * n_obs[:, overlap]).sum(dim=0)
    # Interior face pixels must have cosine similarity near +1.0 (not -1.0!)
    assert float(torch.median(cos).item()) > 0.98
    assert float(cos.mean().item()) > 0.90


def test_mask_depth_stats_scale_prior_and_init_translation():
    h, w = 240, 320
    K = _camera_K(w, h, 300.0)
    # Synthetic front plane at Z=600mm spanning 100x60mm in XY
    depth = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    # At Z=600, f=300: 1 px = 2 mm -> 50px x 30px = 100mm x 60mm (diag ~ 116mm)
    mask[105:135, 135:185] = True
    depth[mask] = 600.0
    # Inject a few outlier bleed pixels on background table at Z=1200mm
    mask[105:107, 135:140] = True
    depth[105:107, 135:140] = 1200.0

    c3, span = estimate_mask_depth_stats(depth, K, mask, [135.0, 105.0, 185.0, 135.0])
    assert c3 is not None and span is not None
    assert abs(float(c3[2]) - 600.0) < 2.0
    assert 80.0 < span < 125.0

    # True-size CAD (diameter 120mm) is fully compatible; tiny 50mm CAD is cleanly downweighted without dropping
    assert depth_scale_compatibility(span, 120.0) == pytest.approx(1.0)
    assert 0.59 <= depth_scale_compatibility(span, 50.0) < 0.80
    # Heavily occluded large CAD gets only a mild gentle penalty
    assert 0.85 <= depth_scale_compatibility(30.0, 150.0) <= 1.0

    t_init = depth_init_translation(c3, cad_diameter_mm=120.0, cad_extents_mm=(100.0, 60.0, 40.0))
    assert float(t_init[2]) > float(c3[2]) + 15.0

    # single_view_generate must use valid init_ts and fall back on zero/invalid init_ts
    tpls = sample_so3_templates(16)
    boxes = np.array([[135.0, 105.0, 185.0, 135.0], [135.0, 105.0, 185.0, 135.0]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    dists = np.ones((2, 16), dtype=np.float32)
    init_ts = np.stack([t_init, np.zeros(3, dtype=np.float32)], axis=0)
    insts = single_view_generate(boxes, scores, dists, tpls, K, cad_diameter=120.0, k=3, init_ts=init_ts)
    np.testing.assert_allclose(insts[0]["t"], t_init, atol=1e-4)
    assert float(insts[1]["t"][2]) > 200.0  # fell back to 2D-box heuristic

    # Metric6DPipeline._external preserves init_ts
    det = Metric6DPipeline._external(
        dict(bboxes_xyxy=boxes, scores=scores, rot_dists=dists, init_ts=init_ts), count=16
    )
    np.testing.assert_allclose(det["init_ts"], init_ts)


def test_rgbd_icp_converges_and_occlusion_aware_scoring():
    """GPU/CPU projective point-to-plane ICP must fix Z + rotation error and rank GT >> bad pose."""
    h, w = 240, 320
    K = _camera_K(w, h, 300.0)
    box = trimesh.creation.box(extents=(110.0, 75.0, 50.0))
    box.unmerge_vertices()
    mesh = load_mesh_asset(box, "cpu", diameter=142.0)
    renderer = BatchMeshRenderer("cpu")
    R_gt = Rotation.from_euler("xyz", [28.0, -35.0, 18.0], degrees=True).as_matrix().astype(np.float32)
    t_gt = np.array([10.0, -5.0, 520.0], dtype=np.float32)

    buf = renderer.render_batch(
        mesh,
        torch.from_numpy(R_gt)[None],
        torch.from_numpy(t_gt)[None],
        torch.from_numpy(K)[None],
        (h, w),
    )
    # Place background table behind the object at Z=750mm
    depth_obs = np.full((h, w), 750.0, dtype=np.float32)
    mask_gt = (buf["mask"][0, 0] > 0.5).numpy()
    depth_obs[mask_gt] = buf["depth"][0, 0].numpy()[mask_gt]

    rgbd = RGBDPoseRefiner(renderer, K, depth_obs, crop_size=128, device="cpu")
    sc_gt = rgbd.score_pose(mesh, torch.from_numpy(R_gt), torch.from_numpy(t_gt))
    assert sc_gt["depth_score"] > 0.85

    # Perturb by 30mm in Z + 5mm in XY + 6 deg rotation
    dR = Rotation.from_euler("xyz", [4.0, -3.5, 3.0], degrees=True).as_matrix().astype(np.float32)
    R_bad = dR @ R_gt
    t_bad = t_gt + np.array([5.0, -4.0, 30.0], dtype=np.float32)
    sc_bad = rgbd.score_pose(mesh, torch.from_numpy(R_bad), torch.from_numpy(t_bad))
    assert sc_gt["depth_score"] > sc_bad["depth_score"] + 0.35

    res = rgbd.refine_pose(
        mesh, R_bad, t_bad, outer_iters=3, inner_iters=8, run_icp=True, rgb_ray_weight=0.0
    )
    t_err = float(np.linalg.norm(res["t"] - t_gt))
    r_err = float(geodesic_angle_deg(res["R"], R_gt))
    assert res["accepted"] is True
    assert t_err < 3.0, f"ICP translation error too high: {t_err:.2f} mm"
    assert r_err < 1.5, f"ICP rotation error too high: {r_err:.2f} deg"
    assert res["depth_score"] > 0.85

    # RGB-ray-anchored ICP must fix 35mm Z error while resisting a (+2, +4) px (4.47 px) sensor shift
    depth_shifted = np.roll(np.roll(depth_obs, 4, axis=0), 2, axis=1)
    rgbd_shift = RGBDPoseRefiner(renderer, K, depth_shifted, crop_size=128, device="cpu")
    t_zerr = t_gt * (555.0 / float(t_gt[2]))  # exact RGB 2D ray, +35mm Z error
    res_free = rgbd_shift.refine_pose(
        mesh, R_gt, t_zerr, outer_iters=3, inner_iters=6, run_icp=True, rgb_ray_weight=0.0, max_uv_drift_px=10.0
    )
    res_anc = rgbd_shift.refine_pose(mesh, R_gt, t_zerr, outer_iters=3, inner_iters=6, run_icp=True)
    uv_free = rgbd_shift._mean_uv_drift(
        mesh, torch.from_numpy(R_gt), torch.from_numpy(t_gt),
        torch.from_numpy(res_free["R"].astype(np.float32)), torch.from_numpy(res_free["t"].astype(np.float32)),
    )
    uv_anc = rgbd_shift._mean_uv_drift(
        mesh, torch.from_numpy(R_gt), torch.from_numpy(t_gt),
        torch.from_numpy(res_anc["R"].astype(np.float32)), torch.from_numpy(res_anc["t"].astype(np.float32)),
    )
    assert abs(float(res_anc["t"][2]) - float(t_gt[2])) < 3.0
    assert uv_anc < 3.2 and uv_anc < uv_free - 1.0, f"RGB-ray anchor drift {uv_anc:.2f} vs free {uv_free:.2f}"

    # Occlusion-aware check: put a foreground occluder at Z=350mm covering left 40% of the object
    depth_occ = depth_obs.copy()
    depth_occ[:, :160] = 350.0
    rgbd_occ = RGBDPoseRefiner(renderer, K, depth_occ, crop_size=128, device="cpu")
    sc_occ_gt = rgbd_occ.score_pose(mesh, torch.from_numpy(R_gt), torch.from_numpy(t_gt))
    # True occluded pose must still score very high (>0.75) because foreground occluder is not penalized!
    assert sc_occ_gt["depth_score"] > 0.75
    # Floating pose in front of the background (free-space violation: D_obs > D_ren + tau) must score low
    t_float = t_gt + np.array([0.0, 0.0, -80.0], dtype=np.float32)
    sc_float = rgbd_occ.score_pose(mesh, torch.from_numpy(R_gt), torch.from_numpy(t_float))
    assert sc_occ_gt["depth_score"] > sc_float["depth_score"] + 0.45


def test_rgbd_check_flips_recovers_180_step_asymmetry():
    """Asymmetric stepped geometry must let check_flips=True recover a 180-deg flip."""
    h, w = 240, 320
    K = _camera_K(w, h, 300.0)
    base = trimesh.creation.box(extents=(120.0, 80.0, 20.0))
    tower = trimesh.creation.box(extents=(40.0, 40.0, 55.0))
    tower.apply_translation([35.0, 0.0, -35.0])
    stepped = trimesh.util.concatenate([base, tower])
    stepped.apply_translation(-0.5 * (stepped.bounds[0] + stepped.bounds[1]))
    stepped.unmerge_vertices()
    mesh = load_mesh_asset(stepped, "cpu", diameter=150.0)
    renderer = BatchMeshRenderer("cpu")
    R_gt = Rotation.from_euler("xyz", [12.0, -15.0, 5.0], degrees=True).as_matrix().astype(np.float32)
    t_gt = np.array([0.0, 0.0, 500.0], dtype=np.float32)

    buf = renderer.render_batch(
        mesh, torch.from_numpy(R_gt)[None], torch.from_numpy(t_gt)[None], torch.from_numpy(K)[None], (h, w)
    )
    depth_obs = np.full((h, w), 800.0, dtype=np.float32)
    m = (buf["mask"][0, 0] > 0.5).numpy()
    depth_obs[m] = buf["depth"][0, 0].numpy()[m]

    rgbd = RGBDPoseRefiner(renderer, K, depth_obs, crop_size=128, device="cpu")
    R_flipped = R_gt @ np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
    res = rgbd.refine_pose(mesh, R_flipped, t_gt, outer_iters=3, inner_iters=6, run_icp=True, check_flips=True)
    assert float(geodesic_angle_deg(res["R"], R_gt)) < 5.0
    assert res["depth_score"] > 0.85


def test_seg_prob_to_full_mask_and_depth_cli_defaults():
    prob = torch.zeros((64, 64), dtype=torch.float32)
    prob[16:48, 16:48] = 0.9
    full = seg_prob_to_full_mask(prob, [100.0, 50.0, 228.0, 178.0], h=240, w=320, thresh=0.5)
    assert full.shape == (240, 320) and full.dtype == torch.bool
    assert bool(full[114, 164].item()) is True
    assert bool(full[10, 10].item()) is False

    # Pure RGB default: every depth option is strictly OFF
    off = _resolve_depth_options(SimpleNamespace(use_depth=False), multi=False)
    assert off == dict(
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
    # Single-view --use-depth: unified Phase 4 defaults
    sv = _resolve_depth_options(SimpleNamespace(use_depth=True), multi=False)
    assert sv["use_depth"] and sv["depth_init"] and sv["depth_init_mode"] == "guarded"
    assert sv["depth_bg_filter"] is True and (not sv["depth_scale_prior"]) and sv["depth_icp"]
    assert sv["depth_normal_rot_weight"] == pytest.approx(0.35)
    assert sv["depth_icp_anneal"] is False and sv["depth_fast_prune"] is True
    assert sv["depth_rescue_flips"] is False
    assert sv["depth_score_beta"] == pytest.approx(1.5)
    assert sv["depth_obs_recall_weight"] == pytest.approx(0.50)
    assert sv["depth_det_gamma"] == pytest.approx(0.50)
    assert sv["depth_logit_temp"] == pytest.approx(1.5)
    assert sv["depth_logit_shift"] == pytest.approx(1.0)
    assert sv["depth_surface_nms"] is True
    assert sv["depth_guided_refine"] is False and sv["depth_logit_weight"] == 0.0 and sv["depth_snap_pnp"] is False
    assert sv["depth_multi_hyp"] is False and sv["depth_multi_hyp_weight"] == 0.0
    # Opting into / out of Phase 4 sub-options cleanly
    sv_no4 = _resolve_depth_options(
        SimpleNamespace(
            use_depth=True,
            depth_normal_rot_weight=0.0,
            depth_icp_anneal=True,
            depth_fast_prune=False,
        ),
        multi=False,
    )
    assert sv_no4["depth_normal_rot_weight"] == 0.0
    assert sv_no4["depth_icp_anneal"] is True and sv_no4["depth_fast_prune"] is False
    # Experimental inside-refiner guidance & multi-hyp opt in cleanly
    p2 = _resolve_depth_options(
        SimpleNamespace(use_depth=True, depth_guided_refine=True, depth_multi_hyp=True), multi=False
    )
    assert p2["depth_guided_refine"] is True and p2["depth_logit_weight"] == pytest.approx(2.5) and p2["depth_snap_pnp"] is True
    assert p2["depth_multi_hyp"] is True and p2["depth_multi_hyp_weight"] == pytest.approx(2.5)
    # Explicit --depth-init / --depth-init-mode / --depth-scale-prior opt in cleanly
    sv_opt = _resolve_depth_options(
        SimpleNamespace(use_depth=True, depth_init=True, depth_scale_prior=True), multi=False
    )
    assert sv_opt["depth_init"] is True and sv_opt["depth_init_mode"] == "always" and sv_opt["depth_scale_prior"] is True
    sv_off = _resolve_depth_options(
        SimpleNamespace(use_depth=True, depth_init=False, depth_bg_filter=False), multi=False
    )
    assert sv_off["depth_init"] is False and sv_off["depth_init_mode"] == "off" and sv_off["depth_bg_filter"] is False
    # Multi-view --use-depth
    mv = _resolve_depth_options(SimpleNamespace(use_depth=True), multi=True)
    assert mv["use_depth"] and (not mv["depth_init"]) and mv["depth_init_mode"] == "off" and (not mv["depth_scale_prior"]) and mv["depth_icp"]
    assert mv["depth_bg_filter"] is True and mv["depth_surface_nms"] is True and mv["depth_icp_anneal"] is False and mv["depth_fast_prune"] is False


def test_batched_depth_scoring_and_snap_and_guided_refine():
    """Phase 2 score_rendered_batch must match score_pose; snap_z_batch and depth-guided pruning must pick true 3D pose."""
    h, w = 240, 320
    K = _camera_K(w, h, 300.0)
    base = trimesh.creation.box(extents=(120.0, 80.0, 20.0))
    tower = trimesh.creation.box(extents=(40.0, 40.0, 55.0))
    tower.apply_translation([35.0, 0.0, -35.0])
    stepped = trimesh.util.concatenate([base, tower])
    stepped.apply_translation(-0.5 * (stepped.bounds[0] + stepped.bounds[1]))
    stepped.unmerge_vertices()
    mesh = load_mesh_asset(stepped, "cpu", diameter=150.0)
    renderer = BatchMeshRenderer("cpu")
    R_gt = Rotation.from_euler("xyz", [12.0, -15.0, 5.0], degrees=True).as_matrix().astype(np.float32)
    t_gt = np.array([0.0, 0.0, 500.0], dtype=np.float32)

    buf_gt = renderer.render_batch(
        mesh, torch.from_numpy(R_gt)[None], torch.from_numpy(t_gt)[None], torch.from_numpy(K)[None], (h, w)
    )
    depth_obs = np.full((h, w), 850.0, dtype=np.float32)
    m = (buf_gt["mask"][0, 0] > 0.5).numpy()
    depth_obs[m] = buf_gt["depth"][0, 0].numpy()[m]

    rgbd = RGBDPoseRefiner(renderer, K, depth_obs, crop_size=128, device="cpu")
    R_flip = R_gt @ np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
    t_far = t_gt * (680.0 / 500.0)  # +180mm Z error along exact ray
    t_near = t_gt * (410.0 / 500.0)  # -90mm Z error along exact ray

    # 1) score_rendered_batch must match score_pose numerically
    K_crop, crop = rgbd._project_crop(mesh, torch.from_numpy(R_gt), torch.from_numpy(t_gt), pad_scale=1.25)
    R_b = torch.stack([torch.from_numpy(R_gt), torch.from_numpy(R_flip), torch.from_numpy(R_gt)])
    t_b = torch.stack([torch.from_numpy(t_gt), torch.from_numpy(t_gt), torch.from_numpy(t_far)])
    buf_b = renderer.render_batch(mesh, R_b, t_b, K_crop[None].expand(3, 3, 3), 128)
    b_scores = rgbd.score_rendered_batch(buf_b["depth"], buf_b["normal_cam"], buf_b["mask"], crop, mesh.diameter)
    sc_single = rgbd.score_pose(mesh, torch.from_numpy(R_gt), torch.from_numpy(t_gt))["depth_score"]
    assert abs(float(b_scores[0].item()) - sc_single) < 1e-4
    assert float(b_scores[0].item()) > float(b_scores[1].item()) + 0.02
    assert float(b_scores[0].item()) > float(b_scores[2].item()) + 0.60

    # 2) snap_z_batch recovers both +180mm and -90mm Z errors in one batched call
    t_errs = torch.stack([torch.from_numpy(t_far), torch.from_numpy(t_near)])
    R_errs = torch.stack([torch.from_numpy(R_gt), torch.from_numpy(R_gt)])
    snapped = rgbd.snap_z_batch(mesh, R_errs, t_errs, crop=crop, K_crop=K_crop, crop_size=128, snap_size=96)
    assert abs(float(snapped[0, 2].item()) - 500.0) < 8.0
    assert abs(float(snapped[1, 2].item()) - 500.0) < 8.0

    # 3) Depth-guided refine_object_multiview: when RGB logits are tied, depth_refiner picks R_gt over R_flip
    class _TiedRGBRefiner:
        use_render_geom = False

        def encode_image(self, img):
            return torch.zeros((img.shape[0], 4, 4, 4), device=img.device)

        def score_renders(self, cache, render_rgb, **kw):
            return torch.zeros((render_rgb.shape[0],), device=render_rgb.device)

        def forward_pair(self, cache, render_rgb, **kw):
            b, _, hc, wc = render_rgb.shape
            return dict(
                score_logit=torch.zeros((b,), device=render_rgb.device),
                seg_logits=torch.full((b, 1, hc, wc), -5.0, device=render_rgb.device),
                feat_real=torch.zeros((b, 4, hc, wc), device=render_rgb.device),
                feat_render=torch.zeros((b, 4, hc, wc), device=render_rgb.device),
            )

    img = np.full((h, w, 3), 120, dtype=np.uint8)
    for bv in (False, True):
        # Put R_flip FIRST and R_gt SECOND so pure-RGB tied tie-breaker would pick R_flip!
        res = refine_object_multiview(
            _TiedRGBRefiner(), renderer, mesh, [img], [K], [np.eye(4, dtype=np.float32)],
            [(R_flip, t_gt), (R_gt, t_gt)],
            num_iters=1, prune_ratio=0.5, crop_size=64,
            post_pnp_rescore=True, check_180_flips=True, batch_views=bv,
            depth_refiner=rgbd, depth_logit_weight=4.0, depth_snap_pnp=True,
        )
        assert float(geodesic_angle_deg(res.best_R, R_gt)) < 1e-3

        # Start ONLY from R_flip -> depth-guided check_180_flips must recover R_gt!
        res_f = refine_object_multiview(
            _TiedRGBRefiner(), renderer, mesh, [img], [K], [np.eye(4, dtype=np.float32)],
            [(R_flip, t_gt)],
            num_iters=1, prune_ratio=0.0, crop_size=64,
            post_pnp_rescore=True, check_180_flips=True, batch_views=bv,
            depth_refiner=rgbd, depth_logit_weight=8.0, depth_snap_pnp=True,
        )
        assert float(geodesic_angle_deg(res_f.best_R, R_gt)) < 1e-3


def test_bidirectional_obs_recall_and_3d_surface_superset_nms():
    """Bidirectional SAM3-mask obs_recall must penalize half-size CADs; nms_3d_surface must suppress sub-part FPs without suppressing distinct occluded objects."""
    h, w = 240, 320
    K = _camera_K(w, h, 300.0)
    renderer = BatchMeshRenderer("cpu")

    # Large 180mm bar vs half-size 90mm sub-part sitting on the left/right ends of the bar
    bar = trimesh.creation.box(extents=(180.0, 50.0, 40.0))
    bar.unmerge_vertices()
    half = trimesh.creation.box(extents=(90.0, 50.0, 40.0))
    half.unmerge_vertices()
    m_bar = load_mesh_asset(bar, "cpu", diameter=191.0)
    m_half = load_mesh_asset(half, "cpu", diameter=110.0)

    R_gt = np.eye(3, dtype=np.float32)
    t_bar = np.array([0.0, 0.0, 550.0], dtype=np.float32)
    t_left = np.array([-45.0, 0.0, 550.0], dtype=np.float32)
    t_right = np.array([45.0, 0.0, 550.0], dtype=np.float32)

    buf_bar = renderer.render_batch(
        m_bar, torch.from_numpy(R_gt)[None], torch.from_numpy(t_bar)[None], torch.from_numpy(K)[None], (h, w)
    )
    depth_obs = np.full((h, w), 850.0, dtype=np.float32)
    bar_mask = (buf_bar["mask"][0, 0] > 0.5).numpy()
    depth_obs[bar_mask] = buf_bar["depth"][0, 0].numpy()[bar_mask]

    rgbd = RGBDPoseRefiner(renderer, K, depth_obs, crop_size=128, device="cpu")
    pm_info = rgbd.prepare_prop_mask(bar_mask)
    assert pm_info is not None

    # 1) Bidirectional obs_recall distinguishes true full bar from half-size sub-part even though both have high vis_inlier
    sc_bar = rgbd.score_pose(
        m_bar, torch.from_numpy(R_gt), torch.from_numpy(t_bar), prop_mask_info=pm_info, obs_recall_weight=0.50
    )
    sc_half = rgbd.score_pose(
        m_half, torch.from_numpy(R_gt), torch.from_numpy(t_left), prop_mask_info=pm_info, obs_recall_weight=0.50
    )
    assert sc_bar["vis_inlier"] > 0.90 and sc_half["vis_inlier"] > 0.90
    assert sc_bar["obs_recall"] > 0.85 and sc_half["obs_recall"] < 0.60
    assert sc_bar["depth_score"] > sc_half["depth_score"] + 0.15

    # 2) Occlusion invariance: place foreground occluder at Z=380mm over left 40% of bar and restrict SAM3 mask to visible part
    depth_occ = depth_obs.copy()
    occ_region = np.zeros((h, w), dtype=bool)
    occ_region[80:160, 80:155] = True
    depth_occ[occ_region] = 380.0
    vis_bar_mask = bar_mask & (~occ_region)
    rgbd_occ = RGBDPoseRefiner(renderer, K, depth_occ, crop_size=128, device="cpu")
    pm_occ = rgbd_occ.prepare_prop_mask(vis_bar_mask)
    sc_bar_occ = rgbd_occ.score_pose(
        m_bar, torch.from_numpy(R_gt), torch.from_numpy(t_bar), prop_mask_info=pm_occ, obs_recall_weight=0.50
    )
    assert sc_bar_occ["obs_recall"] > 0.85

    # 3) nms_3d_surface: sub-parts at +/-45mm escape spherical NMS (0.25 * 110 = 27.5mm) and even have higher raw score,
    #    yet rigid-body 3D observed-surface superset dominance suppresses both sub-parts and keeps the true 180mm bar!
    meshes = {1: m_bar, 2: m_half}
    models = {1: dict(diameter=191.0), 2: dict(diameter=110.0)}
    preds = [
        dict(obj_id=2, R=R_gt, t=t_left, score=0.52),
        dict(obj_id=2, R=R_gt, t=t_right, score=0.50),
        dict(obj_id=1, R=R_gt, t=t_bar, score=0.45),
    ]
    kept = rgbd.nms_3d_surface(preds, meshes, models, ratio=0.25, same_class="diameter")
    assert [p["obj_id"] for p in kept] == [1]

    # 4) Two distinct solid objects at different depths (front occluder at Z=420mm in front of bar at Z=550mm):
    #    both explain disjoint observed 3D pixels, so nms_3d_surface must keep BOTH!
    t_front = np.array([-30.0, 0.0, 420.0], dtype=np.float32)
    buf_front = renderer.render_batch(
        m_half, torch.from_numpy(R_gt)[None], torch.from_numpy(t_front)[None], torch.from_numpy(K)[None], (h, w)
    )
    depth_two = depth_obs.copy()
    fm = (buf_front["mask"][0, 0] > 0.5).numpy()
    depth_two[fm] = buf_front["depth"][0, 0].numpy()[fm]
    rgbd_two = RGBDPoseRefiner(renderer, K, depth_two, crop_size=128, device="cpu")
    kept_two = rgbd_two.nms_3d_surface(
        [dict(obj_id=2, R=R_gt, t=t_front, score=0.70), dict(obj_id=1, R=R_gt, t=t_bar, score=0.60)],
        meshes, models, ratio=0.25, same_class="diameter",
    )
    assert sorted(p["obj_id"] for p in kept_two) == [1, 2]


def test_phase3_occlusion_gate_bounded_guarded_init_and_oversized_bg_filter():
    """Phase 3 occlusion-gated bounded guarded depth init & oversized 3D BG filter."""
    h, w = 240, 320
    K = _camera_K(w, h, 300.0)

    # 1) is_box_occluded_or_truncated: unoccluded on tray -> False; closer occluder on rim -> True; border -> True
    depth_tray = np.full((h, w), 780.0, dtype=np.float32)
    mask_obj = np.zeros((h, w), dtype=bool)
    mask_obj[100:140, 140:180] = True
    depth_tray[mask_obj] = 740.0
    assert is_box_occluded_or_truncated(depth_tray, mask_obj, [140.0, 100.0, 180.0, 140.0], 740.0) is False

    depth_occ = depth_tray.copy()
    depth_occ[100:140, 130:140] = 725.0  # thin 15mm foreground occluder along left rim (>10mm margin)
    assert is_box_occluded_or_truncated(depth_occ, mask_obj, [140.0, 100.0, 180.0, 140.0], 740.0) is True

    mask_edge = np.zeros((h, w), dtype=bool)
    mask_edge[100:140, 0:40] = True
    assert is_box_occluded_or_truncated(depth_tray, mask_edge, [0.0, 100.0, 40.0, 140.0], 740.0) is True

    # 2) Bounded ray-preserving guarded depth init in single_view_generate:
    #    For d=100mm, f=300: box diag = 50px -> z_box = 600mm; box diag = 30px -> z_box = 1000mm; box diag = 10px -> z_box = 3000mm
    tpls = sample_so3_templates(16)
    boxes = np.array(
        [
            [140.0, 100.0, 140.0 + 35.355, 100.0 + 35.355],  # diag=50 -> z_box=600 (ratio=1.00: keep t_box)
            [140.0, 100.0, 140.0 + 21.213, 100.0 + 21.213],  # diag=30 -> z_box=1000 (ratio=1.67 in (1.45, 2.50]: snap Z along ray!)
            [140.0, 100.0, 140.0 + 7.071, 100.0 + 7.071],    # diag=10 -> z_box=3000 (ratio=5.00 > 2.50: giant wrong CAD, do NOT snap!)
            [80.0, 60.0, 80.0 + 106.066, 60.0 + 106.066],    # diag=150 -> z_box=200 (ratio=0.33 in [0.28, 0.55): merged box, snap Z!)
            [10.0, 10.0, 10.0 + 176.777, 10.0 + 176.777],    # diag=250 -> z_box=120 (ratio=0.20 < 0.28: giant clutter box, do NOT snap!)
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float32)
    dists = np.ones((5, 16), dtype=np.float32)
    init_ts = np.array(
        [
            [20.0, 10.0, 600.0],
            [20.0, 10.0, 600.0],
            [20.0, 10.0, 600.0],
            [20.0, 10.0, 600.0],
            [20.0, 10.0, 600.0],
        ],
        dtype=np.float32,
    )
    insts = single_view_generate(
        boxes, scores, dists, tpls, K, cad_diameter=100.0, k=3,
        init_ts=init_ts, init_t_guard_range=(0.55, 1.45),
    )
    # Normal box stays at z_box ~ 600
    assert abs(float(insts[0]["t"][2]) - 600.0) < 2.0
    # Occluded box (ratio=1.67) snaps Z to 600 while preserving its 2D box center ray!
    assert abs(float(insts[1]["t"][2]) - 600.0) < 2.0
    uv1 = K @ insts[1]["t"]
    uv1 = uv1[:2] / uv1[2]
    np.testing.assert_allclose(uv1, (boxes[1, :2] + boxes[1, 2:]) / 2.0, atol=1e-3)
    # Impossible giant wrong CAD (ratio=5.00 > 2.50) stays at z_box ~ 3000 (NOT snapped!)
    assert float(insts[2]["t"][2]) > 2500.0
    # Mildly merged box (ratio=0.33 in [0.28, 0.55)) snaps Z to 600
    assert abs(float(insts[3]["t"][2]) - 600.0) < 2.0
    # Giant clutter box (ratio=0.20 < 0.28) stays at z_box ~ 120 (NOT snapped!)
    assert float(insts[4]["t"][2]) < 150.0

    # Tiny CAD (d < 40mm) is never snapped by guarded init
    insts_tiny = single_view_generate(
        boxes[1:2], scores[1:2], dists[1:2], tpls, K, cad_diameter=25.0, k=3,
        init_ts=np.array([[0.0, 0.0, 150.0]], dtype=np.float32), init_t_guard_range=(0.55, 1.45),
    )
    assert abs(float(insts_tiny[0]["t"][2]) - 250.0) < 2.0

    # 3) _filter_oversized_depth_props drops giant background walls (>1.8x max CAD diameter) and caches _depth_stats
    mask_bg = np.zeros((h, w), dtype=bool)
    mask_bg[20:220, 20:300] = True
    depth_bg = np.full((h, w), 740.0, dtype=np.float32)
    props = [
        dict(xyxy=[140.0, 100.0, 180.0, 140.0], score=0.8, mask=mask_obj),   # ~100mm span -> keep
        dict(xyxy=[20.0, 20.0, 300.0, 220.0], score=0.9, mask=mask_bg),      # ~700mm span -> drop
    ]
    kept = SAM3DINOv3Frontend._filter_oversized_depth_props(
        props, depth_bg, K, models={1: dict(diameter=150.0)}
    )
    assert len(kept) == 1 and kept[0]["score"] == pytest.approx(0.8)
    assert "_depth_stats" in kept[0]


def test_phase4_normal_grid_orientation_separation_and_centroid_ray_anneal():
    """Phase 4 7x7 camera-space normal templates separate 3D orientations and centroid-ray anneal ICP converges."""
    h, w = 240, 320
    K = _camera_K(w, h, 300.0)
    base = trimesh.creation.box(extents=(120.0, 80.0, 24.0))
    tower = trimesh.creation.box(extents=(40.0, 40.0, 56.0))
    tower.apply_translation([35.0, 0.0, -35.0])
    stepped = trimesh.util.concatenate([base, tower])
    stepped.apply_translation(-0.5 * (stepped.bounds[0] + stepped.bounds[1]))
    stepped.unmerge_vertices()
    mesh = load_mesh_asset(stepped, "cpu", diameter=150.0)
    renderer = BatchMeshRenderer("cpu")

    R_gt = Rotation.from_euler("xyz", [18.0, -22.0, 12.0], degrees=True).as_matrix().astype(np.float32)
    R_180 = (R_gt @ np.diag([-1.0, 1.0, -1.0])).astype(np.float32)
    R_90 = (R_gt @ Rotation.from_euler("z", 90.0, degrees=True).as_matrix()).astype(np.float32)
    rots = torch.from_numpy(np.stack([R_gt, R_180, R_90], axis=0))
    _, normals_tpl, masks_tpl = render_object_views(renderer, mesh, rots, view_size=128, return_normals=True)
    n_bank = encode_normal_grid_batch(normals_tpl, masks_tpl, spatial_grid=7)
    assert n_bank.shape == (3, 3 * 7 * 7)

    t_gt = np.array([0.0, 0.0, 480.0], dtype=np.float32)
    buf = renderer.render_batch(
        mesh, torch.from_numpy(R_gt)[None], torch.from_numpy(t_gt)[None], torch.from_numpy(K)[None], (h, w)
    )
    m = (buf["mask"][0, 0] > 0.5).numpy()
    depth_obs = np.full((h, w), 850.0, dtype=np.float32)
    depth_obs[m] = buf["depth"][0, 0].numpy()[m]
    ys, xs = np.nonzero(m)
    props = [dict(xyxy=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], mask=m, score=0.9)]
    q_n = extract_obs_normal_grids(depth_obs, K, props, torch.device("cpu"), spatial_grid=7)
    sims = (q_n @ n_bank.T)[0].tolist()
    assert sims[0] > 0.95 and sims[0] > sims[1] + 0.10 and sims[0] > sims[2] + 0.10

    # Centroid-ray annealed ICP must converge tighter in 3D rotation than fixed per-point ray anchoring
    rgbd = RGBDPoseRefiner(renderer, K, depth_obs, crop_size=128, device="cpu")
    R_pert = (Rotation.from_euler("xyz", [7.0, -6.0, 5.0], degrees=True).as_matrix() @ R_gt).astype(np.float32)
    t_pert = t_gt + np.array([2.0, -2.0, 28.0], dtype=np.float32)
    res_fixed = rgbd.refine_pose(
        mesh, R_pert, t_pert, outer_iters=4, inner_iters=6, run_icp=True, centroid_ray_anneal=False
    )
    res = rgbd.refine_pose(
        mesh, R_pert, t_pert, outer_iters=4, inner_iters=6, run_icp=True, centroid_ray_anneal=True
    )
    err_anneal = float(geodesic_angle_deg(res["R"], R_gt))
    err_fixed = float(geodesic_angle_deg(res_fixed["R"], R_gt))
    assert err_anneal < 4.0 and err_anneal <= err_fixed + 0.1
    assert float(np.linalg.norm(res["t"] - t_gt)) < 6.0


def test_phase4_fast_prune_span_tie_gate_and_occlusion_normal_gate():
    """depth_fast_prune gates secondary CADs & oversized clutter while occlusion gates 7x7 normal fusion."""
    matcher = DINOv3SpatialCADMatcher.__new__(DINOv3SpatialCADMatcher)
    matcher.device = torch.device("cpu")
    matcher.num_templates = 4
    matcher.spatial_grid = 2
    matcher.cls_spatial_weight = 0.0
    matcher.rot_spatial_weight = 0.0
    matcher.rot_temp = 0.05

    # 2 objects x 4 templates: object 0 (d=100) and object 1 (d=100)
    g_bank = torch.zeros((2, 4, 4), dtype=torch.float32)
    g_bank[0, :, 0] = 1.0
    g_bank[1, :, 1] = 1.0
    s_bank = torch.zeros((2, 4, 4), dtype=torch.float32)
    # Normal bank: template 2 strongly matches normal query for object 0
    n_bank = torch.zeros((2, 4, 3), dtype=torch.float32)
    n_bank[:, 0, 0] = 1.0
    n_bank[:, 2, 2] = 1.0
    bank = dict(obj_ids=[1, 2], global_feats=g_bank, spatial_feats=s_bank, normal_feats=n_bank)

    # Proposal 0: strong unoccluded match to obj 1 (sim=0.60, span/d=1.0) -> k_cap=0, normal fusion ACTIVE (tpl 2 wins)
    # Proposal 1: weak tie clutter (sim=0.25 on obj 1, 0.24 on obj 2, span/d=1.0) -> rk>=1 suppressed, k_cap=6
    # Proposal 2: low-sim oversized clutter (sim=0.36, span/d=2.5 > 2.10) -> pruned!
    # Proposal 3: strong match occluded (sim=0.60, span/d=2.5 > 2.10 protected by sim>=0.48)
    q_g = torch.tensor(
        [
            [0.60, 0.10, 0.0, 0.0],
            [0.25, 0.24, 0.0, 0.0],
            [0.36, 0.00, 0.0, 0.0],
            [0.60, 0.10, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    q_s = torch.zeros_like(q_g)
    matcher.encode_batch = lambda crops, masks: (q_g, q_s)
    q_n = torch.tensor([[0.0, 0.0, 1.0]] * 4, dtype=torch.float32)
    crops = torch.zeros((4, 3, 8, 8))
    masks = torch.ones((4, 1, 8, 8))
    xyxy = [[0.0, 0.0, 20.0, 20.0], [40.0, 0.0, 60.0, 20.0], [80.0, 0.0, 100.0, 20.0], [120.0, 0.0, 140.0, 20.0]]
    scores = [0.9, 0.8, 0.8, 0.9]
    models = {1: dict(diameter=100.0), 2: dict(diameter=100.0)}

    dets = matcher.match_crops(
        crops, masks, scores, xyxy, bank,
        top2_tie_ratio=0.88, max_cads_per_prop=3,
        prop_occluded=[False, False, False, True],
        prop_spans=[100.0, 100.0, 250.0, 250.0],
        prop_normal_feats=q_n, normal_rot_weight=0.35,
        depth_fast_prune=True, obj_meta=models,
    )
    # Obj 2 suppressed because Proposal 1 has raw_best=0.28 < 0.32
    assert 2 not in dets
    # Obj 1 retains Proposals 0, 3 (score 0.60*0.9^0.25) and 1 (score 0.28*0.8^0.25) in descending NMS rank order
    # (Proposal 2 is pruned for span/d=2.5 with sim=0.36 < 0.48)
    assert len(dets[1]["scores"]) == 3
    assert dets[1]["k_caps"].tolist() == [0, 0, 6]
    # Proposal 0 (index 0): valid normal vector shifts argmax to template 2!
    assert int(np.argmax(dets[1]["rot_dists"][0])) == 2
    # Zero normal vector (missing depth) cleanly falls back to pure RGB DINOv3 distribution
    q_n_zero = q_n.clone()
    q_n_zero[3] = 0.0
    dets_fb = matcher.match_crops(
        crops, masks, scores, xyxy, bank,
        top2_tie_ratio=0.88, max_cads_per_prop=3,
        prop_occluded=[False, False, False, True],
        prop_spans=[100.0, 100.0, 250.0, 250.0],
        prop_normal_feats=q_n_zero, normal_rot_weight=0.35,
        depth_fast_prune=True, obj_meta=models,
    )
    assert float(dets_fb[1]["rot_dists"][1][2]) == pytest.approx(0.25, abs=1e-4)


