"""Unit tests for SAM 3 + DINOv3 Dense-Patch spatial matcher, SO(3) screening, and flip checks."""

import numpy as np
import torch
import trimesh
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from metric6d.detector.sam3_frontend import (
    EVERYDAY_EXPANDED_PROMPTS,
    INDUSTRIAL_FAST_PROMPTS,
    SAM3DINOv3Frontend,
    TLESS_PROMPTS,
    UNIFIED_PROMPTS,
    deduplicate_proposals,
    encode_spatial_and_global,
    is_dark_or_gray_image,
    is_sparse_bg_mask,
    nms_3d_cross_object,
    resolve_sam3_prompts,
)
from metric6d.objgen import (
    augment_rotations_for_screening,
    geodesic_angle_deg,
    inject_principal_flips,
    sample_so3_templates,
)
from metric6d.pipeline import Metric6DPipeline
from metric6d.refiner import Metric6D, refine_object_multiview
from metric6d.renderer import BatchMeshRenderer, load_mesh_asset


def _tiny_refiner():
    torch.manual_seed(7)
    backbone = DINOv3ViTModel(DINOv3ViTConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        patch_size=16, num_register_tokens=4, image_size=64, pos_embed_rescale=None,
    ))
    return Metric6D(backbone, num_blocks=1, decoder_width=16, feat_dim=16).eval()


def test_spatial_patch_distinguishes_in_plane_rotation():
    """7x7 spatial descriptor must distinguish 180-deg flip when global mean is identical."""
    torch.manual_seed(0)
    c = 16
    # Asymmetric L-shaped object with distinct top-left vs bottom-right features
    grid_a = torch.zeros(1, c, 14, 14)
    feat_head = torch.randn(c)
    feat_tail = -feat_head
    grid_a[0, :, 2:6, 2:6] = feat_head[:, None, None]
    grid_a[0, :, 8:12, 8:12] = feat_tail[:, None, None]
    grid_b = torch.flip(grid_a, dims=(-2, -1))  # 180-degree rotation, identical mean!

    mask_a = (grid_a.abs().sum(dim=1, keepdim=True) > 0).float()
    mask_b = (grid_b.abs().sum(dim=1, keepdim=True) > 0).float()
    cls = torch.ones(1, c)

    ga, sa = encode_spatial_and_global(cls, grid_a.flatten(2).transpose(1, 2), (14, 14), mask_a, spatial_grid=7)
    gb, sb = encode_spatial_and_global(cls, grid_b.flatten(2).transpose(1, 2), (14, 14), mask_b, spatial_grid=7)

    # Global descriptor cannot tell 0-deg from 180-deg flip (sim ~ 1.0)
    assert float((ga * gb).sum()) > 0.99
    # Spatial descriptor cleanly separates them (self-sim == 1.0, 180-deg flip == -1.0)
    torch.testing.assert_close((sa * sa).sum(), torch.tensor(1.0))
    assert float((sa * sb).sum()) < -0.95


def test_nms_3d_cross_object():
    models = {1: {"diameter": 100.0}, 2: {"diameter": 100.0}}
    preds = [
        {"obj_id": 1, "score": 0.9, "t": np.array([0.0, 0.0, 500.0])},
        {"obj_id": 2, "score": 0.7, "t": np.array([5.0, 0.0, 502.0])},   # collides (<25mm)
        {"obj_id": 2, "score": 0.8, "t": np.array([80.0, 0.0, 500.0])},  # distinct object
    ]
    kept = nms_3d_cross_object(preds, models, ratio=0.25)
    assert len(kept) == 2
    assert [p["obj_id"] for p in kept] == [1, 2]
    assert kept[1]["t"][0] == 80.0
    assert "plastic part" in TLESS_PROMPTS and "metal part" not in TLESS_PROMPTS


def test_augment_rotations_for_screening_flips_and_coverage():
    base = np.eye(3, dtype=np.float32)[None]
    expanded = augment_rotations_for_screening(base, target_k=24)
    assert expanded.shape == (24, 3, 3)
    np.testing.assert_allclose(np.linalg.det(expanded), np.ones(24), atol=1e-5)
    np.testing.assert_allclose(expanded @ np.swapaxes(expanded, -2, -1), np.broadcast_to(np.eye(3), (24, 3, 3)), atol=1e-5)
    # Must contain all three 180-deg principal-axis flips of base[0]
    for diag in ([1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
        target = np.diag(diag).astype(np.float32)
        assert float(geodesic_angle_deg(expanded, target).min()) < 1e-3
    # Farthest-point SO(3) fill guarantees tight global coverage (theoretical 24-pt min is ~62.8 deg)
    probe = sample_so3_templates(256)
    min_angles = geodesic_angle_deg(probe[:, None], expanded[None]).min(axis=1)
    assert float(min_angles.max()) < 72.0
    assert float(np.median(min_angles)) < 48.0


def test_score_renders_matches_forward_pair_and_screening_pipeline():
    refiner = _tiny_refiner()
    real = torch.rand(1, 3, 64, 64)
    render = torch.rand(4, 3, 64, 64)
    with torch.inference_mode():
        cache = refiner.encode_image(real)
        full_logits = refiner.forward_pair(cache, render)["score_logit"]
        fast_logits = refiner.score_renders(cache, render)
    torch.testing.assert_close(fast_logits, full_logits, atol=1e-5, rtol=1e-5)

    # Test screening, early-exit, and flip check inside refine_object_multiview & Metric6DPipeline
    mesh = load_mesh_asset(trimesh.creation.box(extents=(60, 40, 20)), "cpu", diameter=80.0)
    renderer = BatchMeshRenderer("cpu")
    img = np.full((128, 128, 3), 120, dtype=np.uint8)
    K = np.array([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    T = np.eye(4, dtype=np.float32)
    rots = sample_so3_templates(8)
    init_poses = [(R, np.array([0.0, 0.0, 400.0], dtype=np.float32)) for R in rots]

    # Early exit when screen_min_logit is unreachable
    res_skip = refine_object_multiview(
        refiner, renderer, mesh, [img], [K], [T], init_poses,
        num_iters=2, crop_size=64, screen_to_k=3, screen_min_logit=1e6, check_180_flips=True,
    )
    assert len(res_skip.history) == 1 and res_skip.history[0]["stage"] == "screen"

    # Normal screen + 2 PnP iters + 180/90 flip check through Metric6DPipeline
    pipeline = Metric6DPipeline(refiner, renderer, {1: mesh}, num_templates=32, crop_size=64)
    ext = {1: dict(bboxes_xyxy=np.array([[32.0, 32.0, 96.0, 96.0]], np.float32),
                   scores=np.array([0.9], np.float32))}
    preds = pipeline.infer_single_view(
        img, K, [1], top_k=3, num_refine_iters=2, external_detections=ext,
        screen_k=10, screen_min_logit=-1e4, check_180_flips=True, post_pnp_rescore=True,
    )
    assert len(preds) == 1
    assert preds[0].history[0]["stage"] == "screen"
    assert preds[0].history[0]["num_hypotheses"] == 10
    assert preds[0].history[0]["num_kept"] == 3
    assert np.isfinite(preds[0].score) and preds[0].initial_pose is not None

    # Test inject_principal_flips + post_pnp_rescore without pre-screening
    flips_k = inject_principal_flips(sample_so3_templates(8), target_k=12)
    assert len(flips_k) == 12
    preds2 = pipeline.infer_single_view(
        img, K, [1], top_k=6, num_refine_iters=2, external_detections=ext,
        check_180_flips=True, post_pnp_rescore=True, inject_flips=True,
        batch_views=True, dedup_pnp=True, prune_ratio=0.67, early_stop_logit=-50.0,
    )
    assert len(preds2) == 1 and np.isfinite(preds2[0].score)

    # Verify batch_views=True matches batch_views=False numerically on a 2-view rig
    T2 = np.eye(4, dtype=np.float32)
    T2[0, 3] = 40.0
    res_seq = refine_object_multiview(
        refiner, renderer, mesh, [img, img], [K, K], [T, T2], init_poses[:4],
        num_iters=2, crop_size=64, post_pnp_rescore=True, check_180_flips=False, batch_views=False,
    )
    res_bat = refine_object_multiview(
        refiner, renderer, mesh, [img, img], [K, K], [T, T2], init_poses[:4],
        num_iters=2, crop_size=64, post_pnp_rescore=True, check_180_flips=False, batch_views=True,
    )
    for iteration in res_bat.history:
        assert list(map(sum, iteration["view_inliers"])) == iteration["inliers"]
        assert all(len(row) == 2 for row in iteration["view_logits"])
    tracked = pipeline.refine_poses(
        [img, img], [K, K], [T, T2], [(1, init_poses[:1], [None, None], 1.)],
        batch_views=True, prefer_init_lm=True, min_view_logit=1e6, num_refine_iters=1,
    )
    assert tracked[0].history[-1]["view_inliers"] == [[0, 0]]
    assert not tracked[0].history[-1]["accepted"][0]
    np.testing.assert_allclose(res_bat.best_R, res_seq.best_R, atol=1e-4)
    np.testing.assert_allclose(res_bat.best_t, res_seq.best_t, atol=1e-3)
    assert abs(res_bat.best_score - res_seq.best_score) < 1e-4


def test_sparse_bg_filter_and_mask_nms_and_per_class_exemplars():
    h, w = 480, 640
    # Compact object mask (keep)
    m_obj = np.zeros((h, w), dtype=bool)
    m_obj[100:180, 120:200] = True
    assert not is_sparse_bg_mask(m_obj, [120, 100, 200, 180], h, w)

    # Long thin shaft (keep: box_frac < 0.15 and single solid bar)
    m_shaft = np.zeros((h, w), dtype=bool)
    m_shaft[50:420, 200:222] = True
    assert not is_sparse_bg_mask(m_shaft, [200, 50, 222, 420], h, w)

    # Giant Swiss-cheese rack spanning top of image (reject)
    m_rack = np.zeros((h, w), dtype=bool)
    for x in range(10, 610, 40):
        m_rack[10:30, x:x + 12] = True
        m_rack[150:170, x:x + 12] = True
    assert is_sparse_bg_mask(m_rack, [10, 10, 622, 170], h, w)

    # Two crossed diagonal bars: identical overlapping AABB (box IoU = 1.0) but disjoint masks!
    m_a = np.zeros((200, 200), dtype=bool)
    m_b = np.zeros((200, 200), dtype=bool)
    for i in range(20, 180):
        m_a[max(0, i - 3):min(200, i + 4), max(0, i - 3):min(200, i + 4)] = True
        j = 199 - i
        m_b[max(0, i - 3):min(200, i + 4), max(0, j - 3):min(200, j + 4)] = True
    props = [
        dict(xyxy=[17.0, 17.0, 183.0, 183.0], score=0.9, mask=m_a),
        dict(xyxy=[17.0, 17.0, 183.0, 183.0], score=0.8, mask=m_b),
    ]
    assert len(deduplicate_proposals(props, iou_thresh=0.70, nms_mode="box")) == 1
    assert len(deduplicate_proposals(props, iou_thresh=0.70, nms_mode="mask")) == 2

    # Per-class exemplar selection (single-class vs multi-class)
    stub = object.__new__(SAM3DINOv3Frontend)
    stub.exemplar_max_classes = 4
    stub.exemplar_min_score = 0.28
    dets_single = {
        9: dict(
            bboxes_xyxy=np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10], [60, 0, 70, 10]], np.float32),
            scores=np.array([0.5, 0.9, 0.7, 0.2], np.float32),
        )
    }
    pos_g, neg_b, scored_b = stub._select_exemplars(dets_single, [dict(xyxy=[1, 2, 3, 4], score=0.8)])
    assert len(pos_g) == 1 and len(pos_g[0]) == 3 and pos_g[0][0] == [20.0, 0.0, 30.0, 10.0]
    assert len(neg_b) == 1 and len(scored_b) == 2

    dets_multi = {
        1: dict(bboxes_xyxy=np.array([[0, 0, 10, 10], [10, 0, 20, 10]], np.float32), scores=np.array([0.8, 0.6], np.float32)),
        2: dict(bboxes_xyxy=np.array([[30, 0, 40, 10]], np.float32), scores=np.array([0.75], np.float32)),
        3: dict(bboxes_xyxy=np.array([[50, 0, 60, 10]], np.float32), scores=np.array([0.15], np.float32)),
    }
    pos_g2, _, _ = stub._select_exemplars(dets_multi, [])
    assert len(pos_g2) == 2 and len(pos_g2[0]) == 2 and len(pos_g2[1]) == 1
    assert len(INDUSTRIAL_FAST_PROMPTS) == 2 and "toy" in EVERYDAY_EXPANDED_PROMPTS


def test_eval_pipeline_unified_multiview_defaults():
    """Multi-view SAM 3 gets unified mainline defaults; single-view, pre-NMS, and external modes stay untouched."""
    from types import SimpleNamespace
    import pytest
    from tools.eval_bop import _resolve_effective_options

    def ns(**kw):
        base = dict(
            sam3_frontend=True,
            objgen_ray_dist_ratio=None,
            objgen_nms_3d_ratio=None,
            sam3_same_class_nms=None,
            sam3_polish_size=None,
            sam3_dice_score=None,
            save_pre_nms=False,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    # 1) Multi-view SAM3 mainline default
    mv = _resolve_effective_options(ns(), multi=True)
    assert mv == dict(
        objgen_ray_dist_ratio=0.25,
        objgen_nms_3d_ratio=0.0,
        sam3_same_class_nms="oriented",
        sam3_polish_size=320,
        sam3_dice_score=True,
    )

    # 2) Single-view SAM3 (T-LESS / LMO / YCB-V) keeps legacy defaults
    sv = _resolve_effective_options(ns(), multi=False)
    assert sv == dict(
        objgen_ray_dist_ratio=0.5,
        objgen_nms_3d_ratio=0.25,
        sam3_same_class_nms="diameter",
        sam3_polish_size=None,
        sam3_dice_score=False,
    )

    # 3) --save-pre-nms suppresses auto polish while keeping unified ObjGen/oriented NMS
    pre = _resolve_effective_options(ns(save_pre_nms=True), multi=True)
    assert pre["sam3_polish_size"] is None and pre["sam3_dice_score"] is False
    assert pre["objgen_ray_dist_ratio"] == 0.25 and pre["sam3_same_class_nms"] == "oriented"

    # 4) Explicit opt-out: --sam3-polish-size 0 or --no-sam3-dice-score
    no_pol = _resolve_effective_options(ns(sam3_polish_size=0), multi=True)
    assert no_pol["sam3_polish_size"] is None and no_pol["sam3_dice_score"] is False
    no_dice = _resolve_effective_options(ns(sam3_dice_score=False), multi=True)
    assert no_dice["sam3_polish_size"] == 320 and no_dice["sam3_dice_score"] is False
    explicit_320 = _resolve_effective_options(ns(sam3_polish_size=320), multi=True)
    assert explicit_320["sam3_polish_size"] == 320 and explicit_320["sam3_dice_score"] is False

    # 5) Non-SAM3 (perturbed-gt / external) keeps original ObjGen defaults
    det = _resolve_effective_options(ns(sam3_frontend=False), multi=True)
    assert det == dict(
        objgen_ray_dist_ratio=0.5,
        objgen_nms_3d_ratio=0.25,
        sam3_same_class_nms="diameter",
        sam3_polish_size=None,
        sam3_dice_score=False,
    )

    # 6) Guard: dice without polish raises ValueError
    with pytest.raises(ValueError, match="sam3-dice-score"):
        _resolve_effective_options(ns(sam3_dice_score=True), multi=False)

    # 7) _box_rows must be JSON-serializable for float32 arrays (--save-boxes)
    import json
    from tools.eval_bop import _box_rows
    dets = {1: {"bboxes_xyxy": np.array([[1.5, 2.5, 11.5, 22.5]], np.float32), "scores": np.array([0.8], np.float32)}}
    dumped = json.loads(json.dumps(list(_box_rows(np.int64(3), np.int64(7), dets))))
    assert dumped == [{"scene_id": 3, "im_id": 7, "obj_id": 1, "score": pytest.approx(0.8), "bbox": [1.5, 2.5, 10.0, 20.0]}]


def test_bop_compliance_unified_prompts_auto_dark_lift_timing_and_cap():
    """Verify zero dataset-name branching, pixel-driven dark_lift, BOP timing sync, and per-image cap."""
    from types import SimpleNamespace
    import pytest
    from tools.eval_bop import _finalize_bop_rows, _resolve_max_poses_per_image

    # 1) Unified prompt list covers industrial, textureless, and everyday objects with no dataset name
    assert resolve_sam3_prompts(None) == UNIFIED_PROMPTS
    assert resolve_sam3_prompts("unified") == UNIFIED_PROMPTS
    for token in ("object", "metal part", "industrial part", "plastic part", "bottle", "bowl", "toy"):
        assert token in UNIFIED_PROMPTS
    with pytest.raises(ValueError, match="Unknown SAM 3 prompt mode"):
        resolve_sam3_prompts("nonexistent_mode")

    # 2) Pixel-content dark/gray detection (no dataset-name whitelist)
    gray_2d = np.full((32, 32), 180, dtype=np.uint8)
    gray_3ch = np.stack([gray_2d, gray_2d, gray_2d], axis=-1)
    dark_color = np.zeros((32, 32, 3), dtype=np.uint8)
    dark_color[..., 0] = 30
    dark_color[..., 1] = 20
    dark_color[..., 2] = 10
    bright_color = np.zeros((32, 32, 3), dtype=np.uint8)
    bright_color[..., 0] = 200
    bright_color[..., 1] = 120
    bright_color[..., 2] = 60
    assert is_dark_or_gray_image(gray_2d) is True
    assert is_dark_or_gray_image(gray_3ch) is True
    assert is_dark_or_gray_image(dark_color) is True
    assert is_dark_or_gray_image(bright_color) is False

    # 3) Per-image BOP estimate cap defaults: 100 single-view, 200 multi-view, 0 disables
    assert _resolve_max_poses_per_image(SimpleNamespace(max_poses_per_image=None), multi=False) == 100
    assert _resolve_max_poses_per_image(SimpleNamespace(max_poses_per_image=None), multi=True) == 200
    assert _resolve_max_poses_per_image(SimpleNamespace(max_poses_per_image=0), multi=False) is None
    assert _resolve_max_poses_per_image(SimpleNamespace(max_poses_per_image=50), multi=True) == 50

    # 4) _finalize_bop_rows sorts by score, enforces cap, and syncs final total_s across all rows
    rows = [{"obj_id": i, "score": float(i) * 0.01, "time": 1.0} for i in range(120)]
    final = _finalize_bop_rows(rows, total_s=12.345, max_poses_per_image=100)
    assert len(final) == 100
    assert final[0]["obj_id"] == 119 and final[-1]["obj_id"] == 20
    assert all(r["time"] == pytest.approx(12.345) for r in final)
