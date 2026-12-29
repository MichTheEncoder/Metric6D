"""Unit tests for the reusable Metric6D video demo toolkit (renderer, HUD, tracker, CLI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metric6d.demo import (
    SceneObject,
    SE3Smoother,
    TrackState,
    VideoWriter,
    align_twist_to_prior,
    compose_detection_seg,
    compose_pose_overlay,
    compose_split_wipe,
    compose_studio_3d,
    decompose_swing_twist,
    draw_cad_pip_card,
    draw_stage_caption,
    draw_telemetry_hud,
    estimate_intrinsics,
    fit_to_canvas,
    iter_video_frames,
    load_demo_mesh,
    orbit_camera_transform,
    render_cad_turntable_card,
    render_scene_composite,
    render_title_card,
    smoothstep,
)
from metric6d.renderer import BatchMeshRenderer


def _box_mesh_asset(tmp_path: Path, extents=(60.0, 40.0, 30.0)):
    mesh = trimesh.creation.box(extents=extents)
    mesh.visual.vertex_colors = np.tile(np.array([120, 180, 240, 255], dtype=np.uint8), (len(mesh.vertices), 1))
    path = tmp_path / "part.ply"
    mesh.export(path)
    return path, load_demo_mesh(path, device="cpu")


def test_orbit_camera_transform_identity_and_centroid_invariance():
    c = np.array([45.0, -30.0, 900.0])
    T0 = orbit_camera_transform(c, yaw_deg=0.0, pitch_deg=0.0, zoom=1.0)
    np.testing.assert_allclose(T0, np.eye(4), atol=1e-7)

    T1 = orbit_camera_transform(c, yaw_deg=35.0, pitch_deg=22.0, zoom=1.15)
    R, t = T1[:3, :3], T1[:3, 3]
    # Rotation must be proper orthonormal
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
    # Centroid stays on the exact original ray, scaled only by 1/zoom
    c_virt = R @ c + t
    np.testing.assert_allclose(c_virt, c / 1.15, atol=1e-5)

    # Full 360-degree revolution must stay proper SO(3) at every quadrant and return to identity at 360 deg
    for deg in (90.0, 180.0, 270.0):
        Tq = orbit_camera_transform(c, yaw_deg=deg, pitch_deg=20.0, zoom=0.88)
        Rq, tq = Tq[:3, :3], Tq[:3, 3]
        np.testing.assert_allclose(Rq @ Rq.T, np.eye(3), atol=1e-6)
        assert np.isclose(np.linalg.det(Rq), 1.0, atol=1e-6)
        np.testing.assert_allclose(Rq @ c + tq, c / 0.88, atol=1e-5)
    T360 = orbit_camera_transform(c, yaw_deg=360.0, pitch_deg=0.0, zoom=1.0)
    np.testing.assert_allclose(T360, np.eye(4), atol=1e-6)


def test_fit_to_canvas_preserves_3d_projection():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    pt = np.array([120.0, -40.0, 800.0])
    uv_orig = (K @ pt)[:2] / pt[2]

    canvas, K_out = fit_to_canvas(img, K, (1080, 1920), crop_roi_xyxy=(80, 60, 560, 330), mode="cover")
    assert canvas.shape == (1080, 1920, 3)
    uv_new = (K_out @ pt)[:2] / pt[2]
    # Compute expected affine manually: roi w=480, h=270 -> exact 16:9 scale=4.0
    assert np.allclose(uv_new, (uv_orig - np.array([80.0, 60.0])) * 4.0, atol=1e-4)


def test_z_buffered_composite_and_visual_layers(tmp_path: Path):
    _, mesh = _box_mesh_asset(tmp_path)
    renderer = BatchMeshRenderer(device="cpu")
    K = estimate_intrinsics(320, 240, fov_deg=55.0)
    # Two overlapping boxes at different depths: front object (idx 0) must occlude back object (idx 1)
    obj_front = SceneObject(obj_id=1, R=np.eye(3), t=np.array([0.0, 0.0, 220.0]), score=0.95, color=(0, 229, 255))
    obj_back = SceneObject(obj_id=1, R=np.eye(3), t=np.array([15.0, 8.0, 320.0]), score=0.88, color=(255, 145, 56))

    comp = render_scene_composite(renderer, {1: mesh}, [obj_front, obj_back], K, (240, 320))
    # Center pixel must belong to front object (instance 0), not back object (instance 1)
    assert comp.instance_id[120, 160] == 0
    assert (comp.instance_id == 1).any()
    assert comp.edge_mask.any()

    bg = np.full((240, 320, 3), 40, dtype=np.uint8)
    seg = compose_detection_seg(bg, [obj_front, obj_back], comp)
    pose = compose_pose_overlay(bg, [obj_front, obj_back], comp, draw_axes=True, meshes={1: mesh}, K=K)
    studio = compose_studio_3d([obj_front, obj_back], comp, K, centroid_orig=np.array([0, 0, 260.0]), T_virt_orig=np.eye(4))
    wiped = compose_split_wipe(seg, pose, 0.5)
    pip = render_cad_turntable_card(renderer, mesh, size=96, yaw_deg=35.0)
    draw_cad_pip_card(pose, pip, corner="bottom_right")
    draw_telemetry_hud(pose, scene_tag="TEST", mode_tag="TRACK", metrics=[("OBJ", "02")], progress=0.5)
    draw_stage_caption(pose, "Test Caption", "Subtitle")
    title = render_title_card((240, 320), "Metric6D Demo", "RGB 6DoF", ["90.34 AP"], progress=0.5)

    for arr in (seg, pose, studio, wiped, title):
        assert arr.shape == (240, 320, 3)
        assert arr.dtype == np.uint8


def test_se3_smoother_intrinsics_and_video_roundtrip(tmp_path: Path):
    K1 = estimate_intrinsics(1280, 720, K="900,900,640,360")
    assert np.isclose(K1[0, 0], 900.0) and np.isclose(K1[1, 2], 360.0)
    k_file = tmp_path / "K.json"
    k_file.write_text(json.dumps({"fx": 800, "fy": 810, "cx": 640, "cy": 360}))
    K2 = estimate_intrinsics(1280, 720, K=k_file)
    assert np.isclose(K2[1, 1], 810.0)

    smoother = SE3Smoother()
    R0, t0 = smoother.update(1, np.eye(3), np.array([0.0, 0.0, 500.0]))
    R1, t1 = smoother.update(1, np.eye(3), np.array([10.0, 0.0, 500.0]))
    assert 0.0 < t1[0] < 10.0
    np.testing.assert_allclose(R1 @ R1.T, np.eye(3), atol=1e-6)

    # VideoWriter -> iter_video_frames roundtrip
    vid_path = tmp_path / "clip.mp4"
    with VideoWriter(vid_path, 160, 120, fps=15.0) as writer:
        for i in range(6):
            frame = np.full((120, 160, 3), i * 35, dtype=np.uint8)
            writer.write(frame)
    assert vid_path.is_file() and vid_path.stat().st_size > 0
    read_back = list(iter_video_frames(vid_path))
    assert len(read_back) == 6
    assert read_back[0][1].shape == (120, 160, 3)

    # TrackState constant velocity extrapolation
    tr = TrackState(track_id=1, obj_id=1, R=np.eye(3), t=np.array([0.0, 0.0, 500.0]), score=0.9, R_vel=np.eye(3), t_vel=np.array([10.0, 0.0, 0.0]))
    _, t_pred = tr.predict_next_pose(vel_damp=0.5)
    np.testing.assert_allclose(t_pred, np.array([5.0, 0.0, 500.0]))
    assert smoothstep(0.0) == 0.0 and smoothstep(0.5) == 0.5 and smoothstep(1.0) == 1.0


def test_swing_twist_and_stationary_yaw_lock():
    from scipy.spatial.transform import Rotation

    axis = np.array([0.0, 1.0, 0.0])
    # Exact reconstruction across general swing + twist combinations and 180-deg swing edge case
    for euler in [(25.0, 47.0, -15.0), (-40.0, -130.0, 20.0), (180.0, 0.0, 0.0), (0.0, 179.0, 0.0)]:
        R_rel = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
        R_sw, R_tw, sw_deg, tw_deg = decompose_swing_twist(R_rel, axis)
        np.testing.assert_allclose(R_sw @ R_tw, R_rel, atol=1e-6)
        np.testing.assert_allclose(R_tw @ axis, axis, atol=1e-6)
        np.testing.assert_allclose(R_sw @ axis, R_rel @ axis, atol=1e-6)
        assert 0.0 <= sw_deg <= 180.0 and -180.0 <= tw_deg <= 180.0

    # align_twist_to_prior keeps measured symmetry axis while preserving prior yaw
    R_prior = Rotation.from_euler("xyz", [12.0, 30.0, -5.0], degrees=True).as_matrix()
    R_meas = R_prior @ Rotation.from_euler("xyz", [4.0, 145.0, 0.0], degrees=True).as_matrix()
    R_al = align_twist_to_prior(R_meas, R_prior, axis)
    np.testing.assert_allclose(R_al @ axis, R_meas @ axis, atol=1e-6)
    _, _, _, rem_tw = decompose_swing_twist(R_prior.T @ R_al, axis)
    assert abs(rem_tw) < 1e-5

    # SE3Smoother with symmetry_axis locks yaw on stationary bottle even under noisy jitter + 180-deg flip
    smoother = SE3Smoother(symmetry_axis=(0.0, 1.0, 0.0), static_twist_alpha=0.0)
    R0 = Rotation.from_euler("x", 160.0, degrees=True).as_matrix()
    t0 = np.array([0.0, 50.0, 600.0])
    smoother.update(1, R0, t0, logit=-1.0)

    # Inject 12-deg axial jitter and a 175-deg symmetry flip while stationary -> yaw must remain locked!
    for yaw_noise in (12.0, -18.0, 175.0, -90.0):
        R_noisy = R0 @ Rotation.from_euler("y", yaw_noise, degrees=True).as_matrix()
        R_out, _ = smoother.update(1, R_noisy, t0 + np.array([1.0, 0.0, 0.0]), logit=-1.1, is_manipulated=False)
        _, _, sw_d, tw_d = decompose_swing_twist(R0.T @ R_out, axis)
        assert abs(tw_d) < 1e-4 and sw_d < 1e-4

    # Camera rotation delta moves locked stationary bottle rigidly with the world
    dR_cam = Rotation.from_euler("y", 4.0, degrees=True).as_matrix()
    dt_cam = np.array([5.0, 0.0, 0.0])
    R_cam_noisy = dR_cam @ R0 @ Rotation.from_euler("y", 20.0, degrees=True).as_matrix()
    R_out_cam, _ = smoother.update(
        1, R_cam_noisy, dR_cam @ t0 + dt_cam, logit=-1.0, cam_delta=(dR_cam, dt_cam), is_manipulated=False
    )
    _, _, _, tw_world = decompose_swing_twist((dR_cam @ R0).T @ R_out_cam, axis)
    assert abs(tw_world) < 1e-4

    # Manipulated bottle (hand spinning around +Y with confident logit) DOES follow deliberate axial spin!
    R_cur = R_out_cam
    t_cur = dR_cam @ t0 + dt_cam
    for _ in range(10):
        R_spin = R_cur @ Rotation.from_euler("y", 18.0, degrees=True).as_matrix()
        t_cur = t_cur + np.array([0.0, -15.0, -20.0])
        R_cur, _ = smoother.update(1, R_spin, t_cur, logit=-0.6, is_manipulated=True)
    _, _, _, total_tw = decompose_swing_twist(R_out_cam.T @ R_cur, axis)
    assert abs(total_tw) > 70.0


def test_fast_motion_preserves_symmetry_axis_and_demo_cli_validation(tmp_path: Path):
    import torch
    from transformers import DINOv3ViTConfig
    from metric6d import Metric6D
    from metric6d.apps import video_demo
    from metric6d.backbones import DINOv3Backbone
    from metric6d.demo import VideoPoseTracker

    _, mesh = _box_mesh_asset(tmp_path)
    cfg = DINOv3ViTConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, patch_size=16, num_register_tokens=4, image_size=64,
    ).to_dict()
    refiner = Metric6D(backbone=DINOv3Backbone(cfg), num_blocks=1, feat_dim=32, decoder_width=32).eval()
    renderer = BatchMeshRenderer(device="cpu")
    tracker = VideoPoseTracker(
        refiner, renderer, {1: mesh}, enable_sam3=False, smooth=True, symmetry_axis=(0.0, 1.0, 0.0)
    )
    frame0 = (0, np.zeros((64, 64, 3), dtype=np.uint8))
    K = estimate_intrinsics(64, 64, fov_deg=55.0)
    init_tr = [TrackState(track_id=1, obj_id=1, R=np.eye(3), t=np.array([0.0, 0.0, 300.0]), score=0.9)]
    tracker.run_sequence([frame0], K, init_tracks=init_tr, fast_motion=True)
    assert tracker.smoother is not None and tracker.smoother.symmetry_axis is not None
    np.testing.assert_allclose(tracker.smoother.symmetry_axis, np.array([0.0, 1.0, 0.0]))

    # CLI exposes --sam3-weights and --realtime and validates orbit custom inputs
    parser = video_demo.build_parser()
    ns_trk = parser.parse_args(["track", "--video", "v.mp4", "--meshes", "a.ply", "--output", "o.mp4", "--sam3-weights", "/tmp/s3", "--realtime"])
    assert ns_trk.sam3_weights == "/tmp/s3"
    assert ns_trk.realtime is True
    ns_orb = parser.parse_args(["orbit", "--image", "i.jpg", "--meshes", "a.ply", "--output", "o.mp4", "--sam3-weights", "/tmp/s3"])
    assert ns_orb.sam3_weights == "/tmp/s3"
    with pytest.raises(ValueError, match="--image"):
        video_demo.cmd_orbit(parser.parse_args(["orbit", "--output", str(tmp_path / "o.mp4"), "--device", "cpu"]))
    with pytest.raises(ValueError, match="--meshes"):
        video_demo.cmd_orbit(parser.parse_args(["orbit", "--image", "i.jpg", "--output", str(tmp_path / "o.mp4"), "--device", "cpu"]))


def test_forward_paired_batch_parity_and_realtime_batched_tracker(tmp_path: Path):
    import torch
    from transformers import DINOv3ViTConfig

    from metric6d import Metric6D
    from metric6d.backbones import DINOv3Backbone
    from metric6d.demo import VideoPoseTracker

    torch.manual_seed(7)
    cfg = DINOv3ViTConfig(
        hidden_size=32, num_attention_heads=4, num_hidden_layers=4,
        intermediate_size=64, num_register_tokens=4, patch_size=16, image_size=64,
    ).to_dict()
    refiner = Metric6D(
        DINOv3Backbone(cfg),
        num_blocks=2, feat_dim=16, decoder_width=16, use_rgb_stem=False,
    ).eval()

    # 1. Exact parity between forward_paired_batch (1 fused backbone pass) and encode_image + forward_pair.
    calls = []
    hook = refiner.backbone.register_forward_hook(lambda _m, inp, _out: calls.append(int(inp[0].shape[0])))
    real = torch.rand(3, 3, 32, 32)
    rend = torch.rand(3, 3, 32, 32)
    with torch.no_grad():
        out_sep = refiner.forward_pair(refiner.encode_image(real), rend)
        calls.clear()
        out_joint = refiner.forward_paired_batch(real, rend)
    assert calls == [6]
    for k in out_sep:
        torch.testing.assert_close(out_joint[k], out_sep[k], rtol=0, atol=1e-5)

    # 2. Multi-object (distinct + identical meshes) realtime batched track_frame executes one fused 2*N backbone pass.
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    _, mesh_a = _box_mesh_asset(dir_a, (60.0, 40.0, 30.0))
    _, mesh_b = _box_mesh_asset(dir_b, (45.0, 45.0, 45.0))
    renderer = BatchMeshRenderer(device="cpu")
    tracker = VideoPoseTracker(
        refiner, renderer, {1: mesh_a, 2: mesh_b},
        crop_size=32, enable_sam3=False, smooth=True,
    )
    K = estimate_intrinsics(160, 120, fov_deg=55.0)
    rgb = np.full((120, 160, 3), 128, dtype=np.uint8)
    tracks = [
        TrackState(track_id=1, obj_id=1, R=np.eye(3), t=np.array([-25.0, 0.0, 260.0]), score=0.9, logit=1.5),
        TrackState(track_id=2, obj_id=1, R=np.eye(3), t=np.array([25.0, 0.0, 260.0]), score=0.9, logit=1.5),
        TrackState(track_id=3, obj_id=2, R=np.eye(3), t=np.array([0.0, 15.0, 280.0]), score=0.9, logit=1.5),
    ]
    calls.clear()
    updated, elapsed_ms = tracker.track_frame(rgb, K, tracks, realtime=True)
    assert elapsed_ms >= 0.0
    assert len(updated) == 3
    # First backbone call must be the single fused batch of 2 * N = 6 crops across all 3 tracks!
    assert calls[0] == 6

    # The same batch also covers all cameras. Force rejection to exercise one bounded retry.
    from metric6d.pipeline import TrackSeed

    seeds = [TrackSeed(tr.obj_id, tr.R, tr.t) for tr in reversed(tracks)]
    for chunk, expected in [(16, [12]), (4, [8, 4])]:
        calls.clear()
        results = tracker.pipeline.track_poses([rgb, rgb], [K, K], [np.eye(4), np.eye(4)], seeds,
                                               batch_chunk=chunk, min_view_logit=np.inf)
        assert results == [None] * 3
        assert calls == expected * 2
    hook.remove()


def _redetect(active, redet, *, max_per_obj):
    """Run detect -> track -> redetect with the network calls replaced by fixed track states."""
    from types import SimpleNamespace

    from metric6d.demo import SE3Smoother, VideoPoseTracker

    tracker = object.__new__(VideoPoseTracker)
    tracker.meshes = {1: SimpleNamespace(diameter=200.0), 2: SimpleNamespace(diameter=200.0)}
    tracker.smoother = SE3Smoother()
    tracker.sam3_frontend = object()
    tracker._logit_baseline = {}
    for tr in [*active, *redet]:
        tracker.smoother.update(tr.track_id, tr.R, tr.t)
    detections = iter([active, redet])
    tracker.detect_frame = lambda *a, **k: (next(detections), 0.0)
    tracker.track_frame = lambda rgb, K, tracks, **k: (active, 0.0)
    frames = [(i, np.zeros((8, 8, 3), dtype=np.uint8)) for i in range(3)]
    out = tracker.run_sequence(frames, np.eye(3), redetect_interval=2, max_per_obj=max_per_obj)
    last = out["frames"][-1]
    assert last["mode"] == "redetect"
    return {o["track_id"]: o["t"][0] for o in last["objects"]}, tracker


def _track(track_id, x, *, lost=0, obj_id=1, score=0.9):
    return TrackState(track_id=track_id, obj_id=obj_id, R=np.eye(3), t=np.array([x, 0.0, 800.0]),
                      score=score, lost_frames=lost)


def test_redetect_recovers_lost_identical_instances():
    # Six identical objects 70 mm apart: three healthy, one coasting (ID 4), two dropped entirely.
    active = [_track(1, 0.0), _track(2, 70.0), _track(3, 140.0), _track(4, 210.0, lost=2)]
    redet = [_track(10 + i, 70.0 * i + 5.0) for i in range(6)]
    objects, tracker = _redetect(active, redet, max_per_obj=6)
    # Healthy tracks keep their pose, ID 4 restarts at its detection, the others get new tracks.
    assert objects == {1: 0.0, 2: 70.0, 3: 140.0, 4: 215.0, 14: 285.0, 15: 355.0}
    # The smoother follows the restart and holds no state for merged detections.
    assert set(tracker.smoother._state) == set(objects)
    np.testing.assert_allclose(tracker.smoother._state[4][1], [215.0, 0.0, 800.0])


def test_redetect_association_limits():
    # A healthy track is neither replaced nor duplicated.
    assert _redetect([_track(1, 0.0)], [_track(9, 20.0)], max_per_obj=3)[0] == {1: 0.0}
    # With one instance allowed, a detection elsewhere does not compete with a healthy track.
    objects, tracker = _redetect([_track(1, 0.0)], [_track(9, 400.0)], max_per_obj=1)
    assert objects == {1: 0.0} and set(tracker.smoother._state) == {1}
    # A coasting object that moved keeps its ID, but not beyond one plausible tracking jump.
    assert _redetect([_track(1, 0.0, lost=3)], [_track(9, 150.0)], max_per_obj=1)[0] == {1: 150.0}
    objects, tracker = _redetect([_track(1, 0.0, lost=3)], [_track(9, 400.0)], max_per_obj=1)
    assert objects == {9: 400.0} and set(tracker.smoother._state) == {9}
    # Caller-supplied tracks above the cap keep coasting.
    init = [_track(1, 0.0), _track(2, 300.0), _track(3, 600.0, lost=1)]
    assert set(_redetect(init, [_track(9, 5.0)], max_per_obj=1)[1].smoother._state) == {1, 2, 3}
    # Free slots go to the most confident detections, and different CAD models never mix.
    redet = [_track(8, 300.0, score=0.6), _track(9, 600.0, score=0.8), _track(10, 0.0, obj_id=2)]
    assert _redetect([_track(1, 0.0)], redet, max_per_obj=2)[0] == {1: 0.0, 9: 600.0, 10: 0.0}
    assert set(_redetect([_track(1, 0.0)], redet, max_per_obj=0)[0]) == {1, 8, 9, 10}


def _fast_motion_recovery(coasting, found, *, max_per_obj):
    """Lose every track in fast-motion mode, then recover from fixed detections."""
    from types import SimpleNamespace

    from metric6d.demo import VideoPoseTracker

    tracker = object.__new__(VideoPoseTracker)
    tracker.meshes = {1: SimpleNamespace(diameter=200.0)}
    tracker.smoother = SE3Smoother()
    tracker.sam3_frontend = object()
    tracker._logit_baseline = {}

    def smoothed(tracks):
        for tr in tracks:
            tracker.smoother.update(tr.track_id, tr.R, tr.t)
        return tracks, 0.0

    tracker.track_frame = lambda rgb, K, tracks, **k: smoothed(coasting)
    tracker.detect_frame = lambda *a, **k: smoothed(found)
    frames = [(i, np.zeros((8, 8, 3), dtype=np.uint8)) for i in range(2)]
    out = tracker.run_sequence(
        frames, np.eye(3), init_tracks=[_track(9, 0.0)], fast_motion=True, max_per_obj=max_per_obj
    )
    last = out["frames"][-1]
    return last["mode"], {o["track_id"]: o["t"][0] for o in last["objects"]}, tracker


def test_fast_motion_recovery_keeps_track_ids():
    # Three identical objects are occluded together and found again, in a different score order.
    coasting = [_track(1, 0.0, lost=3), _track(2, 300.0, lost=3), _track(3, 600.0, lost=3)]
    found = [_track(11, 610.0), _track(12, 5.0), _track(13, 320.0)]
    mode, objects, tracker = _fast_motion_recovery(coasting, found, max_per_obj=3)
    assert mode == "redetect"
    assert objects == {1: 5.0, 2: 320.0, 3: 610.0}
    assert set(tracker.smoother._state) == {1, 2, 3}
    np.testing.assert_allclose(tracker.smoother._state[2][1], [320.0, 0.0, 800.0])

    # Objects that are still hidden keep coasting instead of being dropped.
    _, objects, tracker = _fast_motion_recovery(coasting, found[:1], max_per_obj=3)
    assert objects == {3: 610.0} and set(tracker.smoother._state) == {1, 2, 3}

    # Beyond one plausible tracking jump, the detection is a new track, as after a complete loss.
    _, objects, tracker = _fast_motion_recovery(coasting[:1], [_track(11, 400.0)], max_per_obj=1)
    assert objects == {11: 400.0} and set(tracker.smoother._state) == {11}
    assert _fast_motion_recovery([], found, max_per_obj=3)[1] == {11: 610.0, 12: 5.0, 13: 320.0}
