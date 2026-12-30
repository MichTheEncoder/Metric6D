"""Calibrated real-time tracking and recovery, without downloading model weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from metric6d.detector.templates import cached_rgb_bank
from metric6d.pipeline import tracking


def test_retry_only_weak_instance_and_filter_before_pnp(monkeypatch):
    T = np.eye(4)
    T[0, 3] = 80.
    pipe = SimpleNamespace(device=torch.device("cpu"), meshes={1: SimpleNamespace(diameter=100.)}, min_pnp_views=1,
                           ransac_thresh_crop_px=4.)
    batches = []

    def match(pipeline, images, Ks, pairs, pad, chunk, *, retry):
        batches.append([p[3][0] for p in pairs])
        rows = []
        for _, v, _, t in pairs:
            score = -1. if v == 0 else (1. if len(batches) == 1 and t[0] > 120. else 5.)
            rows.append(tracking.Match(np.zeros((8, 2)), np.zeros((8, 3)), 1., score))
        return rows

    def solve(uv, xyz, Ks, Ts, R, t, *, ransac_thresh_px, prefer_init_lm, min_views):
        assert min_views == 1
        assert prefer_init_lm and list(map(len, uv)) == list(map(len, xyz)) == [0, 8]
        return SimpleNamespace(success=True, R=R, t=t, inlier_mask=np.ones(8, bool), reproj_error_px=1.)

    monkeypatch.setattr(tracking, "paired_matches", match)
    monkeypatch.setattr(tracking, "solve_mv_pnp", solve)
    seeds = [tracking.TrackSeed(1, np.eye(3), np.array([x, 0., 700.]), baseline=5.) for x in (100., 0.)]
    seeds[0].prediction = (np.eye(3), np.array([103., 0., 700.]))
    results = tracking.track_poses(pipe, [np.zeros((4, 4, 3))] * 2, [np.eye(3)] * 2, [np.eye(4), T], seeds)
    assert batches == [[103., 183., 0., 80.], [100., 180., 103., 183.]]
    assert [r.rescued for r in results] == [True, False]
    assert [r.t[0] for r in results] == [100., 0.]
    assert all(r.view_inliers == [0, 8] for r in results)
    pipe.min_pnp_views = 2
    assert tracking.track_poses(pipe, [np.zeros((4, 4, 3))] * 2, [np.eye(3)] * 2,
                                [np.eye(4), T], seeds) == [None, None]


def test_multiview_crop_matches_individual_views():
    boxes = torch.tensor([[10., 30., 90., 70.], [0., 0., 200., 180.]])
    K = torch.eye(3).repeat(2, 1, 1)
    padding = tracking._refinement_padding(boxes, 256)
    intrinsics, crops = tracking.compute_crop_intrinsics(K, boxes, 256, padding)
    for i, scale in enumerate((1.6, 1.15)):
        k, crop = tracking.compute_crop_intrinsics(K[i], boxes[i], 256, scale)
        torch.testing.assert_close(crops[i], crop)
        torch.testing.assert_close(intrinsics[i], k)
        assert tracking._refinement_padding(boxes[i], 256).item() == pytest.approx(scale)


def test_rolled_retry_keeps_one_grid_per_camera_in_original_coordinates():
    rgb = torch.arange(54.).reshape(2, 3, 3, 3)
    geom = torch.zeros((2, 5, 3, 3))
    geom[:, 0] = 1.

    def forward(real, render, *, render_geom):
        assert real.shape == (8, 3, 3, 3)
        assert render_geom[::2, :2, 0, 0].tolist() == [[1., 0.], [0., -1.], [-1., 0.], [0., 1.]]
        scores = torch.tensor([float("nan"), -1., 4., -2., 1., 0., 2., 3.])
        return dict(feat_real=real, feat_render=render, score_logit=scores, seg_logits=real[:, :1])

    out = tracking._rolled_pairs(forward, rgb, rgb + 10, render_geom=geom)
    torch.testing.assert_close(out["feat_real"], rgb)
    torch.testing.assert_close(out["feat_render"], rgb + 10)
    torch.testing.assert_close(out["seg_logits"], rgb[:, :1])
    assert out["score_logit"].tolist() == [4., 3.]


def test_multiview_retry_prefers_lower_residual_over_confidence(monkeypatch):
    pipe = SimpleNamespace(device=torch.device("cpu"), meshes={1: SimpleNamespace(diameter=100.)},
                           min_pnp_views=2, ransac_thresh_crop_px=4.)
    pads = []

    def match(pipeline, images, Ks, pairs, pad, chunk, *, retry):
        pads.append((pad, retry))
        return [tracking.Match(np.zeros((8, 2)), np.zeros((8, 3)), 1., 3. if pad is None else 2.)
                for _ in pairs]

    def solve(uv, xyz, Ks, Ts, R, t, **kwargs):
        error = 2.5 if len(pads) == 1 else 1.
        return SimpleNamespace(success=True, R=R, t=t, inlier_mask=np.ones(16, bool), reproj_error_px=error)

    monkeypatch.setattr(tracking, "paired_matches", match)
    monkeypatch.setattr(tracking, "solve_mv_pnp", solve)
    seed = tracking.TrackSeed(1, np.eye(3), np.array([0., 0., 700.]))
    result, = tracking.track_poses(pipe, [np.zeros((4, 4, 3))] * 2, [np.eye(3)] * 2, [np.eye(4)] * 2, [seed])
    assert pads == [(None, False), (1.65, True)]
    assert result.rescued and not result.high_residual and result.logit == 2.
    assert result.view_inliers == [8, 8]


def test_tracking_warms_dynamic_batch_and_bypasses_other_layouts(monkeypatch):
    calls = []
    compile_fn = torch.compile

    def backend(graph, inputs):
        calls.append("compile")

        def run(*args):
            calls.append("run")
            return graph(*args)
        return run

    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compile_fn(fn, backend=backend, **kw))
    net = SimpleNamespace(parameters=lambda: iter([torch.empty(0)]), use_render_geom=False,
                          forward_paired_batch=lambda x, y: x + y)
    forward = tracking.warmup_tracking(net, 8, 16)
    assert calls == ["compile", "run"]
    with torch.inference_mode(), torch.compiler.set_stance("eager_on_recompile"):
        for n in (2, 12, 16, 17):
            rgb = torch.rand((n, 3, 8, 8))
            render = rgb.contiguous(memory_format=torch.channels_last)
            for x, y in [(rgb, render), (rgb, rgb), (render, render)]:
                torch.testing.assert_close(forward(x, y), x + y)
    assert calls == ["compile"] + ["run"] * 4


def test_eager_warmup_matches_real_and_geometry_layouts(monkeypatch):
    calls = []

    def paired(real, render, *, render_geom):
        assert torch.is_inference_mode_enabled()
        assert real.shape == render.shape == (4, 3, 32, 32)
        assert real.is_contiguous() and render.is_contiguous(memory_format=torch.channels_last)
        assert render_geom.shape == (4, 5, 32, 32) and render_geom.is_contiguous()
        calls.append(True)

    monkeypatch.setattr(torch, "compile", lambda *a, **kw: pytest.fail("compilation disabled"))
    net = SimpleNamespace(parameters=lambda: iter([torch.empty(0)]), use_render_geom=True,
                          forward_paired_batch=paired)
    assert tracking.warmup_tracking(net, 32, 4, compile_model=False) is paired
    assert calls == [True]


def test_compile_once_and_fallback(monkeypatch):
    attempts = []

    def compile_fn(forward, mode, fullgraph):
        attempts.append(mode)
        raise RuntimeError("unsupported")

    monkeypatch.setattr(torch, "compile", compile_fn)
    x = torch.tensor([1.])
    with pytest.warns(RuntimeWarning, match="unsupported"):
        forward, output = tracking.warmup_forward(torch.add, x, x, compile_model=True)
        assert output.item() == 2
    assert forward(x, x).item() == 2
    assert forward(x.repeat(2), x.repeat(2)).tolist() == [2, 2]
    assert attempts == ["default"]


def test_cad_features_reused_by_content_across_scene_ids(tmp_path):
    calls = []

    def build(renderer, meshes):
        calls.append(list(meshes))
        value = torch.full((1, 2, 3), float(len(calls)))
        return dict(global_feats=value, spatial_feats=value.clone())

    matcher = SimpleNamespace(device="cpu", dino=torch.nn.Linear(1, 1), templates=np.arange(2),
                              spatial_grid=7, build_cad_bank=build)
    mesh = SimpleNamespace(vertices=torch.zeros(2, 3), faces=torch.ones(1, 3), vertex_normals=None,
                           diameter=3., vertex_colors=None, uvs=None, texture=torch.ones(2, 2))
    cached_rgb_bank(matcher, None, {1: mesh}, tmp_path, "v1")
    assert cached_rgb_bank(matcher, None, {3: mesh}, tmp_path, "v1")["obj_ids"] == [3]
    mesh.texture.zero_()
    cached_rgb_bank(matcher, None, {2: mesh}, tmp_path, "v1")
    cached_rgb_bank(matcher, None, {2: mesh}, tmp_path, "v2")
    assert calls == [[1], [2], [2]]
