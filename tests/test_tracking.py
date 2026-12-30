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

    def match(pipeline, images, Ks, pairs, pad, chunk):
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


def test_compile_once_and_fallback(monkeypatch):
    attempts = []

    def compile_fn(forward, mode):
        attempts.append(mode)
        raise RuntimeError("unsupported")

    monkeypatch.setattr(torch, "compile", compile_fn)
    forward = tracking.CompiledPairs(torch.add)
    x = torch.tensor([1.])
    with pytest.warns(RuntimeWarning, match="unsupported"):
        assert forward(x, x).item() == 2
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
