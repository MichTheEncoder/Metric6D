"""SO(3) coverage, ray geometry, instance association and orientation consensus."""

import numpy as np
import pytest

Rotation = pytest.importorskip("scipy.spatial.transform").Rotation
from scipy.spatial import cKDTree

from metric6d.objgen import (
    compute_ray_rotation_correction,
    geodesic_angle_deg,
    multi_view_generate,
    rotation_nms_topk,
    sample_icosahedron_views,
    sample_so3_templates,
    single_view_generate,
)


def test_templates():
    prior = sample_icosahedron_views()
    templates = sample_so3_templates()
    assert prior.shape == (12, 3, 3) and prior.dtype == np.float32
    assert np.unique(prior[:, 2, :], axis=0).shape[0] == 12
    assert templates.shape == (5140, 3, 3)
    for R in (prior, templates):
        np.testing.assert_allclose(np.linalg.det(R), 1, atol=1e-6)
        assert np.max(np.abs(R @ R.transpose(0, 2, 1) - np.eye(3))) < 1e-6
    q = Rotation.from_matrix(templates).as_quat()
    np.testing.assert_allclose(q.T @ q / len(q), np.eye(4) / 4, atol=1e-3)
    probes = Rotation.random(10000, random_state=1).as_quat()
    distance, _ = cKDTree(np.vstack((q, -q))).query(probes)
    assert np.rad2deg(4 * np.arcsin(distance.max() / 2)) < 15


def test_single_view():
    K = np.array([[800, 0, 320], [0, 1250, 240], [0, 0, 1.0]])
    boxes = np.array([[370, 175, 430, 255]])
    angles = np.array([1, 0, 50, 120, 180, 240])[:, None]
    templates = Rotation.from_euler("z", angles, degrees=True).as_matrix()
    scores = np.array([0.91, 1, 0.8, 0.7, 0.6, 0.4])
    indices = rotation_nms_topk(templates, scores, 5)
    np.testing.assert_array_equal(indices, [1, 2, 3, 4, 5])
    (obj,) = single_view_generate(boxes, [0.8], [scores], templates, K, 100)
    np.testing.assert_allclose(obj["t"], [100, -20, 1000])
    ray = obj["t"] / np.linalg.norm(obj["t"])
    np.testing.assert_allclose(obj["rotations"][0, :, 2], ray)
    np.testing.assert_allclose(compute_ray_rotation_correction(320, 240, K), np.eye(3))
    assert obj["rotations"].shape == (5, 3, 3)


def _rig():
    rng = np.random.default_rng(22)
    templates = sample_so3_templates()
    objects = np.array([[-130, 20, 800], [115, -60, 970]])
    truth = Rotation.from_euler("xyz", [[179, 3, 7], [25, -25, -5]], degrees=True).as_matrix()
    detections, intrinsics, extrinsics = [], [], []
    for v, center in enumerate([[-200, 0, 0], [180, 30, 0], [0, -170, 15], [0, 210, 10]]):
        K = np.array([[1200, 0, 640], [0, 1200, 480], [0, 0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec([0.03 * v, -0.06 * v, 0.07 * v]).as_matrix()
        T[:3, 3] = -T[:3, :3] @ center
        boxes, dists = [], []
        for point, R in zip(objects, truth):
            p = K @ (T[:3, :3] @ point + T[:3, 3])
            uv = p[:2] / p[2] + rng.normal(0, 0.15, 2)
            half = 1200 * 100 / p[2] / np.sqrt(8)
            boxes.append(np.r_[uv - half, uv + half])
            target = compute_ray_rotation_correction(*uv, K).T @ T[:3, :3] @ R
            dist = np.exp(-0.5 * (geodesic_angle_deg(templates, target) / 9) ** 2)
            # Each camera's strongest individual mode is wrong and inconsistent.
            dist[200 * v] = 1.0
            dists.append(dist)
        boxes.append(
            [[10, 15, 90, 95], [900, 30, 980, 110], [700, 850, 780, 930], [1110, 680, 1190, 760]][v]
        )
        dists.append(rng.random(len(templates)))
        order = rng.permutation(3)
        detections.append(
            {
                "bboxes_xyxy": np.array(boxes)[order],
                "scores": np.array([0.9, 0.8, 0.95])[order],
                "rot_dists": np.array(dists)[order],
            }
        )
        extrinsics.append(T)
        intrinsics.append(K)
    return detections, intrinsics, extrinsics, templates, objects, truth


def test_multiview_and_vmf_consensus():
    views, Ks, Ts, templates, objects, truth = _rig()
    results = multi_view_generate(views, Ks, Ts, templates, 100)
    assert len(results) == 2
    for obj, center, R in zip(results, objects, truth):
        assert len(obj["matches"]) == 4
        assert np.linalg.norm(obj["t"] - center) < 1
        assert obj["rotations"].shape == (8, 3, 3)
        assert geodesic_angle_deg(obj["rotations"][0], R) < 10
        angles = geodesic_angle_deg(obj["rotations"][:, None], obj["rotations"])
        assert np.min(angles[np.triu_indices(8, 1)]) >= 45


def test_ghost_rejection_two_camera_and_minimum_support():
    views, Ks, Ts, templates, _, _ = _rig()
    assert len(multi_view_generate(views[:2], Ks[:2], Ts[:2], templates, 100)) == 2
    empty = {"bboxes_xyxy": [], "scores": [], "rot_dists": []}
    assert not multi_view_generate([*views[:2], empty], Ks[:3], Ts[:3], templates, 100)
    assert not multi_view_generate([views[0]] * 3, Ks[:3], [Ts[0]] * 3, templates, 100)
    # Rays intersect, but the observed apparent size is much too small.
    for view in views:
        boxes = view["bboxes_xyxy"]
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        view["bboxes_xyxy"] = np.hstack((centers - 2, centers + 2))
    assert not multi_view_generate(views, Ks, Ts, templates, 100)


def test_two_view_pairing_with_reversed_detection_confidence():
    K = np.diag([800., 800., 1.])
    centers = np.array([[-60., -5., 800.], [60., 5., 800.]])
    views, poses = [], []
    for dx, scores in ((200., [0.86, 0.84]), (-200., [0.84, 0.86])):
        T = np.eye(4)
        T[0, 3] = dx
        poses.append(T)
        uv = centers[:, :2] + [dx, 0.]
        views.append(dict(bboxes_xyxy=np.hstack([uv - 35, uv + 35]),
                          scores=np.array(scores), rot_dists=np.ones((2, 1))))
    results = multi_view_generate(views, [K, K], poses, np.eye(3)[None], 100)
    assert len(results) == 2
    for obj in results:
        (_, i), (_, j) = obj["matches"]
        assert i == j
        np.testing.assert_allclose(obj["t"], centers[i], atol=1e-4)


def test_3d_nms_removes_duplicate_instance():
    views, Ks, Ts, templates, _, _ = _rig()
    for view in views:
        index = np.flatnonzero(view["scores"] == 0.9)[0]
        for key, values in view.items():
            view[key] = np.concatenate((values, values[[index]]))
        view["scores"][-1] = 0.7
        view["bboxes_xyxy"][-1] += [1, 0, 1, 0]
    args = (views, Ks, Ts, templates, 100)
    raw = multi_view_generate(*args, nms_3d_ratio=0, top_n_per_view=25)
    kept = multi_view_generate(*args, top_n_per_view=25)
    assert len(raw) == 3 and len(kept) == 2
    assert all(obj["score"] > 0.7 for obj in kept)
