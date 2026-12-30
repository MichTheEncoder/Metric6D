"""Synthetic metric pose tests with independent cameras and gross mismatches."""

import numpy as np
import pytest

pytest.importorskip("cv2")
Rotation = pytest.importorskip("scipy.spatial.transform").Rotation

from metric6d.refiner import mv_pnp, solve_mv_pnp, solve_pnp_single


@pytest.mark.parametrize("n_views", [1, 4])
@pytest.mark.parametrize("backend", ["opencv", "poselib"])
def test_metric_pose(n_views, backend, monkeypatch):
    if backend == "opencv":
        monkeypatch.setattr(mv_pnp, "poselib", None)
    elif mv_pnp.poselib is None:
        pytest.skip("PoseLib not installed")
    else:
        # A binding mismatch must not silently turn this into a fallback test.
        monkeypatch.setattr(mv_pnp, "_opencv_seed", lambda *_: None)

    rng = np.random.default_rng(315)
    R = Rotation.from_rotvec([0.21, -0.32, 0.45]).as_matrix()
    t = np.array([34.0, -41.0, 750.0])  # mm
    uv, xyz, intrinsics, extrinsics = [], [], [], []
    for i in range(n_views):
        K = np.array([[1320 + i * 30, 0, 630], [0, 1290, 505], [0, 0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec([0.03 * i, 0.1 * i, -0.07 * i]).as_matrix()
        T[:3, 3] = [-88 * i, 24 * i, 13 * i]
        X = rng.uniform(-60, 60, (200, 3))
        cam = (X @ R.T + t) @ T[:3, :3].T + T[:3, 3]
        p = cam @ K.T
        pixels = p[:, :2] / p[:, 2:] + rng.normal(0, 0.35, (len(X), 2))
        pixels[::5] += rng.uniform(30, 200, (40, 2))
        uv.append(pixels)
        xyz.append(X)
        intrinsics.append(K)
        extrinsics.append(T)

    if n_views == 1:
        result = solve_pnp_single(uv[0], xyz[0], intrinsics[0])
    else:
        result = solve_mv_pnp(uv, xyz, intrinsics, extrinsics)
    assert result.success
    assert result.num_inliers == n_views * 160
    np.testing.assert_array_equal(result.inlier_mask, np.arange(200 * n_views) % 5 != 0)
    assert result.reproj_error_px < 0.6
    assert np.linalg.norm(result.t - t) < 0.5
    assert np.rad2deg(Rotation.from_matrix(result.R @ R.T).magnitude()) < 0.5


@pytest.mark.parametrize("prefer_lm", [True, False])
def test_minimum_camera_support_before_and_after_pnp(prefer_lm):
    K = np.diag([900., 900., 1.])
    T = np.eye(4)
    T[0, 3] = -100.
    X = np.random.default_rng(9).uniform(-50., 50., (40, 3))
    t = np.array([0., 0., 700.])
    pixels = []
    for offset in (np.zeros(3), T[:3, 3]):
        projected = (X + t + offset) @ K.T
        pixels.append(projected[:, :2] / projected[:, 2:])

    def solve(side):
        return solve_mv_pnp([pixels[0], side], [X, X[:len(side)]], [K, K], [np.eye(4), T],
                            np.eye(3), t, min_views=2, prefer_init_lm=prefer_lm)

    assert solve(pixels[1][:6]).success
    assert not solve(pixels[1][:5]).success
    # Enough matches, but only one of the cameras actually agrees with the solution.
    outliers = pixels[1].copy()
    outliers[5:] += 200.
    assert not solve(outliers).success


def test_invalid_matches_keep_initial_pose():
    t = np.array([0, 0, 600])
    R = np.eye(3)
    pixels = np.ones((6, 2))
    pixels[1, 0] = np.nan
    result = solve_pnp_single(pixels, np.ones((6, 3)), np.eye(3), R, t)
    assert not result.success and result.num_inliers == 0
    np.testing.assert_array_equal(result.R, R)
    np.testing.assert_array_equal(result.t, t)
    assert len(result.inlier_mask) == 6 and not result.inlier_mask.any()
    assert not solve_mv_pnp([], [], [], []).success


def test_fast_prior_uses_consistent_cameras_and_recovers_after_motion():
    K = np.diag([950., 950., 1.])
    xyz = np.random.default_rng(1).uniform(-50., 50., (80, 3))
    Ts = np.tile(np.eye(4), (3, 1, 1))
    Ts[:, 0, 3] = [-120., 0., 120.]
    t = np.array([0., 0., 700.])
    uvz = (xyz + t + Ts[:, None, :3, 3]) @ K.T
    uv = uvz[..., :2] / uvz[..., 2:]
    uv[0, :, 1] += 7.
    result = solve_mv_pnp(uv, [xyz] * 3, [K] * 3, Ts, np.eye(3), t + [.2, .2, 0.],
                          min_views=2, prefer_init_lm=True)
    assert result.success
    np.testing.assert_array_equal(result.inlier_mask.reshape(3, -1).sum(1), [0, 80, 80])
    np.testing.assert_allclose(result.t, t, atol=1e-4)
    # A stale prior cannot pin the result or suppress newly visible cameras.
    uv[0, :, 1] -= 7.
    result = solve_mv_pnp(uv, [xyz] * 3, [K] * 3, Ts, np.eye(3), t + [12., 0., 0.],
                          min_views=2, prefer_init_lm=True)
    assert result.success and result.num_inliers == 240
    np.testing.assert_allclose(result.t, t, atol=1e-4)


def test_multiview_consensus_outranks_denser_single_camera(monkeypatch):
    rng = np.random.default_rng(2)
    K = np.diag([950., 950., 1.])
    Ts = np.tile(np.eye(4), (3, 1, 1))
    Ts[:, 0, 3] = [-120., 0., 120.]
    t = np.array([0., 0., 700.])
    wrong = t + [50., 0., 0.]
    points = [rng.uniform(-50., 50., (n, 3)) for n in (90, 20, 20)]
    uv = []
    for i, xyz in enumerate(points):
        proj = (xyz + (wrong if i == 0 else t) + Ts[i, :3, 3]) @ K.T
        uv.append(proj[:, :2] / proj[:, 2:])
    monkeypatch.setattr(mv_pnp, "_poselib_seed", lambda *_: (np.eye(3), wrong))
    result = solve_mv_pnp(uv, points, [K] * 3, Ts, np.eye(3), t, min_views=2)
    assert result.success and result.num_inliers == 40
    np.testing.assert_allclose(result.t, t, atol=1e-4)


def test_nonidentity_single_rig_camera_and_empty_view():
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", 20, degrees=True).as_matrix()
    T[:3, 3] = [30, 17, 600]
    K = np.diag([900.0, 900, 1])
    X = np.random.default_rng(1).normal(size=(35, 3)) * 50
    uvz = (X @ T[:3, :3].T + T[:3, 3]) @ K.T
    uv = uvz[:, :2] / uvz[:, 2:]
    uv[2] = np.nan
    result = solve_mv_pnp([[], uv], [[], X], [K, K], [np.eye(4), T])
    assert result.success and not result.inlier_mask[2]
    np.testing.assert_allclose(result.R, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(result.t, 0, atol=1e-6)


def test_sparse_rig_without_poselib(monkeypatch):
    """Two correspondences per view cannot initialize any individual camera."""
    monkeypatch.setattr(mv_pnp, "poselib", None)
    rng = np.random.default_rng(37)
    xyz = rng.normal(size=(4, 2, 3)) * 50
    K = np.diag([1100.0, 1100.0, 1.0])
    Ts = np.tile(np.eye(4), (4, 1, 1))
    Ts[:, :3, 3] = rng.normal(size=(4, 3)) * 100
    R = Rotation.from_rotvec([0.3, -0.6, 0.4]).as_matrix()
    t = np.array([40.0, 20.0, 650.0])
    pixels = (xyz @ R.T + t + Ts[:, None, :3, 3]) @ K.T
    uv = pixels[..., :2] / pixels[..., 2:] + rng.normal(0, 0.05, (4, 2, 2))
    result = solve_mv_pnp(uv, xyz, [K] * 4, Ts)
    assert result.success and result.num_inliers == 8
    assert np.linalg.norm(result.t - t) < 0.5
    assert np.rad2deg(Rotation.from_matrix(result.R @ R.T).magnitude()) < 0.5


def test_incompatible_poselib_falls_back(monkeypatch):
    class IncompatibleBinding:
        @staticmethod
        def estimate_absolute_pose(uv, xyz, camera, options, bundle):
            assert camera["model"] == "PINHOLE"
            assert camera["params"] == [1000.0, 990.0, 320.0, 240.0]
            raise TypeError("Unsupported camera binding")

    monkeypatch.setattr(mv_pnp, "poselib", IncompatibleBinding)
    K = np.array([[1000.0, 0, 320], [0, 990.0, 240], [0, 0, 1.0]])
    X = np.random.default_rng(44).uniform(-50, 50, (25, 3))
    t = np.array([10.0, 15.0, 600.0])
    p = (X + t) @ K.T
    result = solve_pnp_single(p[:, :2] / p[:, 2:], X, K)
    assert result.success
    np.testing.assert_allclose(result.t, t, atol=1e-6)


def test_prefer_init_lm_bypasses_ransac_and_falls_back_on_bad_prior(monkeypatch):
    rng = np.random.default_rng(99)
    R_gt = Rotation.from_rotvec([0.25, -0.35, 0.40]).as_matrix()
    t_gt = np.array([25.0, -30.0, 650.0])
    K = np.array([[950.0, 0.0, 480.0], [0.0, 950.0, 270.0], [0.0, 0.0, 1.0]])
    X = rng.uniform(-60.0, 60.0, (160, 3))
    cam = X @ R_gt.T + t_gt
    p = cam @ K.T
    uv = p[:, :2] / p[:, 2:] + rng.normal(0, 0.4, (len(X), 2))
    uv[:24] += rng.uniform(40.0, 150.0, (24, 2))  # 15% gross outliers

    ransac_calls = []
    orig_seed = mv_pnp._poselib_seed
    orig_cv = mv_pnp._opencv_seed

    def _spy_seed(*args, **kwargs):
        ransac_calls.append("poselib")
        return orig_seed(*args, **kwargs)

    def _spy_cv(*args, **kwargs):
        ransac_calls.append("opencv")
        return orig_cv(*args, **kwargs)

    monkeypatch.setattr(mv_pnp, "_poselib_seed", _spy_seed)
    monkeypatch.setattr(mv_pnp, "_opencv_seed", _spy_cv)

    # 1. Realistic frame-to-frame prior (~5 deg, ~8 mm off) -> must solve via LM without RANSAC.
    R_init = Rotation.from_euler("xyz", [4.0, -3.0, 2.5], degrees=True).as_matrix() @ R_gt
    t_init = t_gt + np.array([6.0, -5.0, 4.0])
    res_fast = solve_pnp_single(uv, X, K, R_init, t_init, ransac_thresh_px=4.0, prefer_init_lm=True)
    assert res_fast.success and res_fast.num_inliers >= 130
    assert ransac_calls == []
    assert np.linalg.norm(res_fast.t - t_gt) < 1.5
    assert np.rad2deg(Rotation.from_matrix(res_fast.R @ R_gt.T).magnitude()) < 0.8

    # 2. Wildly wrong prior + 65% gross outliers -> LM cannot converge, must fall back to RANSAC and recover pose.
    uv_hard = uv.copy()
    uv_hard[:104] = rng.uniform(0.0, 960.0, (104, 2))  # 65% gross outliers, 56 clean inliers
    R_bad = Rotation.from_euler("xyz", [175.0, -120.0, 90.0], degrees=True).as_matrix() @ R_gt
    t_bad = t_gt + np.array([250.0, -200.0, 300.0])
    res_fb = solve_pnp_single(uv_hard, X, K, R_bad, t_bad, ransac_thresh_px=4.0, prefer_init_lm=True)
    assert res_fb.success and res_fb.num_inliers >= 50
    assert len(ransac_calls) >= 1
    assert np.linalg.norm(res_fb.t - t_gt) < 2.0
    assert np.rad2deg(Rotation.from_matrix(res_fb.R @ R_gt.T).magnitude()) < 1.0
