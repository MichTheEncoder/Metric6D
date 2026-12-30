"""Robust absolute object pose from calibrated, undistorted pixel observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    import poselib
except (ImportError, OSError):
    poselib = None

Pose = tuple[NDArray, NDArray]


@dataclass
class PnPResult:
    """Mask follows input view/point order. Error is mean inlier L2 distance."""

    R: NDArray
    t: NDArray
    num_inliers: int
    inlier_mask: NDArray
    reproj_error_px: float
    success: bool


@dataclass
class _View:
    uv: NDArray
    xyz: NDArray
    K: NDArray
    T: NDArray


def _poselib_cameras(views: list[_View]) -> tuple[list[dict], list]:
    cameras, extrinsics = [], []
    for view in views:
        K = view.K
        cameras.append(
            {
                "model": "PINHOLE",
                "width": max(1, round(2 * K[0, 2])),
                "height": max(1, round(2 * K[1, 2])),
                "params": [float(K[i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2))],
            }
        )
        if len(views) > 1:
            camera = poselib.CameraPose()
            camera.R = view.T[:3, :3]
            camera.t = view.T[:3, 3]
            extrinsics.append(camera)
    return cameras, extrinsics


def _poselib_seed(
    views: list[_View], threshold: float, cameras: list[dict] | None = None,
    extrinsics: list | None = None,
) -> Pose | None:
    """Adapt both PoseLib option conventions. Never rely on its inlier layout."""
    if poselib is None:
        return None
    try:
        if cameras is None or extrinsics is None:
            cameras, extrinsics = _poselib_cameras(views)
        defaults = getattr(poselib, "RansacOptions", dict)()
        key = "max_error" if "max_error" in defaults else "max_reproj_error"
        opts = {key: threshold, "max_iterations": 500}
        bopt = {"loss_type": "HUBER", "loss_scale": float(threshold / 2), "max_iterations": 25}
        if len(views) == 1:
            view = views[0]
            pose, _ = poselib.estimate_absolute_pose(view.uv, view.xyz, cameras[0], opts, bopt)
        else:
            pose, _ = poselib.estimate_generalized_absolute_pose(
                [v.uv for v in views], [v.xyz for v in views], extrinsics, cameras, opts, bopt
            )
        R = np.asarray(pose.R() if callable(pose.R) else pose.R, dtype=float).reshape(3, 3)
        t = np.asarray(pose.t, dtype=float).reshape(3)
        if len(views) == 1:
            return _to_world(R, t, views[0].T)
        return R, t
    except (AttributeError, TypeError, RuntimeError, ValueError, IndexError):
        # Missing generalized solver, incompatible binding, or degenerate sample.
        return None


def _poselib_refine(
    pose: Pose, views: list[_View], mask: NDArray, delta: float,
    cameras: list[dict], extrinsics: list,
) -> Pose | None:
    """Fast C++ analytic-Jacobian Huber LM via PoseLib."""
    if poselib is None:
        return None
    try:
        bopt = {"loss_type": "HUBER", "loss_scale": float(delta), "max_iterations": 30}
        if len(views) == 1:
            v = views[0]
            p0 = poselib.CameraPose()
            p0.R = v.T[:3, :3] @ pose[0]
            p0.t = v.T[:3, :3] @ pose[1] + v.T[:3, 3]
            out, _ = poselib.refine_absolute_pose(v.uv[mask], v.xyz[mask], p0, cameras[0], bopt)
            R = np.asarray(out.R() if callable(out.R) else out.R, dtype=float).reshape(3, 3)
            t = np.asarray(out.t, dtype=float).reshape(3)
            return _to_world(R, t, v.T)
        uvs, xyzs, cams, exts = [], [], [], []
        offset = 0
        for idx, v in enumerate(views):
            end = offset + len(v.uv)
            m = mask[offset:end]
            offset = end
            if m.any():
                uvs.append(v.uv[m])
                xyzs.append(v.xyz[m])
                cams.append(cameras[idx])
                exts.append(extrinsics[idx])
        if not uvs:
            return None
        p0 = poselib.CameraPose()
        p0.R = pose[0]
        p0.t = pose[1]
        out, _ = poselib.refine_generalized_absolute_pose(uvs, xyzs, p0, exts, cams, bopt)
        R = np.asarray(out.R() if callable(out.R) else out.R, dtype=float).reshape(3, 3)
        t = np.asarray(out.t, dtype=float).reshape(3)
        return R, t
    except (AttributeError, TypeError, RuntimeError, ValueError, IndexError):
        return None


def _to_world(R: NDArray, t: NDArray, T: NDArray) -> Pose:
    inv = T[:3, :3].T
    return inv @ R, inv @ (t - T[:3, 3])


def _opencv_seed(v: _View, threshold: float, iterations: int = 500) -> Pose | None:
    if len(v.uv) < 4:
        return None
    try:
        ok, rvec, t, _ = cv2.solvePnPRansac(
            v.xyz,
            v.uv,
            v.K,
            None,
            iterationsCount=iterations,
            reprojectionError=threshold,
            confidence=0.999,
            flags=cv2.SOLVEPNP_AP3P,
        )
        if ok:
            return _to_world(cv2.Rodrigues(rvec)[0], t.ravel(), v.T)
    except cv2.error:
        pass
    return None


def _sparse_rig_seed(xyz: NDArray, uv: NDArray, P: NDArray) -> Pose | None:
    """Linear non-central camera initialization if no view supports P3P RANSAC.

    Each pixel gives two planes in world coordinates. Fit an affine object
    transform to the planes, project its linear part onto SO(3), then solve
    again for translation with the rotation constrained.
    """
    planes = P[:, :2] - uv[:, :, None] * P[:, 2:]
    normals = planes[:, :, :3].reshape(-1, 3)
    offset = -planes[:, :, 3].ravel()
    system = np.einsum("nki,nj->nkij", planes[:, :, :3], xyz).reshape(-1, 9)
    affine, _, rank, _ = np.linalg.lstsq(np.column_stack((system, normals)), offset, rcond=None)
    if rank < 12:
        return None
    u, _, vt = np.linalg.svd(affine[:9].reshape(3, 3))
    u[:, -1] *= np.linalg.det(u @ vt)
    R = u @ vt
    t = np.linalg.lstsq(normals, offset - system @ R.ravel(), rcond=None)[0]
    return R, t


def _refine(pose: Pose, xyz: NDArray, uv: NDArray, projection: NDArray, delta: float) -> Pose:
    """LM on a vector residual whose squared norm equals the radial Huber loss."""

    def residual(x: NDArray) -> NDArray:
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        diff = _residuals((R, x[3:]), xyz, uv, projection)
        norm = np.linalg.norm(diff, axis=1, keepdims=True)
        ratio = delta / np.maximum(norm, delta)
        return (diff * np.sqrt(ratio * (2 - ratio))).ravel()

    x0 = np.r_[Rotation.from_matrix(pose[0]).as_rotvec(), pose[1]]
    result = least_squares(residual, x0, method="lm", x_scale="jac", max_nfev=150)
    return Rotation.from_rotvec(result.x[:3]).as_matrix(), result.x[3:]


def _residuals(pose: Pose, xyz: NDArray, uv: NDArray, P: NDArray) -> NDArray:
    world = xyz @ pose[0].T + pose[1]
    camera = np.einsum("nij,nj->ni", P[:, :, :3], world) + P[:, :, 3]
    z = camera[:, 2:]
    return np.where(z > 0, camera[:, :2] / np.maximum(z, 1e-12) - uv, 1e6)


def solve_mv_pnp(
    views_pts_2d: Sequence[NDArray],
    views_pts_3d: Sequence[NDArray],
    views_K: Sequence[NDArray],
    views_T_cw: Sequence[NDArray],
    init_R: NDArray | None = None,
    init_t: NDArray | None = None,
    ransac_thresh_px: float = 4.0,
    min_inliers: int = 6,
    *,
    prefer_init_lm: bool = False,
    min_views: int = 1,
) -> PnPResult:
    """Estimate object -> world. Extrinsics are world -> camera, in CAD units.

    PoseLib's generalized RANSAC and/or per-view OpenCV seeds are scored
    jointly. Invalid points are excluded but retain their mask positions.
    With min_views > 1, each required camera must contribute at least
    min_inliers inliers. Failure preserves the provided initialization.
    """
    if ransac_thresh_px <= 0 or min_inliers < 3 or min_views < 1:
        raise ValueError("Expected positive threshold, at least three inliers and at least one view")
    if (init_R is None) != (init_t is None):
        raise ValueError("Supply both init_R and init_t")
    initial = (
        (np.eye(3), np.zeros(3))
        if init_R is None
        else (
            np.asarray(init_R, dtype=float).reshape(3, 3),
            np.asarray(init_t, dtype=float).reshape(3),
        )
    )
    views, valid = [], []
    for points, objects, K, T in zip(views_pts_2d, views_pts_3d, views_K, views_T_cw, strict=True):
        uv = np.asarray(points, dtype=float).reshape(-1, 2)
        xyz = np.asarray(objects, dtype=float).reshape(-1, 3)
        if len(uv) != len(xyz):
            raise ValueError("Point counts differ within a view")
        keep = np.isfinite(uv).all(1) & np.isfinite(xyz).all(1)
        valid.append(keep)
        if keep.any():
            views.append(_View(uv[keep], xyz[keep], np.asarray(K, float), np.asarray(T, float)))
    valid = np.concatenate(valid) if valid else np.zeros(0, bool)
    failure = PnPResult(*initial, 0, np.zeros_like(valid), np.inf, False)
    if valid.sum() < min_inliers:
        return failure
    if min_views > 1 and sum(len(v.uv) >= min_inliers for v in views) < min_views:
        return failure
    splits = np.cumsum([len(v.uv) for v in views])[:-1] if min_views > 1 else None

    def supported(mask):
        return splits is None or sum(part.sum() >= min_inliers for part in np.split(mask, splits)) >= min_views

    xyz = np.concatenate([v.xyz for v in views])
    if np.linalg.matrix_rank(xyz - xyz.mean(0)) < 2:
        return failure
    uv = np.concatenate([v.uv for v in views])
    P = np.concatenate([np.repeat((v.K @ v.T[:3])[None], len(v.uv), axis=0) for v in views])

    def errors(pose: Pose) -> NDArray:
        return np.linalg.norm(_residuals(pose, xyz, uv, P), axis=1)

    def consensus(mask):
        return supported(mask), int(mask.sum())

    def quality(err: NDArray) -> tuple[bool, int, float]:
        inside = err <= ransac_thresh_px
        return (*consensus(inside), -float(err[inside].sum()))

    cameras, extrinsics = _poselib_cameras(views) if poselib is not None else ([], [])
    if prefer_init_lm and init_R is not None:
        # Tracking fast path: refine directly from the temporal prior with Huber-LM (~0.2 ms),
        # bypassing 500-iteration RANSAC whenever consensus is strong and automatically falling
        # back to full RANSAC when the prior is far off or outlier-dominated.
        err0 = errors(initial)
        wide_mask = err0 <= max(ransac_thresh_px * 4.5, 24.0)
        # A dense but offset camera can pull a good prior away from the other
        # views even with Huber loss. Restrict only the local solve, and only
        # when enough cameras independently agree with the prediction.
        trusted = None
        if min_views > 1 and len(views) > min_views:
            parts = np.split(err0 <= ransac_thresh_px, splits)
            agree = [p.sum() >= max(min_inliers, len(p) / 2) for p in parts]
            if min_views <= sum(agree) < len(views):
                trusted = np.repeat(agree, [len(p) for p in parts])
                wide_mask &= trusted

        def local_errors(pose):
            err = errors(pose)
            if trusted is not None:
                err[~trusted] = ransac_thresh_px + 1.
            return err

        seed_mask = wide_mask if int(wide_mask.sum()) >= min_inliers else np.ones(len(uv), dtype=bool)
        lm_pose = (
            _poselib_refine(initial, views, seed_mask, ransac_thresh_px / 2, cameras, extrinsics)
            if poselib is not None
            else None
        )
        if lm_pose is None:
            lm_pose = _refine(initial, xyz[seed_mask], uv[seed_mask], P[seed_mask], ransac_thresh_px / 2)
        if (
            lm_pose is not None
            and np.isfinite(lm_pose[0]).all()
            and np.isfinite(lm_pose[1]).all()
            and np.isclose(np.linalg.det(lm_pose[0]), 1.0)
        ):
            best = lm_pose
            err = local_errors(best)
            for _ in range(2):
                mask = err <= ransac_thresh_px
                if mask.sum() < min_inliers or np.linalg.matrix_rank(xyz[mask] - xyz[mask].mean(0)) < 2:
                    break
                refined = (
                    _poselib_refine(best, views, mask, ransac_thresh_px / 2, cameras, extrinsics)
                    if poselib is not None
                    else None
                )
                if refined is None:
                    refined = _refine(best, xyz[mask], uv[mask], P[mask], ransac_thresh_px / 2)
                updated = local_errors(refined)
                if not np.isfinite(updated).all() or consensus(updated <= ransac_thresh_px) < consensus(mask):
                    break
                best, err = refined, updated
                if np.array_equal(mask, err <= ransac_thresh_px):
                    break
            mask = err <= ransac_thresh_px
            n_in = int(mask.sum())
            min_fast_inliers = max(min_inliers, min(16, int(0.30 * len(uv))))
            if (n_in >= min_fast_inliers and supported(mask)
                    and np.linalg.matrix_rank(xyz[mask] - xyz[mask].mean(0)) >= 2):
                full_mask = np.zeros_like(valid)
                full_mask[valid] = mask
                return PnPResult(*best, n_in, full_mask, float(err[mask].mean()), True)

    seeds = [_poselib_seed(views, ransac_thresh_px, cameras, extrinsics)]
    if init_R is not None:
        seeds.append(initial)

    def _valid_candidates(items):
        return [
            s
            for s in items
            if s is not None
            and np.isfinite(s[0]).all()
            and np.isfinite(s[1]).all()
            and np.isclose(np.linalg.det(s[0]), 1)
        ]

    candidates = _valid_candidates(seeds)
    qualified, best_inliers = max((consensus(errors(s) <= ransac_thresh_px) for s in candidates),
                                  default=(False, 0))
    # Skip expensive per-view OpenCV RANSAC when PoseLib already found a clear inlier set;
    # on fallback with PoseLib installed, only try top-2 views (200 iters) to avoid wasting
    # thousands of OpenCV RANSAC iterations on pure-outlier background ghosts.
    if poselib is None:
        candidates.extend(_valid_candidates(_opencv_seed(v, ransac_thresh_px, 500) for v in views))
    elif not qualified or best_inliers < max(min_inliers, 12):
        top_views = sorted(views, key=lambda v: -len(v.uv))[:2]
        candidates.extend(_valid_candidates(_opencv_seed(v, ransac_thresh_px, 200) for v in top_views))
    if not candidates and len(views) > 1 and len(xyz) >= 6:
        sparse = _sparse_rig_seed(xyz, uv, P)
        if sparse is not None:
            candidates.append(_refine(sparse, xyz, uv, P, ransac_thresh_px / 2))
    if not candidates:
        return failure
    best = max(candidates, key=lambda s: quality(errors(s)))
    err = errors(best)
    for _ in range(3):
        mask = err <= ransac_thresh_px
        if mask.sum() < min_inliers or np.linalg.matrix_rank(xyz[mask] - xyz[mask].mean(0)) < 2:
            return failure
        refined = (
            _poselib_refine(best, views, mask, ransac_thresh_px / 2, cameras, extrinsics)
            if poselib is not None else None
        )
        if refined is None:
            refined = _refine(best, xyz[mask], uv[mask], P[mask], ransac_thresh_px / 2)
        updated = errors(refined)
        if not np.isfinite(updated).all() or consensus(updated <= ransac_thresh_px) < consensus(mask):
            break
        best, err = refined, updated
        if np.array_equal(mask, err <= ransac_thresh_px):
            break
    mask = err <= ransac_thresh_px
    if not supported(mask):
        return failure
    full_mask = np.zeros_like(valid)
    full_mask[valid] = mask
    return PnPResult(*best, int(mask.sum()), full_mask, float(err[mask].mean()), True)


def solve_pnp_single(
    pts_2d: NDArray,
    pts_3d: NDArray,
    K: NDArray,
    init_R: NDArray | None = None,
    init_t: NDArray | None = None,
    ransac_thresh_px: float = 4.0,
    min_inliers: int = 6,
    *,
    prefer_init_lm: bool = False,
) -> PnPResult:
    """Estimate object -> camera using the same consensus/refinement as MV-PnP."""
    return solve_mv_pnp(
        [pts_2d], [pts_3d], [K], [np.eye(4)], init_R, init_t, ransac_thresh_px, min_inliers,
        prefer_init_lm=prefer_init_lm,
    )
