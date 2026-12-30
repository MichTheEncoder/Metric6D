"""Convert per-CAD detections into camera or world-frame pose hypotheses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


class Detections(TypedDict):
    bboxes_xyxy: NDArray  # (M, 4)
    scores: NDArray  # (M,)
    rot_dists: NDArray  # (M, num_templates), nonnegative


class Instance(TypedDict):
    t: NDArray
    rotations: NDArray
    rotation_scores: NDArray
    score: float
    matches: list[tuple[int, int]]  # (view, detection) supporting this instance


def sample_icosahedron_views() -> NDArray:
    """Twelve object-to-camera look-at rotations with OpenCV axes."""
    phi = (1 + np.sqrt(5)) / 2
    centers = np.array(
        [np.roll([0, a, b * phi], shift) for shift in range(3) for a in (-1, 1) for b in (-1, 1)]
    )
    z = -centers / np.linalg.norm(centers, axis=1, keepdims=True)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.stack((x, np.cross(z, x), z), axis=1).astype(np.float32)


def sample_so3_templates(n_views: int = 5140) -> NDArray:
    """Super-Fibonacci spiral on S³, projected through the quaternion double cover."""
    if n_views < 1:
        raise ValueError("n_views must be positive")
    s = np.arange(n_views) + 0.5
    r, R = np.sqrt(s / n_views), np.sqrt(1 - s / n_views)
    alpha = 2 * np.pi * s / np.sqrt(2)
    beta = 2 * np.pi * s / 1.5337511687552043
    q = np.column_stack((r * np.sin(alpha), r * np.cos(alpha), R * np.sin(beta), R * np.cos(beta)))
    return Rotation.from_quat(q).as_matrix().astype(np.float32)


def geodesic_angle_deg(R1: NDArray, R2: NDArray) -> NDArray:
    """Broadcasted SO(3) distance, using atan2 for accuracy near 0 and 180 degrees."""
    relative = np.asarray(R1) @ np.swapaxes(R2, -2, -1)
    skew = relative - np.swapaxes(relative, -2, -1)
    sine = np.linalg.norm(skew, axis=(-2, -1)) / np.sqrt(8)
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arctan2(sine, cosine))


def rotation_nms_topk(
    rotations: NDArray, scores: NDArray, k: int, min_angle_deg: float = 45.0
) -> NDArray:
    """Return indices in descending score order, enforcing geodesic separation."""
    pending = np.argsort(-np.asarray(scores, float), kind="stable")
    selected = []
    while pending.size and len(selected) < k:
        i, pending = pending[0], pending[1:]
        selected.append(i)
        pending = pending[geodesic_angle_deg(rotations[pending], rotations[i]) >= min_angle_deg]
    return np.asarray(selected, dtype=int)


_SO3_COVERAGE_BANK: NDArray | None = None


def augment_rotations_for_screening(
    rotations: NDArray,
    target_k: int,
    min_angle_deg: float = 25.0,
) -> NDArray:
    """Expand initial coarse rotations with 180-deg principal flips and SO(3) coverage.

    Keeps top prior modes, injects 3 principal-axis 180-deg flips of the top-2
    prior modes (recovering 180-deg ambiguities missed by DINOv3), and fills any
    remaining slots via farthest-point sampling over SO(3) so the entire rotation
    group is covered within the refiner's attraction basin.
    """
    global _SO3_COVERAGE_BANK
    rotations = np.asarray(rotations, dtype=np.float32).reshape(-1, 3, 3)
    if len(rotations) == 0 or target_k <= 0:
        return rotations[: max(0, target_k)]

    selected: list[NDArray] = []

    def _try_add(R: NDArray, thresh: float) -> bool:
        if not selected:
            selected.append(R.astype(np.float32))
            return True
        if float(geodesic_angle_deg(np.stack(selected, axis=0), R).min()) >= thresh:
            selected.append(R.astype(np.float32))
            return True
        return False

    # 1. Keep top-6 prior modes first.
    n_head = min(len(rotations), min(6, target_k))
    for R in rotations[:n_head]:
        if len(selected) >= target_k:
            break
        _try_add(R, 1e-3)

    # 2. Inject 180-deg principal-axis flips of top-2 prior modes.
    flip_mats = (
        np.diag([1.0, -1.0, -1.0]).astype(np.float32),
        np.diag([-1.0, 1.0, -1.0]).astype(np.float32),
        np.diag([-1.0, -1.0, 1.0]).astype(np.float32),
    )
    for R in rotations[: min(2, len(rotations))]:
        for F in flip_mats:
            if len(selected) >= target_k:
                break
            _try_add(R @ F, min(22.0, min_angle_deg))

    # 3. Add remaining prior modes (up to ~2/3 of budget so SO(3) coverage always gets slots).
    prior_cap = max(len(selected), min(target_k, max(8, (2 * target_k) // 3)))
    for R in rotations[n_head:]:
        if len(selected) >= prior_cap:
            break
        _try_add(R, min_angle_deg)

    # 4. Fill remaining slots by farthest-point sampling over a uniform SO(3) grid.
    if len(selected) < target_k:
        if _SO3_COVERAGE_BANK is None:
            _SO3_COVERAGE_BANK = sample_so3_templates(256)
        bank = _SO3_COVERAGE_BANK
        min_dists = geodesic_angle_deg(bank[:, None], np.stack(selected, axis=0)[None]).min(axis=1)
        while len(selected) < target_k:
            idx = int(np.argmax(min_dists))
            if float(min_dists[idx]) < 1e-3:
                break
            cand = bank[idx]
            selected.append(cand)
            d_new = geodesic_angle_deg(bank, cand)
            min_dists = np.minimum(min_dists, d_new)

    return np.stack(selected, axis=0).astype(np.float32)


def inject_principal_flips(
    rotations: NDArray,
    target_k: int,
    n_flip_seeds: int = 2,
    min_angle_deg: float = 22.0,
) -> NDArray:
    """Keep all prior rotations up to (target_k - 3*n_flip_seeds) and inject 180-deg flips.

    Unlike full SO(3) expansion, this preserves the full top prior ranking while
    guaranteeing that principal-axis 180-deg flips of the top modes directly enter
    iteration-0 MV-PnP (so translation-coupled flips can each solve their own PnP).
    """
    rotations = np.asarray(rotations, dtype=np.float32).reshape(-1, 3, 3)
    if len(rotations) == 0 or target_k <= 0:
        return rotations[: max(0, target_k)]
    selected: list[NDArray] = []

    def _try_add(R: NDArray, thresh: float) -> bool:
        if not selected:
            selected.append(R.astype(np.float32))
            return True
        if float(geodesic_angle_deg(np.stack(selected, axis=0), R).min()) >= thresh:
            selected.append(R.astype(np.float32))
            return True
        return False

    # Keep top-8 (or target_k - 4) prior modes first
    n_prior = min(len(rotations), max(1, target_k - min(4, 3 * n_flip_seeds)))
    for R in rotations[:n_prior]:
        if len(selected) >= target_k:
            break
        _try_add(R, 1e-3)

    flip_mats = (
        np.diag([1.0, -1.0, -1.0]).astype(np.float32),
        np.diag([-1.0, 1.0, -1.0]).astype(np.float32),
        np.diag([-1.0, -1.0, 1.0]).astype(np.float32),
    )
    for R in rotations[: min(n_flip_seeds, len(rotations))]:
        for F in flip_mats:
            if len(selected) >= target_k:
                break
            _try_add(R @ F, min_angle_deg)

    for R in rotations[n_prior:]:
        if len(selected) >= target_k:
            break
        _try_add(R, min_angle_deg)

    return np.stack(selected, axis=0).astype(np.float32)


def compute_ray_rotation_correction(cx: float, cy: float, K: NDArray) -> NDArray:
    """Shortest rotation taking camera +Z onto the pixel ray."""
    ray = np.linalg.solve(K, [cx, cy, 1.0])
    ray /= np.linalg.norm(ray)
    # Unit vector half-angle construction in SciPy's (x, y, z, w) order.
    return Rotation.from_quat([-ray[1], ray[0], 0, 1 + ray[2]]).as_matrix()


def _boxes(detections: Detections, count: int) -> tuple[NDArray, NDArray, NDArray]:
    boxes = np.asarray(detections["bboxes_xyxy"], float).reshape(-1, 4)
    scores = np.asarray(detections["scores"], float).reshape(-1)
    dist = np.asarray(detections["rot_dists"], float).reshape(-1, count)
    if len(boxes) != len(scores) or len(dist) != len(scores):
        raise ValueError("Expected one score and rotation distribution per box")
    if np.any(boxes[:, 2:] <= boxes[:, :2]) or np.any(dist < 0) or np.any(scores < 0):
        raise ValueError("Expected positive box sizes and nonnegative scores")
    return boxes, scores, dist


def _depth(box: NDArray, K: NDArray, diameter: float) -> float:
    focal = np.sqrt(K[0, 0] * K[1, 1])
    return float(focal * diameter / np.linalg.norm(box[2:] - box[:2]))


def single_view_generate(
    bboxes_xyxy: NDArray,
    scores: NDArray,
    rot_dists: NDArray,
    template_rotations: NDArray,
    K: NDArray,
    cad_diameter: float,
    k: int = 5,
    min_angle_deg: float = 45.0,
    init_ts: NDArray | None = None,
    init_t_guard_range: tuple[float, float] | None = None,
) -> list[Instance]:
    """One instance per box, with translations and rotations in camera coordinates."""
    data = Detections(bboxes_xyxy=bboxes_xyxy, scores=scores, rot_dists=rot_dists)
    boxes, scores, dists = _boxes(data, len(template_rotations))
    init_t_arr = None
    if init_ts is not None:
        init_t_arr = np.asarray(init_ts, float).reshape(-1, 3)
        if len(init_t_arr) != len(boxes):
            raise ValueError("Expected one initial translation per box")
    results = []
    for i, (box, score, dist) in enumerate(zip(boxes, scores, dists)):
        center = (box[:2] + box[2:]) / 2
        t_box = np.linalg.solve(K, [*center, 1.0]) * _depth(box, K, cad_diameter)
        used_depth_t = False
        if init_t_arr is not None and np.isfinite(init_t_arr[i]).all() and init_t_arr[i, 2] > 20.0:
            if init_t_guard_range is None:
                t = init_t_arr[i].copy()
                used_depth_t = True
            else:
                lo_r, hi_r = float(init_t_guard_range[0]), float(init_t_guard_range[1])
                ratio = float(t_box[2]) / float(init_t_arr[i, 2])
                if float(cad_diameter) >= 40.0 and ((0.28 <= ratio < lo_r) or (hi_r < ratio <= 2.50)):
                    # Preserve 2D box center ray while snapping plausible occluded/merged Z to observed depth
                    t = t_box * (float(init_t_arr[i, 2]) / max(1e-3, float(t_box[2])))
                else:
                    t = t_box
        else:
            t = t_box
        if used_depth_t:
            uv = K @ t
            ray_u, ray_v = float(uv[0] / uv[2]), float(uv[1] / uv[2])
        else:
            ray_u, ray_v = float(center[0]), float(center[1])
        indices = rotation_nms_topk(template_rotations, dist, k, min_angle_deg)
        rotations = compute_ray_rotation_correction(ray_u, ray_v, K) @ template_rotations[indices]
        results.append(
            Instance(
                t=t,
                rotations=rotations,
                rotation_scores=dist[indices],
                score=float(score),
                matches=[(0, i)],
            )
        )
    return results


@dataclass
class _Ray:
    view: int
    index: int
    origin: NDArray
    direction: NDArray
    projection: NDArray
    box: NDArray
    depth: float
    score: float
    distribution: NDArray
    correction: NDArray

    def fits(self, point: NDArray, tolerance: float) -> bool:
        """Reject behind-camera, wrong-scale and out-of-box intersections."""
        p = self.projection[:, :3] @ point + self.projection[:, 3]
        if not self.depth / 2 <= p[2] <= self.depth * 2:
            return False
        uv = p[:2] / p[2]
        return bool(
            np.all(self.box[:2] <= uv)
            and np.all(uv <= self.box[2:])
            and self.distance(point) <= tolerance
        )

    def distance(self, point: NDArray) -> float:
        offset = point - self.origin
        return float(np.linalg.norm(offset - self.direction * (self.direction @ offset)))


def _rays(
    detections: Sequence[Detections],
    intrinsics: Sequence[NDArray],
    extrinsics: Sequence[NDArray],
    diameter: float,
    count: int,
) -> list[_Ray]:
    rays = []
    for view, (data, K, T) in enumerate(zip(detections, intrinsics, extrinsics, strict=True)):
        inv = T[:3, :3].T
        origin = -inv @ T[:3, 3]
        for i, (box, score, dist) in enumerate(zip(*_boxes(data, count))):
            center = (box[:2] + box[2:]) / 2
            correction = inv @ compute_ray_rotation_correction(*center, K)
            rays.append(
                _Ray(
                    view,
                    i,
                    origin,
                    correction[:, 2],
                    K @ T[:3],
                    box,
                    _depth(box, K, diameter),
                    float(score),
                    dist,
                    correction,
                )
            )
    return rays


def _triangulate(rays: list[_Ray]) -> NDArray | None:
    """Minimize total squared orthogonal distances to all supporting lines."""
    directions = np.array([r.direction for r in rays])
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    system = projectors.sum(0)
    if np.linalg.cond(system) > 1e8:
        return None
    rhs = np.einsum("nij,nj->i", projectors, [r.origin for r in rays])
    return np.linalg.solve(system, rhs)


def _clusters(
    rays: list[_Ray],
    required: int,
    tolerance: float,
) -> list[tuple[list[_Ray], NDArray]]:
    """Seed cliques with valid pairs. Grow using only common graph neighbors."""
    neighbors = [set() for _ in rays]
    seeds = []
    for i, j in combinations(range(len(rays)), 2):
        a, b = rays[i], rays[j]
        if a.view == b.view:
            continue
        point = _triangulate([a, b])
        if point is None or a.distance(point) * 2 > tolerance:
            continue
        if a.fits(point, tolerance) and b.fits(point, tolerance):
            neighbors[i].add(j)
            neighbors[j].add(i)
            seeds.append((i, j, point))

    groups = {}
    for i, j, point in seeds:
        ids = [i, j]
        common = neighbors[i] & neighbors[j]
        while common:
            idx = min(common, key=lambda n: (rays[n].distance(point), -rays[n].score, n))
            common.remove(idx)
            trial = [rays[n] for n in [*ids, idx]]
            fitted = _triangulate(trial)
            if fitted is not None and all(r.fits(fitted, tolerance) for r in trial):
                point = fitted
                ids.append(idx)
                common &= neighbors[idx]
        if len(ids) >= required:
            groups[tuple(sorted(ids))] = point
    return [([rays[n] for n in ids], p) for ids, p in groups.items()]


def _fuse(
    group: list[_Ray],
    templates: NDArray,
    top_n: int,
    kappa: float,
    k: int,
    angle: float,
) -> tuple[NDArray, NDArray]:
    """Antipodally symmetric vMF KDE evaluated at world-frame template samples."""
    rotations, weights = [], []
    for ray in group:
        idx = np.argsort(-ray.distribution, kind="stable")[:top_n]
        rotations.append(ray.correction @ templates[idx])
        weights.append(ray.score * ray.distribution[idx])
    candidates = np.concatenate(rotations)
    q = Rotation.from_matrix(candidates).as_quat()
    weights = np.concatenate(weights)
    # Subtract kappa before exponentiation for numerical stability. Chunk to
    # avoid storing a full pairwise matrix for rigs with many cameras.
    density = np.empty(len(q))
    for start in range(0, len(q), 512):
        block = q[start : start + 512]
        kernel = np.exp(kappa * ((block @ q.T) ** 2 - 1))
        density[start : start + len(block)] = kernel @ weights
    keep = rotation_nms_topk(candidates, density, k, angle)
    return candidates[keep], density[keep]


def multi_view_generate(
    per_view_detections: Sequence[Detections],
    views_K: Sequence[NDArray],
    views_T_cw: Sequence[NDArray],
    template_rotations: NDArray,
    cad_diameter: float,
    k: int = 8,
    min_views: int = 3,
    top_n_per_view: int = 500,
    vmf_kappa: float = 15.0,
    min_angle_deg: float = 45.0,
    ray_dist_ratio: float = 0.5,
    nms_3d_ratio: float = 0.25,
) -> list[Instance]:
    """Return world-frame instances, ranked by distinct view support and confidence.

    Each view has bboxes_xyxy, scores and rot_dists arrays. Each detection
    supports at most one instance. Two-camera rigs require both views.
    """
    if cad_diameter <= 0 or top_n_per_view < 1 or min_views < 2 or vmf_kappa < 0:
        raise ValueError("Invalid geometry or fusion parameters")
    rays = _rays(per_view_detections, views_K, views_T_cw, cad_diameter, len(template_rotations))
    required = 2 if len(views_K) == 2 else min_views
    tolerance = ray_dist_ratio * cad_diameter
    groups = _clusters(rays, required, tolerance)

    def rank(item: tuple[list[_Ray], NDArray]) -> tuple[int, float, float]:
        group, point = item
        confidence = sum(r.score for r in group)
        gap = sum(r.distance(point) for r in group)
        if len(group) == 2 and tolerance > 0:
            # The highest-scoring box in each view may belong to different instances.
            # With no third ray to resolve the pairing, penalize the normalized ray gap.
            confidence *= max(0., 1 - gap / tolerance)
        return len(group), confidence, -gap

    results: list[Instance] = []
    used: set[tuple[int, int]] = set()
    for group, point in sorted(groups, key=rank, reverse=True):
        matches = [(r.view, r.index) for r in group]
        if used.intersection(matches) or any(
            np.linalg.norm(point - obj["t"]) < nms_3d_ratio * cad_diameter for obj in results
        ):
            continue
        rotations, density = _fuse(
            group, template_rotations, top_n_per_view, vmf_kappa, k, min_angle_deg
        )
        results.append(
            Instance(
                t=point,
                rotations=rotations,
                rotation_scores=density,
                score=float(np.mean([r.score for r in group])),
                matches=matches,
            )
        )
        used.update(matches)
    return results
