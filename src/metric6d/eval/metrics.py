"""Local BOP detection metrics. Poses map object -> evaluation camera in mm."""

from __future__ import annotations

import csv
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .bop_dataset import symmetry_transforms

MM_THRESHOLDS = np.arange(2, 21, 2)
REL_THRESHOLDS = np.arange(1, 11) / 20
MSPD_THRESHOLDS = np.arange(5, 51, 5)
IOU_THRESHOLDS = np.arange(50, 96, 5) / 100


def _symmetries(symmetries):
    if (
        isinstance(symmetries, tuple)
        and len(symmetries) == 2
        and isinstance(symmetries[0], np.ndarray)
        and isinstance(symmetries[1], np.ndarray)
    ):
        return symmetries
    if isinstance(symmetries, dict):
        symmetries = (symmetries["symmetries"] if "symmetries" in symmetries
                      else symmetry_transforms(symmetries))
    if symmetries is None or not len(symmetries):
        symmetries = [np.eye(4)]
    if isinstance(symmetries[0], dict):
        rotations = np.array([s["R"] for s in symmetries], float)
        shifts = np.array([s["t"] for s in symmetries], float).reshape(-1, 3)
    else:
        transforms = np.asarray(symmetries, float).reshape(-1, 4, 4)
        rotations, shifts = transforms[:, :3, :3], transforms[:, :3, 3]
    return rotations, shifts


def mssd(R_est, t_est, R_gt, t_gt, vertices, symmetries=None, *, cutoff: float | None = None) -> float:
    """Minimum over GT symmetries of the maximum corresponding vertex distance.

    symmetries accepts model info, homogeneous transforms or BOP toolkit R/t dicts.
    When cutoff is provided, returns inf if the exact MSSD is guaranteed >= cutoff.
    """
    rotations, shifts = _symmetries(symmetries)
    R_gt = np.asarray(R_gt, float).reshape(3, 3)
    delta_R = np.reshape(R_est, (3, 3)) - R_gt @ rotations
    delta_t = np.reshape(t_est, 3) - np.reshape(t_gt, 3) - shifts @ R_gt.T
    points = np.asarray(vertices, float).reshape(-1, 3)
    if not len(points):
        raise ValueError("MSSD requires mesh vertices")

    def maximum_squared(ids, sample):
        diff = delta_R[ids] @ sample.T + delta_t[ids, :, None]
        return np.einsum("ijk,ijk->ik", diff, diff).max(axis=1)

    # A small subset bounds the maximum from below, cheaply ruling out most
    # angles of revolution (and distant GT instances when cutoff is set)
    # without approximating the minimum over symmetries.
    ids = np.arange(len(rotations))
    cutoff_sq = (cutoff * cutoff) if cutoff is not None else np.inf
    if len(ids) <= 8 and (cutoff is None or len(points) <= 64):
        return float(np.sqrt(maximum_squared(ids, points).min()))
    lower = maximum_squared(ids, points[::max(1, len(points) // 32)])
    if lower.min() >= cutoff_sq:
        return float("inf")
    order = lower.argsort()
    best = min(cutoff_sq, float(maximum_squared(order[:1], points)[0]))
    for chunk in range(1, len(ids), 16):
        candidates = order[chunk:chunk + 16]
        candidates = candidates[lower[candidates] < best]
        if not len(candidates):
            break
        best = min(best, float(maximum_squared(candidates, points).min()))
    return float("inf") if best >= cutoff_sq else float(np.sqrt(best))


def mspd(R_est, t_est, R_gt, t_gt, K, vertices, symmetries=None, *, cutoff: float | None = None) -> float:
    """Minimum over GT symmetries of the maximum 2D reprojection vertex distance (px).

    When cutoff is provided, returns inf if the exact MSPD is guaranteed >= cutoff.
    """
    rotations, shifts = _symmetries(symmetries)
    R_est = np.asarray(R_est, float).reshape(3, 3)
    t_est = np.asarray(t_est, float).reshape(3)
    R_gt = np.asarray(R_gt, float).reshape(3, 3)
    t_gt = np.asarray(t_gt, float).reshape(3)
    K = np.asarray(K, float).reshape(3, 3)
    points = np.asarray(vertices, float).reshape(-1, 3)
    if not len(points):
        raise ValueError("MSPD requires mesh vertices")

    est_proj = (points @ R_est.T + t_est) @ K.T
    if np.any(est_proj[:, 2] <= 1e-6):
        return float("inf")
    uv_est = est_proj[:, :2] / est_proj[:, 2:3]
    R_syms = R_gt @ rotations
    t_syms = t_gt + shifts @ R_gt.T

    def maximum_squared(ids, step=1):
        sample = points[::step]
        gt_cam = (R_syms[ids] @ sample.T).transpose(0, 2, 1) + t_syms[ids, None, :]
        gt_proj = gt_cam @ K.T
        z = gt_proj[..., 2]
        valid = (z > 1e-6).all(axis=1)
        safe_z = np.where(z > 1e-6, z, 1.0)[..., None]
        diff = uv_est[None, ::step, :] - gt_proj[..., :2] / safe_z
        sq = np.einsum("bmi,bmi->bm", diff, diff).max(axis=1)
        return np.where(valid, sq, np.inf)

    ids = np.arange(len(rotations))
    cutoff_sq = (cutoff * cutoff) if cutoff is not None else np.inf
    if len(ids) <= 8 and (cutoff is None or len(points) <= 64):
        return float(np.sqrt(maximum_squared(ids).min()))
    stride = max(1, len(points) // 32)
    lower = maximum_squared(ids, stride)
    if lower.min() >= cutoff_sq:
        return float("inf")
    order = lower.argsort()
    best = min(cutoff_sq, float(maximum_squared(order[:1])[0]))
    for chunk in range(1, len(ids), 16):
        candidates = order[chunk:chunk + 16]
        candidates = candidates[lower[candidates] < best]
        if not len(candidates):
            break
        best = min(best, float(maximum_squared(candidates).min()))
    return float("inf") if best >= cutoff_sq else float(np.sqrt(best))


def _points(model, max_vertices):
    if "vertices" in model:
        vertices = np.asarray(model["vertices"])
    else:
        import trimesh

        vertices = np.asarray(trimesh.load(model["mesh_path"], process=False).vertices)
    if max_vertices and len(vertices) > max_vertices:
        vertices = vertices[np.random.default_rng(0).choice(len(vertices), max_vertices, replace=False)]
    return vertices


def _frame(row):
    return int(row["scene_id"]), int(row["im_id"]), str(row.get("cam_id", ""))


def _ignored(rows):
    return np.array([bool(row.get("ignore", False)) for row in rows], dtype=bool)


def _per_object(predictions, ground_truth):
    objects, detections = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for row in ground_truth:
        objects[int(row["obj_id"])][_frame(row)].append(row)
    for row in predictions:
        detections[int(row["obj_id"])].append(row)
    # Classes whose instances are all ignored have no recall and stay out of the class mean.
    objects = {obj: frames for obj, frames in objects.items()
               if not all(_ignored(rows).all() for rows in frames.values())}
    if not objects:
        raise ValueError("No ground truth to evaluate")
    for obj, frames in objects.items():
        yield obj, frames, sorted(detections[obj], key=lambda row: -float(row["score"]))


def _average_precision(rows, frames, thresholds, *, iou=False):
    """Greedy 1:1 assignment in confidence order, independently per threshold.

    A detection assigned to an ignored GT is neither a true nor a false positive.
    Poses take the closest free GT, ignored or not, as in the BOP toolkit. Boxes
    take an ignored GT only if no regular one is left above the threshold, as in COCO.
    """
    if not rows:
        return np.zeros(len(thresholds))
    ignored = {frame: _ignored(gts) for frame, gts in frames.items()}
    count = sum(int((~mask).sum()) for mask in ignored.values())
    hits = np.zeros((len(thresholds), len(rows)), dtype=bool)
    skipped = np.zeros_like(hits)
    taken = {}
    for i, (frame, values) in enumerate(rows):
        if not len(values):
            continue
        if frame not in taken:
            taken[frame] = np.zeros((len(thresholds), len(values)), dtype=bool)
        used = taken[frame]
        cost = np.where(used, np.inf, -values if iou else values)
        ignore = ignored[frame]
        if iou:
            regular_ok = (cost <= -thresholds[:, None]) & ~ignore
            cost = np.where(regular_ok.any(axis=1, keepdims=True) & ignore, np.inf, cost)
        best = cost.argmin(axis=1)
        errors = cost[np.arange(len(thresholds)), best]
        ok = errors <= -thresholds if iou else errors < thresholds
        hits[:, i] = ok & ~ignore[best]
        skipped[:, i] = ok & ignore[best]
        used[ok, best[ok]] = True

    tp = hits.cumsum(axis=1)
    precision = tp / np.maximum((~skipped).cumsum(axis=1), 1)
    envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    # Interpolate at 101 recall levels as in BOP/COCO. Unreached levels give 0.
    ranks = (np.arange(101) * count + 99) // 100
    return np.array([np.append(p, 0)[t.searchsorted(ranks)].mean()
                     for t, p in zip(tp, envelope)])


def _eval_object_ap(args):
    frames, predictions_obj, model, max_vertices, has_mspd = args
    vertices = _points(model, max_vertices)
    syms = _symmetries(model["symmetries"] if "symmetries" in model else symmetry_transforms(model))
    thresholds = np.r_[MM_THRESHOLDS, REL_THRESHOLDS * model["diameter"]]
    mssd_cutoff = float(thresholds.max()) * (1.0 + 1e-9)
    mspd_max = float(MSPD_THRESHOLDS.max()) * (1.0 + 1e-9)
    rows, mspd_rows = [], []
    for pred in predictions_obj:
        frame = _frame(pred)
        gts = frames.get(frame, [])
        errors = [
            mssd(pred["R"], pred["t"], gt["R"], gt["t"], vertices, syms, cutoff=mssd_cutoff)
            for gt in gts
        ]
        rows.append((frame, np.asarray(errors)))
        if has_mspd:
            # Scaling MSPD error by 640 / width matches BOP24 threshold r = width / 640.
            proj_errors = [
                mspd(
                    pred["R"], pred["t"], gt["R"], gt["t"], gt["K"], vertices, syms,
                    cutoff=mspd_max * (float(gt["image_width"]) / 640.0),
                )
                * (640.0 / float(gt["image_width"]))
                for gt in gts
            ]
            mspd_rows.append((frame, np.asarray(proj_errors)))
    ap_main = _average_precision(rows, frames, thresholds)
    ap_mspd = _average_precision(mspd_rows, frames, MSPD_THRESHOLDS) if has_mspd else None
    return ap_main, ap_mspd


def evaluate_pose_ap(predictions, ground_truth, models, max_vertices=2048, workers: int = 1) -> dict:
    """Macro averages over GT classes, using all vertices if max_vertices=0.

    Each row contains scene_id, im_id, obj_id, R, t and optionally cam_id.
    Predictions also require score. GT rows with a true "ignore" value (BOP: less
    than 10% visible) are not counted, and neither are detections matched to them.
    When GT rows include K and image_width, also computes official BOP24 AP_MSPD and
    AP_BOP = 0.5 * (AP_MSSD + AP_MSPD).
    Returned AP values are fractions.
    """
    has_mspd = bool(ground_truth) and all("K" in row and "image_width" in row for row in ground_truth)
    tasks = [
        (dict(frames), predictions_obj, models[obj], max_vertices, has_mspd)
        for obj, frames, predictions_obj in _per_object(predictions, ground_truth)
    ]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(int(workers), len(tasks)),
            mp_context=mp.get_context("spawn"),
        ) as pool:
            evaluated = list(pool.map(_eval_object_ap, tasks))
    else:
        evaluated = [_eval_object_ap(task) for task in tasks]
    results = [item[0] for item in evaluated]
    mspd_results = [item[1] for item in evaluated if has_mspd]
    mm, relative = np.split(np.mean(results, axis=0), 2)
    output = {
        "ap_mm": float(mm.mean()), "ap_mssd": float(relative.mean()),
        "ap_by_mm": dict(zip(map(str, MM_THRESHOLDS), mm.tolist())),
        "ap_by_diameter": dict(zip(map(str, REL_THRESHOLDS), relative.tolist())),
    }
    if has_mspd:
        mspd_ap = np.mean(mspd_results, axis=0)
        output.update(
            ap_mspd=float(mspd_ap.mean()),
            ap_bop=float(0.5 * (output["ap_mssd"] + mspd_ap.mean())),
            ap_by_mspd=dict(zip(map(str, MSPD_THRESHOLDS), mspd_ap.tolist())),
        )
    return output


def _iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return area / max(w * h + s * t - area, 1e-12)


def detection_ap(predictions, ground_truth) -> float:
    """COCO-style box AP for xywh boxes, at most 100 detections per image/class.

    Honors the same optional "ignore" value on GT rows as evaluate_pose_ap.
    """
    results = []
    for _, frames, detections in _per_object(predictions, ground_truth):
        counts, rows = defaultdict(int), []
        for pred in detections:
            frame = _frame(pred)
            counts[frame] += 1
            if counts[frame] <= 100:
                overlaps = [_iou(pred["bbox"], gt["bbox"]) for gt in frames.get(frame, [])]
                rows.append((frame, np.asarray(overlaps)))
        results.append(_average_precision(rows, frames, IOU_THRESHOLDS, iou=True))
    return float(np.mean(results))


def write_bop_pose_csv(predictions, out_path):
    """Write BOP pose rows (row-major rotation, translation in mm, time in s)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])
        for row in predictions:
            rotation = " ".join(map(str, np.asarray(row["R"], float).reshape(9)))
            translation = " ".join(map(str, np.asarray(row["t"], float).reshape(3)))
            writer.writerow([row["scene_id"], row["im_id"], row["obj_id"], row["score"],
                             rotation, translation, row.get("time", -1)])
