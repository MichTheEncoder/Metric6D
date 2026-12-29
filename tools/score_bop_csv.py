"""Evaluate a BOP pose CSV or a list of JSON pose/xywh detections against ground truth."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metric6d.eval import (
    detection_ap, evaluate_pose_ap, iter_bop_scenes, load_bop_models, write_bop_pose_csv,
)
from metric6d.eval.bop_dataset import REFERENCE_CAMERA
from metric6d.utils import get_paths


def read_predictions(path, camera):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream)) if path.suffix.lower() == ".csv" else json.load(stream)
    for row in rows:
        if str(row.get("cam_id", camera)) != camera:
            raise ValueError("Predictions must be in the selected camera frame")
        row.pop("cam_id", None)
        if "category_id" in row:
            row["obj_id"] = row["category_id"]
        if "image_id" in row:
            row["im_id"] = row["image_id"]
        if "R" in row or "t" in row:
            for name, size in (("R", 9), ("t", 3)):
                value = row[name]
                row[name] = np.asarray(value.split() if isinstance(value, str) else value,
                                       float).reshape(size)
                if not np.isfinite(row[name]).all():
                    raise ValueError("Non-finite pose")
        elif "bbox" not in row:
            raise ValueError("Each prediction needs R and t or an xywh bbox")
        if not np.isfinite(float(row["score"])):
            raise ValueError("Non-finite confidence score")
    return rows


def _read_image_width(path: Path | None) -> int | None:
    if path is None or not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        with Image.open(path) as im:
            return int(im.size[0])
    except Exception:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return int(img.shape[1]) if img is not None else None


def ground_truth(root, split, camera, min_visib):
    targets = []
    preferred = REFERENCE_CAMERA.get(root.name.lower(), "")
    chosen = camera
    width_cache: dict[tuple[int, str], int | None] = {}
    for group in iter_bop_scenes(root, split):
        views = group["views"]
        if camera is None:
            cam = preferred if preferred in views else sorted(views)[0]
            if chosen is None:
                chosen = cam
        else:
            cam = camera
            if cam not in views:
                raise ValueError(f"Camera {cam!r} missing, available cameras {list(views)}")
        view = views[cam]
        w_key = (group["scene_id"], cam)
        if w_key not in width_cache:
            width_cache[w_key] = _read_image_width(view.get("image_path"))
        img_w = width_cache[w_key]
        for i, pose in enumerate(view["gt"]):
            info = view["gt_info"][i] if view["gt_info"] else {}
            row = dict(scene_id=group["scene_id"], im_id=group["im_id"], obj_id=pose["obj_id"],
                       R=pose["cam_R_m2c"], t=pose["cam_t_m2c"],
                       ignore=info.get("visib_fract", 1) < min_visib)
            if img_w is not None and view.get("K") is not None:
                row["K"] = view["K"]
                row["image_width"] = img_w
            box = info.get("bbox_visib", info.get("bbox_obj"))
            if box and min(box[2:]) > 0:
                row["bbox"] = box
            targets.append(row)
    if all(row["ignore"] for row in targets):
        raise ValueError("No eligible GT poses. Check split, camera and GT availability.")
    return targets, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", "--dataset-dir", required=True,
                        help="BOP name under METRIC6D_DATASETS_DIR or explicit dataset path")
    parser.add_argument("--split", default="val")
    parser.add_argument("--camera", help="Reference sensor name for camera-frame predictions")
    parser.add_argument("--min-visib", type=float, default=0.1)
    parser.add_argument("--max-vertices", type=int, default=0, help="0 uses all CAD vertices")
    parser.add_argument("--workers", type=int, default=1, help="Parallel per-object metric workers")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--oracle-gt", action="store_true")
    mode.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, help="Save metrics as JSON")
    parser.add_argument("--export-csv", type=Path)
    args = parser.parse_args()
    root = Path(args.dataset)
    if not root.is_dir():
        ds_dir = get_paths()["datasets_dir"]
        cand = ds_dir / args.dataset
        root = cand if cand.is_dir() else (ds_dir / "bop_eval" / args.dataset)
    gt, camera = ground_truth(root, args.split, args.camera, args.min_visib)
    eligible = [row for row in gt if not row["ignore"]]
    pred = ([dict(row, score=1.0) for row in eligible] if args.oracle_gt
            else read_predictions(args.predictions, camera))
    result = dict(dataset=root.name, split=args.split, camera=camera, oracle_gt=args.oracle_gt,
                  n_gt=len(eligible), n_predictions=len(pred), min_visib=args.min_visib,
                  max_vertices=args.max_vertices)
    poses = [row for row in pred if "R" in row]
    boxes = [row for row in pred if "bbox" in row]
    targets = [row for row in gt if "bbox" in row]
    n_gt_boxes = sum(not row["ignore"] for row in targets)
    if poses or not pred:
        result.update(evaluate_pose_ap(poses, gt, load_bop_models(root), args.max_vertices, workers=args.workers))
        if args.export_csv:
            write_bop_pose_csv(poses, args.export_csv)
    if n_gt_boxes and (boxes or not pred):
        result.update(ap_2d=detection_ap(boxes, targets), n_gt_boxes=n_gt_boxes)
    if not poses and pred and not n_gt_boxes:
        parser.error("No GT boxes to evaluate")
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
