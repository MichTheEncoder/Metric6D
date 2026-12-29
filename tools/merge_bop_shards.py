"""Merge sharded BOP evaluation outputs and compute exact full-dataset official AP."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metric6d.eval import (
    detection_ap,
    evaluate_pose_ap,
    iter_bop_scenes,
    load_bop_models,
    write_bop_pose_csv,
)
from metric6d.eval.bop_dataset import REFERENCE_CAMERA
from metric6d.utils import get_paths


def _load_pose_csv(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for r in csv.DictReader(f):
            rows.append(
                dict(
                    scene_id=int(r["scene_id"]),
                    im_id=int(r["im_id"]),
                    obj_id=int(r["obj_id"]),
                    score=float(r["score"]),
                    R=np.fromstring(r["R"], sep=" ").reshape(3, 3),
                    t=np.fromstring(r["t"], sep=" ").reshape(3),
                    time=float(r["time"]),
                )
            )
    return rows


def merge_shards(
    dataset: str,
    shard_jsons: list[Path],
    run_name: str,
    *,
    split: str | None = None,
    scene_ids: list[int] | None = None,
    output_dir: Path | None = None,
    allow_partial: bool = False,
    workers: int = 16,
) -> dict:
    if not shard_jsons:
        raise ValueError("No shard JSON files provided")
    paths = get_paths()
    root = Path(dataset)
    if not root.is_dir():
        cand = paths["datasets_dir"] / dataset
        root = cand if cand.is_dir() else (paths["datasets_dir"] / "bop_eval" / dataset)

    shards = [json.loads(p.read_text()) for p in shard_jsons]
    meta = shards[0]
    split = split or meta["split"]
    camera = meta["camera"]
    min_visib = float(meta["min_visib"])
    ids = list(meta["obj_ids"])
    max_vertices = int(meta.get("max_vertices", 0))

    poses: list[dict] = []
    boxes: list[dict] = []
    frames_meta: list[dict] = []
    runtime: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    seen_frames: set[tuple[int, int]] = set()

    for jp, data in zip(shard_jsons, shards, strict=True):
        cp = jp.with_suffix(".csv")
        if not cp.is_file():
            raise FileNotFoundError(f"Missing shard CSV: {cp}")
        poses.extend(_load_pose_csv(cp))
        bp = jp.with_name(f"{jp.stem}_boxes.json")
        if bp.is_file():
            boxes.extend(json.loads(bp.read_text()))
        for fr in data["frames"]:
            key = (int(fr["scene_id"]), int(fr["im_id"]))
            if key in seen_frames:
                raise ValueError(f"Duplicate frame across shards: {key}")
            seen_frames.add(key)
            frames_meta.append(fr)
            sid = int(fr["scene_id"])
            runtime[sid]["frames"] += 1
            for k in ("cache_s", "detection_s", "generation_s", "refinement_s", "total_s"):
                if k in fr:
                    runtime[sid][k] += float(fr[k])

    models = load_bop_models(root)
    preferred = REFERENCE_CAMERA.get(root.name.lower(), "")
    targets: list[dict] = []
    all_expected_frames: set[tuple[int, int]] = set()
    img_width_cache: dict[tuple[int, str], int] = {}

    scene_filter = set(scene_ids) if scene_ids else None
    for frame in iter_bop_scenes(root, split):
        sid, im, views = frame["scene_id"], frame["im_id"], frame["views"]
        if scene_filter is not None and sid not in scene_filter:
            continue
        cam = camera if camera in views else (preferred if preferred in views else sorted(views)[0])
        view = views[cam]
        if view["image_path"] is None:
            continue
        all_expected_frames.add((sid, im))
        if (sid, im) not in seen_frames:
            continue
        w_key = (sid, cam)
        if w_key not in img_width_cache:
            img = cv2.imread(str(view["image_path"]), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"Missing image {view['image_path']}")
            img_width_cache[w_key] = int(img.shape[1])
        ref_w = img_width_cache[w_key]
        for i, pose in enumerate(view["gt"]):
            obj = int(pose["obj_id"])
            info = view["gt_info"][i] if view["gt_info"] else {}
            if obj not in ids:
                continue
            row = dict(
                scene_id=sid,
                im_id=im,
                obj_id=obj,
                R=np.reshape(pose["cam_R_m2c"], (3, 3)),
                t=np.reshape(pose["cam_t_m2c"], 3),
                K=view["K"],
                image_width=ref_w,
                ignore=info.get("visib_fract", 1) < min_visib,
            )
            box = info.get("bbox_visib", info.get("bbox_obj"))
            if box and min(box[2:]) > 0:
                row["bbox"] = box
            targets.append(row)

    missing = all_expected_frames - seen_frames
    if missing and not allow_partial:
        raise ValueError(
            f"Incomplete shard coverage for {dataset}/{split}: "
            f"{len(seen_frames)}/{len(all_expected_frames)} frames present ({len(missing)} missing)"
        )

    frames_meta.sort(key=lambda r: (int(r["scene_id"]), int(r["im_id"])))
    poses.sort(key=lambda r: (r["scene_id"], r["im_id"], -r["score"]))
    gt_boxes = [r for r in targets if "bbox" in r]
    n_gt = sum(not r["ignore"] for r in targets)
    n_gt_boxes = sum(not r["ignore"] for r in gt_boxes)

    report = dict(meta)
    report.pop("shard_index", None)
    report.update(
        n_shards_merged=len(shard_jsons),
        n_frames=len(frames_meta),
        n_expected_frames=len(all_expected_frames),
        n_predictions=len(poses),
        n_gt=n_gt,
        n_detections=len(boxes),
        n_gt_boxes=n_gt_boxes,
        runtime_by_scene={str(k): dict(v) for k, v in sorted(runtime.items())},
        frames=frames_meta,
        ap_mm=None,
        ap_mssd=None,
        ap_mspd=None,
        ap_bop=None,
        ap_2d=None,
    )
    if n_gt:
        report.update(evaluate_pose_ap(poses, targets, models, max_vertices=max_vertices, workers=workers))
    if n_gt_boxes and boxes:
        report["ap_2d"] = detection_ap(boxes, gt_boxes)

    out_dir = Path(output_dir) if output_dir is not None else paths["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_bop_pose_csv(poses, out_dir / f"{run_name}.csv")
    (out_dir / f"{run_name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--scene-ids", type=int, nargs="+", default=None)
    parser.add_argument("--shards", type=Path, nargs="+", required=True, help="Shard JSON files to merge")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--workers", type=int, default=16, help="Parallel per-object metric workers")
    args = parser.parse_args(argv)
    report = merge_shards(
        args.dataset,
        sorted(args.shards),
        args.run_name,
        split=args.split,
        scene_ids=args.scene_ids,
        output_dir=args.output_dir,
        allow_partial=args.allow_partial,
        workers=args.workers,
    )
    summary = {k: v for k, v in report.items() if k not in ("runtime_by_scene", "frames", "source_sha256")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

