"""Numerical BOP checks with multiple instances, cameras and reference frames."""

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from metric6d.eval import (
    detection_ap, evaluate_pose_ap, iter_bop_scenes, load_bop_models,
    load_bop_rgb_image, mspd, mssd, write_bop_pose_csv,
)
from metric6d.utils import get_paths

POINTS = np.array([[-50., 0, 0], [50., 0, 0], [0, 12., 0]])
MODELS = {1: dict(diameter=100, vertices=POINTS)}
GT = dict(scene_id=0, im_id=2, obj_id=1, R=np.eye(3), t=[0, 0, 500], bbox=[0, 0, 10, 10])


@pytest.mark.parametrize("continuous", [False, True])
def test_mssd_symmetry(continuous):
    R = Rotation.from_euler("z", 90 if continuous else 180, degrees=True).as_matrix()
    offset = np.array([5, 8, 0])
    t = offset - R @ offset
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = R, t
    if continuous:
        model = dict(symmetries_continuous=[dict(axis=[0, 0, 1], offset=offset)])
    else:
        model = dict(symmetries_discrete=[transform.ravel()])
    base = Rotation.from_euler("x", 70, degrees=True).as_matrix()
    args = (base @ R, base @ t + GT["t"], base, GT["t"], POINTS)
    assert mssd(*args) > 50
    assert mssd(*args, model) < 1e-9
    assert mssd(base, GT["t"], base, GT["t"], POINTS, model) == 0
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    assert mspd(*args[:4], K, *args[4:]) > 50
    assert mspd(*args[:4], K, *args[4:], model) < 1e-9
    assert mspd(base, [0, 0, -10], base, GT["t"], K, POINTS, model) == float("inf")


def test_pose_ap_exact():
    pred = dict(GT, score=0.8)
    oracle = evaluate_pose_ap([pred], [GT], MODELS)
    assert oracle["ap_mm"] == oracle["ap_mssd"] == 1
    # Strict BOP threshold, including failure at exactly 10 mm or 10% diameter.
    moved = dict(pred, t=[0, 10, 500])
    metrics = evaluate_pose_ap([moved], [GT], MODELS)
    assert metrics["ap_mm"] == 0.5
    assert metrics["ap_mssd"] == 0.8
    assert metrics["ap_by_mm"]["10"] == 0
    assert metrics["ap_by_mm"]["12"] == 1
    # MSPD with 1280px width (r = 2.0): shift 10 mm at z=500 with f=500 gives 10 px -> 5 px norm -> fails 5r, passes 10r..50r (0.9).
    K = np.array([[500., 0, 640], [0, 500., 480], [0, 0, 1]])
    gt_k = dict(GT, K=K, image_width=1280)
    m_bop = evaluate_pose_ap([moved], [gt_k], MODELS)
    assert m_bop["ap_mspd"] == pytest.approx(0.9)
    assert m_bop["ap_bop"] == pytest.approx(0.5 * (0.8 + 0.9))
    assert evaluate_pose_ap([], [GT], MODELS)["ap_mm"] == 0
    for key in ("im_id", "scene_id", "cam_id"):
        fp = dict(pred, score=0.9, **{key: 3})
        assert evaluate_pose_ap([pred, fp], [GT], MODELS)["ap_mm"] == 0.5
        assert evaluate_pose_ap([pred, dict(fp, score=0.1)], [GT], MODELS)["ap_mm"] == 1


def test_instances_duplicates_and_class_average():
    other = dict(GT, t=[100, 0, 500])
    pred = [dict(GT, score=1), dict(GT, score=0.8), dict(other, score=0.6)]
    # First TP covers recall 0..0.50, then duplicate FP, then second TP.
    expected = (51 + 50 * 2 / 3) / 101
    assert evaluate_pose_ap(pred, [GT, other], MODELS)["ap_mm"] == pytest.approx(expected)
    gt = [GT, other, dict(GT, obj_id=2)]
    assert evaluate_pose_ap(pred, gt, {1: MODELS[1], 2: MODELS[1]})["ap_mm"] == pytest.approx(expected / 2)
    # With both instances inside threshold, match closest available, not first in GT order.
    near = dict(GT, t=[2, 0, 500])
    first = dict(GT, t=[1.5, 0, 500], score=1)
    assert evaluate_pose_ap([first, dict(GT, score=.8)], [GT, near], MODELS)["ap_mm"] == 1


def test_box_ap():
    pred = dict(GT, score=0.8)
    assert detection_ap([pred], [GT]) == 1
    assert detection_ap([dict(pred, bbox=[0, 0, 10, 5])], [GT]) == pytest.approx(0.1)
    assert detection_ap([pred, dict(pred, im_id=0, score=1)], [GT]) == 0.5


def test_ignored_ground_truth():
    """BOP toolkit: detections matched to GT below 10% visibility are neither TP nor FP."""
    hidden = dict(GT, t=[300, 0, 500], bbox=[100, 0, 10, 10], ignore=True)
    on_hidden = dict(hidden, score=0.9)
    pred = dict(GT, score=0.8)
    gt = [GT, hidden]
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    gt_k = [dict(row, K=K, image_width=640) for row in gt]
    metrics = evaluate_pose_ap([on_hidden, pred], gt_k, MODELS)
    assert metrics["ap_mm"] == metrics["ap_mssd"] == metrics["ap_mspd"] == 1
    assert detection_ap([on_hidden, pred], gt) == 1
    # Missing an ignored instance costs no recall.
    assert evaluate_pose_ap([pred], gt, MODELS)["ap_mm"] == 1
    assert detection_ap([pred], gt) == 1
    # One ignored instance absorbs one detection. Duplicates and other errors remain FPs.
    duplicate = dict(on_hidden, score=0.85)
    assert evaluate_pose_ap([on_hidden, duplicate, pred], gt, MODELS)["ap_mm"] == 0.5
    assert detection_ap([on_hidden, duplicate, pred], gt) == 0.5
    # The match is decided per threshold: 11 mm off is ignored only from 12 mm on.
    near_hidden = dict(on_hidden, t=[300, 11, 500])
    by_mm = evaluate_pose_ap([near_hidden, pred], gt, MODELS)["ap_by_mm"]
    assert by_mm["10"] == 0.5 and by_mm["12"] == 1
    # Classes with only ignored instances are left out of the class mean.
    other = dict(hidden, obj_id=2)
    models = {1: MODELS[1], 2: MODELS[1]}
    assert evaluate_pose_ap([pred, dict(other, score=1)], [GT, other], models)["ap_mm"] == 1
    with pytest.raises(ValueError, match="No ground truth"):
        evaluate_pose_ap([on_hidden], [hidden], MODELS)


def test_ignored_match_priority():
    # Poses match the closest GT (BOP toolkit), boxes prefer a regular GT (COCO).
    hidden = dict(GT, t=[1, 0, 500], bbox=[0, 0, 10, 10], ignore=True)
    regular = dict(GT, bbox=[0, 0, 10, 9])
    pred = dict(hidden, score=1, ignore=False)
    assert evaluate_pose_ap([pred], [regular, hidden], MODELS)["ap_mm"] == 0
    # IoU 0.9 with the regular box: matched up to 0.90, absorbed by the hidden box at 0.95.
    assert detection_ap([pred], [regular, hidden]) == pytest.approx(0.9)


def test_csv(tmp_path):
    path = tmp_path / "poses.csv"
    write_bop_pose_csv([dict(GT, score=.99, time=.005)], path)
    with path.open() as file:
        rows = list(csv.reader(file))
    assert rows[0] == "scene_id,im_id,obj_id,score,R,t,time".split(",")
    assert rows[1][:4] == ["0", "2", "1", "0.99"]
    np.testing.assert_allclose(np.fromstring(rows[1][4], sep=" "), GT["R"].ravel())
    np.testing.assert_allclose(np.fromstring(rows[1][5], sep=" "), GT["t"])
    assert float(rows[1][6]) == .005


def _scene(root, sensor="", nested=False, gray=False):
    scene = root / "val" / "000000"
    suffix = "_" + sensor if sensor else ""
    folder = scene / (("gray" if gray else "rgb") + suffix)
    folder.mkdir(parents=True)
    (folder / ("000002.tif" if gray else "000002.png")).touch()
    camera = dict(cam_K=np.eye(3).ravel().tolist(), cam_R_w2c=np.eye(3).ravel().tolist(),
                  cam_t_w2c=[10, 0, 0])
    pose = dict(obj_id=1, cam_R_m2c=GT["R"].ravel().tolist(), cam_t_m2c=GT["t"])
    for key, data in [("camera", camera), ("gt", [pose]), ("gt_info", [dict(bbox_visib=GT["bbox"])])]:
        path = (folder if nested else scene) / f"scene_{key}{suffix}.json"
        path.write_text(json.dumps({"2": data}))
    return scene, camera


def test_industrial_layouts(tmp_path):
    _scene(tmp_path, "cam1", nested=True)
    _scene(tmp_path, "cam2", gray=True)
    group, = iter_bop_scenes(tmp_path, "val")
    assert (group["scene_id"], group["im_id"]) == (0, 2)
    views = group["views"]
    assert sorted(views) == ["cam1", "cam2"]
    assert views["cam1"]["image_path"].suffix == ".png"
    assert views["cam2"]["image_path"].suffix == ".tif"
    assert views["cam1"]["T_cw"][0, 3] == 10
    assert views["cam2"]["gt"][0]["obj_id"] == 1
    # XYZ-IBD uses R_w2c / t_w2c without the cam_ prefix.
    xyz_cam = tmp_path / "val/000000/scene_camera_cam2.json"
    data = json.loads(xyz_cam.read_text())
    data["2"] = dict(cam_K=data["2"]["cam_K"], R_w2c=data["2"]["cam_R_w2c"], t_w2c=[25, 0, 0])
    xyz_cam.write_text(json.dumps(data))
    group_xyz, = iter_bop_scenes(tmp_path, "val")
    assert group_xyz["views"]["cam2"]["T_cw"][0, 3] == 25
    # XYZ-IBD static scenes select wide-baseline frames of the xyz camera (not narrow-baseline sibling sensors).
    xyz_root = tmp_path / "xyzibd"
    s0 = xyz_root / "val" / "000000"
    (s0 / "gray_xyz").mkdir(parents=True)
    cams, gts = {}, {}
    for idx, x in enumerate([0, 300, -300, 150, -150, 10]):
        (s0 / "gray_xyz" / f"{idx:06d}.png").touch()
        cams[str(idx)] = dict(cam_K=np.eye(3).ravel().tolist(), R_w2c=np.eye(3).ravel().tolist(), t_w2c=[x, 0, 0])
        gts[str(idx)] = [dict(obj_id=1, cam_R_m2c=np.eye(3).ravel().tolist(), cam_t_m2c=[0, 0, 500])]
    (s0 / "scene_camera_xyz.json").write_text(json.dumps(cams))
    (s0 / "scene_gt_xyz.json").write_text(json.dumps(gts))
    first = next(iter_bop_scenes(xyz_root, "val"))
    assert first["im_id"] == 0 and len(first["views"]) == 5
    xs = sorted(v["T_cw"][0, 3] for v in first["views"].values())
    assert xs == [-300, -150, 0, 150, 300]
    from tools.eval_bop import _external_group
    # File rows use the physical camera and source image ID, not xyz_vN.
    external = {(0, i, "xyz"): {"id": i} for i in range(6)}
    for name, view in first["views"].items():
        row = _external_group(external, 0, 0, name, view)
        assert row["id"] == int(view["image_path"].stem)
    assert _external_group({(0, 0, "xyz"): {}}, 0, 0, "xyz_v1", first["views"]["xyz_v1"]) == {}


def test_grouped_camera_file(tmp_path):
    scene, cam = _scene(tmp_path)
    cameras = [dict(cam, cam_id=i, im_id=2) for i in (1, 2)]
    path = scene / "scene_camera.json"
    for index in (7, 8):
        (scene / "rgb" / f"{index:06d}.png").touch()
    for data in ({"2": cameras}, {"7": cameras[0], "8": cameras[1]}):
        path.write_text(json.dumps(data))
        group, = iter_bop_scenes(tmp_path, "val")
        assert set(group["views"]) == {"1", "2"}
        assert group["views"]["1"]["gt_info"][0]["bbox_visib"] == GT["bbox"]
        if "7" in data:
            assert group["views"]["1"]["image_path"].stem == "000007"
            assert group["views"]["2"]["image_path"].stem == "000008"


def test_cli_roundtrip(tmp_path):
    _scene(tmp_path)
    folder = tmp_path / "models_eval"
    folder.mkdir()
    (folder / "models_info.json").write_text(json.dumps({"1": {"diameter": 100}}))
    trimesh.creation.box().export(folder / "obj_000001.ply")
    assert load_bop_models(tmp_path)[1]["mesh_path"].is_file()
    # Meter-unit models_info (e.g. HOT-3D) is normalized to millimeters automatically.
    meter_dir = tmp_path / "meter_ds"
    (meter_dir / "models_eval").mkdir(parents=True)
    trimesh.creation.box().export(meter_dir / "models_eval" / "obj_000001.ply")
    sym = np.eye(4); sym[0, 3] = 0.015
    (meter_dir / "models_eval" / "models_info.json").write_text(json.dumps({
        "1": {"diameter": 0.13, "size_x": 0.06, "size_y": 0.11, "size_z": 0.09,
              "symmetries_discrete": [sym.ravel().tolist()]}
    }))
    loaded = load_bop_models(meter_dir)[1]
    assert loaded["diameter"] == pytest.approx(130.0)
    assert loaded["symmetries"][1][0, 3] == pytest.approx(15.0)
    csv_path, output = tmp_path / "poses.csv", tmp_path / "metrics.json"
    cli = [sys.executable, get_paths()["repo_root"] / "tools" / "score_bop_csv.py",
           "--dataset-dir", tmp_path, "--output", output]
    subprocess.run(cli + ["--oracle-gt", "--export-csv", csv_path], check=True)
    assert json.loads(output.read_text())["ap_2d"] == 1
    subprocess.run(cli + ["--predictions", csv_path], check=True)
    assert json.loads(output.read_text())["ap_mm"] == 1
    boxes = tmp_path / "boxes.json"
    boxes.write_text(json.dumps([dict(scene_id=0, image_id=2, category_id=1,
                                      bbox=GT["bbox"], score=.5)]))
    subprocess.run(cli + ["--predictions", boxes], check=True)
    assert json.loads(output.read_text())["ap_2d"] == 1

    # When real RGB images exist, score_bop_csv computes full BOP24 ap_mspd and ap_bop with official defaults.
    import cv2
    cv2.imwrite(str(tmp_path / "val" / "000000" / "rgb" / "000002.png"), np.zeros((480, 640, 3), dtype=np.uint8))
    cam_file = tmp_path / "val" / "000000" / "scene_camera.json"
    cam_data = json.loads(cam_file.read_text())
    cam_data["2"]["cam_K"] = [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]
    cam_file.write_text(json.dumps(cam_data))
    subprocess.run(cli + ["--predictions", csv_path], check=True)
    full_metrics = json.loads(output.read_text())
    assert full_metrics["min_visib"] == pytest.approx(0.1)
    assert full_metrics["max_vertices"] == 0
    assert full_metrics["ap_mspd"] == pytest.approx(1.0)
    assert full_metrics["ap_bop"] == pytest.approx(1.0)


def test_tools_ignore_low_visibility_gt(tmp_path):
    """A correct pose on a barely visible instance must not lower the AP of any entry point."""
    import cv2

    from tools.eval_bop import _targets
    from tools.merge_bop_shards import merge_shards

    scene, _ = _scene(tmp_path)
    cv2.imwrite(str(scene / "rgb" / "000002.png"), np.zeros((32, 32, 3), dtype=np.uint8))
    hidden = dict(GT, t=[300, 0, 500], bbox=[100, 0, 10, 10])
    rows = [GT, hidden]
    (scene / "scene_gt.json").write_text(json.dumps({"2": [
        dict(obj_id=1, cam_R_m2c=r["R"].ravel().tolist(), cam_t_m2c=r["t"]) for r in rows]}))
    (scene / "scene_gt_info.json").write_text(json.dumps({"2": [
        dict(bbox_visib=r["bbox"], visib_fract=v) for r, v in zip(rows, (0.1, 0.05))]}))
    folder = tmp_path / "models_eval"
    folder.mkdir()
    (folder / "models_info.json").write_text(json.dumps({"1": {"diameter": 100}}))
    trimesh.creation.box().export(folder / "obj_000001.ply")

    frame, = iter_bop_scenes(tmp_path, "val")
    assert [row["ignore"] for row in _targets(frame, "", [1], 0.1)] == [False, True]

    shard = tmp_path / "shards" / "s0.csv"
    write_bop_pose_csv([dict(hidden, score=0.9, time=1.0), dict(GT, score=0.8, time=1.0)], shard)
    boxes = [dict(scene_id=0, im_id=2, obj_id=1, score=s, bbox=r["bbox"])
             for r, s in ((hidden, 0.9), (GT, 0.8))]
    box_path = shard.with_name("s0_boxes.json")
    box_path.write_text(json.dumps(boxes))
    shard.with_suffix(".json").write_text(json.dumps({
        "dataset": tmp_path.name, "split": "val", "camera": "", "min_visib": 0.1,
        "obj_ids": [1], "max_vertices": 0,
        "frames": [{"scene_id": 0, "im_id": 2, "total_s": 1.0}],
    }))
    merged = merge_shards(str(tmp_path), [shard.with_suffix(".json")], "merged",
                          output_dir=tmp_path / "out", workers=1)
    assert (merged["n_gt"], merged["n_gt_boxes"]) == (1, 1)
    assert merged["ap_mm"] == merged["ap_bop"] == merged["ap_2d"] == 1

    output = tmp_path / "metrics.json"
    cli = [sys.executable, get_paths()["repo_root"] / "tools" / "score_bop_csv.py",
           "--dataset-dir", tmp_path, "--output", output]
    for mode, metric in ((["--predictions", shard], "ap_bop"), (["--predictions", box_path], "ap_2d"),
                         (["--oracle-gt"], "ap_bop")):
        subprocess.run(cli + mode, check=True)
        scored = json.loads(output.read_text())
        assert scored[metric] == 1 and scored["n_gt"] == 1


def test_merge_shards_skips_metadata_only_frames(tmp_path, monkeypatch):
    """HB val_primesense includes camera metadata for frames without RGB/GT."""
    import cv2

    scene, cam = _scene(tmp_path)
    # Write a real PNG for frame 2 and add a metadata-only frame 999 with no RGB file.
    cv2.imwrite(str(scene / "rgb" / "000002.png"), np.zeros((32, 32, 3), dtype=np.uint8))
    cam_path = scene / "scene_camera.json"
    cam_data = json.loads(cam_path.read_text())
    cam_data["999"] = cam
    cam_path.write_text(json.dumps(cam_data))
    folder = tmp_path / "models_eval"
    folder.mkdir()
    (folder / "models_info.json").write_text(json.dumps({"1": {"diameter": 100}}))
    trimesh.creation.box().export(folder / "obj_000001.ply")

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    write_bop_pose_csv([dict(GT, score=0.9, time=1.0)], shard_dir / "s0.csv")
    (shard_dir / "s0.json").write_text(json.dumps({
        "dataset": tmp_path.name, "split": "val", "camera": "", "min_visib": 0.1,
        "obj_ids": [1], "max_vertices": 0,
        "frames": [{"scene_id": 0, "im_id": 2, "total_s": 1.0}],
    }))
    env_out = tmp_path / "env_out"
    monkeypatch.setenv("METRIC6D_OUTPUT_DIR", str(env_out))
    from tools.merge_bop_shards import merge_shards
    report = merge_shards(str(tmp_path), [shard_dir / "s0.json"], "merged",
                          output_dir=None, workers=1)
    assert report["n_frames"] == 1
    assert report["n_expected_frames"] == 1
    assert report["ap_mm"] == 1.0
    assert (env_out / "merged.csv").is_file()
    assert (env_out / "merged.json").is_file()


def test_official_test_target_filtering_and_dedup(tmp_path):
    """Test splits honor test_targets_multiview_bop25.json (deduped) and test_targets_bop19.json."""
    mv_root = tmp_path / "itoddmv"
    s1 = mv_root / "test" / "000001"
    for cam in ("3dlong", "cam0"):
        (s1 / f"gray_{cam}").mkdir(parents=True)
        cams = {}
        for im in (1, 2, 3):
            (s1 / f"gray_{cam}" / f"{im:06d}.tif").touch()
            entry = dict(cam_K=np.eye(3).ravel().tolist())
            # Mimic official itoddmv frame 776 where ref cam omits identity extrinsics while side cams have T_cw.
            if not (cam == "3dlong" and im == 3):
                entry.update(cam_R_w2c=np.eye(3).ravel().tolist(), cam_t_w2c=[0, 0, 0])
            cams[str(im)] = entry
        (s1 / f"scene_camera_{cam}.json").write_text(json.dumps(cams))
    # Duplicate target for im=1 (mimicking real itoddmv/test_targets_multiview_bop25.json), omit im=2.
    (mv_root / "test_targets_multiview_bop25.json").write_text(json.dumps([
        {"scene_id": 1, "im_id": [["3dlong", 1], ["cam0", 1]]},
        {"scene_id": 1, "im_id": [["3dlong", 1], ["cam0", 1]]},
        {"scene_id": 1, "im_id": [["3dlong", 3], ["cam0", 3]]},
    ]))
    mv_frames = list(iter_bop_scenes(mv_root, "test"))
    assert [(f["scene_id"], f["im_id"]) for f in mv_frames] == [(1, 1), (1, 3)]
    assert list(mv_frames[0]["views"].keys()) == ["3dlong", "cam0"]
    assert np.allclose(mv_frames[1]["views"]["3dlong"]["T_cw"], np.eye(4))

    sv_root = tmp_path / "hb"
    s3 = sv_root / "test_primesense" / "000003"
    (s3 / "rgb").mkdir(parents=True)
    cams = {}
    for im in (0, 1, 2):
        (s3 / "rgb" / f"{im:06d}.png").touch()
        cams[str(im)] = dict(cam_K=np.eye(3).ravel().tolist())
    (s3 / "scene_camera.json").write_text(json.dumps(cams))
    (sv_root / "test_targets_bop19.json").write_text(json.dumps([
        {"scene_id": 3, "im_id": 0, "obj_id": 1, "inst_count": 1},
        {"scene_id": 3, "im_id": 0, "obj_id": 2, "inst_count": 1},
        {"scene_id": 3, "im_id": 2, "obj_id": 1, "inst_count": 1},
    ]))
    sv_frames = list(iter_bop_scenes(sv_root, "test"))
    assert [(f["scene_id"], f["im_id"]) for f in sv_frames] == [(3, 0), (3, 2)]


def test_load_bop_rgb_image_uint16_12bit_and_uint8(tmp_path):
    """12-bit uint16 TIFFs (0..4095, e.g. ITODD-MV side cameras) scale by 255/4095, not /256."""
    import cv2

    p12 = tmp_path / "cam0_12bit.tif"
    img12 = np.full((16, 16), 1024, dtype=np.uint16)
    img12[0, 0] = 4095
    cv2.imwrite(str(p12), img12)
    rgb12 = load_bop_rgb_image(p12)
    assert rgb12.dtype == np.uint8 and rgb12.shape == (16, 16, 3)
    assert int(rgb12[0, 0, 0]) == 255
    assert abs(int(rgb12[8, 8, 0]) - 64) <= 1  # 1024 / 4095 * 255 ~= 63.77 (buggy IMREAD_COLOR gave 4)

    p16 = tmp_path / "cam_16bit.tif"
    img16 = np.full((16, 16), 32768, dtype=np.uint16)
    img16[0, 0] = 65535
    cv2.imwrite(str(p16), img16)
    rgb16 = load_bop_rgb_image(p16)
    assert int(rgb16[0, 0, 0]) == 255
    assert abs(int(rgb16[8, 8, 0]) - 128) <= 1

    p8 = tmp_path / "cam_bgr8.png"
    bgr8 = np.zeros((16, 16, 3), dtype=np.uint8)
    bgr8[:, :, 2] = 200  # red in BGR
    cv2.imwrite(str(p8), bgr8)
    rgb8 = load_bop_rgb_image(p8)
    assert int(rgb8[0, 0, 0]) == 200 and int(rgb8[0, 0, 2]) == 0
