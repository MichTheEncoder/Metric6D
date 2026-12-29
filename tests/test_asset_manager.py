"""Unit and API tests for the Metric6D 3D Object Asset Manager."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from metric6d.demo.assets import AssetLibrary, render_thumbnail_cpu
from metric6d.apps.live_demo import create_app


def _make_box_glb(path: Path, extents: tuple[float, float, float], offset=(0.0, 0.0, 0.0)) -> None:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(offset)
    mesh.visual.vertex_colors = np.tile(np.array([40, 190, 220, 255], dtype=np.uint8), (len(mesh.vertices), 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path), file_type="glb")


def _make_box_obj(path: Path, extents: tuple[float, float, float]) -> None:
    mesh = trimesh.creation.box(extents=extents)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path), file_type="obj")


@pytest.fixture()
def synthetic_library(tmp_path: Path) -> AssetLibrary:
    # 1. Synthetic RoboDojo directory (meters + description.json + curated thumb)
    rd = tmp_path / "robodojo"
    bottle_dir = rd / "Rigid" / "bottle" / "00025"
    bottle_dir.mkdir(parents=True)
    (bottle_dir / "object.usdz").write_bytes(b"fake-usdz")
    (bottle_dir / "metadata.json").write_text(
        json.dumps(
            {
                "physics": {"mass": 0.52},
                "geometry": {
                    "faces": 12000,
                    "vertices": 6000,
                    "aligned_bbox": {"extents": [0.064, 0.064, 0.204]},
                },
            }
        ),
        encoding="utf-8",
    )
    (bottle_dir / "description.json").write_text(
        json.dumps(
            {
                "caption": {
                    "name": ["Dongfang Shuye", "Oriental Tree Leaf"],
                    "size": ["around 500ml", "single-serving"],
                    "color": ["pale yellow liquid", "white label with blue butterfly", "silver cap"],
                    "material": ["transparent plastic bottle"],
                    "shape": ["octagonal body", "narrow neck"],
                },
                "description": ["Dongfang Shuye 500ml herbal tea bottle"],
            }
        ),
        encoding="utf-8",
    )
    rd_curated = tmp_path / "robodojo_catalog"
    (rd_curated / "thumbs").mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 140, 180)).save(rd_curated / "thumbs" / "Rigid_bottle_00025.jpg")

    # 2. Synthetic RoboTwin directory (visual GLB + duplicate collision GLB + Objaverse + PartNet)
    rt_root = tmp_path / "robotwin" / "assets" / "objects"
    rt_desc = tmp_path / "robotwin" / "description" / "objects_description"
    _make_box_glb(rt_root / "001_bottle" / "visual" / "base9.glb", (0.8, 1.9, 0.8), offset=(1.0, 2.0, -0.5))
    # Collision duplicate MUST be skipped
    _make_box_glb(rt_root / "001_bottle" / "collision" / "base9.glb", (0.8, 1.9, 0.8))
    (rt_root / "001_bottle" / "model_data9.json").write_text(
        json.dumps({"extents": [0.8, 1.9, 0.8], "scale": [0.1, 0.1, 0.1]}),
        encoding="utf-8",
    )
    (rt_desc / "001_bottle").mkdir(parents=True)
    (rt_desc / "001_bottle" / "base9.json").write_text(
        json.dumps(
            {
                "raw_description": "bottle",
                "seen": ["brown plastic bottle", "bottle with green screw cap"],
                "unseen": ["plastic Starbucks coffee bottle"],
            }
        ),
        encoding="utf-8",
    )

    # Objaverse subtype (textured.obj indexed, coacd_collision.obj skipped)
    _make_box_obj(rt_root / "objaverse" / "can" / "006" / "textured.obj", (0.06, 0.12, 0.06))
    _make_box_obj(rt_root / "objaverse" / "can" / "006" / "coacd_collision.obj", (0.06, 0.12, 0.06))
    (rt_root / "objaverse" / "can" / "006" / "model_annnotation.json").write_text(
        json.dumps({"object_size": [0.06, 0.12, 0.06], "object_symmetry": 3}),
        encoding="utf-8",
    )
    Image.new("RGB", (64, 64), (200, 60, 60)).save(rt_root / "objaverse" / "can" / "006" / "006.jpg")

    # PartNet subtype
    pnet = rt_root / "010_pen" / "101685"
    _make_box_obj(pnet / "textured_objs" / "part0.obj", (0.2, 2.8, 0.2))
    (pnet / "mobility.urdf").write_text("<robot/>", encoding="utf-8")
    (pnet / "meta.json").write_text(json.dumps({"model_cat": "Pen"}), encoding="utf-8")
    (pnet / "model_data.json").write_text(json.dumps({"scale": 0.05}), encoding="utf-8")
    (pnet / "bounding_box.json").write_text(json.dumps({"min": [-0.1, -1.4, -0.1], "max": [0.1, 1.4, 0.1]}), encoding="utf-8")

    # Helper vis_box must be ignored
    _make_box_glb(rt_root / "vis_box" / "base.glb", (1.0, 1.0, 1.0))

    # 3. Synthetic Curated directory
    curated = tmp_path / "curated"
    _make_box_glb(curated / "oriental_leaf" / "oriental_leaf_500ml.glb", (0.064, 0.204, 0.064))

    return AssetLibrary(
        assets_dir=tmp_path / "work_assets",
        robodojo_dir=rd,
        robotwin_dir=rt_root,
        robotwin_desc_dir=rt_desc,
        curated_dir=curated,
        robodojo_curated_dir=rd_curated,
        auto_load=True,
    )


def test_indexing_deduplication_and_millimeter_extents(synthetic_library: AssetLibrary) -> None:
    lib = synthetic_library
    st = lib.stats()
    # 1 curated + 1 robodojo + 3 unique robotwin (visual glb + objaverse + partnet) = 5
    assert st["total"] == 5
    assert st["by_source"] == {"curated": 1, "robodojo": 1, "robotwin": 3}

    rd_rec = lib.get("robodojo__rigid__bottle__00025")
    assert rd_rec is not None
    assert rd_rec.featured is True
    assert rd_rec.has_thumb is True
    assert rd_rec.capacity_spec == "500ml"
    assert rd_rec.extents_mm == [64.0, 64.0, 204.0]
    assert rd_rec.mass_kg == pytest.approx(0.52)

    rt_rec = lib.get("robotwin__001_bottle__base9")
    assert rt_rec is not None
    # extents [0.8, 1.9, 0.8] * scale 0.1 * 1000 = [80, 190, 80] mm
    assert rt_rec.extents_mm == [80.0, 190.0, 80.0]
    assert "brown" in rt_rec.colors
    assert "green" in rt_rec.pattern_notes.lower()
    assert rt_rec.symmetry_axis == [0.0, 1.0, 0.0]

    ob_rec = lib.get("robotwin__objaverse__can__006")
    assert ob_rec is not None
    assert ob_rec.extents_mm == [60.0, 120.0, 60.0]
    assert ob_rec.has_thumb is True

    pn_rec = lib.get("robotwin__partnet__010_pen__101685")
    assert pn_rec is not None
    # (2.8) * 0.05 * 1000 = 140 mm
    assert pn_rec.extents_mm == [10.0, 140.0, 10.0]


def test_search_normalization_and_cpu_thumbnail(synthetic_library: AssetLibrary) -> None:
    lib = synthetic_library

    # Multi-token search by capacity + pattern
    res = lib.search(q="500ml butterfly")
    assert res["total"] == 1
    assert res["items"][0]["id"] == "robodojo__rigid__bottle__00025"

    # Search RoboTwin by appearance phrase & Chinese category alias
    res2 = lib.search(q="starbucks green", source="robotwin")
    assert res2["total"] == 1
    assert res2["items"][0]["id"] == "robotwin__001_bottle__base9"
    res_zh = lib.search(q="瓶子 starbucks")
    assert res_zh["total"] == 1
    assert res_zh["items"][0]["id"] == "robotwin__001_bottle__base9"

    # Size range filter
    res3 = lib.search(min_size_mm=180, max_size_mm=210)
    ids3 = {it["id"] for it in res3["items"]}
    assert "robotwin__001_bottle__base9" in ids3
    assert "curated__oriental_leaf_500ml" in ids3
    assert "robotwin__objaverse__can__006" not in ids3

    # On-demand normalization centers the offset RoboTwin GLB and scales it to mm
    glb_path = lib.ensure_normalized_glb("robotwin__001_bottle__base9")
    assert glb_path.is_file()
    mesh = trimesh.load(str(glb_path), force="mesh", process=False)
    assert np.allclose(mesh.bounds.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-2)
    assert np.allclose(mesh.extents, [80.0, 190.0, 80.0], atol=1e-1)

    # PartNet multi-obj normalization
    pn_glb = lib.ensure_normalized_glb("robotwin__partnet__010_pen__101685")
    assert pn_glb.is_file()
    pn_mesh = trimesh.load(str(pn_glb), force="mesh", process=False)
    assert np.allclose(pn_mesh.extents, [10.0, 140.0, 10.0], atol=1e-1)

    # CPU thumbnail produces crisp 256x256 RGB PNG
    thumb_p = lib.ensure_thumbnail("robotwin__001_bottle__base9", size=256, device="cpu")
    assert thumb_p.is_file()
    im = Image.open(thumb_p)
    assert im.size == (256, 256)
    arr = np.asarray(im)
    assert arr.std() > 5.0


def test_fastapi_endpoints_edit_upload_clone_delete_and_ui(synthetic_library: AssetLibrary, tmp_path: Path) -> None:
    app = create_app(synthetic_library)
    client = TestClient(app)

    # Serve index.html and vendored offline Three.js
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Metric6D" in r_idx.text
    r_three = client.get("/vendor/three/three.module.js")
    assert r_three.status_code == 200
    assert len(r_three.content) > 100_000
    r_gltf = client.get("/vendor/three/GLTFLoader.js")
    assert r_gltf.status_code == 200
    assert "./BufferGeometryUtils.js" in r_gltf.text

    # List & search API
    r_list = client.get("/api/assets", params={"q": "starbucks"})
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 1

    # Download normalized GLB & auto-generated thumb
    r_mesh = client.get("/api/assets/robotwin__001_bottle__base9/mesh")
    assert r_mesh.status_code == 200
    assert r_mesh.content[:4] == b"glTF"
    r_thumb = client.get("/api/assets/robotwin__001_bottle__base9/thumb")
    assert r_thumb.status_code == 200

    # Patch specs + rescale and verify override survives reindex()
    r_patch = client.patch(
        "/api/assets/robotwin__001_bottle__base9",
        json={
            "name_zh": "星巴克棕瓶咖啡 280ml",
            "capacity_spec": "280ml",
            "pattern_notes": "棕色瓶身配绿色旋盖",
            "target_max_extent_mm": 220.0,
            "featured": True,
        },
    )
    assert r_patch.status_code == 200
    patched = r_patch.json()["asset"]
    assert patched["name_zh"] == "星巴克棕瓶咖啡 280ml"
    assert patched["max_extent_mm"] == pytest.approx(220.0, abs=0.2)

    r_re = client.post("/api/assets/reindex")
    assert r_re.status_code == 200
    r_get = client.get("/api/assets/robotwin__001_bottle__base9")
    assert r_get.json()["asset"]["name_zh"] == "星巴克棕瓶咖啡 280ml"
    assert r_get.json()["asset"]["capacity_spec"] == "280ml"

    # Built-in asset deletion must be rejected
    assert client.delete("/api/assets/robotwin__001_bottle__base9").status_code == 400

    # Clone with new physical size (e.g. 500ml -> 900ml)
    r_clone = client.post(
        "/api/assets/curated__oriental_leaf_500ml/clone",
        json={
            "name": "Oriental Leaf 900ml",
            "name_zh": "东方树叶 900ml 大瓶",
            "capacity_spec": "900ml",
            "target_max_extent_mm": 260.0,
        },
    )
    assert r_clone.status_code == 200
    cloned = r_clone.json()["asset"]
    assert cloned["is_custom"] is True
    assert cloned["max_extent_mm"] == pytest.approx(260.0, abs=0.2)
    assert cloned["capacity_spec"] == "900ml"

    # Upload a fresh custom GLB
    up_path = tmp_path / "custom_mug.glb"
    _make_box_glb(up_path, (0.09, 0.11, 0.09))
    with up_path.open("rb") as f:
        r_up = client.post(
            "/api/assets/upload",
            files={"file": ("custom_mug.glb", f, "model/gltf-binary")},
            data={
                "name": "Ceramic Mug",
                "name_zh": "白色陶瓷马克杯",
                "category": "mug",
                "unit_mode": "target",
                "target_max_extent_mm": "115",
                "capacity_spec": "350ml",
                "pattern_notes": "纯白哑光釉面带侧把手",
                "prompts": "mug, cup",
                "symmetry_axis": "0,1,0",
            },
        )
    assert r_up.status_code == 200
    uploaded = r_up.json()["asset"]
    assert uploaded["max_extent_mm"] == pytest.approx(115.0, abs=0.2)
    assert uploaded["has_normalized_glb"] is True
    assert uploaded["has_thumb"] is True

    # Delete custom upload
    assert client.delete(f"/api/assets/{uploaded['id']}").status_code == 200
    assert client.get(f"/api/assets/{uploaded['id']}").status_code == 404


def test_bundled_curated_assets_work_out_of_the_box(tmp_path: Path) -> None:
    """Fresh repo clone (no RoboDojo/RoboTwin/result dirs) still serves all 8 curated 3D assets."""
    lib = AssetLibrary(
        assets_dir=tmp_path / "fresh_cache",
        robodojo_dir=tmp_path / "missing_rd",
        robotwin_dir=tmp_path / "missing_rt",
        curated_dir=None,
        auto_load=True,
    )
    recs = lib.all_records()
    assert len(recs) == 8
    assert all(r.source == "curated" for r in recs)
    assert all(r.has_normalized_glb and r.has_thumb for r in recs)

    ol = lib.get("curated__oriental_leaf_500ml")
    assert ol is not None
    assert ol.max_extent_mm() == pytest.approx(204.0, abs=1.0)
    glb = lib.ensure_normalized_glb("curated__oriental_leaf_500ml")
    assert glb.is_file() and glb.stat().st_size > 100_000
    thumb = lib.get_existing_thumbnail("curated__oriental_leaf_500ml")
    assert thumb is not None and thumb.is_file()


def test_remote_bundle_export_and_on_demand_lazy_fetch(
    synthetic_library: AssetLibrary, tmp_path: Path
) -> None:
    """Export a portable remote bundle, bootstrap only index+thumbs, then lazy-fetch GLBs on demand."""
    src_lib = synthetic_library
    # Prepare normalized GLBs & thumbnails on publisher side
    src_lib.ensure_normalized_glb("curated__oriental_leaf_500ml")
    src_lib.ensure_thumbnail("curated__oriental_leaf_500ml", device="cpu")
    src_lib.ensure_normalized_glb("robotwin__001_bottle__base9")
    src_lib.ensure_thumbnail("robotwin__001_bottle__base9", device="cpu")

    bundle_dir = tmp_path / "remote_hub"
    exp = src_lib.export_remote_bundle(bundle_dir)
    assert exp["count"] == 2
    assert exp["glb_count"] == 2
    assert exp["thumb_count"] == 2
    assert (bundle_dir / "catalog.json").is_file()
    assert (bundle_dir / "thumbs.tar.gz").is_file()
    assert (bundle_dir / "README.md").is_file()
    assert (bundle_dir / "objects" / "robotwin__001_bottle__base9" / "normalized.glb").is_file()

    # Fresh laptop client with NO local RoboTwin/RoboDojo/curated datasets, pointing at remote hub
    client_cache = tmp_path / "laptop_cache"
    client_lib = AssetLibrary(
        assets_dir=client_cache,
        robodojo_dir=tmp_path / "missing_rd",
        robotwin_dir=tmp_path / "missing_rt",
        curated_dir=tmp_path / "missing_cur",
        remote_repo=bundle_dir.as_uri(),
        remote_provider="http",
        auto_load=True,
    )
    assert client_lib.remote_config_path.is_file()
    st = client_lib.stats()
    assert st["total"] == 2
    assert st["ready_thumb"] == 2
    # Zero GLBs downloaded at startup (lazy on demand!)
    assert st["ready_glb"] == 0
    assert st["remote"]["provider"] == "http"

    app = create_app(client_lib)
    http = TestClient(app)

    # Thumbnail is already available immediately from thumbs.tar.gz
    r_th = http.get("/api/assets/robotwin__001_bottle__base9/thumb")
    assert r_th.status_code == 200
    assert r_th.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Clicking the asset fetches ONLY that single GLB on demand and caches it locally
    r_mesh = http.get("/api/assets/robotwin__001_bottle__base9/mesh")
    assert r_mesh.status_code == 200
    assert r_mesh.content[:4] == b"glTF"
    assert client_lib.stats()["ready_glb"] == 1
    assert client_lib.normalized_glb_path("robotwin__001_bottle__base9").is_file()

    # Batch pre-download fetches remaining GLBs cleanly
    dl_res = client_lib.download_remote_assets(with_glbs=True, workers=2)
    assert dl_res["glb_ok"] == 1
    assert dl_res["glb_fail"] == 0
    assert client_lib.stats()["ready_glb"] == 2
