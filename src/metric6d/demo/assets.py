"""Lightweight 3D object asset library for Metric6D live tracking and asset management.

Indexes and normalizes built-in 3D assets (curated real-world demos, RoboDojo, RoboTwin)
alongside user-uploaded and cloned custom assets, with persistent millimeter-scale GLB
caching, thumbnails, structured real-world specifications, and optional DINOv3 template banks.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
from typing import Any, Callable
import urllib.parse
import urllib.request

import cv2
import numpy as np
from PIL import Image
import trimesh

from metric6d.utils import get_paths

_SUPPORTED_UPLOAD_EXTS = {".glb", ".gltf", ".obj", ".ply", ".stl", ".usdz", ".usd"}
_CAPACITY_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:ml|mL|L|cl|oz|g|kg))\b", re.IGNORECASE)
_SYMMETRIC_CATEGORIES = {
    "bottle",
    "can",
    "cup",
    "mug",
    "thermos",
    "jar",
    "bowl",
    "plate",
    "glass",
    "pot",
    "vase",
    "kettle",
    "cylinder",
    "bell",
    "coaster",
    "pitcher",
    "shampoo",
    "lotion",
    "body_lotion",
    "yogurt",
    "noodles",
    "ice_cream",
    "candle",
    "tea_can",
}
_COLOR_WORDS = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
    "grey",
    "silver",
    "gold",
    "beige",
    "transparent",
    "clear",
    "translucent",
    "cyan",
    "teal",
    "navy",
    "cream",
    "metallic",
)
_MATERIAL_WORDS = (
    "plastic",
    "glass",
    "metal",
    "metallic",
    "aluminum",
    "steel",
    "ceramic",
    "wood",
    "wooden",
    "paper",
    "cardboard",
    "rubber",
    "silicone",
    "fabric",
    "cloth",
    "leather",
    "porcelain",
    "foam",
)
_SHAPE_WORDS = (
    "cylindrical",
    "octagonal",
    "square",
    "rectangular",
    "round",
    "spherical",
    "curved",
    "tapered",
    "ribbed",
    "grooved",
    "flat",
    "slender",
    "tall",
    "short",
    "narrow neck",
    "handle",
    "screw cap",
    "beveled",
)

# Bilingual Chinese search aliases so Chinese queries match English RoboDojo/RoboTwin catalogs
_CATEGORY_ZH_ALIASES: dict[str, str] = {
    "bottle": "瓶子 饮料瓶 水瓶 瓶",
    "can": "易拉罐 罐子 罐头 罐",
    "cup": "杯子 水杯 茶杯",
    "cup_with_liquid": "杯子 水杯 饮料杯",
    "mug": "马克杯 水杯 咖啡杯",
    "thermos": "保温杯 水壶",
    "kettle": "水壶 烧水壶 茶壶",
    "bowl": "碗 餐碗",
    "plate": "盘子 餐盘",
    "mouse": "鼠标 无线鼠标",
    "keyboard": "键盘",
    "laptop": "笔记本 电脑 笔记本电脑",
    "phone": "手机 电话",
    "camera": "相机 照相机",
    "gamepad": "游戏手柄 手柄",
    "calculator": "计算器",
    "microphone": "麦克风 话筒",
    "hammer": "锤子 铁锤",
    "screwdriver": "螺丝刀 起子",
    "wrench": "扳手",
    "pliers": "钳子",
    "scissors": "剪刀",
    "cutter": "美工刀 裁纸刀",
    "knife": "刀 小刀",
    "pen": "笔 签字笔 钢笔 圆珠笔",
    "marker": "马克笔 记号笔",
    "pencil": "铅笔",
    "stapler": "订书机",
    "tape": "胶带",
    "eraser": "橡皮 橡皮擦",
    "book": "书 书本 书籍",
    "box": "盒子 纸盒 包装盒",
    "shoe_box": "鞋盒 盒子",
    "shoe": "鞋子 鞋 运动鞋",
    "slipper": "拖鞋",
    "glasses": "眼镜 墨镜",
    "clock": "时钟 闹钟",
    "bell": "按铃 铃铛",
    "toy": "玩具",
    "block": "积木 方块",
    "apple": "苹果 水果",
    "banana": "香蕉 水果",
    "orange": "橙子 橘子 水果",
    "bread": "面包 食物",
    "hamburg": "汉堡 食物",
    "french_fries": "薯条 食物",
    "noodles": "泡面 方便面 桶面",
    "yogurt": "酸奶 酸奶杯",
    "ice_cream": "冰淇淋 雪糕",
    "cereal": "麦片 谷物盒",
    "coffee_bag": "咖啡 咖啡袋",
    "juice_carton": "果汁 果汁盒 饮料盒",
    "chocolate_bag": "巧克力 零食袋",
    "body_lotion": "身体乳 乳液 护肤品",
    "shampoo": "洗发水 瓶子",
    "pot": "锅 汤锅",
    "kitchenpot": "锅 汤锅 厨具",
    "pan": "平底锅 煎锅",
    "spoon": "勺子 汤勺",
    "fork": "叉子",
    "tray": "托盘 盘子",
    "dustbin": "垃圾桶",
    "plant_pot": "花盆 盆栽",
    "oven": "烤箱 微波炉",
    "microwave": "微波炉",
    "cabinet": "柜子 抽屉柜",
    "chair": "椅子",
    "lamp": "台灯 灯",
    "pillow": "枕头 抱枕",
    "towel": "毛巾",
    "bag": "包 袋子",
    "backpack": "背包 书包",
    "dumbbell": "哑铃",
    "coaster": "杯垫",
    "mahjong": "麻将",
}

# Verified real-world demo meshes under repo_root/result/demo/
_CURATED_SPECS: list[dict[str, Any]] = [
    {
        "id": "curated__oriental_leaf_500ml",
        "relpath": "oriental_leaf/oriental_leaf_500ml.glb",
        "name": "Oriental Leaf Tea Bottle 500ml",
        "name_zh": "东方树叶 500ml",
        "category": "bottle",
        "subcategory": "drinks",
        "capacity_spec": "500ml",
        "colors": ["pale yellow liquid", "white label", "green text", "silver cap"],
        "pattern_notes": "八角透明瓶身，白色纸标带绿色字体与蓝蝴蝶图案，银色螺旋瓶盖，绿色瓶脖环",
        "materials": ["transparent plastic", "printed paper label"],
        "shapes": ["octagonal body", "narrow neck", "beveled base"],
        "prompts": ["bottle", "tea bottle"],
        "symmetry_axis": [0.0, 1.0, 0.0],
        "description": "东方树叶 500ml 无糖茶饮料瓶（已实拍验证高速手转 796°/s 与 6 瓶双层堆叠追踪）",
    },
    {
        "id": "curated__jasmine_honey_tea_500ml",
        "relpath": "jasmine_honey_tea/jasmine_honey_tea_500ml.glb",
        "name": "Jasmine Honey Tea 500ml",
        "name_zh": "康师傅茉莉蜜茶 500ml",
        "category": "bottle",
        "subcategory": "drinks",
        "capacity_spec": "500ml",
        "colors": ["amber tea", "green/white floral label", "yellow-green cap"],
        "pattern_notes": "圆柱透明饮料瓶，绿白茉莉花图案包装标签（已实拍验证冷柜 9 瓶同款追踪）",
        "materials": ["transparent plastic", "printed wrap label"],
        "shapes": ["cylindrical", "narrow neck"],
        "prompts": ["bottle", "tea bottle"],
        "symmetry_axis": [0.0, 1.0, 0.0],
        "description": "500ml 茉莉蜜茶圆柱饮料瓶（冷柜 9 实例对称锁偏航实拍资产）",
    },
    {
        "id": "curated__cola_330ml_recon",
        "relpath": "recon_cola/cola_330ml_recon.glb",
        "name": "Cola Can 330ml (Reconstructed)",
        "name_zh": "可口可乐 330ml 细罐（重建）",
        "category": "can",
        "subcategory": "drinks",
        "capacity_spec": "330ml",
        "colors": ["red", "white logo", "silver top"],
        "pattern_notes": "经典红色细高铝罐，白色飘带字样，顶部银色易拉环（58×145×58 mm）",
        "materials": ["aluminum metal"],
        "shapes": ["cylindrical can"],
        "prompts": ["can", "soda can"],
        "symmetry_axis": [0.0, 1.0, 0.0],
        "description": "手机环拍重建的 330ml 可乐细罐实拍资产（轮廓 IoU 0.986）",
    },
    {
        "id": "curated__desk_bell",
        "relpath": "desk_scene/meshes/desk_bell.ply",
        "name": "Chrome Desk Call Bell",
        "name_zh": "桌面金属按铃",
        "category": "bell",
        "subcategory": "office",
        "capacity_spec": "",
        "colors": ["silver chrome", "black base"],
        "pattern_notes": "高反光银色金属半球罩，顶部黑色按钮，黑色防滑底座",
        "materials": ["chrome metal", "black plastic base"],
        "shapes": ["dome", "cylindrical base"],
        "prompts": ["bell", "desk bell", "metal object"],
        "symmetry_axis": [0.0, 1.0, 0.0],
        "description": "办公桌面金属服务按铃（已实拍验证多物体桌面手部遮挡追踪）",
    },
    {
        "id": "curated__wireless_mouse",
        "relpath": "desk_scene/meshes/wireless_mouse.ply",
        "name": "Wireless Computer Mouse",
        "name_zh": "无线鼠标",
        "category": "mouse",
        "subcategory": "electronics",
        "capacity_spec": "",
        "colors": ["dark gray", "black"],
        "pattern_notes": "流线型办公无线鼠标，顶部滚轮与分体左右按键",
        "materials": ["matte plastic"],
        "shapes": ["ergonomic curved"],
        "prompts": ["mouse", "computer mouse"],
        "symmetry_axis": None,
        "description": "常见桌面无线办公鼠标",
    },
    {
        "id": "curated__vienna_thermos",
        "relpath": "desk_scene/meshes/vienna_thermos.ply",
        "name": "Insulated Thermos Tumbler",
        "name_zh": "直身保温杯",
        "category": "thermos",
        "subcategory": "drinks",
        "capacity_spec": "500ml",
        "colors": ["metallic", "matte finish"],
        "pattern_notes": "圆柱直身不锈钢保温杯，平顶旋盖",
        "materials": ["stainless steel", "plastic lid"],
        "shapes": ["cylindrical"],
        "prompts": ["thermos", "bottle", "tumbler"],
        "symmetry_axis": [0.0, 1.0, 0.0],
        "description": "桌面直身保温杯",
    },
    {
        "id": "curated__silver_pen",
        "relpath": "desk_scene/meshes/silver_pen.glb",
        "name": "Silver Metal Pen",
        "name_zh": "银色金属签字笔",
        "category": "pen",
        "subcategory": "office",
        "capacity_spec": "",
        "colors": ["silver", "metallic"],
        "pattern_notes": "细长银色金属笔杆，带笔夹",
        "materials": ["metal"],
        "shapes": ["slender cylinder"],
        "prompts": ["pen", "marker"],
        "symmetry_axis": None,
        "description": "办公桌面金属签字笔",
    },
    {
        "id": "curated__green_bottle",
        "relpath": "desk_scene/meshes/green_bottle.ply",
        "name": "Green Beverage Bottle",
        "name_zh": "绿色饮料瓶",
        "category": "bottle",
        "subcategory": "drinks",
        "capacity_spec": "500ml",
        "colors": ["green"],
        "pattern_notes": "绿色瓶身塑料饮料瓶",
        "materials": ["plastic"],
        "shapes": ["cylindrical", "narrow neck"],
        "prompts": ["bottle"],
        "symmetry_axis": [0.0, 1.0, 0.0],
        "description": "绿色塑料饮料瓶",
    },
]

_EDITABLE_FIELDS = {
    "name",
    "name_zh",
    "category",
    "subcategory",
    "featured",
    "capacity_spec",
    "mass_kg",
    "colors",
    "pattern_notes",
    "materials",
    "shapes",
    "description",
    "tags",
    "prompts",
    "symmetry_axis",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slugify(value: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_")
    return s or "asset"


def _clean_category(raw: str) -> str:
    # Strip numeric prefixes like "001_bottle" -> "bottle"
    cleaned = re.sub(r"^\d+_", "", raw.strip()).lower()
    cleaned = cleaned.replace("-", "_")
    return cleaned or "object"


def _extract_capacity(texts: list[str]) -> str:
    for text in texts:
        m = _CAPACITY_RE.search(text or "")
        if m:
            tok = re.sub(r"\s+", "", m.group(1))
            if tok.lower().endswith("ml"):
                return tok[:-2] + "ml"
            if tok.lower().endswith("l") and not tok.lower().endswith("cl"):
                return tok[:-1] + "L"
            return tok
    return ""


def _extract_keywords(texts: list[str], vocab: tuple[str, ...], limit: int = 6) -> list[str]:
    joined = " ".join(t.lower() for t in texts if t)
    found: list[str] = []
    for word in vocab:
        if re.search(rf"\b{re.escape(word)}\b", joined):
            if word not in found:
                found.append(word)
        if len(found) >= limit:
            break
    return found


def _default_symmetry_axis(category: str, shapes: list[str]) -> list[float] | None:
    cat = _clean_category(category)
    if cat in _SYMMETRIC_CATEGORIES:
        return [0.0, 1.0, 0.0]
    joined = " ".join(shapes).lower()
    if "cylindrical" in joined or "octagonal" in joined:
        return [0.0, 1.0, 0.0]
    return None


def _default_prompts(category: str, name: str) -> list[str]:
    cat_words = _clean_category(category).replace("_", " ").strip()
    prompts: list[str] = []
    if cat_words and cat_words not in ("object", "custom", "misc", "other"):
        prompts.append(cat_words)
    clean_name = re.sub(r"[^a-zA-Z0-9\s-]+", " ", name).strip().lower()
    words = [w for w in clean_name.split() if len(w) >= 3 and not w.isdigit()]
    if words:
        phrase = " ".join(words[:3])
        if phrase and phrase not in prompts:
            prompts.append(phrase)
    if not prompts:
        prompts.append("object")
    return prompts[:3]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_trimesh_any(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"Expected a non-empty triangle mesh at {path.name}")
    return loaded


def _load_partnet_meshes(partnet_dir: Path) -> trimesh.Trimesh:
    obj_dir = partnet_dir / "textured_objs"
    obj_files = sorted(obj_dir.glob("*.obj")) if obj_dir.is_dir() else sorted(partnet_dir.glob("*.obj"))
    meshes: list[trimesh.Trimesh] = []
    for obj_p in obj_files:
        if "collision" in obj_p.name.lower():
            continue
        try:
            m = _load_trimesh_any(obj_p)
            meshes.append(m)
        except Exception:
            continue
    if not meshes:
        raise ValueError(f"No valid triangle meshes found in PartNet dir {partnet_dir.name}")
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


def _downsize_mesh_textures(mesh: trimesh.Trimesh, max_size: int = 1024) -> None:
    visual = getattr(mesh, "visual", None)
    mat = getattr(visual, "material", None)
    if mat is None:
        return
    for attr in ("image", "baseColorTexture"):
        img = getattr(mat, attr, None)
        if isinstance(img, Image.Image):
            w, h = img.size
            if max(w, h) > max_size:
                scale = max_size / float(max(w, h))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                setattr(mat, attr, img.resize((nw, nh), Image.Resampling.LANCZOS))


def _normalize_trimesh_to_mm(
    mesh: trimesh.Trimesh,
    *,
    scale_vec: float | list[float] | tuple[float, float, float] | None = None,
    target_max_extent_mm: float | None = None,
    center: bool = True,
) -> tuple[trimesh.Trimesh, list[float], float]:
    out = mesh.copy()
    verts = np.asarray(out.vertices, dtype=np.float64)
    if not len(verts) or not np.isfinite(verts).all():
        verts = np.nan_to_num(verts, nan=0.0, posinf=0.0, neginf=0.0)
    if scale_vec is not None:
        if isinstance(scale_vec, (list, tuple, np.ndarray)):
            sv = np.asarray(scale_vec, dtype=np.float64).reshape(3)
            verts = verts * sv[None, :]
        else:
            verts = verts * float(scale_vec)
    ext = verts.max(axis=0) - verts.min(axis=0)
    max_ext = float(ext.max())
    if target_max_extent_mm is not None and float(target_max_extent_mm) > 0.0 and max_ext > 1e-8:
        verts = verts * (float(target_max_extent_mm) / max_ext)
        ext = verts.max(axis=0) - verts.min(axis=0)
    if center:
        verts = verts - 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    out.vertices = verts
    _downsize_mesh_textures(out, max_size=1024)
    ext_list = [round(float(x), 2) for x in ext.tolist()]
    diam = round(float(np.linalg.norm(ext)), 2)
    return out, ext_list, diam


def _sample_face_colors_rgb(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return (F, 3) float32 RGB in [0, 1] from texture UV, vertex colors, or face colors."""
    n_faces = len(mesh.faces)
    default_rgb = np.full((n_faces, 3), 0.72, dtype=np.float32)
    visual = getattr(mesh, "visual", None)
    if visual is None:
        return default_rgb

    # Try UV texture sampling at face UV centroids
    uv = getattr(visual, "uv", None)
    mat = getattr(visual, "material", None)
    tex_img = None
    if mat is not None:
        tex_img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if uv is not None and isinstance(tex_img, Image.Image) and len(uv) == len(mesh.vertices):
        try:
            arr = np.asarray(tex_img.convert("RGB"), dtype=np.float32) / 255.0
            th, tw = arr.shape[:2]
            face_uv = np.asarray(uv, dtype=np.float32)[mesh.faces].mean(axis=1)
            u = np.clip(np.mod(face_uv[:, 0], 1.0) * (tw - 1), 0, tw - 1).astype(np.int32)
            v = np.clip((1.0 - np.mod(face_uv[:, 1], 1.0)) * (th - 1), 0, th - 1).astype(np.int32)
            return arr[v, u]
        except Exception:
            pass

    # Try baseColorFactor on PBR material
    if mat is not None:
        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None and len(bcf) >= 3:
            c = np.asarray(bcf[:3], dtype=np.float32)
            if c.max() > 1.0:
                c = c / 255.0
            return np.broadcast_to(np.clip(c, 0.0, 1.0)[None, :], (n_faces, 3)).copy()

    try:
        fc = getattr(visual, "face_colors", None)
        if fc is not None and len(fc) == n_faces:
            arr = np.asarray(fc[:, :3], dtype=np.float32)
            if arr.max() > 1.0:
                arr = arr / 255.0
            return np.clip(arr, 0.0, 1.0)
    except Exception:
        pass

    try:
        vc = getattr(visual, "vertex_colors", None)
        if vc is not None and len(vc) == len(mesh.vertices):
            arr = np.asarray(vc[:, :3], dtype=np.float32)
            if arr.max() > 1.0:
                arr = arr / 255.0
            return np.clip(arr[mesh.faces].mean(axis=1), 0.0, 1.0)
    except Exception:
        pass

    return default_rgb


def render_thumbnail_cpu(mesh: trimesh.Trimesh, size: int = 256, yaw_deg: float = 34.0, pitch_deg: float = 20.0) -> np.ndarray:
    """Fast pure-CPU studio thumbnail renderer (painter's algorithm with Blinn-Phong shading)."""
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(verts) == 0 or len(faces) == 0:
        return np.full((size, size, 3), 18, dtype=np.uint8)

    # Subsample faces only for ultra-dense meshes; backface cull later avoids pinholes
    face_rgb = _sample_face_colors_rgb(mesh)
    if len(faces) > 60000:
        idx = np.linspace(0, len(faces) - 1, 60000).round().astype(np.int32)
        faces = faces[idx]
        face_rgb = face_rgb[idx]

    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    v = verts - center[None, :]
    diam = max(1e-4, float(np.linalg.norm(v.max(axis=0) - v.min(axis=0))))
    v = v / diam

    # Rotate Y-up mesh cleanly for a pleasant 3/4 view (screen +X right, +Y down)
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    # Flip Y for image coordinates after camera pitch/yaw
    R = Rx @ Ry
    vr = v @ R.T

    # Simple perspective projection looking from +Z toward origin
    cam_z = 2.05
    z = cam_z - vr[:, 2]
    z = np.clip(z, 0.2, 10.0)
    f = size * 1.48
    px = (vr[:, 0] / z) * f + 0.5 * size
    py = (-vr[:, 1] / z) * f + 0.5 * size

    tri_v = vr[faces]  # (F, 3, 3)
    e1 = tri_v[:, 1] - tri_v[:, 0]
    e2 = tri_v[:, 2] - tri_v[:, 0]
    nrm = np.cross(e1, e2)
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, np.maximum(nlen, 1e-6))

    # Back-to-front painter sort by centroid depth
    depths = tri_v[:, :, 2].mean(axis=1)
    order = np.argsort(depths)  # smaller Z is farther from +Z camera

    light_key = np.array([-0.40, 0.55, 0.73], dtype=np.float32)
    light_key /= np.linalg.norm(light_key)
    light_fill = np.array([0.65, -0.15, 0.74], dtype=np.float32)
    light_fill /= np.linalg.norm(light_fill)

    ndotk = np.abs(nrm @ light_key)
    ndotf = np.abs(nrm @ light_fill)
    shade = 0.28 + 0.56 * ndotk + 0.22 * ndotf
    shaded = np.clip(face_rgb * shade[:, None], 0.0, 1.0)
    shaded_u8 = (shaded * 255.0).astype(np.uint8)

    # Dark studio radial gradient background
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r2 = ((xx - 0.5 * size) / (0.65 * size)) ** 2 + ((yy - 0.5 * size) / (0.65 * size)) ** 2
    bg_fade = np.clip(1.0 - 0.45 * r2, 0.45, 1.0)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[..., 0] = np.clip(22.0 * bg_fade, 8, 34).astype(np.uint8)
    canvas[..., 1] = np.clip(31.0 * bg_fade, 12, 46).astype(np.uint8)
    canvas[..., 2] = np.clip(48.0 * bg_fade, 18, 66).astype(np.uint8)

    pts_2d = np.stack([px, py], axis=-1)
    tris_2d = np.rint(pts_2d[faces]).astype(np.int32)
    for fi in order:
        col = (int(shaded_u8[fi, 0]), int(shaded_u8[fi, 1]), int(shaded_u8[fi, 2]))
        cv2.fillConvexPoly(canvas, tris_2d[fi], col, lineType=cv2.LINE_AA)
    return canvas


def _find_blender() -> Path | None:
    env_bin = os.getenv("METRIC6D_BLENDER_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    which_b = shutil.which("blender")
    if which_b:
        return Path(which_b)
    paths = get_paths()
    candidates = [
        paths["repo_root"] / "env" / "blender",
    ]
    if "shared_root" in paths:
        candidates.insert(0, paths["shared_root"] / "env" / "blender")
    for base in candidates:
        if base.is_dir():
            bins = sorted(base.glob("*/blender"), reverse=True)
            for b in bins:
                if b.is_file():
                    return b
    return None


def convert_usd_to_glb_via_blender(usd_path: Path, out_glb: Path, *, timeout_s: int = 120) -> Path:
    """Convert a .usdz/.usd asset to a UV-textured .glb using headless Blender."""
    blender = _find_blender()
    if blender is None:
        raise RuntimeError(
            "Blender binary not found for USDZ/USD conversion. "
            "Set METRIC6D_BLENDER_BIN or install Blender."
        )
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    expr = (
        "import bpy, os, sys; "
        "src, dst = sys.argv[-2], sys.argv[-1]; "
        "bpy.ops.wm.read_factory_settings(use_empty=True); "
        "bpy.ops.wm.usd_import(filepath=os.path.abspath(src)); "
        "bpy.ops.export_scene.gltf("
        "filepath=os.path.abspath(dst), export_format='GLB', "
        "export_texcoords=True, export_normals=True, "
        "export_materials='EXPORT', export_yup=True)"
    )
    cmd = [str(blender), "--background", "--factory-startup", "--python-expr", expr, "--", str(usd_path), str(out_glb)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0 or not out_glb.is_file() or out_glb.stat().st_size == 0:
        err_tail = (proc.stderr or proc.stdout or "")[-600:]
        raise RuntimeError(f"Blender USD->GLB export failed (rc={proc.returncode}): {err_tail}")
    return out_glb


@dataclass
class AssetRecord:
    """Structured metadata and tracking specification for one 3D object asset."""

    id: str
    name: str
    name_zh: str = ""
    source: str = "upload"  # curated | robodojo | robotwin | upload
    source_ref: str = ""
    source_kind: str = "glb"  # glb | mesh | usdz | partnet_dir | upload
    source_relpath: str = ""
    category: str = "object"
    subcategory: str = ""
    featured: bool = False

    extents_mm: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    height_mm: float = 0.0
    diameter_mm: float = 0.0
    capacity_spec: str = ""
    mass_kg: float | None = None
    unit_scale: float = 1000.0
    scale_vec: list[float] | None = None

    colors: list[str] = field(default_factory=list)
    pattern_notes: str = ""
    materials: list[str] = field(default_factory=list)
    shapes: list[str] = field(default_factory=list)
    description: str = ""
    tags: list[str] = field(default_factory=list)

    prompts: list[str] = field(default_factory=lambda: ["object"])
    symmetry_axis: list[float] | None = None

    has_normalized_glb: bool = False
    has_thumb: bool = False
    has_template_bank: bool = False
    mesh_sha256: str | None = None
    num_faces: int | None = None
    num_vertices: int | None = None
    source_thumb_relpath: str | None = None

    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def max_extent_mm(self) -> float:
        return max(self.extents_mm) if self.extents_mm else 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["max_extent_mm"] = round(self.max_extent_mm(), 2)
        d["is_custom"] = self.source == "upload"
        # Strip internal source_relpath/source_thumb_relpath from API responses
        d.pop("source_relpath", None)
        d.pop("source_thumb_relpath", None)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AssetRecord:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def search_blob(self) -> str:
        zh_alias = _CATEGORY_ZH_ALIASES.get(self.category, "")
        parts = [
            self.id,
            self.name,
            self.name_zh,
            self.source,
            self.source_ref,
            self.category,
            self.subcategory,
            zh_alias,
            self.capacity_spec,
            self.pattern_notes,
            self.description,
            " ".join(self.colors),
            " ".join(self.materials),
            " ".join(self.shapes),
            " ".join(self.tags),
            " ".join(self.prompts),
        ]
        return " ".join(p for p in parts if p).lower()


def _safe_extract_thumbs_tar(tar_path: Path, objects_dir: Path) -> int:
    """Safely extract objects/<asset_id>/thumb.png entries from thumbs.tar.gz."""
    extracted = 0
    objects_root = objects_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            raw_name = member.name.lstrip("./")
            parts = Path(raw_name).parts
            if not parts or any(p in ("..", "") for p in parts):
                continue
            if len(parts) == 3 and parts[0] == "objects" and parts[2] == "thumb.png":
                asset_id = parts[1]
            elif len(parts) == 2 and parts[1] == "thumb.png":
                asset_id = parts[0]
            else:
                continue
            dst = (objects_root / asset_id / "thumb.png").resolve()
            if objects_root not in dst.parents:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is None:
                continue
            tmp_dst = dst.parent / f".thumb.{os.getpid()}.{threading.get_ident()}.tmp.png"
            try:
                with src_f, tmp_dst.open("wb") as out_f:
                    shutil.copyfileobj(src_f, out_f, length=1 << 16)
                tmp_dst.replace(dst)
                extracted += 1
            except Exception:
                tmp_dst.unlink(missing_ok=True)
                raise
    return extracted


class RemoteAssetClient:
    """Provider-agnostic remote 3D asset hub client (HuggingFace, ModelScope, HTTP/file)."""

    def __init__(
        self,
        repo: str,
        *,
        provider: str = "auto",
        revision: str = "main",
        token: str | None = None,
    ) -> None:
        self.repo = str(repo).strip()
        if not self.repo:
            raise ValueError("Remote repo must be non-empty")
        self.provider = self._resolve_provider(self.repo, provider)
        self.revision = str(revision or "main").strip()
        self.token = token

    @staticmethod
    def _resolve_provider(repo: str, provider: str) -> str:
        p = str(provider or "auto").strip().lower()
        if p in ("hf", "huggingface"):
            return "hf"
        if p in ("modelscope", "ms"):
            return "modelscope"
        if p in ("http", "https", "url", "file", "local"):
            return "http"
        if repo.startswith(("http://", "https://", "file://")) or Path(repo).is_dir():
            return "http"
        env_p = os.getenv("METRIC6D_ASSET_PROVIDER", "").strip().lower()
        if env_p in ("modelscope", "ms"):
            return "modelscope"
        if env_p in ("http", "https", "url", "file"):
            return "http"
        return "hf"

    def to_dict(self) -> dict[str, str]:
        return {"repo": self.repo, "provider": self.provider, "revision": self.revision}

    def _download_http_stream(self, url: str, dst: Path, headers: dict[str, str] | None = None) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        req = urllib.request.Request(url, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1 << 18)
            tmp.replace(dst)
            return dst
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def download_file(self, relpath: str, dst_path: Path) -> Path:
        rel = relpath.lstrip("/")
        dst = Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"

        if self.provider == "http":
            if self.repo.startswith("file://") or Path(self.repo).is_dir():
                base = (
                    Path(urllib.parse.unquote(urllib.parse.urlparse(self.repo).path))
                    if self.repo.startswith("file://")
                    else Path(self.repo)
                ).resolve()
                src = (base / rel).resolve()
                if base not in src.parents and src != base:
                    raise ValueError(f"Unsafe remote path: {rel}")
                if not src.is_file():
                    raise FileNotFoundError(f"Remote asset file not found: {src}")
                shutil.copy2(src, tmp)
                tmp.replace(dst)
                return dst
            url = f"{self.repo.rstrip('/')}/{urllib.parse.quote(rel, safe='/')}"
            return self._download_http_stream(url, dst)

        if self.provider == "hf":
            tok = self.token or os.getenv("HF_TOKEN") or None
            try:
                from huggingface_hub import hf_hub_download

                cached = hf_hub_download(
                    repo_id=self.repo,
                    repo_type="dataset",
                    filename=rel,
                    revision=self.revision,
                    token=tok,
                )
                shutil.copy2(cached, tmp)
                tmp.replace(dst)
                return dst
            except ImportError:
                endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
                url = f"{endpoint}/datasets/{self.repo}/resolve/{self.revision}/{urllib.parse.quote(rel, safe='/')}"
                hdrs = {"Authorization": f"Bearer {tok}"} if tok else None
                return self._download_http_stream(url, dst, headers=hdrs)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

        if self.provider == "modelscope":
            try:
                from modelscope.hub.file_download import dataset_file_download

                cached = dataset_file_download(
                    dataset_id=self.repo,
                    file_path=rel,
                    revision=self.revision,
                )
                shutil.copy2(cached, tmp)
                tmp.replace(dst)
                return dst
            except ImportError:
                url = (
                    f"https://www.modelscope.cn/datasets/{self.repo}/resolve/"
                    f"{self.revision}/{urllib.parse.quote(rel, safe='/')}"
                )
                return self._download_http_stream(url, dst)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

        raise ValueError(f"Unsupported remote provider: {self.provider}")

    def upload_bundle(self, export_dir: Path, *, private: bool = False) -> dict[str, Any]:
        folder = Path(export_dir).resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Bundle directory not found: {folder}")

        if self.provider == "hf":
            from huggingface_hub import HfApi

            tok = self.token or os.getenv("HF_TOKEN") or None
            api = HfApi(token=tok)
            api.create_repo(repo_id=self.repo, repo_type="dataset", private=private, exist_ok=True)
            if hasattr(api, "upload_large_folder"):
                api.upload_large_folder(
                    repo_id=self.repo,
                    repo_type="dataset",
                    folder_path=str(folder),
                    revision=self.revision,
                )
            else:
                api.upload_folder(
                    repo_id=self.repo,
                    repo_type="dataset",
                    folder_path=str(folder),
                    revision=self.revision,
                    commit_message="Upload Metric6D 3D asset catalog and normalized GLBs",
                )
            endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
            return {
                "provider": "hf",
                "repo": self.repo,
                "revision": self.revision,
                "url": f"{endpoint}/datasets/{self.repo}",
            }

        if self.provider == "modelscope":
            from modelscope.hub.api import HubApi
            from modelscope.hub.constants import Visibility

            tok = self.token or os.getenv("MODELSCOPE_API_TOKEN") or None
            api = HubApi()
            if tok:
                api.login(tok)
            parts = self.repo.split("/", 1)
            if len(parts) == 2:
                ns, ds_name = parts
                try:
                    vis = Visibility.PRIVATE if private else Visibility.PUBLIC
                    api.create_dataset(dataset_name=ds_name, namespace=ns, visibility=vis)
                except Exception:
                    # Dataset may already exist; proceed to folder upload
                    pass
            api.upload_folder(
                repo_id=self.repo,
                folder_path=str(folder),
                repo_type="dataset",
                revision=self.revision,
                commit_message="Upload Metric6D 3D asset catalog and normalized GLBs",
            )
            return {
                "provider": "modelscope",
                "repo": self.repo,
                "revision": self.revision,
                "url": f"https://www.modelscope.cn/datasets/{self.repo}",
            }

        raise ValueError(f"Publishing is supported for 'hf' and 'modelscope', not '{self.provider}'")


class AssetLibrary:
    """Thread-safe 3D asset registry managing built-in catalogs, uploads, meshes, and caches."""

    def __init__(
        self,
        assets_dir: str | Path | None = None,
        *,
        robodojo_dir: str | Path | None = None,
        robotwin_dir: str | Path | None = None,
        robotwin_desc_dir: str | Path | None = None,
        curated_dir: str | Path | None = None,
        robodojo_curated_dir: str | Path | None = None,
        remote_repo: str | None = None,
        remote_provider: str = "auto",
        remote_revision: str = "main",
        auto_load: bool = True,
    ) -> None:
        paths = get_paths()
        self.repo_root = paths["repo_root"]
        self.assets_dir = Path(
            assets_dir
            or os.getenv("METRIC6D_DEMO_ASSETS_DIR")
            or (self.repo_root / ".cache" / "demo_assets")
        ).resolve()
        self.objects_dir = self.assets_dir / "objects"
        self.uploads_dir = self.assets_dir / "uploads"
        self.catalog_path = self.assets_dir / "catalog.json"
        self.overrides_path = self.assets_dir / "overrides.json"
        self.custom_path = self.assets_dir / "custom_assets.json"
        self.remote_config_path = self.assets_dir / "remote.json"

        self.robodojo_dir = self._resolve_optional_dir(
            robodojo_dir,
            "METRIC6D_ROBODOJO_ASSETS_DIR",
            None,
        )
        self.robotwin_dir = self._resolve_optional_dir(
            robotwin_dir,
            "METRIC6D_ROBOTWIN_ASSETS_DIR",
            None,
        )
        if robotwin_desc_dir is not None:
            self.robotwin_desc_dir: Path | None = Path(robotwin_desc_dir)
        elif self.robotwin_dir is not None:
            cand = self.robotwin_dir.parents[1] / "description" / "objects_description"
            self.robotwin_desc_dir = cand if cand.is_dir() else None
        else:
            self.robotwin_desc_dir = None

        self._explicit_curated_dir = curated_dir is not None
        self.bundled_curated_dir: Path | None = (
            None if self._explicit_curated_dir else (self.repo_root / "assets" / "curated")
        )
        self.curated_dir = Path(curated_dir) if curated_dir is not None else (self.repo_root / "result" / "demo")
        self.robodojo_curated_dir = (
            Path(robodojo_curated_dir)
            if robodojo_curated_dir is not None
            else (self.curated_dir / "robodojo_catalog")
        )

        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._asset_locks: dict[str, threading.Lock] = {}
        self._records: dict[str, AssetRecord] = {}
        self._search_index: dict[str, str] = {}
        self._overrides: dict[str, dict[str, Any]] = {}
        self._custom_records: dict[str, dict[str, Any]] = {}
        self._remote_client: RemoteAssetClient | None = None

        # Resolve remote asset hub configuration (explicit arg > env var > saved remote.json)
        eff_repo = remote_repo if remote_repo is not None else os.getenv("METRIC6D_ASSET_REPO")
        eff_prov = remote_provider
        eff_rev = remote_revision
        if not eff_repo and self.remote_config_path.is_file():
            try:
                rcfg = json.loads(self.remote_config_path.read_text(encoding="utf-8"))
                eff_repo = rcfg.get("repo")
                if eff_prov == "auto" and rcfg.get("provider"):
                    eff_prov = str(rcfg["provider"])
                if eff_rev == "main" and rcfg.get("revision"):
                    eff_rev = str(rcfg["revision"])
            except Exception:
                pass
        if eff_repo:
            self._remote_client = RemoteAssetClient(eff_repo, provider=eff_prov, revision=eff_rev)

        # Lazy GPU resources for template banks & GPU thumbnail rendering
        self._gpu_lock = threading.Lock()
        self._gpu_renderer: Any = None
        self._gpu_matcher: Any = None
        self._gpu_matcher_key: tuple[str, int] | None = None

        if auto_load:
            self.load_or_reindex()

    @staticmethod
    def _resolve_optional_dir(explicit: str | Path | None, env_var: str, default_path: Path | None) -> Path | None:
        if explicit is not None:
            return Path(explicit)
        env_v = os.getenv(env_var)
        if env_v:
            return Path(env_v)
        return default_path if (default_path is not None and default_path.is_dir()) else None

    def _get_asset_lock(self, asset_id: str) -> threading.Lock:
        with self._lock:
            lk = self._asset_locks.get(asset_id)
            if lk is None:
                lk = threading.Lock()
                self._asset_locks[asset_id] = lk
            return lk

    def object_dir(self, asset_id: str) -> Path:
        return self.objects_dir / asset_id

    def normalized_glb_path(self, asset_id: str) -> Path:
        return self.object_dir(asset_id) / "normalized.glb"

    def thumb_path(self, asset_id: str) -> Path:
        return self.object_dir(asset_id) / "thumb.png"

    def bank_path(self, asset_id: str, backbone: str = "dinov3-vitl16-pretrain-lvd1689m", num_templates: int = 600) -> Path:
        slug = _slugify(backbone)
        return self.object_dir(asset_id) / f"bank_{slug}_{int(num_templates)}.pt"

    def _has_any_bank(self, asset_id: str) -> bool:
        od = self.object_dir(asset_id)
        return od.is_dir() and any(od.glob("bank_*.pt"))

    def _resolve_source_path(self, rec: AssetRecord) -> Path | None:
        if not rec.source_relpath:
            return None
        if rec.source == "curated":
            if self.bundled_curated_dir is not None:
                bp = self.bundled_curated_dir / rec.source_relpath
                if bp.is_file():
                    return bp
            return self.curated_dir / rec.source_relpath
        if rec.source == "robodojo" and self.robodojo_dir is not None:
            return self.robodojo_dir / rec.source_relpath
        if rec.source == "robotwin" and self.robotwin_dir is not None:
            return self.robotwin_dir / rec.source_relpath
        if rec.source == "upload":
            return self.assets_dir / rec.source_relpath
        return None

    def _resolve_source_thumb_path(self, rec: AssetRecord) -> Path | None:
        if not rec.source_thumb_relpath:
            return None
        if rec.source == "curated" and self.bundled_curated_dir is not None:
            bp = self.bundled_curated_dir / rec.source_thumb_relpath
            if bp.is_file():
                return bp
        if rec.source == "robodojo" and self.robodojo_curated_dir is not None:
            p = self.robodojo_curated_dir / rec.source_thumb_relpath
            if p.is_file():
                return p
        if rec.source == "robotwin" and self.robotwin_dir is not None:
            p = self.robotwin_dir / rec.source_thumb_relpath
            if p.is_file():
                return p
        p = self.assets_dir / rec.source_thumb_relpath
        return p if p.is_file() else None

    def _refresh_cache_flags(self, rec: AssetRecord) -> None:
        has_bundled_glb = (
            rec.source == "curated"
            and self.bundled_curated_dir is not None
            and bool(rec.source_relpath)
            and (self.bundled_curated_dir / rec.source_relpath).is_file()
        )
        rec.has_normalized_glb = self.normalized_glb_path(rec.id).is_file() or has_bundled_glb
        rec.has_thumb = self.thumb_path(rec.id).is_file() or (self._resolve_source_thumb_path(rec) is not None)
        rec.has_template_bank = self._has_any_bank(rec.id)

    def _load_sidecars(self) -> None:
        if self.overrides_path.is_file():
            try:
                self._overrides = json.loads(self.overrides_path.read_text(encoding="utf-8"))
            except Exception:
                self._overrides = {}
        else:
            self._overrides = {}
        if self.custom_path.is_file():
            try:
                self._custom_records = json.loads(self.custom_path.read_text(encoding="utf-8"))
            except Exception:
                self._custom_records = {}
        else:
            self._custom_records = {}

    def _atomic_write_json(self, path: Path, payload: Any) -> None:
        tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _save_overrides(self) -> None:
        self._atomic_write_json(self.overrides_path, self._overrides)

    def _save_custom_records(self) -> None:
        self._atomic_write_json(self.custom_path, self._custom_records)

    def _save_catalog(self) -> None:
        payload = {
            "version": 1,
            "updated_at": _utc_now(),
            "count": len(self._records),
            "items": [r.to_dict() for r in self._records.values()],
        }
        self._atomic_write_json(self.catalog_path, payload)

    def _apply_override(self, rec: AssetRecord) -> None:
        ov = self._overrides.get(rec.id)
        if not ov:
            return
        for k, v in ov.items():
            if hasattr(rec, k):
                setattr(rec, k, v)

    def load_or_reindex(self) -> int:
        with self._lock:
            self._load_sidecars()
            if self.catalog_path.is_file():
                try:
                    data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
                    items = data.get("items", [])
                    self._records.clear()
                    for item in items:
                        rec = AssetRecord.from_dict(item)
                        self._apply_override(rec)
                        self._refresh_cache_flags(rec)
                        self._records[rec.id] = rec
                    for cid, cdata in self._custom_records.items():
                        rec = AssetRecord.from_dict(cdata)
                        self._apply_override(rec)
                        self._refresh_cache_flags(rec)
                        self._records[cid] = rec
                    self._rebuild_search_index()
                    return len(self._records)
                except Exception:
                    pass
            if self._remote_client is not None:
                try:
                    res = self.sync_remote_index()
                    if res.get("count", 0) > 0:
                        return int(res["count"])
                except Exception:
                    pass
            return self.reindex()

    def _rebuild_search_index(self) -> None:
        self._search_index = {aid: rec.search_blob() for aid, rec in self._records.items()}

    # ------------------------------------------------------------------
    # Built-in source indexers
    # ------------------------------------------------------------------

    def _parse_robodojo_curated_titles(self) -> dict[str, str]:
        titles: dict[str, str] = {}
        idx_html = self.robodojo_curated_dir / "index.html"
        if not idx_html.is_file():
            return titles
        try:
            content = idx_html.read_text(encoding="utf-8", errors="ignore")
            blocks = re.findall(
                r"onclick=\"copyId\('([^']+)'\)\".*?<div class=\"name\">([^<]+)</div>",
                content,
                flags=re.DOTALL,
            )
            for ref, name in blocks:
                titles[ref.strip()] = html.unescape(name.strip())
        except Exception:
            pass
        return titles

    def _index_curated(self) -> list[AssetRecord]:
        out: list[AssetRecord] = []
        has_bundled = self.bundled_curated_dir is not None and self.bundled_curated_dir.is_dir()
        if not has_bundled and not self.curated_dir.is_dir():
            return out
        for spec in _CURATED_SPECS:
            slug = spec["id"].removeprefix("curated__")
            bundled_glb = (self.bundled_curated_dir / slug / "normalized.glb") if has_bundled else None
            bundled_thumb = (self.bundled_curated_dir / slug / "thumb.png") if has_bundled else None
            if bundled_glb is not None and bundled_glb.is_file():
                p = bundled_glb
                src_rel = f"{slug}/normalized.glb"
                thumb_rel = f"{slug}/thumb.png" if (bundled_thumb is not None and bundled_thumb.is_file()) else None
            else:
                p = self.curated_dir / spec["relpath"]
                if not p.is_file():
                    continue
                src_rel = spec["relpath"]
                thumb_rel = None
            ext_mm = [0.0, 0.0, 0.0]
            diam_mm = 0.0
            unit_scale = 1000.0
            n_faces = None
            n_verts = None
            try:
                mesh = _load_trimesh_any(p)
                raw_ext = np.asarray(mesh.extents, dtype=np.float64)
                unit_scale = 1000.0 if float(raw_ext.max()) < 2.5 else 1.0
                mm_ext = raw_ext * unit_scale
                ext_mm = [round(float(x), 2) for x in mm_ext.tolist()]
                diam_mm = round(float(np.linalg.norm(mm_ext)), 2)
                n_faces = int(len(mesh.faces))
                n_verts = int(len(mesh.vertices))
            except Exception:
                pass
            rec = AssetRecord(
                id=spec["id"],
                name=spec["name"],
                name_zh=spec["name_zh"],
                source="curated",
                source_ref=spec["relpath"],
                source_kind="glb" if p.suffix.lower() == ".glb" else "mesh",
                source_relpath=src_rel,
                source_thumb_relpath=thumb_rel,
                category=spec["category"],
                subcategory=spec["subcategory"],
                featured=True,
                extents_mm=ext_mm,
                height_mm=max(ext_mm) if ext_mm else 0.0,
                diameter_mm=diam_mm,
                capacity_spec=spec.get("capacity_spec", ""),
                unit_scale=unit_scale,
                colors=list(spec.get("colors", [])),
                pattern_notes=spec.get("pattern_notes", ""),
                materials=list(spec.get("materials", [])),
                shapes=list(spec.get("shapes", [])),
                description=spec.get("description", ""),
                tags=["curated", "verified", spec["category"], spec["subcategory"]],
                prompts=list(spec.get("prompts", ["object"])),
                symmetry_axis=spec.get("symmetry_axis"),
                num_faces=n_faces,
                num_vertices=n_verts,
            )
            out.append(rec)
        return out

    def _index_robodojo(self) -> list[AssetRecord]:
        out: list[AssetRecord] = []
        if self.robodojo_dir is None or not self.robodojo_dir.is_dir():
            return out

        curated_titles = self._parse_robodojo_curated_titles()
        thumbs_dir = self.robodojo_curated_dir / "thumbs"

        for group_dir in sorted(self.robodojo_dir.iterdir()):
            if not group_dir.is_dir():
                continue
            group = group_dir.name
            for cat_dir in sorted(group_dir.iterdir()):
                if not cat_dir.is_dir():
                    continue
                raw_cat = cat_dir.name
                category = _clean_category(raw_cat)
                for item_dir in sorted(cat_dir.iterdir()):
                    if not item_dir.is_dir():
                        continue
                    item_id = item_dir.name
                    mesh_file = item_dir / "object.usdz"
                    if not mesh_file.is_file():
                        mesh_file = item_dir / "object.usd"
                    if not mesh_file.is_file():
                        continue

                    source_ref = f"{group}/{raw_cat}/{item_id}"
                    asset_id = f"robodojo__{_slugify(group)}__{_slugify(raw_cat)}__{_slugify(item_id)}"

                    ext_mm = [0.0, 0.0, 0.0]
                    diam_mm = 0.0
                    mass_kg = None
                    n_faces = None
                    n_verts = None
                    meta_p = item_dir / "metadata.json"
                    if meta_p.is_file():
                        try:
                            meta = json.loads(meta_p.read_text(encoding="utf-8"))
                            geom = meta.get("geometry", {})
                            n_faces = geom.get("faces")
                            n_verts = geom.get("vertices")
                            ab = geom.get("aligned_bbox", {})
                            raw_ext = ab.get("extents")
                            if isinstance(raw_ext, list) and len(raw_ext) == 3:
                                mm = [round(float(x) * 1000.0, 2) for x in raw_ext]
                                ext_mm = mm
                                diam_mm = round(float(math.sqrt(sum(x * x for x in mm))), 2)
                            phys = meta.get("physics", {})
                            if isinstance(phys.get("mass"), (int, float)):
                                mass_kg = round(float(phys["mass"]), 4)
                        except Exception:
                            pass

                    names: list[str] = []
                    colors: list[str] = []
                    materials: list[str] = []
                    shapes: list[str] = []
                    sizes: list[str] = []
                    functions: list[str] = []
                    desc_lines: list[str] = []
                    desc_p = item_dir / "description.json"
                    if desc_p.is_file():
                        try:
                            desc = json.loads(desc_p.read_text(encoding="utf-8"))
                            cap = desc.get("caption", {})
                            if isinstance(cap, dict):
                                names = [str(x).strip() for x in cap.get("name", []) if str(x).strip()]
                                colors = [str(x).strip() for x in cap.get("color", []) if str(x).strip()]
                                materials = [str(x).strip() for x in cap.get("material", []) if str(x).strip()]
                                shapes = [str(x).strip() for x in cap.get("shape", []) if str(x).strip()]
                                sizes = [str(x).strip() for x in cap.get("size", []) if str(x).strip()]
                                functions = [str(x).strip() for x in cap.get("function", []) if str(x).strip()]
                            raw_desc = desc.get("description", [])
                            if isinstance(raw_desc, list):
                                desc_lines = [str(x).strip() for x in raw_desc[:4] if str(x).strip()]
                            elif isinstance(raw_desc, str) and raw_desc.strip():
                                desc_lines = [raw_desc.strip()]
                        except Exception:
                            pass

                    display_name = (
                        curated_titles.get(source_ref)
                        or (names[0] if names else f"{category.replace('_', ' ').title()} {item_id}")
                    )
                    capacity = _extract_capacity(sizes + names + desc_lines)
                    pattern_notes = "; ".join(colors[:4])
                    description = desc_lines[0] if desc_lines else "; ".join(functions[:2])
                    tags = list(dict.fromkeys([group.lower(), category, *names[:3], *sizes[:2]]))

                    thumb_name = f"{group}_{raw_cat}_{item_id}.jpg"
                    source_thumb_rel = None
                    featured = False
                    if (thumbs_dir / thumb_name).is_file():
                        source_thumb_rel = f"thumbs/{thumb_name}"
                        featured = True

                    rec = AssetRecord(
                        id=asset_id,
                        name=display_name,
                        name_zh="",
                        source="robodojo",
                        source_ref=source_ref,
                        source_kind="usdz",
                        source_relpath=str(mesh_file.relative_to(self.robodojo_dir)),
                        category=category,
                        subcategory=group.lower(),
                        featured=featured,
                        extents_mm=ext_mm,
                        height_mm=max(ext_mm) if ext_mm else 0.0,
                        diameter_mm=diam_mm,
                        capacity_spec=capacity,
                        mass_kg=mass_kg,
                        unit_scale=1000.0,
                        colors=colors[:6],
                        pattern_notes=pattern_notes,
                        materials=materials[:5],
                        shapes=shapes[:5],
                        description=description,
                        tags=tags,
                        prompts=_default_prompts(category, display_name),
                        symmetry_axis=_default_symmetry_axis(category, shapes),
                        num_faces=n_faces,
                        num_vertices=n_verts,
                        source_thumb_relpath=source_thumb_rel,
                    )
                    out.append(rec)
        return out

    def _index_robotwin(self) -> list[AssetRecord]:
        out: list[AssetRecord] = []
        if self.robotwin_dir is None or not self.robotwin_dir.is_dir():
            return out

        for cat_dir in sorted(self.robotwin_dir.iterdir()):
            if not cat_dir.is_dir() or cat_dir.name in ("vis_box", ".cache", "__MACOSX"):
                continue

            # Subtype B: objaverse/<subcat>/<item_id>/textured.obj
            if cat_dir.name == "objaverse":
                for sub_dir in sorted(cat_dir.iterdir()):
                    if not sub_dir.is_dir():
                        continue
                    category = _clean_category(sub_dir.name)
                    for item_dir in sorted(sub_dir.iterdir()):
                        if not item_dir.is_dir():
                            continue
                        obj_p = item_dir / "textured.obj"
                        if not obj_p.is_file():
                            continue
                        item_id = item_dir.name
                        asset_id = f"robotwin__objaverse__{_slugify(sub_dir.name)}__{_slugify(item_id)}"
                        ext_mm = [0.0, 0.0, 0.0]
                        diam_mm = 0.0
                        sym_axis = _default_symmetry_axis(category, [])
                        anno_p = item_dir / "model_annnotation.json"
                        if not anno_p.is_file():
                            anno_p = item_dir / "model_annotation.json"
                        if anno_p.is_file():
                            try:
                                anno = json.loads(anno_p.read_text(encoding="utf-8"))
                                osz = anno.get("object_size")
                                if isinstance(osz, list) and len(osz) == 3:
                                    ext_mm = [round(float(x) * 1000.0, 2) for x in osz]
                                    diam_mm = round(float(math.sqrt(sum(x * x for x in ext_mm))), 2)
                                if anno.get("object_symmetry") in (1, 2, 3) and sym_axis is None:
                                    sym_axis = [0.0, 1.0, 0.0]
                            except Exception:
                                pass
                        jpg_p = item_dir / f"{item_id}.jpg"
                        thumb_rel = str(jpg_p.relative_to(self.robotwin_dir)) if jpg_p.is_file() else None
                        display_name = f"{category.replace('_', ' ').title()} #{item_id}"
                        out.append(
                            AssetRecord(
                                id=asset_id,
                                name=display_name,
                                source="robotwin",
                                source_ref=f"objaverse/{sub_dir.name}/{item_id}",
                                source_kind="mesh",
                                source_relpath=str(obj_p.relative_to(self.robotwin_dir)),
                                category=category,
                                subcategory="objaverse",
                                featured=False,
                                extents_mm=ext_mm,
                                height_mm=max(ext_mm) if ext_mm else 0.0,
                                diameter_mm=diam_mm,
                                unit_scale=1000.0,
                                description=f"RoboTwin Objaverse {category.replace('_', ' ')} ({item_id})",
                                tags=["robotwin", "objaverse", category],
                                prompts=_default_prompts(category, display_name),
                                symmetry_axis=sym_axis,
                                source_thumb_relpath=thumb_rel,
                            )
                        )
                continue

            cat_name = cat_dir.name
            category = _clean_category(cat_name)

            # Subtype A: <cat_dir>/visual/base<N>.glb
            vis_dir = cat_dir / "visual"
            if vis_dir.is_dir():
                for glb_p in sorted(vis_dir.glob("base*.glb")):
                    stem = glb_p.stem  # e.g. base13
                    suffix = stem[4:]  # e.g. "13"
                    asset_id = f"robotwin__{_slugify(cat_name)}__{_slugify(stem)}"
                    ext_mm = [0.0, 0.0, 0.0]
                    diam_mm = 0.0
                    scale_vec: list[float] | None = None
                    unit_scale = 1000.0

                    md_p = cat_dir / f"model_data{suffix}.json"
                    if not md_p.is_file() and suffix == "":
                        md_p = cat_dir / "model_data.json"
                    if md_p.is_file():
                        try:
                            md = json.loads(md_p.read_text(encoding="utf-8"))
                            raw_ext = md.get("extents")
                            sc = md.get("scale", 1.0)
                            if isinstance(sc, list) and len(sc) == 3:
                                sv = [float(x) for x in sc]
                            elif isinstance(sc, (int, float)):
                                sv = [float(sc)] * 3
                            else:
                                sv = [1.0, 1.0, 1.0]
                            scale_vec = [x * 1000.0 for x in sv]
                            unit_scale = float(np.mean(scale_vec))
                            if isinstance(raw_ext, list) and len(raw_ext) == 3:
                                ext_mm = [round(float(e) * s * 1000.0, 2) for e, s in zip(raw_ext, sv)]
                                diam_mm = round(float(math.sqrt(sum(x * x for x in ext_mm))), 2)
                        except Exception:
                            pass

                    seen: list[str] = []
                    unseen: list[str] = []
                    raw_desc = category.replace("_", " ")
                    if self.robotwin_desc_dir is not None:
                        dp = self.robotwin_desc_dir / cat_name / f"{stem}.json"
                        if dp.is_file():
                            try:
                                djson = json.loads(dp.read_text(encoding="utf-8"))
                                raw_desc = str(djson.get("raw_description", raw_desc)).strip() or raw_desc
                                seen = [str(x).strip() for x in djson.get("seen", []) if str(x).strip()]
                                unseen = [str(x).strip() for x in djson.get("unseen", []) if str(x).strip()]
                            except Exception:
                                pass

                    all_phrases = seen + unseen
                    colors = _extract_keywords(all_phrases, _COLOR_WORDS)
                    materials = _extract_keywords(all_phrases, _MATERIAL_WORDS)
                    shapes = _extract_keywords(all_phrases, _SHAPE_WORDS)
                    capacity = _extract_capacity(all_phrases)
                    short_hint = ""
                    for p in unseen + seen:
                        if 6 <= len(p) <= 44 and p.lower() != raw_desc.lower():
                            short_hint = p
                            break
                    display_name = (
                        f"{raw_desc.title()} #{suffix or '0'} · {short_hint}"
                        if short_hint
                        else f"{raw_desc.title()} #{suffix or '0'}"
                    )
                    pattern_notes = "; ".join(dict.fromkeys((unseen[:2] + seen[:3])))[:240]
                    description = "; ".join(all_phrases[:6])
                    tags = list(dict.fromkeys(["robotwin", category, raw_desc.lower(), *colors[:3], *materials[:2]]))

                    out.append(
                        AssetRecord(
                            id=asset_id,
                            name=display_name,
                            source="robotwin",
                            source_ref=f"{cat_name}/{stem}",
                            source_kind="glb",
                            source_relpath=str(glb_p.relative_to(self.robotwin_dir)),
                            category=category,
                            subcategory="visual_glb",
                            featured=False,
                            extents_mm=ext_mm,
                            height_mm=max(ext_mm) if ext_mm else 0.0,
                            diameter_mm=diam_mm,
                            capacity_spec=capacity,
                            unit_scale=unit_scale,
                            scale_vec=scale_vec,
                            colors=colors,
                            pattern_notes=pattern_notes,
                            materials=materials,
                            shapes=shapes,
                            description=description,
                            tags=tags,
                            prompts=_default_prompts(category, short_hint or raw_desc),
                            symmetry_axis=_default_symmetry_axis(category, shapes),
                        )
                    )

            # Subtype C: PartNet articulated <cat_dir>/<partnet_id>/mobility.urdf
            for sub in sorted(cat_dir.iterdir()):
                if not sub.is_dir() or sub.name in ("visual", "collision"):
                    continue
                if not (sub / "mobility.urdf").is_file() and not (sub / "textured_objs").is_dir():
                    continue
                partnet_id = sub.name
                asset_id = f"robotwin__partnet__{_slugify(cat_name)}__{_slugify(partnet_id)}"
                model_cat = category.replace("_", " ").title()
                meta_p = sub / "meta.json"
                if meta_p.is_file():
                    try:
                        mj = json.loads(meta_p.read_text(encoding="utf-8"))
                        if mj.get("model_cat"):
                            model_cat = str(mj["model_cat"])
                    except Exception:
                        pass

                scale_m = 1.0
                md_p = sub / "model_data.json"
                if md_p.is_file():
                    try:
                        md = json.loads(md_p.read_text(encoding="utf-8"))
                        sc = md.get("scale", 1.0)
                        scale_m = float(np.mean(sc)) if isinstance(sc, list) else float(sc)
                    except Exception:
                        pass

                ext_mm = [0.0, 0.0, 0.0]
                diam_mm = 0.0
                bb_p = sub / "bounding_box.json"
                if bb_p.is_file():
                    try:
                        bb = json.loads(bb_p.read_text(encoding="utf-8"))
                        bmin = np.asarray(bb.get("min", [0, 0, 0]), dtype=np.float64)
                        bmax = np.asarray(bb.get("max", [0, 0, 0]), dtype=np.float64)
                        mm = (bmax - bmin) * scale_m * 1000.0
                        if np.all(np.isfinite(mm)) and float(mm.max()) > 0.0:
                            ext_mm = [round(float(x), 2) for x in mm.tolist()]
                            diam_mm = round(float(np.linalg.norm(mm)), 2)
                    except Exception:
                        pass

                display_name = f"{model_cat} (PartNet #{partnet_id})"
                out.append(
                    AssetRecord(
                        id=asset_id,
                        name=display_name,
                        source="robotwin",
                        source_ref=f"{cat_name}/{partnet_id}",
                        source_kind="partnet_dir",
                        source_relpath=str(sub.relative_to(self.robotwin_dir)),
                        category=category,
                        subcategory="partnet",
                        featured=False,
                        extents_mm=ext_mm,
                        height_mm=max(ext_mm) if ext_mm else 0.0,
                        diameter_mm=diam_mm,
                        unit_scale=scale_m * 1000.0,
                        description=f"RoboTwin PartNet articulated {model_cat} ({partnet_id})",
                        tags=["robotwin", "partnet", "articulated", category, model_cat.lower()],
                        prompts=_default_prompts(category, model_cat),
                        symmetry_axis=_default_symmetry_axis(category, []),
                    )
                )

        return out

    def reindex(self) -> int:
        with self._lock:
            self._load_sidecars()
            all_built = self._index_curated() + self._index_robodojo() + self._index_robotwin()
            new_records: dict[str, AssetRecord] = {}
            for rec in all_built:
                self._apply_override(rec)
                self._refresh_cache_flags(rec)
                new_records[rec.id] = rec
            for cid, cdata in self._custom_records.items():
                rec = AssetRecord.from_dict(cdata)
                self._apply_override(rec)
                self._refresh_cache_flags(rec)
                new_records[cid] = rec
            self._records = new_records
            self._rebuild_search_index()
            self._save_catalog()
            return len(self._records)

    # ------------------------------------------------------------------
    # Normalization, Thumbnails, and Template Banks
    # ------------------------------------------------------------------

    def _invalidate_banks(self, asset_id: str) -> None:
        od = self.object_dir(asset_id)
        if od.is_dir():
            for p in od.glob("bank_*.pt"):
                try:
                    p.unlink()
                except OSError:
                    pass

    def ensure_normalized_glb(
        self,
        asset_id: str,
        *,
        target_max_extent_mm: float | None = None,
        force: bool = False,
        persist_catalog: bool = True,
    ) -> Path:
        rec = self.get(asset_id)
        if rec is None:
            raise KeyError(f"Unknown asset_id: {asset_id}")
        out_path = self.normalized_glb_path(asset_id)
        with self._get_asset_lock(asset_id):
            if out_path.is_file() and not force and target_max_extent_mm is None:
                return out_path

            # Fast path: bundled pre-normalized curated GLB under repo assets/curated/
            if (
                not force
                and target_max_extent_mm is None
                and rec.source == "curated"
                and self.bundled_curated_dir is not None
                and rec.source_relpath
            ):
                bp = self.bundled_curated_dir / rec.source_relpath
                if bp.is_file() and bp.name == "normalized.glb":
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_out = out_path.parent / f".normalized.{os.getpid()}.{threading.get_ident()}.tmp.glb"
                    shutil.copy2(bp, tmp_out)
                    tmp_out.replace(out_path)
                    sha = _sha256_file(out_path)
                    with self._lock:
                        rec.mesh_sha256 = sha
                        rec.has_normalized_glb = True
                        if persist_catalog:
                            self._save_catalog()
                    return out_path

            # If only rescaling an already-normalized GLB, reuse it directly (fast, no Blender rerun)
            if out_path.is_file() and target_max_extent_mm is not None and not force:
                mesh = _load_trimesh_any(out_path)
                norm_mesh, ext_mm, diam_mm = _normalize_trimesh_to_mm(
                    mesh, scale_vec=None, target_max_extent_mm=target_max_extent_mm, center=True
                )
            else:
                src = self._resolve_source_path(rec)
                if src is None or not src.exists():
                    # Transparent on-demand fetch from remote asset hub (HF / ModelScope / HTTP)
                    if self._remote_client is not None and rec.source != "upload":
                        self._remote_client.download_file(f"objects/{asset_id}/normalized.glb", out_path)
                        if target_max_extent_mm is not None:
                            mesh = _load_trimesh_any(out_path)
                            norm_mesh, ext_mm, diam_mm = _normalize_trimesh_to_mm(
                                mesh, scale_vec=None, target_max_extent_mm=target_max_extent_mm, center=True
                            )
                        else:
                            sha = _sha256_file(out_path)
                            with self._lock:
                                rec.mesh_sha256 = sha
                                rec.has_normalized_glb = True
                                rec.updated_at = _utc_now()
                                if persist_catalog:
                                    self._save_catalog()
                            return out_path
                    else:
                        raise FileNotFoundError(
                            f"Source file missing for asset {asset_id} "
                            "(configure --remote-repo or METRIC6D_ASSET_REPO for on-demand download)"
                        )
                elif rec.source_kind == "usdz" or src.suffix.lower() in (".usdz", ".usd"):
                    with tempfile.TemporaryDirectory(prefix="m6d_usd_") as td:
                        tmp_glb = Path(td) / "exported.glb"
                        convert_usd_to_glb_via_blender(src, tmp_glb)
                        mesh = _load_trimesh_any(tmp_glb)
                    # Blender USD export preserves meters; auto-detect if already mm
                    raw_max = float(np.asarray(mesh.extents, dtype=np.float64).max())
                    if target_max_extent_mm is not None:
                        scale_arg = None
                    elif rec.extents_mm and max(rec.extents_mm) > 1.0:
                        scale_arg = None
                        target_max_extent_mm = max(rec.extents_mm)
                    else:
                        scale_arg = 1000.0 if raw_max < 2.5 else 1.0
                    norm_mesh, ext_mm, diam_mm = _normalize_trimesh_to_mm(
                        mesh, scale_vec=scale_arg, target_max_extent_mm=target_max_extent_mm, center=True
                    )
                elif rec.source_kind == "partnet_dir" or src.is_dir():
                    mesh = _load_partnet_meshes(src)
                    scale_arg = rec.scale_vec if rec.scale_vec is not None else rec.unit_scale
                    norm_mesh, ext_mm, diam_mm = _normalize_trimesh_to_mm(
                        mesh,
                        scale_vec=None if target_max_extent_mm is not None else scale_arg,
                        target_max_extent_mm=target_max_extent_mm,
                        center=True,
                    )
                else:
                    mesh = _load_trimesh_any(src)
                    if target_max_extent_mm is not None:
                        scale_arg = None
                    elif rec.scale_vec is not None:
                        scale_arg = rec.scale_vec
                    elif rec.unit_scale and rec.unit_scale > 0:
                        scale_arg = rec.unit_scale
                    else:
                        raw_max = float(np.asarray(mesh.extents, dtype=np.float64).max())
                        scale_arg = 1000.0 if raw_max < 2.5 else 1.0
                    norm_mesh, ext_mm, diam_mm = _normalize_trimesh_to_mm(
                        mesh, scale_vec=scale_arg, target_max_extent_mm=target_max_extent_mm, center=True
                    )

            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_path.parent / f".normalized.{os.getpid()}.{threading.get_ident()}.tmp.glb"
            norm_mesh.export(str(tmp_out), file_type="glb")
            tmp_out.replace(out_path)

            sha = _sha256_file(out_path)
            with self._lock:
                rec.extents_mm = ext_mm
                rec.height_mm = max(ext_mm) if ext_mm else 0.0
                rec.diameter_mm = diam_mm
                rec.num_faces = int(len(norm_mesh.faces))
                rec.num_vertices = int(len(norm_mesh.vertices))
                rec.mesh_sha256 = sha
                rec.has_normalized_glb = True
                rec.updated_at = _utc_now()
                if rec.source == "upload":
                    self._custom_records[rec.id] = rec.to_dict()
                    self._save_custom_records()
                elif target_max_extent_mm is not None:
                    ov = self._overrides.setdefault(rec.id, {})
                    ov["extents_mm"] = ext_mm
                    ov["height_mm"] = rec.height_mm
                    ov["diameter_mm"] = diam_mm
                    ov["mesh_sha256"] = sha
                    self._save_overrides()
                self._search_index[rec.id] = rec.search_blob()
                if persist_catalog:
                    self._save_catalog()
            return out_path

    def _render_thumbnail_gpu(self, glb_path: Path, size: int = 256) -> np.ndarray | None:
        try:
            import torch
            if not torch.cuda.is_available():
                return None
            from metric6d.demo.renderer import load_demo_mesh, render_cad_turntable_card
            from metric6d.renderer import BatchMeshRenderer

            with self._gpu_lock:
                if self._gpu_renderer is None:
                    self._gpu_renderer = BatchMeshRenderer(device=torch.device("cuda"))
                mesh_asset = load_demo_mesh(glb_path, device=torch.device("cuda"), scale=1.0, center=True)
                # Flip Y-up glTF into upright OpenCV camera view (+Y down)
                cy, sy = math.cos(math.radians(35.0)), math.sin(math.radians(35.0))
                cp, sp = math.cos(math.radians(22.0)), math.sin(math.radians(22.0))
                Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
                Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
                R_upright = Rx @ Ry @ np.diag([1.0, -1.0, -1.0])
                card = render_cad_turntable_card(
                    self._gpu_renderer,
                    mesh_asset,
                    size=size,
                    R_pose=R_upright,
                    shade_mode="cad_color",
                )
                return card
        except Exception:
            return None

    def get_existing_thumbnail(self, asset_id: str) -> Path | None:
        rec = self.get(asset_id)
        if rec is None:
            return None
        tp = self.thumb_path(asset_id)
        if tp.is_file():
            return tp
        return self._resolve_source_thumb_path(rec)

    def ensure_thumbnail(
        self,
        asset_id: str,
        *,
        size: int = 256,
        force: bool = False,
        device: str = "cpu",
        persist_catalog: bool = True,
    ) -> Path:
        rec = self.get(asset_id)
        if rec is None:
            raise KeyError(f"Unknown asset_id: {asset_id}")
        if not force:
            existing = self.get_existing_thumbnail(asset_id)
            if existing is not None:
                return existing

        tp = self.thumb_path(asset_id)
        if self._remote_client is not None and rec.source != "upload":
            try:
                with self._get_asset_lock(asset_id):
                    if not tp.is_file() or force:
                        self._remote_client.download_file(f"objects/{asset_id}/thumb.png", tp)
                    with self._lock:
                        rec.has_thumb = True
                        if persist_catalog:
                            self._save_catalog()
                    return tp
            except Exception:
                pass

        glb_path = self.ensure_normalized_glb(asset_id, persist_catalog=persist_catalog)
        with self._get_asset_lock(asset_id):
            if tp.is_file() and not force:
                return tp
            img_rgb = None
            if device in ("cuda", "auto"):
                img_rgb = self._render_thumbnail_gpu(glb_path, size=size)
            if img_rgb is None:
                mesh = _load_trimesh_any(glb_path)
                img_rgb = render_thumbnail_cpu(mesh, size=size)
            tp.parent.mkdir(parents=True, exist_ok=True)
            tmp_tp = tp.parent / f".thumb.{os.getpid()}.{threading.get_ident()}.tmp.png"
            Image.fromarray(img_rgb).save(tmp_tp, format="PNG")
            tmp_tp.replace(tp)
            with self._lock:
                rec.has_thumb = True
                if persist_catalog:
                    self._save_catalog()
            return tp

    def build_template_bank(
        self,
        asset_id: str,
        *,
        backbone: str = "dinov3-vitl16-pretrain-lvd1689m",
        num_templates: int = 600,
        device: str = "cuda",
        force: bool = False,
    ) -> Path:
        import torch
        from metric6d.demo.renderer import load_demo_mesh
        from metric6d.detector.sam3_frontend import DINOv3SpatialCADMatcher
        from metric6d.renderer import BatchMeshRenderer

        glb_path = self.ensure_normalized_glb(asset_id)
        rec = self.get(asset_id)
        assert rec is not None
        bp = self.bank_path(asset_id, backbone=backbone, num_templates=num_templates)
        if bp.is_file() and not force:
            try:
                saved = torch.load(bp, map_location="cpu", weights_only=False)
                if saved.get("mesh_sha256") == rec.mesh_sha256:
                    rec.has_template_bank = True
                    return bp
            except Exception:
                pass

        dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        with self._gpu_lock:
            if self._gpu_renderer is None:
                self._gpu_renderer = BatchMeshRenderer(device=dev)
            key = (backbone, int(num_templates))
            if self._gpu_matcher is None or self._gpu_matcher_key != key:
                self._gpu_matcher = DINOv3SpatialCADMatcher(
                    device=dev, backbone=backbone, num_templates=int(num_templates)
                )
                self._gpu_matcher_key = key
            mesh_asset = load_demo_mesh(glb_path, device=dev, scale=1.0, center=True)
            bank = self._gpu_matcher.build_cad_bank(self._gpu_renderer, {1: mesh_asset})

        payload = {
            "asset_id": asset_id,
            "mesh_sha256": rec.mesh_sha256,
            "backbone": backbone,
            "num_templates": int(num_templates),
            "global_feats": bank["global_feats"].cpu(),
            "spatial_feats": bank["spatial_feats"].cpu(),
            "templates": self._gpu_matcher.templates,
        }
        bp.parent.mkdir(parents=True, exist_ok=True)
        tmp_bp = bp.with_suffix(".tmp.pt")
        torch.save(payload, tmp_bp)
        tmp_bp.replace(bp)
        with self._lock:
            rec.has_template_bank = True
            rec.updated_at = _utc_now()
            self._save_catalog()
        return bp

    # ------------------------------------------------------------------
    # Query, CRUD, Upload, Clone
    # ------------------------------------------------------------------

    def get(self, asset_id: str) -> AssetRecord | None:
        with self._lock:
            return self._records.get(asset_id)

    def all_records(self) -> list[AssetRecord]:
        with self._lock:
            return list(self._records.values())

    def stats(self) -> dict[str, Any]:
        with self._lock:
            recs = list(self._records.values())
            by_source = Counter(r.source for r in recs)
            by_cat = Counter(r.category for r in recs)
            return {
                "total": len(recs),
                "featured": sum(1 for r in recs if r.featured),
                "ready_glb": sum(1 for r in recs if r.has_normalized_glb),
                "ready_thumb": sum(1 for r in recs if r.has_thumb),
                "ready_bank": sum(1 for r in recs if r.has_template_bank),
                "by_source": dict(by_source),
                "by_category": dict(by_cat.most_common()),
                "blender_available": _find_blender() is not None,
                "remote": self._remote_client.to_dict() if self._remote_client is not None else None,
            }

    def search(
        self,
        *,
        q: str = "",
        source: str = "all",
        category: str = "",
        featured_only: bool = False,
        ready_only: bool = False,
        min_size_mm: float | None = None,
        max_size_mm: float | None = None,
        sort: str = "featured",
        page: int = 1,
        page_size: int = 48,
    ) -> dict[str, Any]:
        tokens = [t.strip().lower() for t in q.split() if t.strip()]
        src_filter = (source or "all").strip().lower()
        cat_filter = category.strip().lower()
        page = max(1, int(page))
        page_size = max(1, min(200, int(page_size)))

        with self._lock:
            all_recs = list(self._records.values())
            matched: list[AssetRecord] = []
            for rec in all_recs:
                if src_filter != "all" and rec.source != src_filter:
                    continue
                if cat_filter and rec.category != cat_filter:
                    continue
                if featured_only and not rec.featured:
                    continue
                if ready_only and not (rec.has_normalized_glb or rec.has_template_bank):
                    continue
                mext = rec.max_extent_mm()
                if min_size_mm is not None and mext < float(min_size_mm):
                    continue
                if max_size_mm is not None and mext > float(max_size_mm):
                    continue
                if tokens:
                    blob = self._search_index.get(rec.id, "")
                    if not all(tok in blob for tok in tokens):
                        continue
                matched.append(rec)

            src_rank = {"curated": 0, "upload": 1, "robodojo": 2, "robotwin": 3}
            if sort == "name":
                matched.sort(key=lambda r: ((r.name_zh or r.name).lower(), r.id))
            elif sort == "size_asc":
                matched.sort(key=lambda r: (r.max_extent_mm() if r.max_extent_mm() > 0 else 1e9, r.id))
            elif sort == "size_desc":
                matched.sort(key=lambda r: (-r.max_extent_mm(), r.id))
            elif sort == "updated":
                matched.sort(key=lambda r: (r.updated_at, r.id), reverse=True)
            else:  # featured
                matched.sort(
                    key=lambda r: (
                        0 if r.featured else 1,
                        src_rank.get(r.source, 9),
                        0 if r.has_thumb else 1,
                        (r.name_zh or r.name).lower(),
                    )
                )

            total = len(matched)
            total_pages = max(1, math.ceil(total / page_size))
            page = min(page, total_pages)
            start = (page - 1) * page_size
            page_items = [r.to_public_dict() for r in matched[start : start + page_size]]

            # Compute facets over full library (for filter dropdowns)
            by_source = Counter(r.source for r in all_recs)
            by_cat = Counter(r.category for r in all_recs)

            return {
                "items": page_items,
                "total": total,
                "page": page,
                "page_size": page_size,
                "total_pages": total_pages,
                "facets": {
                    "by_source": dict(by_source),
                    "by_category": dict(by_cat.most_common()),
                },
                "stats": self.stats(),
            }

    def update_asset(self, asset_id: str, patch: dict[str, Any]) -> AssetRecord:
        rec = self.get(asset_id)
        if rec is None:
            raise KeyError(f"Unknown asset_id: {asset_id}")

        target_mm = patch.get("target_max_extent_mm")
        with self._lock:
            ov = self._overrides.setdefault(asset_id, {})
            for k, v in patch.items():
                if k not in _EDITABLE_FIELDS:
                    continue
                if k in ("colors", "materials", "shapes", "tags", "prompts"):
                    if isinstance(v, str):
                        v = [x.strip() for x in re.split(r"[,;，；\n]+", v) if x.strip()]
                    elif isinstance(v, list):
                        v = [str(x).strip() for x in v if str(x).strip()]
                elif k == "symmetry_axis":
                    if v is None or v == "" or v == "none":
                        v = None
                    elif isinstance(v, list) and len(v) == 3:
                        v = [float(x) for x in v]
                elif k == "mass_kg":
                    v = None if (v is None or v == "") else float(v)
                elif k == "featured":
                    v = bool(v)
                elif k == "category":
                    v = _clean_category(str(v))
                setattr(rec, k, v)
                ov[k] = v

            rec.updated_at = _utc_now()
            ov["updated_at"] = rec.updated_at
            if rec.source == "upload":
                self._custom_records[rec.id] = rec.to_dict()
                self._save_custom_records()
            else:
                self._save_overrides()
            self._search_index[rec.id] = rec.search_blob()
            self._save_catalog()

        if target_mm is not None and str(target_mm).strip() != "":
            tval = float(target_mm)
            if tval <= 0.0:
                raise ValueError("target_max_extent_mm must be positive")
            self._invalidate_banks(asset_id)
            rec.has_template_bank = False
            self.ensure_normalized_glb(asset_id, target_max_extent_mm=tval, force=False)
            self.ensure_thumbnail(asset_id, force=True, device="cpu")

        return rec

    def clone_asset(
        self,
        asset_id: str,
        *,
        name: str,
        name_zh: str = "",
        target_max_extent_mm: float | None = None,
        capacity_spec: str | None = None,
        pattern_notes: str | None = None,
    ) -> AssetRecord:
        src_rec = self.get(asset_id)
        if src_rec is None:
            raise KeyError(f"Unknown asset_id: {asset_id}")
        src_glb = self.ensure_normalized_glb(asset_id)

        suffix = hashlib.sha1(f"{asset_id}:{name}:{_utc_now()}".encode()).hexdigest()[:8]
        new_id = f"upload__{_slugify(name or src_rec.name)[:32]}__{suffix}"
        raw_rel = f"uploads/{new_id}/raw.glb"
        raw_dst = self.assets_dir / raw_rel
        raw_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_glb, raw_dst)

        new_rec = AssetRecord.from_dict(src_rec.to_dict())
        new_rec.id = new_id
        new_rec.name = name.strip() or f"{src_rec.name} (Copy)"
        new_rec.name_zh = name_zh.strip() or (f"{src_rec.name_zh} (副本)" if src_rec.name_zh else "")
        new_rec.source = "upload"
        new_rec.source_ref = f"clone:{asset_id}"
        new_rec.source_kind = "upload"
        new_rec.source_relpath = raw_rel
        new_rec.source_thumb_relpath = None
        new_rec.featured = True
        new_rec.unit_scale = 1.0
        new_rec.scale_vec = None
        new_rec.has_normalized_glb = False
        new_rec.has_thumb = False
        new_rec.has_template_bank = False
        new_rec.created_at = _utc_now()
        new_rec.updated_at = new_rec.created_at
        if capacity_spec is not None:
            new_rec.capacity_spec = capacity_spec.strip()
        if pattern_notes is not None:
            new_rec.pattern_notes = pattern_notes.strip()

        with self._lock:
            self._records[new_id] = new_rec
            self._custom_records[new_id] = new_rec.to_dict()
            self._save_custom_records()
            self._search_index[new_id] = new_rec.search_blob()
            self._save_catalog()

        self.ensure_normalized_glb(new_id, target_max_extent_mm=target_max_extent_mm, force=True)
        self.ensure_thumbnail(new_id, force=True, device="cpu")
        return new_rec

    def upload_asset(
        self,
        filename: str,
        data: bytes,
        *,
        name: str = "",
        name_zh: str = "",
        category: str = "custom",
        unit_mode: str = "auto",  # auto | m | mm | target
        target_max_extent_mm: float | None = None,
        capacity_spec: str = "",
        pattern_notes: str = "",
        colors: list[str] | str | None = None,
        materials: list[str] | str | None = None,
        shapes: list[str] | str | None = None,
        prompts: list[str] | str | None = None,
        symmetry_axis: list[float] | None = None,
        description: str = "",
    ) -> AssetRecord:
        if not data:
            raise ValueError("Uploaded file is empty")
        ext = Path(filename).suffix.lower()
        if ext not in _SUPPORTED_UPLOAD_EXTS:
            raise ValueError(f"Unsupported 3D format {ext!r}. Supported: {sorted(_SUPPORTED_UPLOAD_EXTS)}")

        stem = Path(filename).stem
        display_name = name.strip() or stem.replace("_", " ").strip() or "Custom Asset"
        cat = _clean_category(category)
        suffix = hashlib.sha1(data[:65536] + _utc_now().encode()).hexdigest()[:8]
        asset_id = f"upload__{_slugify(display_name)[:32]}__{suffix}"

        raw_rel = f"uploads/{asset_id}/raw{ext}"
        raw_path = self.assets_dir / raw_rel
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(data)

        def _as_list(val: list[str] | str | None) -> list[str]:
            if val is None:
                return []
            if isinstance(val, str):
                return [x.strip() for x in re.split(r"[,;，；\n]+", val) if x.strip()]
            return [str(x).strip() for x in val if str(x).strip()]

        unit_scale = 0.0
        eff_target = target_max_extent_mm
        if unit_mode == "m":
            unit_scale = 1000.0
            eff_target = None
        elif unit_mode == "mm":
            unit_scale = 1.0
            eff_target = None
        elif unit_mode == "target":
            if eff_target is None or float(eff_target) <= 0:
                raise ValueError("target_max_extent_mm must be positive when unit_mode='target'")
            unit_scale = 1.0
        else:  # auto
            unit_scale = 0.0

        prompt_list = _as_list(prompts) or _default_prompts(cat, display_name)
        shape_list = _as_list(shapes)
        rec = AssetRecord(
            id=asset_id,
            name=display_name,
            name_zh=name_zh.strip(),
            source="upload",
            source_ref=filename,
            source_kind="usdz" if ext in (".usdz", ".usd") else "upload",
            source_relpath=raw_rel,
            category=cat,
            subcategory="custom",
            featured=True,
            capacity_spec=capacity_spec.strip(),
            unit_scale=unit_scale,
            colors=_as_list(colors),
            pattern_notes=pattern_notes.strip(),
            materials=_as_list(materials),
            shapes=shape_list,
            description=description.strip(),
            tags=["upload", "custom", cat],
            prompts=prompt_list,
            symmetry_axis=symmetry_axis,
        )

        with self._lock:
            self._records[asset_id] = rec
            self._custom_records[asset_id] = rec.to_dict()
            self._save_custom_records()
            self._search_index[asset_id] = rec.search_blob()
            self._save_catalog()

        try:
            self.ensure_normalized_glb(asset_id, target_max_extent_mm=eff_target, force=True)
            self.ensure_thumbnail(asset_id, force=True, device="cpu")
        except Exception:
            # Clean up failed upload cleanly
            self.delete_asset(asset_id)
            raise
        return rec

    def delete_asset(self, asset_id: str) -> bool:
        rec = self.get(asset_id)
        if rec is None:
            raise KeyError(f"Unknown asset_id: {asset_id}")
        if rec.source != "upload":
            raise ValueError("Built-in catalog assets cannot be deleted")
        with self._lock:
            self._records.pop(asset_id, None)
            self._search_index.pop(asset_id, None)
            self._custom_records.pop(asset_id, None)
            self._overrides.pop(asset_id, None)
            self._save_custom_records()
            self._save_overrides()
            self._save_catalog()
        for folder in (self.object_dir(asset_id), self.uploads_dir / asset_id):
            if folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)
        return True

    # ------------------------------------------------------------------
    # Remote On-Demand Asset Hub (Sync Index / Download / Export / Publish)
    # ------------------------------------------------------------------

    def configure_remote(
        self,
        repo: str,
        *,
        provider: str = "auto",
        revision: str = "main",
        token: str | None = None,
    ) -> dict[str, str]:
        client = RemoteAssetClient(repo, provider=provider, revision=revision, token=token)
        with self._lock:
            self._remote_client = client
            self._atomic_write_json(self.remote_config_path, client.to_dict())
            return client.to_dict()

    def sync_remote_index(
        self,
        *,
        repo: str | None = None,
        provider: str = "auto",
        revision: str = "main",
        token: str | None = None,
        download_thumbs_archive: bool = True,
    ) -> dict[str, Any]:
        """Pull catalog.json + overrides.json + thumbs.tar.gz (~36 MB total) for instant search."""
        if repo:
            self.configure_remote(repo, provider=provider, revision=revision, token=token)
        if self._remote_client is None:
            raise ValueError("No remote asset repository configured (pass --remote-repo or set METRIC6D_ASSET_REPO)")
        client = self._remote_client
        self._atomic_write_json(self.remote_config_path, client.to_dict())

        thumbs_extracted = 0
        with tempfile.TemporaryDirectory(prefix="m6d_remote_sync_") as td:
            td_p = Path(td)
            cat_tmp = td_p / "catalog.json"
            client.download_file("catalog.json", cat_tmp)
            cat_data = json.loads(cat_tmp.read_text(encoding="utf-8"))
            remote_items = cat_data.get("items", [])

            remote_overrides: dict[str, dict[str, Any]] = {}
            try:
                ov_tmp = td_p / "overrides.json"
                client.download_file("overrides.json", ov_tmp)
                raw_ov = json.loads(ov_tmp.read_text(encoding="utf-8"))
                if isinstance(raw_ov, dict):
                    remote_overrides = raw_ov
            except Exception:
                pass

            if download_thumbs_archive:
                try:
                    tar_tmp = td_p / "thumbs.tar.gz"
                    client.download_file("thumbs.tar.gz", tar_tmp)
                    thumbs_extracted = _safe_extract_thumbs_tar(tar_tmp, self.objects_dir)
                except Exception:
                    thumbs_extracted = 0

        with self._lock:
            self._load_sidecars()
            # Merge remote overrides underneath any local user edits
            merged_ov = dict(remote_overrides)
            for aid, loc_ov in self._overrides.items():
                base = dict(merged_ov.get(aid, {}))
                base.update(loc_ov)
                merged_ov[aid] = base
            self._overrides = merged_ov
            if self._overrides:
                self._save_overrides()

            new_records: dict[str, AssetRecord] = {}
            # First ensure bundled local curated assets (assets/curated/) stay available with bundled paths
            bundled_curated = {r.id: r for r in self._index_curated()}
            for item in remote_items:
                rec = AssetRecord.from_dict(item)
                if rec.id in bundled_curated:
                    # Prefer local bundled relpath/thumb so offline curated GLBs stay instant
                    b = bundled_curated[rec.id]
                    rec.source_relpath = b.source_relpath
                    rec.source_thumb_relpath = b.source_thumb_relpath
                self._apply_override(rec)
                self._refresh_cache_flags(rec)
                new_records[rec.id] = rec
            for aid, b in bundled_curated.items():
                if aid not in new_records:
                    self._apply_override(b)
                    self._refresh_cache_flags(b)
                    new_records[aid] = b
            for cid, cdata in self._custom_records.items():
                rec = AssetRecord.from_dict(cdata)
                self._apply_override(rec)
                self._refresh_cache_flags(rec)
                new_records[cid] = rec

            self._records = new_records
            self._rebuild_search_index()
            self._save_catalog()
            return {
                "count": len(self._records),
                "thumbs_extracted": thumbs_extracted,
                "remote": client.to_dict(),
                "stats": self.stats(),
            }

    def download_remote_assets(
        self,
        *,
        repo: str | None = None,
        provider: str = "auto",
        revision: str = "main",
        token: str | None = None,
        with_glbs: bool = False,
        source: str = "all",
        featured_only: bool = False,
        limit: int = 0,
        workers: int = 6,
        force: bool = False,
        progress_cb: Callable[[int, int, str, bool], None] | None = None,
    ) -> dict[str, Any]:
        """Sync remote index + thumbnails, and optionally pre-download GLBs in parallel."""
        sync_res = self.sync_remote_index(
            repo=repo,
            provider=provider,
            revision=revision,
            token=token,
            download_thumbs_archive=True,
        )
        if not with_glbs:
            return {**sync_res, "glb_ok": 0, "glb_fail": 0, "glb_total": 0}

        recs = self.all_records()
        if source != "all":
            recs = [r for r in recs if r.source == source]
        if featured_only:
            recs = [r for r in recs if r.featured]
        if not force:
            recs = [r for r in recs if not self.normalized_glb_path(r.id).is_file()]
        if limit > 0:
            recs = recs[:limit]

        ok, fail = 0, 0
        errors: list[tuple[str, str]] = []
        total = len(recs)
        if total > 0:
            def _fetch_one(asset_id: str) -> tuple[str, bool, str]:
                try:
                    self.ensure_normalized_glb(asset_id, force=force, persist_catalog=False)
                    return asset_id, True, ""
                except Exception as e:
                    return asset_id, False, f"{type(e).__name__}: {e}"

            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
                futs = [pool.submit(_fetch_one, r.id) for r in recs]
                for i, fut in enumerate(as_completed(futs), 1):
                    aid, success, err = fut.result()
                    if success:
                        ok += 1
                    else:
                        fail += 1
                        errors.append((aid, err))
                    if progress_cb is not None:
                        progress_cb(i, total, aid, success)
            with self._lock:
                self._save_catalog()

        return {
            **sync_res,
            "glb_ok": ok,
            "glb_fail": fail,
            "glb_total": total,
            "errors": errors[:10],
            "stats": self.stats(),
        }

    def export_remote_bundle(
        self,
        export_dir: str | Path,
        *,
        source: str = "all",
        hardlink: bool = True,
        repo_hint: str = "<owner>/metric6d-3d-assets",
        provider_hint: str = "hf",
    ) -> dict[str, Any]:
        """Export a clean, portable asset bundle ready for HF / ModelScope / static HTTP hosting."""
        dst_root = Path(export_dir).resolve()
        dst_objs = dst_root / "objects"
        dst_objs.mkdir(parents=True, exist_ok=True)

        recs = self.all_records()
        if source != "all":
            recs = [r for r in recs if r.source == source]
        recs = [r for r in recs if r.source != "upload"]

        exported_items: list[dict[str, Any]] = []
        thumb_pairs: list[tuple[str, Path]] = []
        glb_count = 0
        total_glb_bytes = 0

        def _link_or_copy(src: Path, dst: Path) -> None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            if hardlink:
                try:
                    os.link(src, dst)
                    return
                except OSError:
                    pass
            shutil.copy2(src, dst)

        for rec in recs:
            glb_src = self.normalized_glb_path(rec.id)
            if not glb_src.is_file() and rec.source == "curated" and self.bundled_curated_dir is not None and rec.source_relpath:
                cand = self.bundled_curated_dir / rec.source_relpath
                if cand.is_file():
                    glb_src = cand
            if not glb_src.is_file():
                continue

            item_dir = dst_objs / rec.id
            glb_dst = item_dir / "normalized.glb"
            _link_or_copy(glb_src, glb_dst)
            glb_count += 1
            total_glb_bytes += glb_src.stat().st_size

            thumb_src = self.get_existing_thumbnail(rec.id)
            has_thumb = False
            if thumb_src is not None and thumb_src.is_file():
                thumb_dst = item_dir / "thumb.png"
                if thumb_src.stat().st_size > 120_000 or thumb_src.suffix.lower() != ".png":
                    try:
                        with Image.open(thumb_src) as im:
                            im = im.convert("RGB")
                            if max(im.size) > 256:
                                im.thumbnail((256, 256), Image.Resampling.LANCZOS)
                            thumb_dst.parent.mkdir(parents=True, exist_ok=True)
                            im.save(thumb_dst, format="PNG", optimize=True)
                    except Exception:
                        _link_or_copy(thumb_src, thumb_dst)
                else:
                    _link_or_copy(thumb_src, thumb_dst)
                thumb_pairs.append((rec.id, thumb_dst))
                has_thumb = True

            d = rec.to_dict()
            # Portable metadata: no local cache flags or local machine paths
            d["has_normalized_glb"] = False
            d["has_thumb"] = has_thumb
            d["has_template_bank"] = False
            exported_items.append(d)

        # Write portable catalog.json & overrides.json
        cat_payload = {
            "version": 1,
            "updated_at": _utc_now(),
            "count": len(exported_items),
            "items": exported_items,
        }
        (dst_root / "catalog.json").write_text(
            json.dumps(cat_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if self._overrides:
            kept_ids = {item["id"] for item in exported_items}
            filtered_ov = {k: v for k, v in self._overrides.items() if k in kept_ids}
            if filtered_ov:
                (dst_root / "overrides.json").write_text(
                    json.dumps(filtered_ov, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        # Pack all thumbnails into a single thumbs.tar.gz (~34 MB) for 1-request bootstrap
        thumbs_tar = dst_root / "thumbs.tar.gz"
        with tarfile.open(thumbs_tar, "w:gz", compresslevel=6) as tf:
            for aid, tp in thumb_pairs:
                tf.add(tp, arcname=f"objects/{aid}/thumb.png")

        by_src = Counter(item["source"] for item in exported_items)
        readme = (
            "# Metric6D 3D Object Asset Library\n\n"
            f"Millimeter-normalized `.glb` meshes and studio thumbnails for **{len(exported_items)}** unique 3D objects "
            f"(curated: {by_src.get('curated', 0)}, RoboDojo: {by_src.get('robodojo', 0)}, RoboTwin: {by_src.get('robotwin', 0)}).\n\n"
            "## Quick Start (On-Demand Lazy Download)\n\n"
            "Downloads only `catalog.json` + `thumbs.tar.gz` (~36 MB) upfront; individual `.glb` meshes are fetched\n"
            "automatically on demand when selected in the Metric6D Web UI or live 6DoF tracker:\n\n"
            "```bash\n"
            f"python tools/live_demo.py serve --remote-repo {repo_hint} --remote-provider {provider_hint}\n"
            "```\n\n"
            "Or pre-download the index (or full offline cache with `--with-glbs`):\n\n"
            "```bash\n"
            f"python tools/live_demo.py download-assets --remote-repo {repo_hint} --provider {provider_hint}\n"
            "```\n"
        )
        (dst_root / "README.md").write_text(readme, encoding="utf-8")

        return {
            "export_dir": str(dst_root),
            "count": len(exported_items),
            "glb_count": glb_count,
            "thumb_count": len(thumb_pairs),
            "total_glb_mb": round(total_glb_bytes / (1024**2), 1),
            "thumbs_tar_mb": round(thumbs_tar.stat().st_size / (1024**2), 1),
            "by_source": dict(by_src),
        }

    def publish_remote_bundle(
        self,
        repo_id: str,
        *,
        provider: str = "hf",
        revision: str = "main",
        private: bool = False,
        source: str = "all",
        export_dir: str | Path | None = None,
        token: str | None = None,
    ) -> dict[str, Any]:
        """Export and upload the normalized 3D asset catalog + thumbs + GLBs to HF or ModelScope."""
        client = RemoteAssetClient(repo_id, provider=provider, revision=revision, token=token)
        if export_dir is not None:
            exp = self.export_remote_bundle(
                export_dir, source=source, hardlink=True, repo_hint=repo_id, provider_hint=client.provider
            )
            up = client.upload_bundle(Path(export_dir), private=private)
            return {"export": exp, "upload": up}

        # Use a temp staging directory inside assets_dir (same filesystem -> zero-copy hardlinks!)
        with tempfile.TemporaryDirectory(prefix=".publish_bundle_", dir=str(self.assets_dir)) as td:
            exp = self.export_remote_bundle(
                td, source=source, hardlink=True, repo_hint=repo_id, provider_hint=client.provider
            )
            up = client.upload_bundle(Path(td), private=private)
            return {"export": exp, "upload": up}
