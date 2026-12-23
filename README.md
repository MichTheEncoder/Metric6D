<div align="center">

# Metric6D

**Millimeter-Accurate Zero-Shot 6DoF Object Perception & Real-Time Tracking**

**English** | [简体中文](README_ZH.md)

[![BOP-Classic-Core RGB: #1 (72.2 AP)](https://img.shields.io/badge/BOP--Classic--Core%20RGB-%231%20%2872.2%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)
[![BOP-Industrial: #2 Overall (88.6 AP)](https://img.shields.io/badge/BOP--Industrial-%232%20Overall%20%2888.6%20AP%29-2ECC71.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/)
[![XYZ-IBD: #1 Overall (91.0 AP)](https://img.shields.io/badge/XYZ--IBD-%231%20Overall%20%2891.0%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/xyz-ibd/None/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](#license)
[![Weights License: DINOv3](https://img.shields.io/badge/Weights-DINOv3%20License-blue.svg)](#license)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#installation)

*Zero-shot CAD-conditioned 6DoF pose estimation and monocular video tracking across industrial bin-picking and everyday tabletop scenes — from pure RGB (single-view / multi-view), with optional zero-training RGB-D refinement.*

</div>

---

## News & Official BOP Challenge Highlights

> **Official Hidden-Test Results Live on [BOP Benchmark](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/) (`2026-12`):** Trained **exclusively on synthetic RGB renders** (zero BOP real images, zero `train_pbr`, zero depth sensor, zero per-object fine-tuning), **Metric6D** sets new pure-RGB records on the official BOP Challenge hidden test sets (*Model-based 6D Detection of Unseen Objects*):
>
> - **🥇 #1 Pure RGB on [BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/) (`72.2 AP_Core`):** **[Metric6D (RGB, Single-View)](https://bop.felk.cvut.cz/method_info/2077/)** tops the pure-RGB leaderboard across all 7 datasets — beating CoRL 2026 `3PTv2` (`70.2`, **`+2.0`**), CVPR 2026 `3PT-Pose` (`68.9`, **`+3.3`**), and the previous single-view RGB SOTA `Co-op` (`60.6`, **`+11.6`**). Using **strictly single-view RGB on all 7/7 datasets** (without multi-view `ITODD-MV`), it sweeps **#1 Single-View RGB on 7/7 datasets**, **#1 Pure RGB overall on 5/7 datasets** (`LM-O 73.1`, `TUD-L 85.1`, `IC-BIN 61.2`, `HB 84.0`, `YCB-V 70.4`), and even outperforms several **RGB-D** methods (`FreeZeV2 70.7`, `Co-op RGB-D 69.3`) with zero depth at `8.6 s/frame`.
> - **🥇 World #1 Overall on [XYZ-IBD](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/xyz-ibd/None/) (`91.0 AP`) & 🥈 #2 Overall on [BOP-Industrial](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/) (`88.6 AP_Industrial`):** **[Metric6D (RGB, Multi-View)](https://bop.felk.cvut.cz/method_info/2081/)** takes **#1 across all RGB & RGB-D methods on `XYZ-IBD`** (`91.0` vs. `3PTv2 90.2`, `3PT-Pose 81.6`, and top RGB-D `SAM-FP 76.5`) and **#2 overall on BOP-Industrial** (`IPD 97.5`, `XYZ-IBD 91.0`, `ITODD-MV 77.2`), surpassing CVPR 2026 `3PT-Pose` (`88.1`) and **every RGB-D method on the benchmark** — beating #1 RGB-D `FRTPose-WAPR.v2` (`83.4`) by **`+5.2 AP` at 5.0× faster speed**, `FreeZeV2.2` (`61.7`) by **`+26.9 AP`**, and `FoundationPose` (`49.5`) by **`+39.1 AP`**.
> - **📦 Open-Source Inference & Evaluation Release:** The unified `metric6d` network architecture, BOP single-view / multi-view / zero-training RGB-D reproduction pipeline, real-time monocular video tracking CLI, and exact `Metric6D.pt` inference weights (`1.43 GB`, bit-for-bit identical to the BOP leaderboard submissions) are available below.

---

## Demo Showcase

All videos below are generated directly from **unseen 3D CAD models** with **pure RGB input (no depth sensor, no per-object fine-tuning)**. Click any animated preview or link to view/download the full 1080p MP4 video.

### 1. All 13 BOP Benchmarks · Depth-Free 360° 3D Orbit Reveal

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/metric6d_all13_datasets_orbit_demo.mp4">
    <img src="assets/demos/metric6d_all13_datasets_orbit_preview.webp" alt="Metric6D All 13 BOP Benchmarks 360-Degree 3D Orbit Reveal" width="100%" />
  </a>
</p>

- **Coverage:** One unified pure-RGB zero-shot pipeline evaluated across all **13 BOP benchmarks** — **BOP-Industrial** (`XYZ-IBD`, `IPD`, `ITODD-MV`), **BOP-Classic-Core** (`ITODD`, `T-LESS`, `HB`, `IC-BIN`, `LM-O`, `YCB-V`, `TUD-L`), and **BOP-H3** (`HOPE`, `HANDAL`, `HOT3D`).
- **Highlights:** `37/37` dense interlocking metal star-gears (`1.04 mm` median MSSD), `9/9` sub-millimeter industrial brackets (`0.70 mm`), specular metallic valves (`0.85 mm`), textureless mechanical parts, and cluttered everyday tabletop/egocentric objects.
- **Full 1080p Video (2m07s):** [Download / Watch `metric6d_all13_datasets_orbit_demo.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/metric6d_all13_datasets_orbit_demo.mp4) ([view in repo](assets/demos/metric6d_all13_datasets_orbit_demo.mp4))

---

### 2. 6× Identical Semi-Transparent Bottles · 2-Story 3D Tower & Cap-Bridge (Phone RGB)

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/six_bottles_ar_overlay.mp4">
    <img src="assets/demos/six_bottles_ar_overlay_preview.webp" alt="Metric6D 6-Bottle Semi-Transparent 3D Tower Stacking Demo" width="100%" />
  </a>
</p>

- **Setup:** Continuous 45-second monocular smartphone RGB sequence with **6 identical semi-transparent bottles** (`B1`–`B6`) rearranged live by hand across 5 phases.
- **Highlights:** Zero-shot 6-instance lock-on → mid-air 90° rotation & dual horizontal cap-to-cap balancing → heavy hand & bottle-on-bottle occlusion recovery → vertical cap-on-cap stacking into a `3×2` two-story 3D bottle tower → multi-angle camera pan with consistent 6DoF alignment.
- **Full 1080p Video (45s):** [Download / Watch `six_bottles_ar_overlay.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/six_bottles_ar_overlay.mp4) ([view in repo](assets/demos/six_bottles_ar_overlay.mp4))

---

### 3. 9× Identical Bottles in Retail Fridge · Yaw-Locked Tracking & 3D Orbit (Phone RGB)

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/jasmine_honey_tea_9obj_6dof_yawlock_demo.mp4">
    <img src="assets/demos/jasmine_honey_tea_9obj_6dof_yawlock_preview.webp" alt="Metric6D 9-Bottle Retail Display Yaw-Locked Tracking and 3D Orbit" width="100%" />
  </a>
</p>

- **Setup:** Handheld monocular RGB recording of **9 identical cylindrical translucent bottles** tightly clustered inside a reflective retail display cooler.
- **Highlights:** Zero-shot `9/9` multi-instance initialization, continuous yaw-locked tracking (swing-twist symmetry lock on shelf with dynamic spin unlock when picked up by hand), and a depth-free 3D orbit reveal recovering the true metric 3D layout (`8` standing + `1` horizontal bottle).
- **Full 1080p Video (30s):** [Download / Watch `jasmine_honey_tea_9obj_6dof_yawlock_demo.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/jasmine_honey_tea_9obj_6dof_yawlock_demo.mp4) ([view in repo](assets/demos/jasmine_honey_tea_9obj_6dof_yawlock_demo.mp4))

---

### 4. High-Speed Handheld 6DoF Tracking & Live 3D Digital Twin (Phone RGB)

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/oriental_leaf_fast_spin_6dof_demo.mp4">
    <img src="assets/demos/oriental_leaf_fast_spin_6dof_preview.webp" alt="Metric6D High-Speed Handheld 6DoF Tracking and 3D Digital Twin" width="100%" />
  </a>
</p>

- **Setup:** Uncalibrated monocular 30fps smartphone video (no depth sensor) + a single 3D textured mesh of an unseen bottle.
- **Highlights:** Zero-shot Frame-0 initialization followed by continuous pose-only tracking under rapid end-over-end tumble, axial spin (up to `796 °/s`), motion blur, and hand occlusion — **`375 / 375` frames locked** with zero symmetry flips, synchronized live with a 3D studio digital twin.
- **Full 1080p Video (13s):** [Download / Watch `oriental_leaf_fast_spin_6dof_demo.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/oriental_leaf_fast_spin_6dof_demo.mp4) ([view in repo](assets/demos/oriental_leaf_fast_spin_6dof_demo.mp4))

---

### 5. Multi-Object Tabletop 6DoF Tracking with Occlusion Handling (Phone RGB)

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/desk_tea_and_bell_demo.mp4">
    <img src="assets/demos/desk_tea_and_bell_preview.webp" alt="Metric6D Multi-Object Tabletop 6DoF Tracking Demo" width="100%" />
  </a>
</p>

- **Setup:** Handheld smartphone RGB sweep across a cluttered office desk containing **multiple identical instances** (`3×` Oriental Leaf bottles) and distinct objects (`Desk Bell`).
- **Highlights:** Simultaneous zero-shot multi-instance 6DoF tracking from monocular RGB with automatic occlusion handling when hands pass in front of objects, plus a real-time 3D digital twin Picture-in-Picture view.
- **Full 1080p Video (21s):** [Download / Watch `desk_tea_and_bell_demo.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/desk_tea_and_bell_demo.mp4) ([view in repo](assets/demos/desk_tea_and_bell_demo.mp4))

---

## Key Capabilities

- **Millimeter-Grade Pure RGB Perception:** Combines a zero-shot `SAM 3 + DINOv3` frontend, tight epipolar multi-view 3D triangulation with oriented 3D NMS, true UV-textured differentiable rendering, and an iterative dense-correspondence ViT-L/16 refiner with calibrated scoring.
- **Unified Single-View, Multi-View & Video Tracking:** Seamless transition between multi-view industrial bin picking, single-view everyday scenes, and real-time monocular detect-and-track with fast-motion kinematic seeding.
- **Zero-Training RGB-D Extension (`--use-depth`):** Optional pure-PyTorch GPU geometric refinement (occlusion-gated ray-preserving Z-alignment, RGB line-of-sight anchored point-to-plane ICP, and occlusion-aware depth scoring) requiring zero RGB-D retraining.
- **Large-Scale Ray-Traced Synthetic Training:** Trained on ~980K multi-view ray-traced scenes across 27,874 diverse CAD assets spanning dark specular industrial bins, homogeneous tightly packed piles, and everyday cluttered tabletops.

---

## Official BOP Challenge Benchmark Results

> All leaderboard scores below are **official hidden-test results** verified live on **[bop.felk.cvut.cz](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)** under the **Model-based 6D Detection of Unseen Objects** track (`AP = (AP_MSSD + AP_MSPD) / 2`, reported in `%`; zero BOP real/PBR training images, zero target CAD overlap, zero per-object fine-tuning).

### 1. BOP-Industrial — Official Hidden Test Set (`#2 Overall` · `#1 Overall on XYZ-IBD`)

Live leaderboard: **[BOP-Industrial](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/)** | Official entry: **[Metric6D (RGB, Multi-View)](https://bop.felk.cvut.cz/method_info/2081/)**

| Rank | Method | Modality | Views | **`AP_Industrial`** | `IPD` | `XYZ-IBD` | `ITODD-MV` | Time |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#1` | `3PTv2` *(CoRL 2026)* | RGB | Multi | `91.6` | `98.5` | `90.2` | `86.0` | `19.8 s` |
| **`#2`** | **[Metric6D (RGB, Multi-View)](https://bop.felk.cvut.cz/method_info/2081/) (Ours)** | **RGB** | **Multi** | **`88.6`** | **`97.5`** | **`91.0` (#1)** | `77.2` | `32.6 s` |
| `#3` | `3PT-Pose` *(CVPR 2026)* | RGB | Multi | `88.1` | `98.4` | `81.6` | `84.4` | `30.5 s` |
| `#4` | `3PT-Pose-Industrial (IPT)` | RGB | Multi | `85.0` | `92.3` | `79.2` | `83.3` | `515.8 s` |
| `#5` | `FRTPose-WAPR.v2 (Multi View)` *(RGB-D #1)* | RGB-D | Multi | `83.4` | `92.6` | `74.4` | `83.1` | `161.5 s` |
| `#7` | `AlignPose` | RGB | Multi | `74.4` | `79.8` | `66.5` | `76.8` | — |
| `#10` | `FreeZeV2.2` | RGB-D | Single | `61.7` | `43.9` | `63.6` | `77.5` | `16.8 s` |
| `#13` | `SAM-6D (SAM)` | RGB-D | Single | `52.9` | `41.5` | `57.8` | `59.5` | `2.9 s` |
| `#15` | `FoundationPose (CNOS-SAM)` | RGB-D | Single | `49.5` | `40.8` | `56.4` | `51.2` | `21.8 s` |

- **World #1 on `XYZ-IBD` (`91.0 AP`, `91.3 MSSD` / `90.8 MSPD`):** Surpasses every RGB and RGB-D submission on the official hidden test set (`+0.8` over `3PTv2`, `+9.4` over `3PT-Pose`, `+14.5` over top RGB-D `SAM-FP 76.5`, `+16.6` over `FRTPose-WAPR.v2`).
- **Pure RGB Outperforms Every RGB-D Method:** Beats the #1 RGB-D system `FRTPose-WAPR.v2 (Multi View)` by **`+5.2 AP`** while running **5.0× faster** (`32.6 s` vs. `161.5 s`), and outperforms `FreeZeV2.2` (`+26.9 AP`) and `FoundationPose` (`+39.1 AP`) without using depth sensors.
- **Millimeter-Level Precision (`AP-mm`, 2–20 mm):** On the full local BOP-Industrial `val` set (892 frames / 20,621 GT), the same weights achieve **`83.96 AP-mm`** (`IPD 91.87` / `XYZ-IBD 80.49` / `ITODD-MV 79.52`) and `90.69 AP_Industrial`.

---

### 2. BOP-Classic-Core — Official Hidden Test Set (`#1 Pure RGB` · `7/7 Single-View RGB Sweep`)

Live leaderboard: **[BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)** | Official entry: **[Metric6D (RGB, Single-View)](https://bop.felk.cvut.cz/method_info/2077/)**

| RGB Rank | Method | Modality | Views | **`AP_Core`** | `LM-O` | `T-LESS` | `TUD-L` | `IC-BIN` | `ITODD` | `HB` | `YCB-V` | Time |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`#1`** | **[Metric6D (RGB, Single-View)](https://bop.felk.cvut.cz/method_info/2077/) (Ours)** | **RGB** | **Single** | **`72.2`** | **`73.1` (#1)** | `73.9` *(SV #1)* | **`85.1` (#1)** | **`61.2` (#1)** | `57.5` *(SV #1)* | **`84.0` (#1)** | **`70.4` (#1)** | **`8.6 s`** |
| `#2` | `3PTv2` *(CoRL 2026)* | RGB | Multi<sup>†</sup> | `70.2` | `66.4` | `68.4` | `78.0` | `49.3` | `86.0`<sup>†</sup> | `77.2` | `66.1` | — |
| `#3` | `3PT-Pose` *(CVPR 2026)* | RGB | Multi<sup>†</sup> | `68.9` | `64.2` | **`77.5`** | `71.8` | `37.1` | `84.4`<sup>†</sup> | `79.6` | `67.5` | `9.0 s` |
| `#4` | `Co-op (F3DT2D, 5 Hypo)` | RGB | Single | `60.6` | `63.7` | `61.6` | `65.8` | `46.7` | `50.4` | `73.2` | `62.6` | `8.7 s` |
| `#5` | `Co-op (CNOS, 1 Hypo)` | RGB | Single | `57.7` | `61.5` | `58.8` | `64.1` | `40.9` | `46.5` | `72.7` | `59.2` | `6.4 s` |
| `#6` | `GigaPose+GenFlow (5 Hypo)` | RGB | Single | `57.5` | `59.7` | `56.5` | `68.8` | `43.9` | `42.5` | `70.7` | `60.7` | `15.5 s` |
| `#9` | `GigaPose + GenFlow` | RGB | Single | `50.4` | `55.4` | `43.6` | `60.8` | `35.3` | `36.7` | `66.8` | `54.6` | `4.7 s` |
| *ref* | *`FreeZeV2 (SAM6D, Coarse-to-Fine)`* | *RGB-D* | *Single* | *`70.7`* | *`74.3`* | *`60.1`* | *`90.2`* | *`53.1`* | *`57.3`* | *`74.1`* | *`85.8`* | *`12.9 s`* |
| *ref* | *`Co-op (F3DT2D, Coarse, RGBD)`* | *RGB-D* | *Single* | *`69.3`* | *`69.8`* | *`62.0`* | *`84.1`* | *`56.4`* | *`57.6`* | *`74.6`* | *`80.8`* | *`0.9 s`* |

- **New Pure-RGB SOTA with Strictly Single-View Input:** <sup>†</sup>Whereas `3PTv2` (`70.2`) and `3PT-Pose` (`68.9`) leverage multi-view `ITODD-MV` (`86.0` / `84.4`) on the `ITODD` column, **Metric6D** uses **strict single-view RGB on all 7 datasets** yet still wins **#1 Pure RGB overall (`72.2`)** — leading `3PTv2` by **`+7.05 AP`** on average across the 6 single-view datasets (`74.62` vs. `67.57`) and outperforming the prior strict single-view RGB #1 `Co-op` by **`+11.6 AP`**!
- **7/7 Single-View RGB Clean Sweep & 5/7 Overall RGB #1:** Ranks **#1 Single-View RGB on every single Classic-Core dataset** (`LM-O`, `T-LESS`, `TUD-L`, `IC-BIN`, `ITODD`, `HB`, `YCB-V`), and **#1 Pure RGB overall** on `LM-O` (`+6.7` vs. `3PTv2`), `TUD-L` (`+7.1`), `IC-BIN` (`+11.9` vs. `3PTv2`, `+24.1` vs. `3PT-Pose`), `HB` (`+4.4` vs. `3PT-Pose`), and `YCB-V` (`+2.9` vs. `3PT-Pose`).
- **Depth-Free Beats RGB-D Baselines:** Pure-RGB Metric6D (`72.2`, `8.6 s/f`) surpasses multiple RGB-D methods on the official leaderboard (`FreeZeV2 Coarse-to-Fine` `70.7`, `Co-op RGB-D` `69.3`, `GigaPose+GenFlow RGB-D` `56.7`).

#### Optional Zero-Training RGB-D Extension (`--use-depth`, Official BOP Test Verification Pending)

Using the **exact same pure-RGB ViT-L/16 weights** with zero RGB-D retraining ([registered BOP entry](https://bop.felk.cvut.cz/method_info/2080/)), adding test-time geometric depth refinement (`--use-depth`) boosts local full-dataset evaluation across BOP-Classic-Core (5 official `test` + 2 public `val` sets) to **`84.96 AP_Core`** (`LM-O 80.7` / `T-LESS 83.7` / `TUD-L 96.7` / `IC-BIN 68.6` / `ITODD val 87.3` / `HB val 86.1` / `YCB-V 91.7`, `13.3 s/f`), closely tracking top trained RGB-D systems (`CIPE-6D++ 86.0`, `FRTPose-WAPR.v2 85.6`, `FreeZeV2.2 83.3`) at 2–14× lower runtime.

---

## Installation

### 1. Environment & Dependencies

Metric6D requires **Python >= 3.10**, **PyTorch (CUDA)**, and **[`nvdiffrast`](https://github.com/NVlabs/nvdiffrast)** for GPU differentiable rendering:

```bash
git clone https://github.com/gaoxiang12/Metric6D.git
cd Metric6D

# 1. Install PyTorch with CUDA matching your driver (e.g. CUDA 12.x)
pip install torch torchvision

# 2. Install nvdiffrast (requires CUDA toolkit / ninja)
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git

# 3. Install Metric6D in editable mode
pip install -e .
```

### 2. Model Weights & Frozen Frontend

Place the inference checkpoint and frozen upstream foundation models as follows (see [weights/README.md](weights/README.md) for details):

```text
Metric6D/
├── weights/
│   ├── Metric6D.pt                      # Metric6D ViT-L/16 inference checkpoint (1.43 GB, FP32)
│   └── Metric6D.pt.sha256               # Official SHA-256 checksum
├── pretrained/
│   ├── dinov3-vitl16-pretrain-lvd1689m/ # Frozen DINOv3 ViT-L/16 (frontend retrieval)
│   └── sam3/                            # Frozen SAM 3 (zero-shot mask proposals)
└── datasets/                            # BOP datasets (lmo, tless, ipd, xyzibd, itoddmv, ...)
```

- **Metric6D Checkpoint (`Metric6D.pt`, `1.43 GB`):** Download directly from [GitHub Releases (`v1.0.0`)](https://github.com/gaoxiang12/Metric6D/releases/tag/v1.0.0) and verify integrity:
  ```bash
  curl -L -o weights/Metric6D.pt https://github.com/gaoxiang12/Metric6D/releases/download/v1.0.0/Metric6D.pt
  (cd weights && sha256sum -c Metric6D.pt.sha256)
  ```
  *(Expected SHA-256: `bdd4dfc0e968d16676d66bfc804eb6ed352da91478cd54550cecc7f9d60380a5`.)*
- **Custom Paths via Environment Variables:** Override defaults anytime with `METRIC6D_WEIGHTS`, `METRIC6D_PRETRAINED_DIR`, `METRIC6D_SAM3_DIR`, and `METRIC6D_DATASETS_DIR`.

---

## Reproducing Official BOP Challenge Results

All official BOP Challenge results in the tables above are reproduced directly from the same `weights/Metric6D.pt` checkpoint using the version-controlled YAML presets in [configs/](configs/):

### 1. BOP-Classic-Core — `#1 Pure RGB` (`72.2 AP_Core`, Strict Single-View)

```bash
# Single dataset (e.g. LM-O test)
python tools/eval_bop.py \
  --preset configs/bop_classic_rgb.yaml \
  --dataset lmo --split test \
  --weights weights/Metric6D.pt \
  --sha256 weights/Metric6D.pt.sha256 \
  --run-name Metric6D_lmo-test

# Full 7-dataset benchmark + official BOP compliance audit
METRIC6D_DATASETS_DIR=/path/to/bop_datasets bash scripts/eval_bop_classic_rgb.sh
```

### 2. BOP-Industrial — `#2 Overall` (`88.6 AP`) & `#1 Overall on XYZ-IBD` (`91.0 AP`)

```bash
# Single dataset (e.g. XYZ-IBD test, Multi-View RGB)
python tools/eval_bop.py \
  --preset configs/bop_industrial_rgb.yaml \
  --dataset xyzibd --split test \
  --weights weights/Metric6D.pt \
  --run-name Metric6D_xyzibd-test

# Full 3-dataset industrial benchmark + compliance audit
METRIC6D_DATASETS_DIR=/path/to/bop_datasets bash scripts/eval_bop_industrial_rgb.sh
```

### 3. BOP-Classic-Core — Zero-Training RGB-D (`--use-depth`, Same Pure-RGB Weights)

```bash
# 100% dataset-agnostic unified preset across all 7 datasets
python tools/eval_bop.py \
  --preset configs/bop_classic_rgbd.yaml \
  --dataset ycbv --split test \
  --weights weights/Metric6D.pt \
  --run-name Metric6D-RGBD_ycbv-test

# Full 7-dataset RGB-D benchmark
METRIC6D_DATASETS_DIR=/path/to/bop_datasets bash scripts/eval_bop_classic_rgbd.sh
```

> **Multi-GPU Sharding & Validation:** Pass `--num-shards N --shard-index i --skip-metrics` across `N` GPUs, merge shards with `python tools/merge_bop_shards.py`, and verify official BOP24/25 submission format via `python tools/validate_bop_submission.py <csv_or_zip>`.

---

## Quick Start: Real-Time Monocular Tracking & 3D Orbit Demo

Run zero-shot 6DoF tracking or a depth-free 360° 3D orbit reveal on your own smartphone RGB video/photo + unseen 3D CAD mesh (`.glb` / `.obj` / `.ply` / `.stl`; pass `--mesh-scale 1000 --center-mesh` for meter-unit meshes):

```bash
# 1. Real-time monocular handheld RGB 6DoF tracking + 1080p 3D Digital Twin
#    (`--realtime` enables batched cross-object 1-iter tracking + LM-first PnP: ~45-48 FPS single-object, ~23-26 FPS for 4-6 objects on ViT-L/16)
python tools/video_demo.py track \
  --video my_object.mp4 \
  --meshes object.glb --mesh-scale 1000 --center-mesh \
  --fov-deg 41 --prompts bottle "tea bottle" object \
  --realtime --fast-motion --layout dual_twin \
  --weights weights/Metric6D.pt \
  --output result/my_object_dual_twin.mp4

# 2. Single-photo depth-free 360° 3D orbit reveal
python tools/video_demo.py orbit \
  --image desk.jpg --meshes object.glb --mesh-scale 1000 --center-mesh \
  --fov-deg 65 --orbit-mode full360 \
  --weights weights/Metric6D.pt \
  --output result/desk_orbit.mp4
```

### Python API

```python
from metric6d import Metric6DPipeline, load_metric6d

model, cfg, step = load_metric6d("weights/Metric6D.pt", device="cuda")
```

### Repository Overview

```text
Metric6D/
├── configs/                 # Exact BOP reproduction presets (Classic RGB, Industrial MV RGB, Zero-Training RGB-D)
├── scripts/                 # One-command BOP benchmark reproduction scripts
├── src/metric6d/
│   ├── backbones/           # DINOv3 vision backbone (config-init & HF/ModelScope/local loader)
│   ├── detector/            # Zero-shot SAM 3 + DINOv3 frontend, template bank & 3D NMS
│   ├── objgen/              # Epipolar multi-view triangulation, single-view 3D lifting & SO(3) templates
│   ├── refiner/             # Metric6D network, checkpoint loader, dense matching, MV-PnP, verifier & RGB-D
│   ├── renderer/            # UV-textured GPU differentiable renderer (nvdiffrast) & CPU reference
│   ├── pipeline/            # Unified single-view / multi-view Metric6DPipeline
│   ├── eval/                # BOP dataset loader (12-bit TIFF support) & MSSD/MSPD/AP/AP-mm metrics
│   └── demo/                # Real-time monocular Detect-and-Track & studio 3D digital-twin renderer
├── tools/                   # eval_bop.py, merge_bop_shards.py, score_bop_csv.py, validate_bop_submission.py, video_demo.py
├── tests/                   # Core unit tests (`pytest -q tests/`)
└── weights/                 # Metric6D.pt checkpoint documentation & official SHA-256 checksum
```

---

## Release Roadmap

- [x] Project launch & 1080p demo showcase (13 BOP datasets + handheld smartphone tracking)
- [x] Official BOP Challenge Pure-RGB hidden-test leaderboard submissions (**#1 RGB** on BOP-Classic-Core, **#2 Overall / #1 XYZ-IBD** on BOP-Industrial)
- [x] Open-source `metric6d` network architecture, BOP reproducible evaluation, zero-training RGB-D & video demo CLI
- [x] Export and publish verified `Metric6D.pt` inference weights (`1.43 GB`, bit-exact parity with BOP submissions) on [GitHub Releases (`v1.0.0`)](https://github.com/gaoxiang12/Metric6D/releases/tag/v1.0.0)
- [ ] Complete official BOP Challenge zero-training RGB-D leaderboard verification

---

## License

To ensure full compliance with upstream foundation models and rendering dependencies, Metric6D separates licenses across code, weights, and third-party components:

- **Source Code:** Released under the **[MIT License](LICENSE)** (independent data-generation scripts invoking Blender/BlenderProc rely on GPL-3.0 runtime environments).
- **Model Weights:** Fine-tuned checkpoints derived from DINOv3 are distributed under the **Meta DINOv3 License**. Training CAD corpora also incorporate academic datasets with non-commercial terms; downstream commercial users should verify asset licensing accordingly.
- **Third-Party Dependencies:** Runtime usage of **SAM 3** is subject to the **Meta SAM License**, and GPU differentiable rasterization via **`nvdiffrast`** is subject to the **NVIDIA Source Code License (Non-Commercial)**.

## Acknowledgements

Metric6D began as a clean-room reproduction of **3PT: 3D-Object Perception Transformer (CVPR 2026)** and evolved with independent frontend, multi-view geometry, refiner/scorer training, zero-training RGB-D, and monocular tracking extensions. We gratefully acknowledge [3PT](https://www.intrinsic.ai/publications/3pt-cvpr2026), [DINOv3](https://ai.meta.com/dinov3/), [SAM 3](https://ai.meta.com/sam3/), [MegaPose](https://github.com/megapose6d/megapose6d), [BOP Challenge](https://bop.felk.cvut.cz/), and [`nvdiffrast`](https://github.com/NVlabs/nvdiffrast).
