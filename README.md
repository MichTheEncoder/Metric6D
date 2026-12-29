<div align="center">

# Metric6D

**Millimeter-Accurate Zero-Shot 6DoF Object Perception & Real-Time Tracking**

**English** | [简体中文](README_ZH.md)

[![6D Det Classic RGB: #1 (72.2 AP)](https://img.shields.io/badge/6D%20Det%20Classic%20RGB-%231%20%2872.2%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)
[![6D Det Classic RGB-D: 84.1 AP (Zero-Train)](https://img.shields.io/badge/6D%20Det%20Classic%20RGB--D-84.1%20AP%20%28Zero--Train%29-3498DB.svg)](https://bop.felk.cvut.cz/method_info/2087/)
[![6D Det Industrial: #2 (88.6 AP)](https://img.shields.io/badge/6D%20Det%20Industrial-%232%20Overall%20%2888.6%20AP%29-2ECC71.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/)
[![XYZ-IBD: #1 Overall (91.0 AP)](https://img.shields.io/badge/XYZ--IBD-%231%20Overall%20%2891.0%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/xyz-ibd/None/)
<br/>
[![2D Det Classic: #1 (80.2 / 75.6 AP)](https://img.shields.io/badge/2D%20Det%20Classic-%231%20%2880.2%20%2F%2075.6%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop23/bop-classic-core/None/)
[![2D Det Industrial: #1 (85.4 AP)](https://img.shields.io/badge/2D%20Det%20Industrial-%231%20%2885.4%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop23/bop-industrial/None/)
[![2D Seg Classic: #1 (70.4 / 59.3 AP)](https://img.shields.io/badge/2D%20Seg%20Classic-%231%20%2870.4%20%2F%2059.3%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/segmentation-unseen-bop23/bop-classic-core/None/)
[![6D Loc Classic RGB: #1 (72.2 AR)](https://img.shields.io/badge/6D%20Loc%20Classic%20RGB-%231%20%2872.2%20AR%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/pose-localization-unseen-bop23/bop-classic-core/None/)
<br/>
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](#license)
[![Weights License: DINOv3](https://img.shields.io/badge/Weights-DINOv3%20License-blue.svg)](#license)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#installation)

*Zero-shot CAD-conditioned 6DoF pose estimation and monocular video tracking across industrial bin-picking and everyday tabletop scenes — from pure RGB (single-view / multi-view), with optional zero-training RGB-D refinement.*

</div>

---

## News & Official BOP Challenge Highlights

> **Official Hidden-Test Results Live Across 6 [BOP Challenge](https://bop.felk.cvut.cz/) Leaderboards (`2026-12`):** Trained **exclusively on synthetic RGB renders** (zero BOP real images, zero `train_pbr`, zero depth sensor, zero per-object fine-tuning), **one unified `Metric6D.pt` checkpoint** sets new SOTA records across **6D Detection, 6D Localization, 2D Detection, and 2D Segmentation** on the official hidden test sets:
>
> - **🥇 #1 Pure RGB & Top-10 Zero-Training RGB-D on [BOP-Classic-Core 6D Detection](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/):**
>   - **[Metric6D (RGB, Single-View)](https://bop.felk.cvut.cz/method_info/2077/) (`72.2 AP_Core`, `8.6 s`):** **#1 Pure RGB overall** using strictly single-view RGB on all 7/7 datasets — beating CoRL 2026 `3PTv2` (`70.2`, **`+2.0`**), CVPR 2026 `3PT-Pose` (`68.9`, **`+3.3`**), and prior single-view RGB SOTA `Co-op` (`60.6`, **`+11.6`**).
>   - **[Metric6D (RGB-D, Multi-View)](https://bop.felk.cvut.cz/method_info/2087/) (`84.1 AP_Core`, `#9 Overall`, `16.7 s`) & [Metric6D (RGB-D, Single-View)](https://bop.felk.cvut.cz/method_info/2080/) (`83.1 AP_Core`, `#12 Overall`, `17.5 s`):** Using the **exact same pure-RGB weights** with zero RGB-D retraining (`--use-depth`), surpassing trained RGB-D baselines (`FreeZeV2.2 83.3`, `WAPR.v2 Default 83.3`, `FRTPose.v1 82.4`).
> - **🥇 World #1 Overall on [XYZ-IBD](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/xyz-ibd/None/) (`91.0 AP`) & 🥈 #2 Overall on [BOP-Industrial 6D Detection](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/) (`88.6 AP_Industrial`):** **[Metric6D (RGB, Multi-View)](https://bop.felk.cvut.cz/method_info/2081/)** tops all RGB & RGB-D methods on `XYZ-IBD` (`91.0` vs. `3PTv2 90.2`, `3PT-Pose 81.6`, top RGB-D `SAM-FP 76.5`), surpasses CVPR 2026 `3PT-Pose` (`88.1`) and **every RGB-D method on BOP-Industrial** (`+5.2 AP` over #1 RGB-D `FRTPose-WAPR.v2` `83.4` at **5.0× faster speed**, `+39.1 AP` over `FoundationPose`).
> - **🥇 #1 Overall Sweep on BOP 2D Detection ([Classic-Core](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop23/bop-classic-core/None/) & [Industrial](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop23/bop-industrial/None/)) (`2026-12-23`):** Projecting amodal 2D boxes directly from the same 6D CAD poses:
>   - **BOP-Classic-Core:** **#1 Overall `80.2 AP_Core`** ([RGB-D SV](https://bop.felk.cvut.cz/method_info/2080/), **`+12.0 AP`** over prior #1 `3PTv2 68.2`) & **#2 Overall / #1 Pure RGB `75.6 AP_Core`** ([RGB SV](https://bop.felk.cvut.cz/method_info/2077/), **`+7.4 AP`** over `3PTv2`, **`+9.4 AP`** over `SD 66.2`), beating every prior method on **all 7/7 datasets**.
>   - **BOP-Industrial:** **#1 Overall `85.4 AP_Industrial`** ([MV Pure RGB](https://bop.felk.cvut.cz/method_info/2081/): `IPD 93.0`, `XYZ-IBD 90.0`, `ITODD-MV 73.4`), leading prior #1 `3PTv2` (`70.7`) by **`+14.7 AP`** and #1 RGB-D `CadGeoH2-MVMax-v5` (`60.7`) by **`+24.7 AP`** across **3/3 datasets**.
> - **🥇 #1 & #2 Overall on [BOP-Classic-Core 2D Segmentation](https://bop.felk.cvut.cz/leaderboards/segmentation-unseen-bop23/bop-classic-core/None/) (`2026-12-23`):** Rendering modal visibility masks directly from the same 6D poses achieves **#1 Overall `70.4 AP_Core`** ([RGB-D SV](https://bop.felk.cvut.cz/method_info/2080/), **`+13.5 AP`** over prior #1 `SPOT / 3PTv2 56.9`, **`+16.1 AP`** over #1 RGB-D `CLON 54.3`, sweeping **7/7 datasets**) and **#2 Overall / #1 Pure RGB `59.3 AP_Core`** ([RGB SV](https://bop.felk.cvut.cz/method_info/2077/), **`+2.4 AP`** over `SPOT / 3PTv2`).
> - **🥇 #1 Pure RGB & Top-10 Zero-Training RGB-D on [BOP-Classic-Core 6D Localization](https://bop.felk.cvut.cz/leaderboards/pose-localization-unseen-bop23/bop-classic-core/None/) (`2026-12-23`):** Directly reusing target-filtered 6D detections achieves **#1 Pure RGB `72.2 AR_Core`** ([RGB SV](https://bop.felk.cvut.cz/method_info/2077/), **`+4.0 AR`** over prior RGB #1 `Co-op 68.2` across all 7/7 datasets) and **#10 Overall `83.1 AR_Core`** ([Zero-Training RGB-D SV](https://bop.felk.cvut.cz/method_info/2080/), `16.6 s`) — outperforming `LingBot-PoseV2(MUSE)` (`83.0`) and `SRTP-FoundationPose-Unseen` (`82.9`, `125.8 s`, **7.6× slower**).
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

> All leaderboard scores below are **official hidden-test results** verified live on **[bop.felk.cvut.cz](https://bop.felk.cvut.cz/)** (`2026-12-24`) using **one single `Metric6D.pt` checkpoint** trained exclusively on synthetic RGB renders (zero BOP real/PBR training images, zero target CAD overlap, zero RGB-D retraining, zero per-object fine-tuning). All `AP` / `AR` scores are reported in `%`.

### At a Glance — 6 Official BOP Challenge Leaderboards from One Checkpoint

| BOP Task & Benchmark | Metric6D Submission | Modality | Official Score | Official Standing |
| :--- | :--- | :---: | :---: | :--- |
| **[6D Detection · BOP-Industrial](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/)** | [Metric6D (RGB, Multi-View)](https://bop.felk.cvut.cz/method_info/2081/) | RGB (MV) | **`88.6 AP`** | 🥈 **#2 Overall** · 🥇 **#1 Overall `XYZ-IBD` (`91.0`)** · #1 over all RGB-D |
| **[6D Detection · BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)** | [Metric6D (RGB, Single-View)](https://bop.felk.cvut.cz/method_info/2077/) | RGB (SV) | **`72.2 AP`** | 🥇 **#1 Pure RGB** (7/7 Single-View RGB sweep) |
| **[6D Detection · BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)** | [Metric6D (RGB-D, MV / SV)](https://bop.felk.cvut.cz/method_info/2087/) | RGB-D<sup>\*</sup> | **`84.1 / 83.1 AP`** | 🔥 **#9 / #12 Overall** (Zero RGB-D training, beats `FreeZeV2.2 83.3`) |
| **[2D Detection · BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop23/bop-classic-core/None/)** | [Metric6D (RGB-D / RGB, SV)](https://bop.felk.cvut.cz/method_info/2080/) | RGB-D<sup>\*</sup> / RGB | **`80.2 / 75.6 AP`** | 🥇🥈 **#1 & #2 Overall** (`+12.0 / +7.4` over prior #1 `3PTv2 68.2`) |
| **[2D Detection · BOP-Industrial](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop23/bop-industrial/None/)** | [Metric6D (RGB, Multi-View)](https://bop.felk.cvut.cz/method_info/2081/) | RGB (MV) | **`85.4 AP`** | 🥇 **#1 Overall** (`+14.7` over prior #1 `3PTv2 70.7`, 3/3 sweep) |
| **[2D Segmentation · BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/segmentation-unseen-bop23/bop-classic-core/None/)** | [Metric6D (RGB-D / RGB, SV)](https://bop.felk.cvut.cz/method_info/2080/) | RGB-D<sup>\*</sup> / RGB | **`70.4 / 59.3 AP`** | 🥇🥈 **#1 & #2 Overall** (`+13.5 / +2.4` over prior #1 `SPOT / 3PTv2 56.9`) |
| **[6D Localization · BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/pose-localization-unseen-bop23/bop-classic-core/None/)** | [Metric6D (RGB / RGB-D, SV)](https://bop.felk.cvut.cz/method_info/2077/) | RGB / RGB-D<sup>\*</sup> | **`72.2 / 83.1 AR`** | 🥇 **#1 Pure RGB** (`+4.0` vs. `Co-op`) · 🔥 **#10 Overall RGB-D** |

*<sup>\*</sup>Zero-Training RGB-D (`--use-depth`): reuses the exact same pure-RGB `Metric6D.pt` weights with test-time geometric depth refinement only.*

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

# 3. Install Metric6D in editable mode (add `.[live]` for the interactive Web UI & live camera tracking demo)
pip install -e ".[live]"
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

### 3. BOP-Classic-Core — Zero-Training RGB-D (`83.1` SV / `84.1` MV `AP_Core`, Same Pure-RGB Weights)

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

## Interactive Live Camera Tracking & 3D Asset Manager (Web UI)

Connect any standard RGB webcam (laptop webcam, USB camera, or Intel RealSense RGB — **no depth sensor required**) to browse/import 3D objects and track them live at up to **30+ FPS** with a cinema WebGL AR overlay and synchronized 3D Digital Twin:

```bash
# Install live demo extras once (FastAPI + Uvicorn + WebSockets)
pip install -e ".[live]"

# Launch Web UI (8 real-world millimeter-normalized 3D assets are bundled in assets/curated/)
python tools/live_demo.py serve \
  --host 127.0.0.1 --port 8000 \
  --weights weights/Metric6D.pt \
  --vram-profile auto
```

Then open **`http://localhost:8000`** in Chrome/Edge (supports **Auto**, **Click**, and zero-SAM3 **Guide-Box** lock-on modes, 6–8 GB laptop BF16 VRAM optimization, fast zero-SAM3 local re-acquisition, and remote on-demand HuggingFace/ModelScope asset libraries).

📖 **Full Step-by-Step Guide:** [Live Demo User Manual (`docs/LIVE_DEMO.md`)](docs/LIVE_DEMO.md) | [中文操作指南 (`docs/LIVE_DEMO_ZH.md`)](docs/LIVE_DEMO_ZH.md)

---

## Quick Start: Offline Monocular Video Tracking & 3D Orbit Demo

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
├── assets/
│   ├── curated/             # 8 bundled real-world millimeter-normalized 3D assets & thumbnails for Live Demo
│   └── demos/               # 1080p showcase demos & animated previews
├── configs/                 # Exact BOP reproduction presets (Classic RGB, Industrial MV RGB, Zero-Training RGB-D)
├── docs/                    # Interactive Live Demo user manuals (English & Chinese)
├── scripts/                 # One-command BOP benchmark reproduction scripts
├── src/metric6d/
│   ├── apps/                # CLI application backends (eval_bop, video_demo, live_demo)
│   ├── backbones/           # DINOv3 vision backbone (config-init & HF/ModelScope/local loader)
│   ├── detector/            # Zero-shot SAM 3 + DINOv3 frontend, template bank & 3D NMS
│   ├── objgen/              # Epipolar multi-view triangulation, single-view 3D lifting & SO(3) templates
│   ├── refiner/             # Metric6D network, checkpoint loader, dense matching, MV-PnP, verifier & RGB-D
│   ├── renderer/            # UV-textured GPU differentiable renderer (nvdiffrast) & CPU reference
│   ├── pipeline/            # Unified single-view / multi-view Metric6DPipeline
│   ├── eval/                # BOP dataset loader (12-bit TIFF support) & MSSD/MSPD/AP/AP-mm metrics
│   └── demo/                # Real-time monocular Detect-and-Track, 3D asset library & live tracking engine
├── tools/                   # eval_bop.py, live_demo.py (+ live_demo_ui/), video_demo.py, BOP utilities
├── tests/                   # Core unit tests (`pytest -q tests/`)
└── weights/                 # Metric6D.pt checkpoint documentation & official SHA-256 checksum
```

---

## Release Roadmap

- [x] Project launch & 1080p demo showcase (13 BOP datasets + handheld smartphone tracking)
- [x] Official BOP Challenge Pure-RGB hidden-test leaderboard submissions (**#1 RGB** on BOP-Classic-Core, **#2 Overall / #1 XYZ-IBD** on BOP-Industrial)
- [x] Open-source `metric6d` network architecture, BOP reproducible evaluation, zero-training RGB-D & video demo CLI
- [x] Export and publish verified `Metric6D.pt` inference weights (`1.43 GB`, bit-exact parity with BOP submissions) on [GitHub Releases (`v1.0.0`)](https://github.com/gaoxiang12/Metric6D/releases/tag/v1.0.0)
- [x] Complete official BOP Challenge zero-training RGB-D (`84.1 / 83.1 AP_Core`) and multi-track leaderboard verification (**#1 Overall** on 2D Detection Classic-Core & Industrial, **#1 Overall** on 2D Segmentation Classic-Core, **#1 Pure RGB & #10 Overall RGB-D** on 6D Localization)
- [x] Interactive Live Camera 6DoF Tracking & 3D Asset Manager Web Demo (`tools/live_demo.py`, bundled curated 3D assets, BF16 low-VRAM laptop mode, RealSense RGB UX & bilingual user manual)

---

## License

To ensure full compliance with upstream foundation models and rendering dependencies, Metric6D separates licenses across code, weights, and third-party components:

- **Source Code:** Released under the **[MIT License](LICENSE)** (independent data-generation scripts invoking Blender/BlenderProc rely on GPL-3.0 runtime environments).
- **Model Weights:** Fine-tuned checkpoints derived from DINOv3 are distributed under the **Meta DINOv3 License**. Training CAD corpora also incorporate academic datasets with non-commercial terms; downstream commercial users should verify asset licensing accordingly.
- **Third-Party Dependencies:** Runtime usage of **SAM 3** is subject to the **Meta SAM License**, and GPU differentiable rasterization via **`nvdiffrast`** is subject to the **NVIDIA Source Code License (Non-Commercial)**.

## Acknowledgements

Metric6D began as a clean-room reproduction of **3PT: 3D-Object Perception Transformer (CVPR 2026)** and evolved with independent frontend, multi-view geometry, refiner/scorer training, zero-training RGB-D, and monocular tracking extensions. We gratefully acknowledge [3PT](https://www.intrinsic.ai/publications/3pt-cvpr2026), [DINOv3](https://ai.meta.com/dinov3/), [SAM 3](https://ai.meta.com/sam3/), [MegaPose](https://github.com/megapose6d/megapose6d), [BOP Challenge](https://bop.felk.cvut.cz/), and [`nvdiffrast`](https://github.com/NVlabs/nvdiffrast).
