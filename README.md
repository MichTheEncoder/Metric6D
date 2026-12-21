<div align="center">

# Metric6D

**Millimeter-Accurate Zero-Shot 6DoF Object Perception & Real-Time Tracking**

**English** | [简体中文](README_ZH.md)

[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](#license)
[![Weights License: DINOv3](https://img.shields.io/badge/Weights-DINOv3%20License-blue.svg)](#license)
[![Status: Preview](https://img.shields.io/badge/Release-Code%20%26%20Weights%20Coming%20Soon-orange.svg)](#release-roadmap)

*Zero-shot CAD-conditioned 6DoF pose estimation and monocular video tracking across industrial bin-picking and everyday tabletop scenes — from pure RGB (single-view / multi-view), with optional zero-training RGB-D refinement.*

</div>

---

> **Release Status:** Official BOP Challenge benchmark evaluations are currently wrapping up. The refactored `metric6d` codebase, inference & video tracking CLI, and pretrained model weights will be released here shortly. Meanwhile, check out our live demo showcase below!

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

## Preliminary Benchmark Results

> *Note: Official hidden-test BOP Challenge evaluations are currently running. Local numbers below follow the official BOP evaluation protocol (`AP = (AP_MSSD + AP_MSPD) / 2` and millimeter macro-average `AP-mm` over 2–20 mm).*

### BOP-Industrial (Multi-View Pure RGB · Full Local `val`: 892 frames / 20,621 GT)

| Method | Modality | Views | **`AP_Industrial`** | `IPD` | `XYZ-IBD` | `ITODD-MV` | **`AP-mm`** *(IPD / XYZ / ITODD)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Metric6D (ViT-L/16)** *(local full `val`)* | **RGB** | Multi | **`90.69`** | `97.20` | `88.87` | `85.99` | **`83.96`** *(`91.87 / 80.49 / 79.52`)* |

### BOP-Classic-Core (Pure RGB · Unified Single-View, Zero Per-Dataset Tuning)

| Setting | Modality | `AP_Core` *(7 sets)* | `LM-O` *(test)* | `T-LESS` *(test)* | `TUD-L` *(test)* | `IC-BIN` *(test)* | `ITODD` *(val)* | `HB` *(val)* | `YCB-V` *(test)* | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Metric6D (Pure RGB)** | RGB | **`68.99`** *(MV `71.29`)* | `72.33` | `72.42` | `84.20` | `32.50` | `69.86` *(MV `85.99`)* | `83.45` | `68.15` | `6.1 s/f` |
| **Metric6D (`--use-depth`, Zero-Training)** *(paired 264f subset)* | RGB-D | **`85.71`** | `78.79` | `86.94` | `96.07` | `72.92` | `85.34` | `92.26` | `87.66` | `13.6 s/f` |

---

## Release Roadmap

- [x] Project launch & 1080p demo showcase (13 BOP datasets + handheld smartphone tracking)
- [ ] Complete official BOP Challenge hidden-test leaderboard submissions
- [ ] Release refactored `metric6d` inference, evaluation & video demo codebase
- [ ] Release pretrained `Metric6D` ViT-L/16 checkpoints and synthetic data generation pipeline

---

## License

To ensure full compliance with upstream foundation models and rendering dependencies, Metric6D separates licenses across code, weights, and third-party components:

- **Source Code:** Will be released under the **MIT License** (independent data-generation scripts invoking Blender/BlenderProc rely on GPL-3.0 runtime environments).
- **Model Weights:** Fine-tuned checkpoints derived from DINOv3 will be distributed under the **Meta DINOv3 License**. Training CAD corpora also incorporate academic datasets with non-commercial terms; downstream commercial users should verify asset licensing accordingly.
- **Third-Party Dependencies:** Runtime usage of **SAM 3** is subject to the **Meta SAM License**, and GPU differentiable rasterization via **`nvdiffrast`** is subject to the **NVIDIA Source Code License (Non-Commercial)**.

## Acknowledgements

Metric6D began as a clean-room reproduction of **3PT: 3D-Object Perception Transformer (CVPR 2026)** and evolved with independent frontend, multi-view geometry, refiner/scorer training, zero-training RGB-D, and monocular tracking extensions. We gratefully acknowledge [3PT](https://www.intrinsic.ai/publications/3pt-cvpr2026), [DINOv3](https://ai.meta.com/dinov3/), [SAM 3](https://ai.meta.com/sam3/), [MegaPose](https://github.com/megapose6d/megapose6d), [BOP Challenge](https://bop.felk.cvut.cz/), and [`nvdiffrast`](https://github.com/NVlabs/nvdiffrast).
