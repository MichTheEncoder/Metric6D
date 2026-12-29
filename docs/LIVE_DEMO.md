# Metric6D Real-Time 6DoF Camera Tracking & 3D Asset Manager Guide

**English** | [简体中文](LIVE_DEMO_ZH.md)

The Metric6D Live Demo provides a zero-build Web UI combining a **3D Object Asset Manager** and a **Real-Time Monocular RGB 6DoF Object Tracker** with WebGL cinema AR overlay and a live 360° 3D Digital Twin.

---

## 1. Requirements

- **Camera:** Any standard RGB camera works (**no depth / RGB-D sensor required**): laptop webcam, USB webcam, smartphone stream, or Intel RealSense RGB stream.
- **GPU & VRAM Profiles (`--vram-profile`):**
  - `auto` *(recommended)*: automatically selects `full` on `>= 10 GB` GPUs and `low` (BF16) on `6–8 GB` GPUs.
  - `full` (`>= 10 GB` VRAM, e.g. RTX 3060 12GB / 4070 / cloud GPU): keeps Metric6D + DINOv3 + SAM 3 resident on GPU for instant lock-on and ~30–50 FPS tracking.
  - `low` (`6–8 GB` VRAM, e.g. RTX 3060/4060 Laptop): loads Metric6D, DINOv3, and the active SAM 3 model in **BF16** (~3.1 GB total on 8 GB GPUs without PCIe thrashing; auto-offloads inactive frontends on 6 GB GPUs).
  - `ultra_low` (`4–6 GB` VRAM): loads **Metric6D only** (`< 1.5 GB` VRAM, zero SAM 3 dependency) and uses **Guide-Box** lock-on mode.

---

## 2. Installation & Weights

1. **Install Metric6D with Live Demo dependencies:**
   ```bash
   pip install -e ".[live]"
   ```
   *(Installs `fastapi`, `uvicorn`, `python-multipart`, `websockets`, and `httpx` on top of core dependencies.)*

2. **Prepare model weights** (see [weights/README.md](../weights/README.md)):
   - `weights/Metric6D.pt` *(required; download from [GitHub Releases](https://github.com/gaoxiang12/Metric6D/releases/tag/v1.0.0))*
   - `pretrained/dinov3-vitl16-pretrain-lvd1689m/` *(required for `Auto` / `Click` lock-on and template bank matching)*
   - `pretrained/sam3/` *(required for `Auto` / `Click` modes; **optional** if running `--vram-profile ultra_low` with `Guide` mode)*

3. **Bundled Ready-to-Use 3D Assets:**
   This repository ships with **8 real-world millimeter-normalized 3D assets** under `assets/curated/` (500ml Oriental Leaf tea bottle, 500ml Jasmine Honey Tea bottle, 330ml Cola can, desk call bell, wireless mouse, insulated thermos, metal pen, green bottle) — ready immediately after `git clone`.

---

## 3. Launching the Live Demo

### Option A: Local GPU Machine / Laptop

```bash
python tools/live_demo.py serve \
  --host 127.0.0.1 --port 8000 \
  --weights weights/Metric6D.pt \
  --vram-profile auto
```
Or via the installed console script:
```bash
metric6d-live serve --host 127.0.0.1 --port 8000 --vram-profile auto
```
Open **`http://localhost:8000`** in Chrome / Edge.

> **Optional Triton Speedup:** Add `--compile` to compile the single-object tracking step with `torch.compile` (adds a few seconds of one-time warm-up on first lock, then speeds up per-frame tracking).

### Option B: Remote Cloud GPU + Local Laptop Webcam (SSH Port Forwarding)

1. Start the server on your GPU server:
   ```bash
   CUDA_VISIBLE_DEVICES=0 python tools/live_demo.py serve \
     --host 127.0.0.1 --port 8000 \
     --weights weights/Metric6D.pt
   ```
2. On your laptop, forward port `8000` over SSH:
   ```bash
   ssh -N -L 8000:127.0.0.1:8000 <user>@<gpu-server>
   ```
3. Open **`http://localhost:8000`** in your laptop browser. Because `localhost` is a browser secure context, your laptop's webcam works directly without HTTPS certificates.

---

## 4. Step-by-Step Operation Guide

### Step 1 — Browse, Inspect, or Import a 3D Asset (`3D 资产库`)

1. Browse or search the asset library by name, category, capacity (`500ml`, `330ml`), color, or size (`mm`).
2. Click any card to inspect the 3D mesh in the interactive 360° viewer on the right (check bounding-box dimensions in **mm**, textures, and optional symmetry axis).
3. **Import Your Own 3D Object** (`+ 导入新 3D 资产` button in the top-right):
   - Supported formats: `.glb`, `.gltf`, `.obj`, `.ply`, `.stl`, `.usdz` *(USDZ requires Blender installed)*.
   - **Important — Set True Physical Scale (mm):** Monocular 6DoF metric depth depends directly on accurate 3D object size. Measure the longest dimension of your real object with a ruler (e.g., bottle height `204 mm`), choose **按实物最长边精确指定 (mm)**, and enter the exact millimeter value.
   - Enter 1–2 concise English SAM 3 prompts (e.g. `bottle, tea bottle` or `mug, cup`) for `Auto` mode.
   - You can also clone an existing asset into a new physical size using **复制并改尺寸** (e.g. scaling a 500ml bottle to 900ml).
4. Click **`🎯 开始实时追踪`** on a card or in the inspector panel to switch straight into the Live Tracking workspace.

### Step 2 — Connect a Camera or Test Video (`实时摄像头追踪`)

1. **Physical Camera:** Select your camera from the **摄像头设备** dropdown and click **开启摄像头**.
   - *Intel RealSense note:* RealSense exposes multiple video streams (depth/IR/RGB). The UI automatically tags the recommended RGB stream (`RGB推荐`) and selects it by default; switching the dropdown switches cameras live.
   - Recommended capture resolution: **`640×480`** for lowest latency.
2. **No Camera? Test with Any Local MP4:** Click **导入本地 MP4 模拟测试流** to stream any smartphone video through the exact same real-time WebSocket pipeline.
3. **Adjust Camera Horizontal FOV:** Drag the **相机水平视场角 FOV** slider to roughly match your lens (`60°–65°` for most webcams and landscape phones; `41°` for portrait phone videos).

### Step 3 — Choose a Lock-On Mode

| Mode | How to Use | Best For |
| :--- | :--- | :--- |
| **Auto (自动)** *(Default)* | Hold or place the object in view. SAM 3 + DINOv3 automatically detects & locks onto it, then switches to pure Metric6D tracking. Brief occlusions trigger fast zero-SAM3 **local re-acquisition (~70–200 ms)** before falling back to full-frame search. | Hands-free everyday demos |
| **Click (点击)** | Left-click directly on the target object in the video feed. `Sam3TrackerModel` segments the clicked instance and locks 6DoF pose in ~0.3 s. | Cluttered tabletops or selecting one specific instance |
| **Guide (引导框)** | Align the real object with the cyan 3D wireframe centered in the frame (adjust Yaw / Pitch sliders if needed), then press **Space** or click **立即吸锁引导框**. | **Zero SAM 3 / ultra-low VRAM (`< 1.5 GB`)** |

### Step 4 — Visualization, Controls & Telemetry

- **Cinema WebGL AR Overlay (Center):** Renders screen-space depth+normal glowing neon mint contours (`#40ff9e`), subtle 16% studio-lit CAD fill with Fresnel rim lighting, and crisp dark-haloed 3D RGB coordinate axes (`X` coral, `Y` emerald, `Z` cyan) directly in WebGL at 60 FPS.
- **Live 3D Digital Twin (Right):** Interactive studio turntable synchronized in real time with the tracked 6DoF pose (drag to orbit, scroll to zoom, click **重置视角** to re-center) plus live `X/Y/Z (mm)`, `Roll/Pitch/Yaw (°)`, and confidence telemetry.
- **Status Bar Telemetry:** Displays **`流 FPS`** (end-to-end delivered pose rate), **`GPU ms`** (server per-frame tracking latency), and **`RTT ms`** (network round-trip time).
- **Recommended Toggles:**
  - `帧同步零拖影 (Synced)` *(ON by default)*: buffers the exact RGB frame matching each returned pose for zero AR-to-video sliding. Turn OFF if you prefer raw lowest-delay camera preview.
  - `高速防丢跟 (Fast Motion)` *(ON by default)*: widens tracking search window and kinematic prediction for rapid handheld rotation.
  - `对称轴锁偏航 (静态防抖)` *(OFF by default)*: enable only when tracking stationary symmetric cylinders (bottles/cans on a shelf) to suppress axial yaw jitter; keep OFF when spinning objects by hand.
- **Snapshot:** Click **截图** anytime to export a composited PNG of the live frame + AR overlay + 3D axes.

---

## 5. Optional: Large Asset Catalogs & Remote On-Demand Asset Hub

Beyond the 8 bundled curated assets, `tools/live_demo.py` supports indexing external local libraries or pulling large pre-normalized catalogs on demand from **HuggingFace Datasets**, **ModelScope Datasets**, or an HTTP mirror:

```bash
# 1. Start with a remote asset hub (downloads ~54 MB index + all thumbnails upfront;
#    individual .glb meshes are fetched lazily on demand when clicked or tracked)
python tools/live_demo.py serve \
  --remote-repo <owner/metric6d-3d-assets> \
  --remote-provider modelscope   # or hf / http

# 2. Or pre-sync index + thumbnails (add --with-glbs to pre-download all GLBs offline)
python tools/live_demo.py download-assets \
  --remote-repo <owner/metric6d-3d-assets> \
  --provider modelscope

# 3. Publish your own normalized asset library to HuggingFace or ModelScope
python tools/live_demo.py publish-assets \
  --remote-repo <owner/metric6d-3d-assets> \
  --provider hf                  # or modelscope
```

You can also point to local RoboDojo / RoboTwin asset directories via `METRIC6D_ROBODOJO_ASSETS_DIR` and `METRIC6D_ROBOTWIN_ASSETS_DIR`, then run `python tools/live_demo.py index`.

---

## 6. Troubleshooting

| Symptom | Cause & Fix |
| :--- | :--- |
| Browser refuses camera access (`getUserMedia` unavailable) | Browsers only allow camera capture on **`http://localhost`** or HTTPS. If connecting to a remote server, use SSH port forwarding (`ssh -N -L 8000:127.0.0.1:8000 ...`) and open `http://localhost:8000` instead of the server's raw IP. |
| Intel RealSense shows green/gray depth or IR image | Pick the stream labeled **`RGB推荐`** in the **摄像头设备** dropdown. |
| 3D overlay looks too big/small or drifts in depth (`Z`) | Double-check the object's physical size in **mm** (re-scale in the asset inspector if needed) and tune the **FOV** slider to match your camera. |
| Low `流 FPS` while `GPU ms` is fast (`~20 ms`) | Network bandwidth / SSH RTT bottleneck. Keep capture resolution at `640×480` or run locally on your GPU laptop. |
| Out of VRAM on a 6–8 GB laptop GPU | Pass `--vram-profile low` (BF16, ~3.1 GB on 8 GB GPUs) or `--vram-profile ultra_low` (Guide-Box mode, `< 1.5 GB`, zero SAM 3). |
| Click / Auto mode reports missing SAM 3 weights | Download SAM 3 into `pretrained/sam3/` (or set `METRIC6D_SAM3_DIR`), or switch to **Guide (引导框)** mode which needs zero SAM 3 weights. |
