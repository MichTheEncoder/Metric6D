<div align="center">

# Metric6D

**毫米级精度零样本 6DoF 物体感知与实时追踪框架**

[English](README.md) | **简体中文**

[![BOP-Classic-Core RGB: #1 (72.2 AP)](https://img.shields.io/badge/BOP--Classic--Core%20RGB-%231%20%2872.2%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)
[![BOP-Industrial: #2 Overall (88.6 AP)](https://img.shields.io/badge/BOP--Industrial-%232%20Overall%20%2888.6%20AP%29-2ECC71.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/)
[![XYZ-IBD: #1 Overall (91.0 AP)](https://img.shields.io/badge/XYZ--IBD-%231%20Overall%20%2891.0%20AP%29-F5B041.svg)](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/xyz-ibd/None/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](#开源协议)
[![Weights License: DINOv3](https://img.shields.io/badge/Weights-DINOv3%20License-blue.svg)](#开源协议)
[![Status: Preview](https://img.shields.io/badge/Release-Code%20%26%20Weights%20Coming%20Soon-orange.svg)](#发布计划)

*基于任意未见 3D CAD 模型的零样本 6DoF 物体位姿估计与单目视频实时追踪系统，覆盖工业密集料箱与日常桌面场景——仅需纯 RGB 输入（单视图 / 多视图），并可选零训练 RGB-D 几何精修。*

</div>

---

## 最新进展 · BOP Challenge 官方测试集登榜亮点

> **BOP 官方隐藏测试集排名已正式上线（`2026-12`，[bop.felk.cvut.cz](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)）：** 在**纯光追合成 RGB 训练**（零 BOP 真实图、零 `train_pbr`、零深度传感器、零逐物体微调）下，**Metric6D** 于 *Model-based 6D Detection of Unseen Objects* 官方赛道刷新多项纯 RGB 历史纪录：
>
> - **🥇 [BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/) 纯 RGB 总榜第一（`72.2 AP_Core`）：** **[Metric6D（单视图纯 RGB）](https://bop.felk.cvut.cz/method_info/2077/)** 在全部 7 个经典数据集上**严格仅用单视图 RGB**（未使用多视图 `ITODD-MV`），仍登顶纯 RGB 总榜 **#1**，反超 CoRL 2026 `3PTv2`（`70.2`，**`+2.0`**）、CVPR 2026 `3PT-Pose`（`68.9`，**`+3.3`**），并大幅领先此前单视图纯 RGB 榜首 `Co-op`（`60.6`，**`+11.6`**）！横扫 **7/7 全集单视图纯 RGB 第一**与 **5/7 纯 RGB 总榜第一**（`LM-O 73.1`、`TUD-L 85.1`、`IC-BIN 61.2`、`HB 84.0`、`YCB-V 70.4`），纯 RGB 即可反超多款 **RGB-D** 方法（`FreeZeV2 70.7`、`Co-op RGB-D 69.3`），单帧均耗仅 `8.6 s`。
> - **🥇 [XYZ-IBD](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/xyz-ibd/None/) 全榜世界第一（`91.0 AP`）& 🥈 [BOP-Industrial](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/) 总榜第二（`88.6 AP_Industrial`）：** **[Metric6D（多视图纯 RGB）](https://bop.felk.cvut.cz/method_info/2081/)** 在高反光工业密集料箱基准 **`XYZ-IBD` 斩获全模态（含 RGB 与 RGB-D）世界 #1**（`91.0` vs. `3PTv2 90.2`、`3PT-Pose 81.6`、最强 RGB-D `SAM-FP 76.5`），工业总榜位列**全榜 #2**（`IPD 97.5`、`XYZ-IBD 91.0`、`ITODD-MV 77.2`），超越 CVPR 2026 `3PT-Pose`（`88.1`）并**力压榜单全部 RGB-D 方案**——超 RGB-D 第一 `FRTPose-WAPR.v2`（`83.4`）**`+5.2 AP` 且提速 5.0×**，超 `FreeZeV2.2` **`+26.9 AP`**，超 `FoundationPose` **`+39.1 AP`**！
> - **🚀 开源预告：** 重构后的 `metric6d` 代码库、推理与视频实时追踪 CLI 以及预训练 ViT-L/16 权重将于近期正式开源，欢迎先查看下方官方榜单详情与 1080p 实测演示视频！

---

## 演示视频（Demo Showcase）

以下全部演示均基于**未见 3D CAD 模型**与**纯 RGB 输入（无深度传感器、无逐物体微调）**实测生成。点击动图预览或下方链接即可观看 / 下载完整 1080p MP4 视频。

### 1. 全 13 个 BOP 基准数据集 · 无深度 360° 空间环绕揭秘

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/metric6d_all13_datasets_orbit_demo.mp4">
    <img src="assets/demos/metric6d_all13_datasets_orbit_preview.webp" alt="Metric6D 全 13 个 BOP 基准 360° 空间环绕演示" width="100%" />
  </a>
</p>

- **全集覆盖：** 单套纯 RGB 零样本流水线覆盖全部 **13 个 BOP 基准数据集**——**BOP-Industrial**（`XYZ-IBD`、`IPD`、`ITODD-MV`）、**BOP-Classic-Core**（`ITODD`、`T-LESS`、`HB`、`IC-BIN`、`LM-O`、`YCB-V`、`TUD-L`）以及 **BOP-H3**（`HOPE`、`HANDAL`、`HOT3D`）。
- **亮点表现：** 37/37 密集互锁金属星形齿轮全量检出（中位 MSSD `1.04 mm`）、9/9 亚毫米工业支架（`0.70 mm`）、高反光金属三通阀（`0.85 mm`）、无纹理机械零件，以及杂乱日常桌面与第一视角场景。
- **完整 1080p 视频（2 分 07 秒）：** [观看 / 下载 `metric6d_all13_datasets_orbit_demo.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/metric6d_all13_datasets_orbit_demo.mp4)（[在仓库中查看](assets/demos/metric6d_all13_datasets_orbit_demo.mp4)）

---

### 2. 6 瓶同款半透明饮料 · 水平瓶盖搭桥与双层 3D 堆叠追踪（手机纯 RGB）

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/six_bottles_ar_overlay.mp4">
    <img src="assets/demos/six_bottles_ar_overlay_preview.webp" alt="Metric6D 6 瓶同款半透明饮料双层 3D 堆叠追踪演示" width="100%" />
  </a>
</p>

- **测试条件：** 45 秒连续手机单目 RGB 实拍，**6 瓶完全相同的半透明东方树叶**（`B1`–`B6`）经手持实时搬移、横置与叠放，完整覆盖 5 个连续阶段。
- **亮点表现：** 6 实例零样本同时锁定 → 空中 90° 翻转与双瓶水平瓶盖对顶搭桥 → 强手部及瓶身互遮挡重连恢复 → 竖直瓶盖对顶搭建 `3×2` 双层 3D 瓶塔 → 多角度环绕移动保持全实例稳定贴合。
- **完整 1080p 视频（45 秒）：** [观看 / 下载 `six_bottles_ar_overlay.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/six_bottles_ar_overlay.mp4)（[在仓库中查看](assets/demos/six_bottles_ar_overlay.mp4)）

---

### 3. 商超冷柜 9 瓶同款饮品 · 对称锁偏航多实例追踪与 3D 环绕重建（手机纯 RGB）

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/jasmine_honey_tea_9obj_6dof_yawlock_demo.mp4">
    <img src="assets/demos/jasmine_honey_tea_9obj_6dof_yawlock_preview.webp" alt="Metric6D 冷柜 9 瓶同款饮品多实例追踪与 3D 环绕重建" width="100%" />
  </a>
</p>

- **测试条件：** 手机手持单目 RGB 拍摄冷柜内紧密排布的 **9 瓶同款圆柱半透明茉莉蜜茶**（含反光玻璃/金属柜体与强互遮挡）。
- **亮点表现：** 首帧 `9/9` 同款实例零样本初始化，在货架静止状态下启用 Swing-Twist 对称偏航锁定、手持拿起时动态解锁自旋，并于片尾通过无深度 3D 虚拟相机环绕真实还原 3D 空间布局（8 瓶直立 + 1 瓶横放）。
- **完整 1080p 视频（30 秒）：** [观看 / 下载 `jasmine_honey_tea_9obj_6dof_yawlock_demo.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/jasmine_honey_tea_9obj_6dof_yawlock_demo.mp4)（[在仓库中查看](assets/demos/jasmine_honey_tea_9obj_6dof_yawlock_demo.mp4)）

---

### 4. 手机单目高速手持翻转 6DoF 追踪与实时 3D 数字孪生

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/oriental_leaf_fast_spin_6dof_demo.mp4">
    <img src="assets/demos/oriental_leaf_fast_spin_6dof_preview.webp" alt="Metric6D 手机单目高速手持翻转 6DoF 追踪与实时 3D 数字孪生" width="100%" />
  </a>
</p>

- **测试条件：** 未标定普通手机 30fps 单目 RGB 视频（无深度相机）+ 单个未见饮料瓶带纹理 3D 网格。
- **亮点表现：** 首帧零样本检测初始化，后续帧纯位姿连续追踪；在高速端到端翻滚、轴向疾转（峰值角速度 `796 °/s`）、剧烈运动模糊与手部遮挡下实现 **`375 / 375` 全程锁死、0 对称跳变**，右侧实时同步呈现 3D 数字孪生。
- **完整 1080p 视频（13 秒）：** [观看 / 下载 `oriental_leaf_fast_spin_6dof_demo.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/oriental_leaf_fast_spin_6dof_demo.mp4)（[在仓库中查看](assets/demos/oriental_leaf_fast_spin_6dof_demo.mp4)）

---

### 5. 手机单目多物体桌面 6DoF 追踪与手部遮挡处理

<p align="center">
  <a href="https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/desk_tea_and_bell_demo.mp4">
    <img src="assets/demos/desk_tea_and_bell_preview.webp" alt="Metric6D 多物体桌面 6DoF 追踪演示" width="100%" />
  </a>
</p>

- **测试条件：** 手持手机在杂乱办公桌面移动拍摄，包含**多个同款实例**（3 瓶东方树叶）与不同物体（桌面按铃）。
- **亮点表现：** 单目纯 RGB 同时完成多实例零样本初始化、连续 6DoF 追踪、手部遮挡自动隐退恢复以及实时 3D 数字孪生画中画与结尾 360° 场景重建展示。
- **完整 1080p 视频（21 秒）：** [观看 / 下载 `desk_tea_and_bell_demo.mp4`](https://github.com/gaoxiang12/Metric6D/raw/main/assets/demos/desk_tea_and_bell_demo.mp4)（[在仓库中查看](assets/demos/desk_tea_and_bell_demo.mp4)）

---

## 核心特性

- **毫米级纯 RGB 零样本感知：** 结合零样本 `SAM 3 + DINOv3` 前端、紧致极线多视图 3D 三角化与定向 3D NMS、真 UV 纹理可微渲染，以及带校准打分头的迭代密集对应 ViT-L/16 精修网络。
- **单视图 / 多视图 / 视频追踪一体化：** 同一套模型无缝支持工业多相机料箱分拣、日常单视图 6D 检测与带高速运动学前瞻的单目视频 Detect-and-Track。
- **零训练 RGB-D 扩展（`--use-depth`）：** 提供可选的纯 PyTorch GPU 几何精修模块（遮挡门控射线保持深度对齐、RGB 视线线性锚定 Point-to-Plane ICP 与遮挡感知深度重打分），无需任何 RGB-D 重新训练。
- **百万级光追合成训练管线：** 基于 27,874 个多源 3D CAD 资产构建约 98 万帧多视角物理光追场景，覆盖工业暗光反光料箱、同款紧密堆叠与日常杂乱桌面。

---

## BOP Challenge 官方测试集榜单成绩

> 以下榜单成绩均同步自 **[bop.felk.cvut.cz](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)** 官方隐藏测试集评测（赛道：**Model-based 6D Detection of Unseen Objects**，主指标 `AP = (AP_MSSD + AP_MSPD) / 2`，以百分制列示；全程零 BOP 真实/PBR 训练图、零测试物体 CAD 重叠、零逐物体微调）。

### 1. BOP-Industrial · 官方隐藏测试集（`全榜 #2` · `XYZ-IBD 世界 #1`）

实时官方榜单：**[BOP-Industrial](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-industrial/None/)** | 官方提交页：**[Metric6D (RGB, Multi-View)](https://bop.felk.cvut.cz/method_info/2081/)**

| 排名 | 方法 | 模态 | 视角 | **`AP_Industrial`** | `IPD` | `XYZ-IBD` | `ITODD-MV` | 单帧耗时 |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#1` | `3PTv2` *(CoRL 2026)* | RGB | 多视图 | `91.6` | `98.5` | `90.2` | `86.0` | `19.8 s` |
| **`#2`** | **[Metric6D (RGB, Multi-View)](https://bop.felk.cvut.cz/method_info/2081/)（Ours）** | **RGB** | **多视图** | **`88.6`** | **`97.5`** | **`91.0` (#1)** | `77.2` | `32.6 s` |
| `#3` | `3PT-Pose` *(CVPR 2026)* | RGB | 多视图 | `88.1` | `98.4` | `81.6` | `84.4` | `30.5 s` |
| `#4` | `3PT-Pose-Industrial (IPT)` | RGB | 多视图 | `85.0` | `92.3` | `79.2` | `83.3` | `515.8 s` |
| `#5` | `FRTPose-WAPR.v2 (Multi View)` *（RGB-D #1）* | RGB-D | 多视图 | `83.4` | `92.6` | `74.4` | `83.1` | `161.5 s` |
| `#7` | `AlignPose` | RGB | 多视图 | `74.4` | `79.8` | `66.5` | `76.8` | — |
| `#10` | `FreeZeV2.2` | RGB-D | 单视图 | `61.7` | `43.9` | `63.6` | `77.5` | `16.8 s` |
| `#13` | `SAM-6D (SAM)` | RGB-D | 单视图 | `52.9` | `41.5` | `57.8` | `59.5` | `2.9 s` |
| `#15` | `FoundationPose (CNOS-SAM)` | RGB-D | 单视图 | `49.5` | `40.8` | `56.4` | `51.2` | `21.8 s` |

- **`XYZ-IBD` 全模态世界 #1（`91.0 AP`，`MSSD 91.3` / `MSPD 90.8`）：** 超越官方榜单全部 RGB 与 RGB-D 方法（领先 `3PTv2` `+0.8`、领先 `3PT-Pose` `+9.4`、领先最强 RGB-D `SAM-FP 76.5` `+14.5`、领先 `FRTPose-WAPR.v2` `+16.6`）。
- **无深度纯 RGB 全面反超所有 RGB-D 方法：** 相比工业榜 RGB-D 第一名 `FRTPose-WAPR.v2 (Multi View)` 精度高 **`+5.2 AP`** 且速度快 **5.0×**（`32.6 s` vs. `161.5 s`），分别领先 `FreeZeV2.2` **`+26.9 AP`** 与 `FoundationPose` **`+39.1 AP`**。
- **毫米级高精度参考（`AP-mm`，2–20 mm）：** 同套权重在本地 BOP-Industrial 全量 `val` 集（892 帧 / 20,621 GT）达到 **`83.96 AP-mm`**（`IPD 91.87` / `XYZ-IBD 80.49` / `ITODD-MV 79.52`）及 `90.69 AP_Industrial`。

---

### 2. BOP-Classic-Core · 官方隐藏测试集（`纯 RGB 总榜 #1` · `7/7 全集单视图纯 RGB #1`）

实时官方榜单：**[BOP-Classic-Core](https://bop.felk.cvut.cz/leaderboards/pose-detection-unseen-bop24/bop-classic-core/None/)** | 官方提交页：**[Metric6D (RGB, Single-View)](https://bop.felk.cvut.cz/method_info/2077/)**

| RGB 排名 | 方法 | 模态 | 视角 | **`AP_Core`** | `LM-O` | `T-LESS` | `TUD-L` | `IC-BIN` | `ITODD` | `HB` | `YCB-V` | 单帧耗时 |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`#1`** | **[Metric6D (RGB, Single-View)](https://bop.felk.cvut.cz/method_info/2077/)（Ours）** | **RGB** | **单视图** | **`72.2`** | **`73.1` (#1)** | `73.9` *(单视 #1)* | **`85.1` (#1)** | **`61.2` (#1)** | `57.5` *(单视 #1)* | **`84.0` (#1)** | **`70.4` (#1)** | **`8.6 s`** |
| `#2` | `3PTv2` *(CoRL 2026)* | RGB | 多视图<sup>†</sup> | `70.2` | `66.4` | `68.4` | `78.0` | `49.3` | `86.0`<sup>†</sup> | `77.2` | `66.1` | — |
| `#3` | `3PT-Pose` *(CVPR 2026)* | RGB | 多视图<sup>†</sup> | `68.9` | `64.2` | **`77.5`** | `71.8` | `37.1` | `84.4`<sup>†</sup> | `79.6` | `67.5` | `9.0 s` |
| `#4` | `Co-op (F3DT2D, 5 Hypo)` | RGB | 单视图 | `60.6` | `63.7` | `61.6` | `65.8` | `46.7` | `50.4` | `73.2` | `62.6` | `8.7 s` |
| `#5` | `Co-op (CNOS, 1 Hypo)` | RGB | 单视图 | `57.7` | `61.5` | `58.8` | `64.1` | `40.9` | `46.5` | `72.7` | `59.2` | `6.4 s` |
| `#6` | `GigaPose+GenFlow (5 Hypo)` | RGB | 单视图 | `57.5` | `59.7` | `56.5` | `68.8` | `43.9` | `42.5` | `70.7` | `60.7` | `15.5 s` |
| `#9` | `GigaPose + GenFlow` | RGB | 单视图 | `50.4` | `55.4` | `43.6` | `60.8` | `35.3` | `36.7` | `66.8` | `54.6` | `4.7 s` |
| *对照* | *`FreeZeV2 (SAM6D, Coarse-to-Fine)`* | *RGB-D* | *单视图* | *`70.7`* | *`74.3`* | *`60.1`* | *`90.2`* | *`53.1`* | *`57.3`* | *`74.1`* | *`85.8`* | *`12.9 s`* |
| *对照* | *`Co-op (F3DT2D, Coarse, RGBD)`* | *RGB-D* | *单视图* | *`69.3`* | *`69.8`* | *`62.0`* | *`84.1`* | *`56.4`* | *`57.6`* | *`74.6`* | *`80.8`* | *`0.9 s`* |

- **严格单视图纯 RGB 登顶总榜第一：** <sup>†</sup>`3PTv2`（`70.2`）与 `3PT-Pose`（`68.9`）在 `ITODD` 列提交的是多视图 `ITODD-MV` 成绩（`86.0` / `84.4`）；**Metric6D 全程 7 个数据集严格仅用单视图纯 RGB**，依然夺得**纯 RGB 总榜 #1（`72.2`）**——在其余 6 个单视图数据集上均值领先 `3PTv2` 高达 **`+7.05 AP`**（`74.62` vs. `67.57`），并较原严格单视图纯 RGB 榜首 `Co-op` 大幅提升 **`+11.6 AP`**！
- **7/7 单视图纯 RGB 全满贯 & 5/7 纯 RGB 总榜第一：** 在全部 7 个经典数据集上包揽单视图纯 RGB #1，并在 `LM-O`（较 `3PTv2` `+6.7`）、`TUD-L`（`+7.1`）、`IC-BIN`（较 `3PTv2` `+11.9` / 较 `3PT-Pose` `+24.1`）、`HB`（较 `3PT-Pose` `+4.4`）与 `YCB-V`（较 `3PT-Pose` `+2.9`）5 项刷新纯 RGB 榜单历史新高。
- **纯 RGB 越级超越多款 RGB-D 基线：** 仅凭单帧 RGB（`72.2`，`8.6 s/f`）即超越官方榜单上多款使用深度图的 RGB-D 方法（如 `FreeZeV2 Coarse-to-Fine 70.7`、`Co-op RGB-D 69.3`、`GigaPose+GenFlow RGB-D 56.7`）。

#### 可选零训练 RGB-D 扩展（`--use-depth`，官方 RGB-D 榜单核验中）

**复用同一份纯 RGB ViT-L/16 权重、零 RGB-D 重训**（已登记 [BOP 方法页](https://bop.felk.cvut.cz/method_info/2080/)），仅在推理端开启 `--use-depth` 几何精修，即可将 BOP-Classic-Core 本地全量 7 集评测（5 官方 `test` + 2 公开 `val`）跃升至 **`84.96 AP_Core`**（`LM-O 80.7` / `T-LESS 83.7` / `TUD-L 96.7` / `IC-BIN 68.6` / `ITODD val 87.3` / `HB val 86.1` / `YCB-V 91.7`，`13.3 s/f`），在速度领先 2–14× 的同时逼近官方有训练 RGB-D 榜首阵营（`CIPE-6D++ 86.0`、`FRTPose-WAPR.v2 85.6`、`FreeZeV2.2 83.3`）。

---

## 发布计划

- [x] 项目主页上线与 1080p 实测演示视频发布（13 个 BOP 数据集 + 手机单目追踪）
- [x] 完成 BOP Challenge 纯 RGB 官方隐藏测试集登榜（BOP-Classic-Core **纯 RGB #1**、BOP-Industrial **全榜 #2 / XYZ-IBD 世界 #1**）
- [ ] 完成 BOP Challenge 零训练 RGB-D 官方隐藏测试集榜单核验
- [ ] 开源重构后的 `metric6d` 推理、评测与视频 Demo 工具链代码
- [ ] 发布预训练 `Metric6D` ViT-L/16 权重及光追合成数据生成管线

---

## 开源协议

为严格遵循上游基础模型与渲染库的许可条款，Metric6D 对源码、模型权重与第三方依赖采用分离式许可说明：

- **源代码：** 采用 **[MIT License](LICENSE)** 开源（独立运行的 Blender / BlenderProc 数据合成脚本依赖 GPL-3.0 运行环境）。
- **模型权重：** 基于 DINOv3 微调衍生的权重将沿用 **Meta DINOv3 License** 分发。训练所使用的 CAD 资产库包含部分非商用学术数据集，下游商业使用者需自行评估相关数据许可。
- **第三方依赖：** 运行时调用 **SAM 3** 需遵守 **Meta SAM License**，GPU 可微光栅化渲染库 **`nvdiffrast`** 遵循 **NVIDIA Source Code License（非商用）**。

## 致谢

Metric6D 起步于对 **3PT: 3D-Object Perception Transformer (CVPR 2026)** 的独立复现，并在零样本前端、多视图几何、精修与打分网络训练、零训练 RGB-D 及单目视频追踪等方向进行了系统扩展。诚挚感谢 [3PT](https://www.intrinsic.ai/publications/3pt-cvpr2026)、[DINOv3](https://ai.meta.com/dinov3/)、[SAM 3](https://ai.meta.com/sam3/)、[MegaPose](https://github.com/megapose6d/megapose6d)、[BOP Challenge](https://bop.felk.cvut.cz/) 与 [`nvdiffrast`](https://github.com/NVlabs/nvdiffrast) 等优秀工作。
