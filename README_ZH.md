<div align="center">

# Metric6D

**毫米级精度零样本 6DoF 物体感知与实时追踪框架**

[English](README.md) | **简体中文**

[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](#开源协议)
[![Weights License: DINOv3](https://img.shields.io/badge/Weights-DINOv3%20License-blue.svg)](#开源协议)
[![Status: Preview](https://img.shields.io/badge/Release-Code%20%26%20Weights%20Coming%20Soon-orange.svg)](#发布计划)

*基于任意未见 3D CAD 模型的零样本 6DoF 物体位姿估计与单目视频实时追踪系统，覆盖工业密集料箱与日常桌面场景——仅需纯 RGB 输入（单视图 / 多视图），并可选零训练 RGB-D 几何精修。*

</div>

---

> **发布进度：** BOP Challenge 官方隐藏测试集评测正在收尾中。重构后的 `metric6d` 代码库、推理与视频追踪 CLI 以及预训练权重将在评测完成后正式开源，欢迎先浏览下方实测演示视频。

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

## 阶段性基准评测结果

> *说明：BOP Challenge 官方隐藏测试集评测正在进行中。以下本地评测严格遵循 BOP 官方协议（主指标 `AP = (AP_MSSD + AP_MSPD) / 2`，毫米级高精度指标 `AP-mm` 为 2–20 mm 宏平均 AP）。*

### BOP-Industrial（多视图纯 RGB · 本地全量 `val`：892 帧 / 20,621 GT）

| 方法 | 模态 | 视角 | **`AP_Industrial`** | `IPD` | `XYZ-IBD` | `ITODD-MV` | **`AP-mm`** *(IPD / XYZ / ITODD)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Metric6D (ViT-L/16)** *（本地全量 `val`）* | **RGB** | 多视图 | **`90.69`** | `97.20` | `88.87` | `85.99` | **`83.96`** *(`91.87 / 80.49 / 79.52`)* |

### BOP-Classic-Core（统一零分集调参单视图评测）

| 配置 | 模态 | `AP_Core` *（7 集均值）* | `LM-O` *(test)* | `T-LESS` *(test)* | `TUD-L` *(test)* | `IC-BIN` *(test)* | `ITODD` *(val)* | `HB` *(val)* | `YCB-V` *(test)* | 单帧耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Metric6D（纯 RGB）** | RGB | **`68.99`** *（配 MV `71.29`）* | `72.33` | `72.42` | `84.20` | `32.50` | `69.86` *（MV `85.99`）* | `83.45` | `68.15` | `6.1 s/f` |
| **Metric6D（`--use-depth` 零训练）** *（264 帧配对子集）* | RGB-D | **`85.71`** | `78.79` | `86.94` | `96.07` | `72.92` | `85.34` | `92.26` | `87.66` | `13.6 s/f` |

---

## 发布计划

- [x] 项目主页上线与 1080p 实测演示视频发布（13 个 BOP 数据集 + 手机单目追踪）
- [ ] 完成 BOP Challenge 官方隐藏测试集提交与榜单核验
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
