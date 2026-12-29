# Metric6D 实时摄像头 6DoF 追踪与 3D 资产管理操作指南

[English](LIVE_DEMO.md) | **简体中文**

Metric6D Live Demo 提供开箱即用的 Web 工作台，集成了 **3D 物体资产管理** 与 **单目纯 RGB 实时 6DoF 物体追踪**（WebGL 影棚级发光轮廓 AR 叠加 + 实时 360° 3D 数字孪生），无需额外前端构建。

---

## 一、软硬件准备

- **摄像头要求**：任意普通 **纯 RGB 摄像头** 即可（**无需深度 / RGB-D 传感器**）——笔记本自带摄像头、普通 USB 摄像头、手机采集画面或 Intel RealSense RGB 流均可。
- **GPU 与显存档位（`--vram-profile`）**：
  - `auto` *（默认推荐）*：`>= 10 GB` 显存自动启用 `full`，`6–8 GB` 显存自动启用 `low`（BF16 低显存模式）。
  - `full`（`>= 10 GB`，如 RTX 3060 12GB / 4070 / 云端卡）：Metric6D + DINOv3 + SAM 3 全常驻 GPU，自动锁姿无切换延迟，追踪可达 ~30–50 FPS。
  - `low`（`6–8 GB` 笔记本显卡，如 RTX 3060/4060 Laptop）：全模型自动以 **BF16** 加载；8 GB 显卡常驻仅占约 **3.1 GB** 显存且不触发频繁 PCIe 换页，6 GB 显卡在追踪期自动将闲置前端卸载回内存。
  - `ultra_low`（`4–6 GB` 极限轻量）：仅加载 **Metric6D 主模型**（显存 **`< 1.5 GB`**，完全不需要 SAM 3），配合 **引导框 Guide** 模式秒锁追踪。

---

## 二、安装与模型放置

1. **安装 Live Demo 可选依赖**：
   ```bash
   pip install -e ".[live]"
   ```
   *（会在核心依赖基础上安装 `fastapi`、`uvicorn`、`python-multipart`、`websockets`、`httpx`。）*

2. **准备权重文件**（详见 [weights/README.md](../weights/README.md)）：
   - `weights/Metric6D.pt` *（必需，从 [GitHub Releases](https://github.com/gaoxiang12/Metric6D/releases/tag/v1.0.0) 下载）*
   - `pretrained/dinov3-vitl16-pretrain-lvd1689m/` *（`自动 Auto` / `点击 Click` 锁姿与 600 视角模板检索需要）*
   - `pretrained/sam3/` *（`自动 Auto` / `点击 Click` 模式需要；若使用 `--vram-profile ultra_low` + 引导框模式则**无需**下载 SAM 3）*

3. **仓库自带 8 件精选实拍 3D 资产**：
   克隆仓库后，`assets/curated/` 下已内置 8 件毫米级标准 3D 网格与缩略图（东方树叶 500ml、茉莉蜜茶 500ml、可口可乐 330ml 细罐、桌面金属按铃、无线鼠标、直身保温杯、银色金属笔、绿色饮料瓶），启动即可直接浏览和追踪。

---

## 三、启动服务（两种方式）

### 方式 1：本地 GPU 电脑 / 笔记本直接运行

```bash
python tools/live_demo.py serve \
  --host 127.0.0.1 --port 8000 \
  --weights weights/Metric6D.pt \
  --vram-profile auto
```
也可使用安装后的全局命令：
```bash
metric6d-live serve --host 127.0.0.1 --port 8000 --vram-profile auto
```
启动后在 Chrome / Edge 打开 **`http://localhost:8000`**。

> **可选 Triton 加速**：追加 `--compile` 可启用 `torch.compile` 编译单物体追踪步（首次锁姿预热几秒后，后续单帧延迟进一步降低）。

### 方式 2：云端 GPU 服务器 + 本地笔记本摄像头（SSH 端口转发）

1. 在云端 GPU 服务器启动服务：
   ```bash
   CUDA_VISIBLE_DEVICES=0 python tools/live_demo.py serve \
     --host 127.0.0.1 --port 8000 \
     --weights weights/Metric6D.pt
   ```
2. 在本地笔记本终端建立 SSH 端口转发：
   ```bash
   ssh -N -L 8000:127.0.0.1:8000 <用户名>@<服务器地址>
   ```
3. 在笔记本浏览器打开 **`http://localhost:8000`**。由于 `localhost` 属于浏览器安全上下文，无需配置 HTTPS 证书即可直接调用本机摄像头。

---

## 四、Web 界面操作流程

### 第 1 步：在「3D 资产库」选择或导入目标物体

1. 通过顶部搜索框或分类/尺寸筛选找到目标物体（支持中英文混合关键词，如 `瓶子`、`500ml`、`鼠标`）。
2. 点击任意物体卡片，右侧实时 360° 交互查看 3D 网格、**毫米级包围盒尺寸（W×H×D mm）**与外观备注。
3. **导入你自己的 3D 物体**（点击右上角 **`+ 导入新 3D 资产`**）：
   - 支持 `.glb / .gltf / .obj / .ply / .stl / .usdz`（`.usdz` 需本机已安装 Blender）；
   - **最关键一步——校准真实物理尺寸（mm）**：单目 6DoF 深度估计严格依赖真实 3D 尺寸。请用尺子量出实物最长边或高度（例如饮料瓶高 `204 mm`），在“尺度换算方式”里选 **按实物最长边精确指定 (mm)** 并填入精确毫米数；
   - 填写 1–2 个简洁英文 SAM 3 提示词（如 `bottle, tea bottle` 或 `mug, cup`）供自动锁姿使用；
   - 如需基于同款模型改容量/尺寸（例如 500ml → 900ml），可直接点 **复制并改尺寸** 一键等比缩放。
4. 点击卡片或详情页里的绿色按钮 **`🎯 开始实时追踪`**，自动切入追踪工作台并加载该物体的 3D 模板库。

### 第 2 步：连接摄像头或导入本地视频测试

1. **物理摄像头**：在左侧「摄像头设备」下拉框中选择设备，点击 **开启摄像头**。
   - *Intel RealSense 提示*：RealSense 会暴露多个视频流节点（深度/红外/RGB），界面会自动标注并默认优先选中 **`RGB推荐`** 节点；追踪过程中切换下拉框可直接热切摄像头。
   - 采集分辨率建议保持 **`640×480`**（延迟最低、帧率最高）。
2. **手头暂时没有摄像头？** 点击左侧 **导入本地 MP4 模拟测试流**，任选一段手机实拍物体视频，即可走完全相同的实时 WebSocket 管线体验效果。
3. **调整水平视场角（FOV）**：拖动 **相机水平视场角 FOV** 滑块使其接近镜头参数（常见笔记本/USB 摄像头约 `60°–65°`，手机横屏约 `65°`，手机竖屏约 `41°`）。

### 第 3 步：三种 6DoF 锁姿模式

| 模式 | 操作方式 | 适用场景 |
| :--- | :--- | :--- |
| **自动 Auto** *（默认推荐）* | 把物体拿到镜头前，系统自动调用 SAM 3 + DINOv3 锁姿，锁上后切入纯 Metric6D 高速追踪；若目标短暂遮挡或移出画面，会先执行 **~70–200 ms 原位快速找回**，超时后再自动全图重搜。 | 日常免操作演示、单物体快速体验 |
| **点击 Click** | 直接用鼠标左键点击画面中的目标物体，`Sam3TrackerModel` 单点精确分割并在 ~0.3 秒内锁定 6DoF 位姿。 | 桌面杂物较多、需要人工指定唯一目标 |
| **引导框 Guide** | 画面中央显示青色 3D 轮廓引导框（可用水平/俯仰滑块调角度），把实物对准线框后按 **空格键（Space）** 或点 **立即吸锁引导框** 秒锁。 | **零 SAM 3 / 4–6 GB 极低显存（`< 1.5 GB`）** |

### 第 4 步：画面叠加、数字孪生与遥测开关

- **中央主画面（离线 Demo 同款渲染）**：浏览器端 WebGL 直接计算屏幕空间深度+法线轮廓，叠加 **薄荷绿霓虹发光轮廓线（`#40ff9e`）+ 16% 轻透三点布光填充 + 粗描边 XYZ 坐标三轴**（X 珊瑚红 / Y 翠绿 / Z 天青），高面数扫描模型也能稳跑 60 FPS。
- **右侧实时 3D 数字孪生**：深曜石影棚 + 同心圆转盘，随追踪结果实时同步旋转与平移（支持鼠标左键旋转视角、滚轮缩放、点 **重置视角** 回正），下方实时展示 `X/Y/Z (mm)`、`Roll/Pitch/Yaw (°)` 与置信度。
- **顶部性能遥测**：实时拆显 **`流 FPS`**（端到端位姿刷新帧率）、**`GPU ms`**（服务端单帧推理耗时）和 **`RTT ms`**（网络往返耗时）。
- **常用开关建议**：
  - `帧同步零拖影 (Synced)` *（默认开启）*：缓存与返回位姿对应的同一帧图像同帧绘制，彻底消除 AR 轮廓拖影；若追求最低画面预览延迟可取消勾选。
  - `高速防丢跟 (Fast Motion)` *（默认开启）*：手持快速旋转/翻转时扩大局部搜索窗口并开启运动预测。
  - `对称轴锁偏航 (静态防抖)` *（默认关闭）*：圆柱瓶罐**静止放在桌面/货架**时勾选可抑制绕轴微抖；手持旋转物体时建议关闭。
- **一键截图**：点击顶部 **截图** 按钮，即可下载合成后的高清 PNG（实拍画面 + 3D 轮廓 + 坐标轴）。

---

## 五、扩展大型 3D 资产库与远程按需拉取（可选）

除仓库自带的 8 件精选资产外，`tools/live_demo.py` 还支持接入外部本地库或从 **ModelScope / HuggingFace / HTTP 镜像** 按需拉取大型资产库：

```bash
# 1. 连接远程资产库（首启仅下载约 54 MB 索引与全部缩略图；
#    点击或追踪具体物体时再自动按需下载对应的单个 .glb 并缓存到本地）
python tools/live_demo.py serve \
  --remote-repo <用户名/metric6d-3d-assets> \
  --remote-provider modelscope   # 国内推荐 modelscope，海外可用 hf

# 2. 或先单独拉取索引与缩略图（追加 --with-glbs 可一次性离线拉全量 GLB）
python tools/live_demo.py download-assets \
  --remote-repo <用户名/metric6d-3d-assets> \
  --provider modelscope

# 3. 将本地规范化好的资产库打包并发布到 ModelScope / HuggingFace
python tools/live_demo.py publish-assets \
  --remote-repo <用户名/metric6d-3d-assets> \
  --provider modelscope          # 或 hf
```

若本机已有 RoboDojo / RoboTwin 等第三方物体库，也可通过环境变量 `METRIC6D_ROBODOJO_ASSETS_DIR` / `METRIC6D_ROBOTWIN_ASSETS_DIR` 指定路径后运行 `python tools/live_demo.py index` 自动纳入索引。

---

## 六、常见问题排查（FAQ）

| 现象 | 原因与解决方法 |
| :--- | :--- |
| 浏览器提示无法访问摄像头（`getUserMedia` 不可用） | 浏览器安全策略仅在 **`http://localhost`** 或 HTTPS 下开放摄像头。连远程服务器时请通过 SSH 转发到本机 `localhost:8000`，不要直接用服务器局域网 IP 打开。 |
| 插上 Intel RealSense 后画面发绿/发灰 | RealSense 会暴露深度/红外/RGB 多个节点，请在「摄像头设备」下拉框中选择标注 **`RGB推荐`** 的节点。 |
| 叠加的 3D 轮廓明显偏大/偏小，或前后深度（`Z`）漂移 | 请核对资产的物理尺寸（mm）是否与实物一致（可在资产详情页重新缩放校准），并将 **FOV** 滑块调至接近当前镜头视场角。 |
| `GPU ms` 很快（~20 ms），但 `流 FPS` 偏低 | 说明瓶颈在网络带宽或 SSH 往返 RTT，建议分辨率保持 `640×480` 或直接在带独立显卡的笔记本本地运行。 |
| 6–8 GB 笔记本显卡报显存不足（OOM） | 启动时确认传入 `--vram-profile low`（BF16 低显存模式）；若只有 4–6 GB 显存，请使用 `--vram-profile ultra_low`（引导框模式，`< 1.5 GB`，无需 SAM 3）。 |
| 自动 / 点击模式提示找不到 SAM 3 权重 | 将 SAM 3 权重放至 `pretrained/sam3/`（或设置 `METRIC6D_SAM3_DIR`），或者直接切换至无需 SAM 3 的 **引导框 Guide** 模式。 |
