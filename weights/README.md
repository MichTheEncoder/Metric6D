# Metric6D Model Weights

This directory stores the pretrained **Metric6D** inference checkpoint and checksums.

## Checkpoints

| File | Architecture | Precision | Size | Download | SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Metric6D.pt` | DINOv3 ViT-L/16 + 4-block Cross-Attn + DPT + Calibrated Scorer | FP32 | `1.43 GB` (`1,425.79 MB`) | [GitHub Release `v1.0.0`](https://github.com/gaoxiang12/Metric6D/releases/download/v1.0.0/Metric6D.pt) | `bdd4dfc0e968d16676d66bfc804eb6ed352da91478cd54550cecc7f9d60380a5` |

> `Metric6D.pt` is the **exact** inference checkpoint used for all official BOP Challenge submissions (`#1 Pure RGB` on BOP-Classic-Core, `#2 Overall / #1 XYZ-IBD` on BOP-Industrial, and zero-training `--use-depth` RGB-D) and all 1080p demos. Optimizer states and training metadata have been stripped while preserving bit-for-bit identical weights.

## Download & Verification

```bash
curl -L -o weights/Metric6D.pt https://github.com/gaoxiang12/Metric6D/releases/download/v1.0.0/Metric6D.pt
(cd weights && sha256sum -c Metric6D.pt.sha256)
```

## Required Frozen Frontend Weights

At inference time, the zero-shot frontend also uses two frozen upstream foundation models placed under `pretrained/` (or `METRIC6D_PRETRAINED_DIR`):

1. **DINOv3 ViT-L/16 (`dinov3-vitl16-pretrain-lvd1689m`)**:
   - Place at `pretrained/dinov3-vitl16-pretrain-lvd1689m/` (Hugging Face: `facebook/dinov3-vitl16-pretrain-lvd1689m`), or allow automatic download via Hugging Face / ModelScope (`METRIC6D_DINOV3_SOURCE=auto|huggingface|modelscope|local`).
2. **SAM 3 (`sam3`)**:
   - Place the Hugging Face SAM 3 checkpoint directory at `pretrained/sam3/` (or set `METRIC6D_SAM3_DIR=/path/to/sam3` / pass `--sam3-weights`).

> Note: Loading `Metric6D.pt` standalone via `metric6d.load_metric6d("weights/Metric6D.pt")` does **not** require a separate DINOv3 download because the DINOv3 architecture config and fine-tuned backbone weights are embedded inside `Metric6D.pt`.
