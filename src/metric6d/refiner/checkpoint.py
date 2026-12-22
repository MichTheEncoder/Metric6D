"""Inference checkpoint loading, clean export, and SHA-256 verification for Metric6D."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from metric6d.backbones import resolve_dinov3_path
from metric6d.refiner.model import Metric6D
from metric6d.utils import resolve_default_weights

MODEL_CONFIG_KEYS = (
    "num_blocks",
    "feat_dim",
    "decoder_width",
    "bidirectional",
    "use_rgb_stem",
    "scorer_pool",
    "scorer_dropout",
    "fusion_style",
    "decoder_style",
    "use_render_geom",
    "scorer_style",
    "drop_path",
    "layer_scale_init",
)

EXPORT_CONFIG_KEYS = ("model_name", "backbone", "crop_size", "stage", *MODEL_CONFIG_KEYS)


def compute_sha256(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hex SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected: str | Path) -> str:
    """Verify file SHA-256 against an expected hex string or ``.sha256`` checksum file."""
    expected_path = Path(expected)
    if expected_path.is_file():
        expected_hex = expected_path.read_text(encoding="utf-8").strip().split()[0].lower()
    else:
        expected_hex = str(expected).strip().lower()
    actual = compute_sha256(path)
    if actual != expected_hex:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_hex}, got {actual}")
    return actual


def _backbone_spec_for_load(cfg: dict[str, Any], state: dict[str, Any]):
    backbone_cfg = state.get("backbone_config") or cfg.get("backbone_config")
    if isinstance(backbone_cfg, dict):
        return backbone_cfg
    return cfg["backbone"]


def load_metric6d(
    path: str | Path | None = None,
    device: str | torch.device = "cuda",
    *,
    sha256: str | Path | None = None,
) -> tuple[Metric6D, dict[str, Any], int | None]:
    """Load a ``Metric6D`` inference checkpoint onto ``device`` in eval mode.

    Supports both clean open-source ``Metric6D.pt`` weights (with embedded
    ``backbone_config``, requiring no separate DINOv3 base download to construct the
    refiner) and full training checkpoints containing ``state["model"]``.
    """
    ckpt_path = resolve_default_weights() if path is None else Path(path).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Metric6D checkpoint not found at {ckpt_path}. "
            "Pass --weights /path/to/Metric6D.pt or set METRIC6D_WEIGHTS."
        )
    if sha256 is not None:
        verify_sha256(ckpt_path, sha256)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    cfg = dict(state["config"])
    backbone_spec = _backbone_spec_for_load(cfg, state)
    kwargs = {k: cfg[k] for k in MODEL_CONFIG_KEYS if k in cfg}
    model = Metric6D(backbone=backbone_spec, **kwargs)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg, state.get("step")


def export_inference_checkpoint(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    model_name: str = "Metric6D",
    dinov3_config_path: str | Path | None = None,
    write_sha256: bool = True,
) -> dict[str, Any]:
    """Strip optimizer states and training metadata into a bit-for-bit inference checkpoint."""
    src = Path(src_path).expanduser().resolve()
    dst = Path(dst_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    raw = torch.load(src, map_location="cpu", weights_only=True)
    raw_cfg = dict(raw["config"])
    clean_cfg: dict[str, Any] = {"model_name": model_name}
    for key in EXPORT_CONFIG_KEYS:
        if key in raw_cfg and key != "model_name":
            clean_cfg[key] = raw_cfg[key]

    backbone_cfg = raw.get("backbone_config")
    if backbone_cfg is None:
        if dinov3_config_path is not None:
            cfg_file = Path(dinov3_config_path)
            if cfg_file.is_dir():
                cfg_file = cfg_file / "config.json"
        else:
            bb = clean_cfg["backbone"]
            if isinstance(bb, str) and bb in ("vitb16", "vitl16", "vith16plus"):
                bb = f"dinov3-{bb}-pretrain-lvd1689m"
            cfg_file = resolve_dinov3_path(bb) / "config.json"
        backbone_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    # Clone tensors to break any shared storage references to stripped optimizer/raw states.
    model_state = {k: v.detach().cpu().clone() for k, v in raw["model"].items()}
    payload = {
        "format": "metric6d-inference-v1",
        "model_name": model_name,
        "step": raw.get("step"),
        "config": clean_cfg,
        "backbone_config": backbone_cfg,
        "model": model_state,
    }
    torch.save(payload, dst)
    digest = compute_sha256(dst)
    if write_sha256:
        sha_file = Path(f"{dst}.sha256")
        sha_file.write_text(f"{digest}  {dst.name}\n", encoding="utf-8")
    return {
        "path": str(dst),
        "size_bytes": dst.stat().st_size,
        "num_tensors": len(model_state),
        "sha256": digest,
        "config": clean_cfg,
    }
