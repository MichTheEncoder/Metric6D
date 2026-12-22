"""Unit tests for Metric6D path resolution and DINOv3 backbone wrapper."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from metric6d.backbones import DINOv3Backbone, resolve_dinov3_path
from metric6d.utils import get_paths, resolve_default_weights


def test_get_paths_defaults_and_env_overrides(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("METRIC6D_ROOT", str(tmp_path))
    monkeypatch.delenv("METRIC6D_CHECKPOINTS_DIR", raising=False)
    monkeypatch.delenv("METRIC6D_PRETRAINED_DIR", raising=False)
    monkeypatch.delenv("METRIC6D_DATASETS_DIR", raising=False)
    monkeypatch.delenv("METRIC6D_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("METRIC6D_WEIGHTS", raising=False)

    paths = get_paths()
    assert paths["repo_root"] == tmp_path.resolve()
    assert paths["checkpoints_dir"] == (tmp_path / "weights").resolve()
    assert paths["pretrained_dir"] == (tmp_path / "pretrained").resolve()
    assert paths["datasets_dir"] == (tmp_path / "datasets").resolve()
    assert resolve_default_weights() == (tmp_path / "weights" / "Metric6D.pt").resolve()

    custom_w = tmp_path / "custom" / "Metric6D.pt"
    monkeypatch.setenv("METRIC6D_WEIGHTS", str(custom_w))
    assert resolve_default_weights() == custom_w.resolve()


def test_resolve_dinov3_local_directory_and_local_only_guard(tmp_path: Path, monkeypatch):
    model_dir = tmp_path / "dinov3-vitl16-pretrain-lvd1689m"
    model_dir.mkdir()
    assert resolve_dinov3_path(model_dir) == model_dir.resolve()
    assert resolve_dinov3_path("dinov3-vitl16-pretrain-lvd1689m", asset_root=tmp_path) == model_dir.resolve()

    monkeypatch.setenv("METRIC6D_DINOV3_SOURCE", "local")
    with pytest.raises(FileNotFoundError):
        resolve_dinov3_path("dinov3-missing", asset_root=tmp_path)


def test_dinov3_backbone_from_config_dict_extracts_multiscale_features():
    cfg_dict = DINOv3ViTConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        patch_size=16,
        num_register_tokens=4,
        image_size=64,
    ).to_dict()
    bb = DINOv3Backbone(cfg_dict).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = bb(x)
    assert out["cls_token"].shape == (2, 64)
    assert out["register_tokens"].shape == (2, 4, 64)
    assert out["patch_tokens"].shape == (2, 16, 64)
    assert out["grid_size"] == (4, 4)
    assert len(out["multi_scale_features"]) == 4
    assert all(f.shape == (2, 16, 64) for f in out["multi_scale_features"])
    assert isinstance(bb.model, DINOv3ViTModel)
