"""DINOv3 vision backbone loader and patch-only rotary feature extractor for Metric6D."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict

import requests
import torch
from torch import Tensor, nn

from metric6d.utils import get_paths


class Features(TypedDict):
    cls_token: Tensor
    register_tokens: Tensor
    prior_tokens: Tensor
    patch_tokens: Tensor
    grid_size: tuple[int, int]
    multi_scale_features: list[Tensor]


def _download_modelscope(model_id: str, target: Path) -> None:
    """Download verified DINOv3 files atomically from ModelScope."""
    url = f"https://www.modelscope.cn/api/v1/models/{model_id}/repo"
    target.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, TemporaryDirectory(dir=target.parent) as tmp:
        session.trust_env = False
        response = session.get(
            url + "/files", params={"Revision": "master", "Recursive": "true"}, timeout=30
        )
        response.raise_for_status()
        files = {f["Path"]: f for f in response.json()["Data"]["Files"]}
        names = {"config.json", "model.safetensors"}
        if not names <= files.keys():
            raise ValueError(f"Missing DINOv3 config or safetensors for {model_id}")
        for name in sorted(names | ({"preprocessor_config.json"} & files.keys())):
            meta = files[name]
            expected = meta.get("Sha256") or ""
            if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                raise ValueError(f"Missing SHA-256 for {name}")
            digest = hashlib.sha256()
            params = {"Revision": meta.get("Revision") or "master", "FilePath": name}
            with session.get(url, params=params, stream=True, timeout=(15, 120)) as stream:
                stream.raise_for_status()
                dest = Path(tmp) / name
                with dest.open("wb") as out:
                    for chunk in stream.iter_content(1024 * 1024):
                        digest.update(chunk)
                        out.write(chunk)
                dest.chmod(0o644)
            if digest.hexdigest() != expected.lower():
                raise ValueError(f"SHA-256 mismatch for {name}")
        Path(tmp).chmod(0o755)
        try:
            Path(tmp).rename(target)
        except OSError:
            if not all((target / name).is_file() for name in names):
                raise


def _download_huggingface(model_id: str, target: Path) -> None:
    """Download DINOv3 weights from Hugging Face Hub into target directory."""
    from huggingface_hub import snapshot_download

    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(target),
        allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
    )


def resolve_dinov3_path(path_or_spec: str | Path, asset_root: str | Path | None = None) -> Path:
    """Resolve a local DINOv3 directory, bare model name, or owner/name spec.

    Search order:
      1. Existing local directory ``path_or_spec``
      2. ``<asset_root or METRIC6D_PRETRAINED_DIR>/<name>``
      3. Optional download according to ``METRIC6D_DINOV3_SOURCE``
         (``auto`` tries Hugging Face Hub then ModelScope; ``huggingface``, ``modelscope``, or ``local``).
    """
    local = Path(path_or_spec).expanduser()
    if local.is_dir():
        return local.resolve()
    if not re.fullmatch(r"(?:[\w-]+/)?[\w-][\w.-]*", str(path_or_spec)):
        raise FileNotFoundError(local)
    root = Path(asset_root).expanduser() if asset_root else get_paths()["pretrained_dir"]
    target = root / local.name
    if target.is_dir():
        return target.resolve()

    model_id = str(local) if len(local.parts) == 2 else f"facebook/{local.name}"
    source = os.getenv("METRIC6D_DINOV3_SOURCE", "auto").strip().lower()
    if source == "local":
        raise FileNotFoundError(
            f"DINOv3 weights not found at {target}. Place {model_id} under {root} "
            "or unset METRIC6D_DINOV3_SOURCE=local."
        )
    if source == "modelscope":
        _download_modelscope(model_id, target)
    elif source == "huggingface":
        _download_huggingface(model_id, target)
    else:
        try:
            _download_huggingface(model_id, target)
        except Exception:
            _download_modelscope(model_id, target)
    return target.resolve()


class _DINOv3Encoder(nn.Module):
    """Shared block traversal for DINOv3 vision towers with patch-only 2D RoPE."""

    def __init__(
        self,
        path_or_spec: str | Path | dict[str, Any] | nn.Module,
        asset_root: str | Path | None = None,
    ):
        super().__init__()
        if isinstance(path_or_spec, nn.Module):
            self.model = path_or_spec
        elif isinstance(path_or_spec, dict):
            from transformers import DINOv3ViTConfig, DINOv3ViTModel

            self.model = DINOv3ViTModel(DINOv3ViTConfig(**path_or_spec))
        else:
            from transformers import DINOv3ViTConfig, DINOv3ViTModel

            if isinstance(path_or_spec, DINOv3ViTConfig):
                self.model = DINOv3ViTModel(path_or_spec)
            else:
                self.model = DINOv3ViTModel.from_pretrained(
                    resolve_dinov3_path(path_or_spec, asset_root), local_files_only=True
                )
        config = self.model.config
        self.prefix = 1 + config.num_register_tokens
        size = config.patch_size
        self.patch_size = (size, size) if isinstance(size, int) else tuple(size)
        self.feature_layers = tuple((config.num_hidden_layers * i + 3) // 4 for i in range(1, 5))

    def _encode(self, pixels: Tensor, priors: Tensor | None, multi: bool) -> Features:
        model = self.model
        # Transformers 4.x stores blocks directly, 5.x uses a nested encoder.
        blocks = getattr(model, "model", model).layer
        rope = getattr(model, "rotary_emb", None)
        if rope is None:
            rope = model.rope_embeddings
        pixels = pixels.to(model.embeddings.patch_embeddings.weight.dtype)
        tokens = model.embeddings(pixels)
        h, w = pixels.shape[-2:]
        grid = (h // self.patch_size[0], w // self.patch_size[1])
        positions = rope(pixels)
        count = grid[0] * grid[1]
        if tokens.size(1) != self.prefix + count or positions[0].shape[-2] != count:
            raise RuntimeError("DINOv3 embedding and rotary patch counts disagree")
        if priors is not None:
            if priors.ndim != 3 or priors.shape[::2] != tokens.shape[::2]:
                raise ValueError("prior_tokens must have shape (batch, num_priors, hidden_size)")
            tokens = torch.cat(
                (tokens[:, : self.prefix], priors.to(tokens), tokens[:, self.prefix :]), dim=1
            )
        scales = []
        for index, block in enumerate(blocks, 1):
            tokens = block(tokens, position_embeddings=positions)
            if multi and index in self.feature_layers:
                scales.append(tokens[:, -count:])
        tokens = model.norm(tokens)
        return Features(
            cls_token=tokens[:, 0],
            register_tokens=tokens[:, 1 : self.prefix],
            prior_tokens=tokens[:, self.prefix : -count],
            patch_tokens=tokens[:, -count:],
            grid_size=grid,
            multi_scale_features=scales,
        )


class DINOv3Backbone(_DINOv3Encoder):
    """Extract final normalized tokens and four evenly spaced pre-norm block outputs."""

    def forward(self, pixel_values: Tensor, return_multi_scale: bool = True) -> Features:
        return self._encode(pixel_values, None, return_multi_scale)
