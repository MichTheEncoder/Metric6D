"""Clean environment-variable and repository-relative path resolution for Metric6D."""

from __future__ import annotations

import os
from pathlib import Path


def _repo_root() -> Path:
    env = os.getenv("METRIC6D_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "pyproject.toml").is_file() or (candidate / "weights").is_dir():
        return candidate
    return Path.cwd().resolve()


def get_paths() -> dict[str, Path]:
    """Return standard Metric6D directory paths.

    Every entry can be overridden via environment variables:
      - ``METRIC6D_ROOT``: repository root
      - ``METRIC6D_CHECKPOINTS_DIR``: model checkpoints directory (default: ``<root>/weights``)
      - ``METRIC6D_PRETRAINED_DIR``: frozen foundation models (SAM 3, DINOv3; default: ``<root>/pretrained``)
      - ``METRIC6D_DATASETS_DIR``: BOP evaluation datasets root (default: ``<root>/datasets``)
      - ``METRIC6D_OUTPUT_DIR``: default evaluation output directory (default: ``<root>/result``)
    """
    root = _repo_root()

    def _resolve(env_key: str, default_rel: str) -> Path:
        raw = os.getenv(env_key)
        if raw:
            p = Path(raw).expanduser()
            return (p if p.is_absolute() else (root / p)).resolve()
        return (root / default_rel).resolve()

    return {
        "repo_root": root,
        "checkpoints_dir": _resolve("METRIC6D_CHECKPOINTS_DIR", "weights"),
        "pretrained_dir": _resolve("METRIC6D_PRETRAINED_DIR", "pretrained"),
        "datasets_dir": _resolve("METRIC6D_DATASETS_DIR", "datasets"),
        "output_dir": _resolve("METRIC6D_OUTPUT_DIR", "result"),
    }


def resolve_default_weights() -> Path:
    """Resolve the default ``Metric6D.pt`` checkpoint path."""
    env = os.getenv("METRIC6D_WEIGHTS")
    if env:
        return Path(env).expanduser().resolve()
    return get_paths()["checkpoints_dir"] / "Metric6D.pt"
