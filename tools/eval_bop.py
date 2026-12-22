"""Evaluate Metric6D on BOP benchmarks (single-view RGB, multi-view RGB, or zero-training RGB-D).

Thin runnable CLI wrapper delegating to :mod:`metric6d.apps.eval_bop` so both
``python tools/eval_bop.py`` and the installed ``metric6d-eval`` console script
execute the exact same implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from metric6d.apps import eval_bop as _impl  # noqa: E402
from metric6d.apps.eval_bop import (  # noqa: E402, F401
    _apply_preset,
    _box_rows,
    _depth_mm,
    _external,
    _external_group,
    _finalize_bop_rows,
    _gt_seeds,
    _image,
    _load,
    _resolve_dataset_dir,
    _resolve_depth_options,
    _resolve_effective_options,
    _resolve_max_poses_per_image,
    _targets,
    _view_detections,
    evaluate,
    main,
)

__all__ = [name for name in dir(_impl) if not name.startswith("__")]


if __name__ == "__main__":
    main()
