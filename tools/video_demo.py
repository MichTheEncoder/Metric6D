"""Metric6D 6DoF video demo CLI: custom monocular RGB video tracking and 3D orbit reveal.

Thin runnable CLI wrapper delegating to :mod:`metric6d.apps.video_demo` so both
``python tools/video_demo.py`` and the installed ``metric6d-demo`` console script
execute the exact same implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from metric6d.apps import video_demo as _impl  # noqa: E402
from metric6d.apps.video_demo import (  # noqa: E402, F401
    build_parser,
    cmd_orbit,
    cmd_track,
    main,
    render_dual_twin_clip,
    render_montage_card_clip,
    render_orbit_reveal_clip,
    render_tracking_clip,
    render_vertical_ar_clip,
)

__all__ = [name for name in dir(_impl) if not name.startswith("__")]


if __name__ == "__main__":
    main()
