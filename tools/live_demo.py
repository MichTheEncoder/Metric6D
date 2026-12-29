"""Metric6D Interactive 3D Asset Manager & Real-Time 6DoF Tracking Web Demo CLI.

Thin runnable CLI wrapper delegating to :mod:`metric6d.apps.live_demo` so both
``python tools/live_demo.py`` and the installed ``metric6d-live`` console script
execute the exact same implementation.

Examples:
  # Launch the 3D Asset Manager & Real-Time Camera Tracking Web UI
  python tools/live_demo.py serve --host 127.0.0.1 --port 8000 --weights weights/Metric6D.pt

  # Pull remote 1,521-object index + thumbnails (~54 MB, GLBs lazy on demand)
  python tools/live_demo.py download-assets --remote-repo <owner/repo> --provider modelscope
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from metric6d.apps import live_demo as _impl  # noqa: E402
from metric6d.apps.live_demo import (  # noqa: E402, F401
    cmd_build_banks,
    cmd_build_thumbs,
    cmd_download_assets,
    cmd_index,
    cmd_publish_assets,
    cmd_serve,
    create_app,
    main,
)

__all__ = [name for name in dir(_impl) if not name.startswith("__")]


if __name__ == "__main__":
    main()
