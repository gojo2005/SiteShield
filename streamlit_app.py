"""Root Streamlit deployment entrypoint for SiteShield."""

from __future__ import annotations

from pathlib import Path
import runpy
import sys


_ROOT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_APP_PATH = _SRC_DIR / "siteshield" / "app.py"
runpy.run_path(str(_APP_PATH), run_name="__main__")
