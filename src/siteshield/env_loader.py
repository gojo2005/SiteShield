"""Zero-dependency .env loader for SiteShield."""

from __future__ import annotations

import os
from pathlib import Path


_PLACEHOLDER_VALUES = {
    "gsk_YOUR_ACTUAL_KEY",
    "YOUR_API_KEY",
    "<your-api-key>",
    "<your-groq-api-key>",
}


def _strip_quotes(val: str) -> str:
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    # Strip inline comment for unquoted values
    if " #" in val:
        val = val.split(" #", 1)[0].rstrip()
    return val


def load_project_env(env_path: str | Path | None = None, override: bool = True) -> dict[str, object]:
    """Load key=value pairs from project .env into os.environ without exposing secrets."""
    for key in ("SITESHILD_LLM_BASE_URL", "SITESHILD_LLM_MODEL", "SITESHILD_LLM_API_KEY"):
        if os.environ.get(key, "").strip() in _PLACEHOLDER_VALUES:
            os.environ.pop(key, None)

    path = Path(env_path) if env_path is not None else Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return {"env_file_found": False, "loaded_keys": []}

    loaded_keys: list[str] = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.lstrip("\ufeff").strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, raw_val = line.split("=", 1)
        key = key.lstrip("\ufeff").strip()
        if not key:
            continue

        value = _strip_quotes(raw_val.strip())
        existing = os.environ.get(key, "").strip()
        if override or not existing or existing in _PLACEHOLDER_VALUES:
            os.environ[key] = value
            loaded_keys.append(key)

    return {"env_file_found": True, "loaded_keys": loaded_keys}
