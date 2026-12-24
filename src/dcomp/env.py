"""Minimal ``.env`` loader (no extra dependency, existing environment wins)."""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_value(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_dotenv(path: str | Path | None = None) -> dict[str, str]:
    """Load ``KEY=VALUE`` pairs into ``os.environ`` without overriding existing keys.

    With no explicit path, looks for ``.env`` in the current working directory
    first, then in the repository root. Returns only the keys actually applied.
    """
    if path is not None:
        candidates = [Path(path)]
    else:
        candidates = [Path.cwd() / ".env", _REPO_ROOT / ".env"]

    env_file = next((candidate for candidate in candidates if candidate.is_file()), None)
    if env_file is None:
        return {}

    applied: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        if key not in os.environ:
            parsed = _parse_value(value)
            os.environ[key] = parsed
            applied[key] = parsed
    return applied
