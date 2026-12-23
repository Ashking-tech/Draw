"""Content-addressed stage cache under ``.cache/``.

Keyed by (stage, input hashes, params, code version). No third-party deps.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from dcomp import __version__


class Cache:
    def __init__(self, root: str | Path = ".cache") -> None:
        self.root = Path(root)

    @staticmethod
    def key(stage: str, inputs: list[str], params: dict[str, Any]) -> str:
        payload = {
            "stage": stage,
            "inputs": inputs,
            "params": params,
            "code_version": __version__,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def path_for(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any | None:
        path = self.path_for(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, value: Any) -> Path:
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def clear(self) -> None:
        import shutil

        if self.root.exists():
            shutil.rmtree(self.root)
