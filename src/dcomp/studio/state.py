"""Read-only model behind the local dcomp studio dashboard."""

from __future__ import annotations

import json
import os
from dataclasses import fields
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

from dcomp.config import RunConfig
from dcomp.evaluate.metrics import compute_metrics
from dcomp.render.desmos_api import desmos_available

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}
TEXT_EXTENSIONS = {".txt", ".md", ".json", ".yaml", ".yml", ".csv", ".log", ".tex"}
# viewer.html may contain an inlined Desmos API key.
BLOCKED_ARTIFACTS = {"viewer.html", "web/viewer.html"}


def _stage_of(name: str) -> str:
    if name.startswith("00-"):
        return "preprocess"
    if name.startswith("01-"):
        return "quantize"
    if name.startswith("02-"):
        return "trace"
    if name.startswith("03-"):
        return "fit"
    if name.startswith("04-"):
        return "assemble"
    if name == "graph.txt":
        return "emit"
    if name == "render-self.png":
        return "render (self)"
    if name == "render-desmos.png":
        return "render (desmos)"
    return "other"


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


class StudioState:
    def __init__(self, out_dir: str | Path = "out", project_root: str | Path | None = None) -> None:
        self.project_root = (
            Path(project_root).resolve() if project_root is not None else Path.cwd().resolve()
        )
        out = Path(out_dir)
        self.out_root = (out if out.is_absolute() else self.project_root / out).resolve()
        self._graph_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
        self._metrics_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    # ---- path safety -------------------------------------------------
    def _resolve_run(self, run_id: str) -> Path:
        if run_id in ("", "."):
            candidate = self.out_root
        else:
            candidate = (self.out_root / run_id).resolve()
        if not candidate.is_relative_to(self.out_root) or not candidate.is_dir():
            raise FileNotFoundError(f"run not found: {run_id!r}")
        return candidate

    def _run_id(self, run_dir: Path) -> str:
        if run_dir == self.out_root:
            return "."
        return run_dir.relative_to(self.out_root).as_posix()

    def artifact_path(self, run_id: str, filename: str) -> Path:
        if not filename or "/" in filename or "\\" in filename or filename in {".", ".."}:
            raise FileNotFoundError("invalid artifact name")
        if filename.startswith(".") or filename in BLOCKED_ARTIFACTS or filename == "viewer.html":
            raise FileNotFoundError("artifact is not exposed")
        run_dir = self._resolve_run(run_id)
        candidate = (run_dir / filename).resolve()
        if candidate.parent != run_dir or not candidate.is_file():
            raise FileNotFoundError("artifact not found")
        return candidate

    # ---- discovery ---------------------------------------------------
    def discover_runs(self) -> list[dict[str, Any]]:
        if not self.out_root.is_dir():
            return []
        run_dirs: set[Path] = set()
        for marker in ("04-graph.json", "00-pre.png", "graph.txt"):
            for found in self.out_root.rglob(marker):
                if found.is_file():
                    run_dirs.add(found.parent)
        runs: list[dict[str, Any]] = []
        for run_dir in sorted(run_dirs):
            meta = self._metadata(run_dir)
            run_id = self._run_id(run_dir)
            thumb = None
            for name in ("render-self.png", "00-pre.png", "render-desmos.png", "01-labels.png"):
                path = run_dir / name
                if path.is_file():
                    thumb = f"/artifact?run={run_id}&file={name}&v={int(_mtime(path) * 1000)}"
                    break
            runs.append(
                {
                    "id": run_id,
                    "name": run_dir.name if run_dir != self.out_root else "root",
                    "path": str(run_dir),
                    "updated": meta["updated"],
                    "source": meta["source"],
                    "config": meta["config"],
                    "budget": meta["budget"],
                    "layers": meta["layer_count"],
                    "thumbnail": thumb,
                    "has_desmos": (run_dir / "render-desmos.png").is_file(),
                    "has_self": (run_dir / "render-self.png").is_file(),
                }
            )
        runs.sort(key=lambda item: float(item.get("updated") or 0), reverse=True)
        return runs

    def _graph(self, run_dir: Path) -> dict[str, Any]:
        graph_path = run_dir / "04-graph.json"
        try:
            stat = graph_path.stat()
        except OSError:
            return {}
        key = (str(graph_path), stat.st_mtime_ns, stat.st_size)
        if key in self._graph_cache:
            return self._graph_cache[key]
        try:
            data = json.loads(graph_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        self._graph_cache[key] = data
        # Bound cache in long-lived sessions.
        if len(self._graph_cache) > 256:
            for old_key in list(self._graph_cache)[:128]:
                self._graph_cache.pop(old_key, None)
        return data

    def _metadata(self, run_dir: Path) -> dict[str, Any]:
        graph = self._graph(run_dir)
        metadata = graph.get("metadata") if isinstance(graph, dict) else {}
        metadata = metadata if isinstance(metadata, dict) else {}
        source = metadata.get("source") if isinstance(metadata.get("source"), dict) else {}
        budget = graph.get("budget") if isinstance(graph.get("budget"), dict) else {}
        layers = graph.get("layers") if isinstance(graph.get("layers"), list) else []
        files = [
            path for path in run_dir.iterdir() if path.is_file() and not path.name.startswith(".")
        ]
        updated = max((_mtime(path) for path in files), default=_mtime(run_dir))
        return {
            "updated": updated,
            "source": source.get("path") or "",
            "config": metadata.get("config") if isinstance(metadata.get("config"), dict) else {},
            "budget": budget,
            "layer_count": len(layers),
            "graph": graph,
        }

    # ---- run detail --------------------------------------------------
    def run_detail(self, run_id: str) -> dict[str, Any]:
        run_dir = self._resolve_run(run_id)
        meta = self._metadata(run_dir)
        graph = meta["graph"]
        metadata = graph.get("metadata") if isinstance(graph, dict) else {}
        metadata = metadata if isinstance(metadata, dict) else {}

        artifacts: list[dict[str, Any]] = []
        for path in sorted(run_dir.iterdir(), key=lambda p: p.name):
            if path.name.startswith(".") or not path.is_file():
                continue
            if path.name in BLOCKED_ARTIFACTS or path.name == "viewer.html":
                continue
            ext = path.suffix.lower()
            kind = (
                "image"
                if ext in IMAGE_EXTENSIONS
                else "text"
                if ext in TEXT_EXTENSIONS
                else "other"
            )
            artifacts.append(
                {
                    "name": path.name,
                    "kind": kind,
                    "stage": _stage_of(path.name),
                    "size": path.stat().st_size,
                    "updated": _mtime(path),
                    "url": f"/artifact?run={run_id}&file={path.name}&v={int(_mtime(path) * 1000)}",
                }
            )

        layers: list[dict[str, Any]] = []
        for layer in graph.get("layers", []) if isinstance(graph, dict) else []:
            if not isinstance(layer, dict):
                continue
            rings = layer.get("rings") if isinstance(layer.get("rings"), list) else []
            outer = sum(
                1 for ring in rings if isinstance(ring, dict) and ring.get("role") == "outer"
            )
            hole = sum(1 for ring in rings if isinstance(ring, dict) and ring.get("role") == "hole")
            color = layer.get("color") if isinstance(layer.get("color"), dict) else {}
            layers.append(
                {
                    "id": layer.get("id"),
                    "color": color.get("hex"),
                    "z": layer.get("z"),
                    "fill_opacity": layer.get("fill_opacity"),
                    "opacity": layer.get("opacity"),
                    "rings": len(rings),
                    "outer_rings": outer,
                    "holes": hole,
                    "area": layer.get("area"),
                }
            )

        metrics: dict[str, Any] = {}
        ref = run_dir / "00-pre.png"
        for name, filename in (("self", "render-self.png"), ("desmos", "render-desmos.png")):
            render = run_dir / filename
            if not (ref.is_file() and render.is_file()):
                continue
            cache_key = (
                str(ref),
                ref.stat().st_mtime_ns,
                str(render),
                render.stat().st_mtime_ns,
            )
            if cache_key not in self._metrics_cache:
                try:
                    self._metrics_cache[cache_key] = compute_metrics(ref, render).to_dict()
                except (OSError, ValueError):
                    continue
            metrics[name] = self._metrics_cache[cache_key]

        return {
            "id": run_id,
            "name": run_dir.name if run_dir != self.out_root else "root",
            "path": str(run_dir),
            "updated": meta["updated"],
            "source": meta["source"],
            "config": meta["config"],
            "budget": meta["budget"],
            "metadata": metadata,
            "layers": layers,
            "artifacts": artifacts,
            "metrics": metrics,
            "viewer_available": (run_dir / "viewer.html").is_file(),
        }

    # ---- run creation ------------------------------------------------
    def sample_images(self) -> list[str]:
        samples_dir = self.project_root / "assets" / "samples"
        if not samples_dir.is_dir():
            return []
        return [
            path.relative_to(self.project_root).as_posix()
            for path in sorted(samples_dir.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

    def config_schema(self) -> list[dict[str, Any]]:
        hints = get_type_hints(RunConfig)
        schema: list[dict[str, Any]] = []
        for field in fields(RunConfig):
            typ = hints.get(field.name, field.type)
            origin = get_origin(typ)
            args = get_args(typ)
            entry: dict[str, Any] = {"name": field.name, "default": field.default}
            if origin is Literal:
                entry["type"] = "choice"
                entry["choices"] = list(args)
            elif typ is bool:
                entry["type"] = "bool"
            elif typ is int:
                entry["type"] = "int"
            elif typ is float:
                entry["type"] = "float"
            else:
                entry["type"] = "str"
            schema.append(entry)
        return schema

    def parse_config(self, raw: dict[str, Any]) -> RunConfig:
        known = {field.name for field in fields(RunConfig)}
        schema = {item["name"]: item for item in self.config_schema()}
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key not in known:
                raise ValueError(f"unknown config field: {key}")
            kind = schema[key]["type"]
            if kind == "int":
                kwargs[key] = int(value)
            elif kind == "float":
                kwargs[key] = float(value)
            elif kind == "bool":
                kwargs[key] = bool(value)
            else:
                kwargs[key] = str(value)
        return RunConfig(**kwargs)

    def resolve_image(self, raw: str) -> Path:
        if not raw:
            raise ValueError("image path is required")
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        candidate = candidate.resolve()
        if not candidate.is_relative_to(self.project_root):
            raise ValueError("image must be inside the project directory")
        if candidate.suffix.lower() not in IMAGE_EXTENSIONS or not candidate.is_file():
            raise ValueError(f"not a readable image: {raw}")
        return candidate

    def desmos_ready(self) -> bool:
        return bool(os.environ.get("DESMOS_API_KEY")) and desmos_available()
