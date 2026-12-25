"""Tiny local before/after demo server (stdlib HTTP + uploaded image inference)."""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageOps

from dcomp import __version__

_MAX_UPLOAD_BYTES = 15 * 1024 * 1024
_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def _checkpoint_candidates(project_root: Path) -> list[Path]:
    return [
        project_root / "checkpoints" / "synthetic" / "scaled" / "model.pt",
        project_root / "checkpoints" / "synthetic" / "overfit100" / "model.pt",
    ]


def find_default_checkpoint(project_root: str | Path) -> Path | None:
    root = Path(project_root).resolve()
    for candidate in _checkpoint_candidates(root):
        if candidate.is_file():
            return candidate
    found = sorted(
        root.glob("checkpoints/**/model.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return found[0] if found else None


def _data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _open_uploaded_image(data: bytes, *, max_side: int) -> Image.Image:
    with Image.open(io.BytesIO(data)) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


class DemoState:
    def __init__(
        self,
        *,
        project_root: str | Path | None = None,
        checkpoint: str | Path | None = None,
        device: str = "auto",
        max_side: int = 512,
        api_key: str | None = None,
        max_plots: int = 32,
    ) -> None:
        self.project_root = (
            Path(project_root).resolve() if project_root is not None else Path.cwd().resolve()
        )
        if checkpoint is None:
            self.checkpoint_path = find_default_checkpoint(self.project_root)
        else:
            candidate = Path(checkpoint)
            self.checkpoint_path = (
                candidate if candidate.is_absolute() else self.project_root / candidate
            ).resolve()
        self.device = device
        self.max_side = int(max_side)
        self.api_key = api_key if api_key is not None else os.environ.get("DESMOS_API_KEY")
        self._model: Any = None
        self._model_error: str | None = None
        self._lock = threading.Lock()
        self._plots: OrderedDict[str, Any] = OrderedDict()
        self._plots_lock = threading.Lock()
        self._max_plots = max(1, int(max_plots))
        self._samples = self._load_manifest()

    def _load_manifest(self) -> list[dict[str, Any]]:
        manifest = self.project_root / "assets" / "samples" / "manifest.json"
        try:
            raw = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        images = raw.get("images") if isinstance(raw, dict) else None
        if not isinstance(images, list):
            return []
        samples: list[dict[str, Any]] = []
        for item in images:
            if not isinstance(item, dict):
                continue
            sample_id = str(item.get("id") or "")
            file_value = str(item.get("file") or "")
            if not sample_id or not file_value:
                continue
            file_path = (self.project_root / file_value).resolve()
            if not file_path.is_file() or not file_path.is_relative_to(self.project_root):
                continue
            samples.append(
                {
                    "id": sample_id,
                    "name": file_path.stem.replace("-", " ").title(),
                    "category": str(item.get("category") or ""),
                    "width": int(item.get("width_px") or 0),
                    "height": int(item.get("height_px") or 0),
                }
            )
        return samples

    def sample_path(self, sample_id: str) -> Path:
        for sample in self._samples:
            if sample["id"] == sample_id:
                manifest = self.project_root / "assets" / "samples" / "manifest.json"
                raw = json.loads(manifest.read_text(encoding="utf-8"))
                for item in raw.get("images", []):
                    if isinstance(item, dict) and str(item.get("id")) == sample_id:
                        path = (self.project_root / str(item.get("file"))).resolve()
                        if path.is_file() and path.is_relative_to(self.project_root):
                            return path
        raise FileNotFoundError(f"sample not found: {sample_id!r}")

    def samples(self) -> list[dict[str, Any]]:
        return [{**sample, "url": f"/api/sample?id={sample['id']}"} for sample in self._samples]

    def model_status(self) -> dict[str, Any]:
        path = self.checkpoint_path
        return {
            "checkpoint": str(path.relative_to(self.project_root))
            if path is not None and path.is_relative_to(self.project_root)
            else (str(path) if path is not None else None),
            "available": path is not None and path.is_file(),
            "loaded": self._model is not None,
            "error": self._model_error,
            "device": self.device,
        }

    def desmos_status(self) -> dict[str, Any]:
        return {"available": bool(self.api_key)}

    def _store_plot(self, document: Any) -> str:
        plot_id = uuid.uuid4().hex
        with self._plots_lock:
            self._plots[plot_id] = document
            while len(self._plots) > self._max_plots:
                self._plots.popitem(last=False)
        return plot_id

    def plot_html(self, plot_id: str) -> str:
        """Render a self-contained Desmos viewer for a processed result."""
        if not plot_id:
            raise ValueError("missing plot id")
        if not self.api_key:
            raise RuntimeError("DESMOS_API_KEY is not set; add it to .env and restart dcomp demo")
        with self._plots_lock:
            document = self._plots.get(plot_id)
        if document is None:
            raise KeyError("plot not found; process an image first")
        from dcomp.emit.strokes import emit_stroke_document, render_stroke_viewer_html

        emitted = emit_stroke_document(document)
        return render_stroke_viewer_html(document, emitted, api_key=self.api_key)

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self.checkpoint_path is None or not self.checkpoint_path.is_file():
            raise RuntimeError(
                "no model checkpoint found; train one with scripts/train_synthetic.py"
            )
        from dcomp.ml.inference import load_stroke_model

        model, _payload = load_stroke_model(self.checkpoint_path, device=self.device)
        self._model = model
        return model

    def process_image(
        self,
        data: bytes,
        *,
        threshold: float = 0.5,
        max_strokes: int = 200,
    ) -> dict[str, Any]:
        if not data:
            raise ValueError("empty image upload")
        if len(data) > _MAX_UPLOAD_BYTES:
            raise ValueError("image is too large (max 15 MB)")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if max_strokes < 1:
            raise ValueError("max_strokes must be >= 1")
        started = time.perf_counter()
        with self._lock:
            try:
                model = self._get_model()
            except Exception as exc:
                self._model_error = f"{type(exc).__name__}: {exc}"
                raise
            image = _open_uploaded_image(data, max_side=self.max_side)
            rgb = np.asarray(image, dtype=np.uint8)
            from dcomp.evaluate.stroke_metrics import score_rendered_mask
            from dcomp.ml.inference import vectorize_line_map
            from dcomp.render.strokes import rasterize_stroke_document
            from dcomp.trace.xdog import extract_xdog_line_map

            line_map = extract_xdog_line_map(rgb)
            result = vectorize_line_map(
                model,
                line_map,
                threshold=threshold,
                max_strokes=max_strokes,
                device=self.device,
            )
            height, width = line_map.shape
            coverage = rasterize_stroke_document(
                result.document,
                height=height,
                width=width,
                stroke_width=1.6,
            )
            target_mask = line_map >= 0.25
            pred_mask = coverage >= 0.25
            score = score_rendered_mask(
                pred_mask,
                target_mask,
                stroke_count=len(result.document.strokes),
                render_ms=result.inference_ms,
            )
            target_gray = ((1.0 - line_map) * 255.0).clip(0, 255).astype(np.uint8)
            after_gray = ((1.0 - coverage) * 255.0).clip(0, 255).astype(np.uint8)
            target_image = Image.fromarray(np.repeat(target_gray[..., None], 3, axis=2))
            after_image = Image.fromarray(np.repeat(after_gray[..., None], 3, axis=2))
            plot_id = self._store_plot(result.document)
            payload = {
                "version": __version__,
                "width": width,
                "height": height,
                "original": _data_uri(image),
                "target": _data_uri(target_image),
                "after": _data_uri(after_image),
                "strokes": result.document.to_json_dict(),
                "plot_id": plot_id,
                "plot_url": f"/plot?id={plot_id}",
                "stats": {
                    "stroke_count": len(result.document.strokes),
                    "candidate_strokes": result.candidate_strokes,
                    "max_strokes": max_strokes,
                    "patch_count": result.patch_count,
                    "processing_ms": round((time.perf_counter() - started) * 1000.0, 1),
                    "inference_ms": round(result.inference_ms, 1),
                    "threshold": threshold,
                    "f1_at_2px": round(score.f1_at_2px, 4),
                    "chamfer_distance_px": round(score.chamfer_distance_px, 3),
                },
                "model": {
                    "checkpoint": self.model_status()["checkpoint"],
                    "device": str(next(model.parameters()).device),
                },
                "desmos": self.desmos_status(),
            }
        return payload


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], state: DemoState) -> None:
        self.state = state
        super().__init__(address, DemoHandler)


class DemoHandler(BaseHTTPRequestHandler):
    server: DemoServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if "/api/" in str(args[0] if args else ""):
            return
        super().log_message(format, *args)

    def _json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message: str, status: int) -> None:
        self._json({"error": message}, status=status)

    def _ui_file(self, filename: str) -> Path:
        candidates = [
            self.server.state.project_root / "web" / "demo" / filename,
            Path(__file__).resolve().parents[3] / "web" / "demo" / filename,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    def _static(self, path: Path, content_type: str | None = None) -> None:
        if not path.is_file():
            self._error("not found", HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type",
            content_type or _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream"),
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path in ("/", "/index.html"):
                self._static(self._ui_file("index.html"))
            elif parsed.path == "/demo.css":
                self._static(self._ui_file("demo.css"), "text/css; charset=utf-8")
            elif parsed.path == "/demo.js":
                self._static(self._ui_file("demo.js"), "application/javascript; charset=utf-8")
            elif parsed.path == "/api/health":
                self._json(
                    {
                        "ok": True,
                        "version": __version__,
                        "model": self.server.state.model_status(),
                        "desmos": self.server.state.desmos_status(),
                    }
                )
            elif parsed.path == "/plot":
                plot_id = (query.get("id") or [""])[0]
                html_text = self.server.state.plot_html(plot_id)
                body = html_text.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
            elif parsed.path == "/api/samples":
                self._json({"samples": self.server.state.samples()})
            elif parsed.path == "/api/sample":
                sample_id = (query.get("id") or [""])[0]
                path = self.server.state.sample_path(sample_id)
                self._static(path, _MIME_TYPES.get(path.suffix.lower()))
            else:
                self._error("not found", HTTPStatus.NOT_FOUND)
        except (FileNotFoundError, KeyError) as exc:
            self._error(str(exc), HTTPStatus.NOT_FOUND)
        except (ValueError, OSError) as exc:
            self._error(str(exc), HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._error(str(exc), HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(f"{type(exc).__name__}: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/process":
            self._error("not found", HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._error("empty request body", HTTPStatus.BAD_REQUEST)
            return
        if length > _MAX_UPLOAD_BYTES:
            self._error("image is too large (max 15 MB)", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        data = self.rfile.read(length)
        try:
            payload = self.server.state.process_image(data)
        except (ValueError, OSError) as exc:
            self._error(str(exc), HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._error(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(f"{type(exc).__name__}: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            self._json(payload)


def create_demo_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    project_root: str | Path | None = None,
    checkpoint: str | Path | None = None,
    device: str = "auto",
    max_side: int = 512,
    api_key: str | None = None,
) -> DemoServer:
    state = DemoState(
        project_root=project_root,
        checkpoint=checkpoint,
        device=device,
        max_side=max_side,
        api_key=api_key,
    )
    return DemoServer((host, int(port)), state)


def serve_demo(
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    project_root: str | Path | None = None,
    checkpoint: str | Path | None = None,
    device: str = "auto",
    max_side: int = 512,
    api_key: str | None = None,
) -> None:
    server = create_demo_server(
        host=host,
        port=port,
        project_root=project_root,
        checkpoint=checkpoint,
        device=device,
        max_side=max_side,
        api_key=api_key,
    )
    actual_host, actual_port = server.server_address[:2]
    status = server.state.model_status()
    print(f"dcomp demo: http://{actual_host}:{actual_port}")
    if status["checkpoint"]:
        print(f"checkpoint: {status['checkpoint']}")
    else:
        print("checkpoint: none found (train a model first)")
    desmos_note = (
        "API key loaded; Plot in Desmos enabled" if server.state.api_key else "no DESMOS_API_KEY"
    )
    print(f"desmos: {desmos_note}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


__all__ = [
    "DemoServer",
    "DemoState",
    "create_demo_server",
    "find_default_checkpoint",
    "serve_demo",
]
