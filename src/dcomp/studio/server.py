"""Local HTTP server for dcomp studio (stdlib only, no extra dependencies)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from dcomp import __version__
from dcomp.emit import render_viewer_html
from dcomp.pipeline import run_pipeline
from dcomp.render.desmos_api import render_desmos
from dcomp.studio.state import StudioState

_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}


class JobManager:
    def __init__(self, state: StudioState) -> None:
        self.state = state
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def _update(self, job_id: str, **values: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(values)

    def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        image = self.state.resolve_image(str(payload.get("image") or ""))
        config = self.state.parse_config(payload.get("config") or {})
        raw_name = str(payload.get("name") or "").strip()
        if raw_name:
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_name).strip(".-")
            if not safe_name:
                raise ValueError("invalid run name")
        else:
            safe_name = f"{image.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
        out_dir = self.state.out_root / safe_name
        if out_dir.exists():
            safe_name = f"{safe_name}-{time.strftime('%H%M%S')}"
            out_dir = self.state.out_root / safe_name
        out_dir.mkdir(parents=True, exist_ok=True)
        run_id = out_dir.relative_to(self.state.out_root).as_posix()
        render_desmos_flag = bool(payload.get("render_desmos"))
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "state": "running",
            "run_id": run_id,
            "image": image.relative_to(self.state.project_root).as_posix(),
            "render_desmos": render_desmos_flag,
            "started": time.time(),
            "finished": None,
            "warning": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        thread = threading.Thread(
            target=self._run,
            args=(job_id, image, out_dir, config, render_desmos_flag),
            daemon=True,
            name=f"dcomp-job-{job_id}",
        )
        thread.start()
        return dict(job)

    def _run(
        self, job_id: str, image: Path, out_dir: Path, config: Any, render_desmos_flag: bool
    ) -> None:
        try:
            result = run_pipeline(
                image,
                out_dir,
                config,
                api_key=os.environ.get("DESMOS_API_KEY"),
            )
            warning = None
            if render_desmos_flag:
                try:
                    key = os.environ.get("DESMOS_API_KEY")
                    if not key:
                        raise RuntimeError("DESMOS_API_KEY is not set")
                    html_text = render_viewer_html(
                        result.document,
                        result.emit_result.expressions,
                        api_key=key,
                        screenshot=True,
                    )
                    render_desmos(
                        result.document,
                        html_text,
                        out_dir / "render-desmos.png",
                        api_key=key,
                    )
                except Exception as exc:  # noqa: BLE001 - self render is still useful
                    warning = f"Desmos render failed: {type(exc).__name__}: {exc}"
            self._update(
                job_id,
                state="done",
                finished=time.time(),
                warning=warning,
            )
        except Exception as exc:  # noqa: BLE001 - surface job errors in UI
            traceback.print_exc()
            self._update(
                job_id,
                state="error",
                finished=time.time(),
                error=f"{type(exc).__name__}: {exc}",
            )


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], state: StudioState) -> None:
        self.state = state
        self.jobs = JobManager(state)
        super().__init__(address, StudioHandler)


class StudioHandler(BaseHTTPRequestHandler):
    server: StudioServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if "/api/" in str(args[0] if args else ""):
            return
        super().log_message(format, *args)

    # ---- helpers -----------------------------------------------------
    def _json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, default=str, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message: str, status: int) -> None:
        self._json({"error": message}, status=status)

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

    def _query_one(self, query: dict[str, list[str]], key: str) -> str:
        values = query.get(key)
        return values[0] if values else ""

    def _ui_file(self, filename: str) -> Path:
        candidates = [
            self.server.state.project_root / "web" / "studio" / filename,
            Path(__file__).resolve().parents[3] / "web" / "studio" / filename,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    # ---- GET ---------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                self._static(self._ui_file("index.html"))
            elif parsed.path == "/app.js":
                self._static(self._ui_file("app.js"), "application/javascript; charset=utf-8")
            elif parsed.path == "/style.css":
                self._static(self._ui_file("style.css"), "text/css; charset=utf-8")
            elif parsed.path == "/api/health":
                self._json({"ok": True, "version": __version__})
            elif parsed.path == "/api/runs":
                self._json({"runs": self.server.state.discover_runs()})
            elif parsed.path == "/api/run":
                run_id = self._query_one(query, "run")
                self._json(self.server.state.run_detail(run_id))
            elif parsed.path == "/api/config":
                self._json(
                    {
                        "fields": self.server.state.config_schema(),
                        "samples": self.server.state.sample_images(),
                        "desmos_available": self.server.state.desmos_ready(),
                        "out_root": str(self.server.state.out_root),
                    }
                )
            elif parsed.path == "/api/jobs":
                job_id = self._query_one(query, "id")
                job = self.server.jobs.get(job_id)
                if job is None:
                    self._error("job not found", HTTPStatus.NOT_FOUND)
                else:
                    self._json(job)
            elif parsed.path == "/artifact":
                run_id = self._query_one(query, "run")
                filename = self._query_one(query, "file")
                path = self.server.state.artifact_path(run_id, filename)
                self._static(path, _MIME_TYPES.get(path.suffix.lower()))
            else:
                self._error("not found", HTTPStatus.NOT_FOUND)
        except FileNotFoundError as exc:
            self._error(str(exc), HTTPStatus.NOT_FOUND)
        except (ValueError, OSError) as exc:
            self._error(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(f"{type(exc).__name__}: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    # ---- POST --------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self._error("not found", HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 1_000_000:
            self._error("invalid request body", HTTPStatus.BAD_REQUEST)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
            job = self.server.jobs.start(payload)
            self._json(job, status=HTTPStatus.ACCEPTED)
        except (ValueError, OSError) as exc:
            self._error(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(f"{type(exc).__name__}: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(
    out_dir: str | Path = "out",
    *,
    project_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> StudioServer:
    state = StudioState(out_dir=out_dir, project_root=project_root)
    return StudioServer((host, port), state)


def serve(
    out_dir: str | Path = "out",
    *,
    project_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    httpd = create_server(out_dir, project_root=project_root, host=host, port=port)
    actual_port = httpd.server_address[1]
    print(f"dcomp studio: http://{host}:{actual_port}/  (out: {httpd.state.out_root})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
