from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from dcomp.config import RunConfig
from dcomp.pipeline import run_pipeline
from dcomp.studio import StudioState, create_server

REPO = Path(__file__).resolve().parents[2]


def _make_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (48, 48), (245, 242, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((6, 6, 30, 30), fill=(200, 60, 40))
    draw.ellipse((22, 22, 42, 42), fill=(40, 90, 160))
    image.save(path)
    return path


def _make_run(tmp_path: Path, name: str = "demo") -> tuple[StudioState, Path]:
    image = _make_image(tmp_path / "assets" / "samples" / "tiny.png")
    out_root = tmp_path / "out"
    run_pipeline(
        image,
        out_root / name,
        RunConfig(
            colors=3,
            max_side=48,
            epsilon=1.0,
            vertices_per_region=24,
            output_mode="fill",
        ),
    )
    return StudioState(out_root, project_root=tmp_path), out_root / name


def test_studio_state_discovers_run_and_computes_metrics(tmp_path: Path) -> None:
    state, run_dir = _make_run(tmp_path)

    runs = state.discover_runs()
    assert [run["id"] for run in runs] == ["demo"]
    assert runs[0]["source"] == str(tmp_path / "assets" / "samples" / "tiny.png")
    assert runs[0]["thumbnail"].startswith("/artifact?run=demo&file=render-self.png")
    assert runs[0]["has_self"] is True

    detail = state.run_detail("demo")
    names = {artifact["name"] for artifact in detail["artifacts"]}
    assert {"00-pre.png", "01-labels.png", "04-graph.json", "graph.txt", "render-self.png"} <= names
    assert "viewer.html" not in names
    assert detail["metrics"]["self"]["ssim"] > 0.3
    assert "desmos" not in detail["metrics"]
    assert len(detail["layers"]) >= 2
    assert detail["layers"][0]["color"].startswith("#")
    assert detail["budget"]["expressions"] >= 1
    assert detail["config"]["colors"] == 3
    assert detail["viewer_available"] is True
    assert (run_dir / "viewer.html").is_file()


def test_studio_state_rejects_unsafe_artifacts_and_paths(tmp_path: Path) -> None:
    state, _ = _make_run(tmp_path)

    with pytest.raises(FileNotFoundError):
        state.artifact_path("demo", "viewer.html")
    with pytest.raises(FileNotFoundError):
        state.artifact_path("demo", "../demo/render-self.png")
    with pytest.raises(FileNotFoundError):
        state.artifact_path("missing", "00-pre.png")
    with pytest.raises(ValueError):
        state.resolve_image(str(tmp_path.parent / "outside.png"))
    with pytest.raises(ValueError):
        state.parse_config({"not_a_field": 1})
    assert state.artifact_path("demo", "render-self.png").is_file()


def test_studio_config_schema_and_overrides(tmp_path: Path) -> None:
    state, _ = _make_run(tmp_path)
    schema = {entry["name"]: entry for entry in state.config_schema()}
    assert schema["colors"]["type"] == "int"
    assert schema["epsilon"]["type"] == "float"
    assert schema["tier"]["type"] == "choice"
    assert "polygon" in schema["tier"]["choices"]

    cfg = state.parse_config({"colors": "4", "epsilon": "0.5", "tier": "polygon"})
    assert cfg.colors == 4
    assert cfg.epsilon == 0.5
    assert cfg.tier == "polygon"


def test_studio_http_api_and_live_job(tmp_path: Path) -> None:
    state, _ = _make_run(tmp_path)
    del state
    server = create_server(tmp_path / "out", project_root=REPO, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as response:
            assert response.status == 200
            assert b"dcomp studio" in response.read()
        with urllib.request.urlopen(f"{base}/api/runs") as response:
            runs = json.loads(response.read())["runs"]
            assert any(run["id"] == "demo" for run in runs)
        with urllib.request.urlopen(f"{base}/api/run?run=demo") as response:
            detail = json.loads(response.read())
            assert detail["name"] == "demo"
        with urllib.request.urlopen(f"{base}/artifact?run=demo&file=render-self.png") as response:
            assert response.headers["Content-Type"] == "image/png"
            assert response.read(8) == b"\x89PNG\r\n\x1a\n"
        with pytest.raises(urllib.error.HTTPError) as blocked:
            urllib.request.urlopen(f"{base}/artifact?run=demo&file=viewer.html")
        assert blocked.value.code == 404

        payload = json.dumps(
            {
                "image": "assets/samples/logo.png",
                "config": {"colors": 2, "max_side": 48},
                "name": "http-run",
                "render_desmos": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{base}/api/run",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            assert response.status == 202
            job = json.loads(response.read())
        assert job["run_id"] == "http-run"

        deadline = 15.0
        waited = 0.0
        while waited < deadline:
            with urllib.request.urlopen(f"{base}/api/jobs?id={job['id']}") as response:
                status = json.loads(response.read())
            if status["state"] != "running":
                break
            threading.Event().wait(0.1)
            waited += 0.1
        assert status["state"] == "done", status
        assert (tmp_path / "out" / "http-run" / "04-graph.json").is_file()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
