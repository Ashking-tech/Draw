from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from dcomp.studio.demo import DemoState, create_demo_server

REPO = Path(__file__).resolve().parents[2]


def _tiny_checkpoint(path: Path) -> Path:
    try:
        import torch
    except ImportError:
        return path
    from dcomp.ml.models import StrokeModelConfig, StrokePredictor

    cfg = StrokeModelConfig(d_model=16, n_heads=2, n_layers=1, dim_feedforward=32)
    model = StrokePredictor(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "model_config": cfg.__dict__}, path)
    return path


def _tiny_png() -> bytes:
    image = Image.new("RGB", (40, 36), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.line((4, 28, 18, 6, 34, 24), fill=(0, 0, 0), width=2)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_demo_state_samples_status_and_validation(tmp_path: Path) -> None:
    state = DemoState(
        project_root=REPO,
        checkpoint=tmp_path / "missing.pt",
        device="cpu",
        api_key="",
    )
    samples = state.samples()
    assert any(sample["id"] == "lineart" for sample in samples)
    assert all(sample["url"].startswith("/api/sample?id=") for sample in samples)
    assert state.sample_path("lineart").is_file()
    with pytest.raises(FileNotFoundError):
        state.sample_path("missing")
    assert state.model_status()["available"] is False
    assert state.desmos_status()["available"] is False
    with pytest.raises(ValueError):
        state.process_image(b"")
    with pytest.raises(RuntimeError, match="DESMOS_API_KEY"):
        state.plot_html("anything")

    no_sample_state = DemoState(
        project_root=tmp_path,
        checkpoint=None,
        device="cpu",
        api_key="",
    )
    assert no_sample_state.samples() == []
    assert no_sample_state.model_status()["available"] is False


def test_demo_http_api_before_after(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    checkpoint = _tiny_checkpoint(tmp_path / "checkpoints" / "model.pt")
    server = create_demo_server(
        host="127.0.0.1",
        port=0,
        project_root=REPO,
        checkpoint=checkpoint,
        device="cpu",
        max_side=96,
        api_key="test-key",
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as response:
            html = response.read()
            assert response.status == 200
            assert b"Inkline" in html
            assert b"before" in html.lower()
        with urllib.request.urlopen(f"{base}/demo.css") as response:
            assert response.headers["Content-Type"].startswith("text/css")
        with urllib.request.urlopen(f"{base}/demo.js") as response:
            assert b"api/process" in response.read()
        with urllib.request.urlopen(f"{base}/api/health") as response:
            health_raw = response.read()
            health = json.loads(health_raw)
            assert health["model"]["available"] is True
            assert health["desmos"]["available"] is True
            assert b"test-key" not in health_raw
        with urllib.request.urlopen(f"{base}/api/samples") as response:
            samples = json.loads(response.read())["samples"]
            assert any(sample["id"] == "lineart" for sample in samples)
        with urllib.request.urlopen(f"{base}/api/sample?id=lineart") as response:
            assert response.read(8) == b"\x89PNG\r\n\x1a\n"
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(f"{base}/api/sample?id=missing")
        assert missing.value.code == 404

        request = urllib.request.Request(
            f"{base}/api/process",
            data=_tiny_png(),
            headers={"Content-Type": "image/png"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            process_raw = response.read()
            result = json.loads(process_raw)
        assert response.status == 200
        assert result["width"] == 40 and result["height"] == 36
        for key in ("original", "target", "after"):
            assert result[key].startswith("data:image/png;base64,")
        assert result["strokes"]["version"] == 1
        assert result["stats"]["stroke_count"] == len(result["strokes"]["strokes"])
        assert result["stats"]["patch_count"] == 1
        assert result["stats"]["max_strokes"] == 200
        assert "f1_at_2px" in result["stats"]
        assert result["model"]["device"] == "cpu"
        assert result["desmos"]["available"] is True
        assert result["plot_url"].startswith("/plot?id=")
        assert b"test-key" not in process_raw

        with urllib.request.urlopen(f"{base}{result['plot_url']}") as response:
            viewer_html = response.read()
            assert response.status == 200
            assert response.headers["Content-Type"].startswith("text/html")
            assert b"calculator.js?apiKey=test-key" in viewer_html
            assert b"const EXPRESSIONS" in viewer_html
        with pytest.raises(urllib.error.HTTPError) as missing_plot:
            urllib.request.urlopen(f"{base}/plot?id=missing")
        assert missing_plot.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
