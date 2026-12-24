"""Ground-truth renderer: viewer.html -> Playwright -> Desmos canvas screenshot."""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from dcomp.ir.model import Document


def desmos_available() -> bool:
    """True when the optional ``playwright`` package can be imported."""
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        return False
    return True


def render_desmos_html(
    html_text: str,
    out_path: str | Path,
    *,
    width: int,
    height: int,
    api_key: str | None = None,
    timeout_ms: int = 30_000,
    headless: bool = True,
) -> float:
    """Open viewer HTML in a headless browser, wait for render, screenshot.

    Returns screenshot wall time in milliseconds. Raises RuntimeError with a
    clear message when playwright, a browser, or the API key is missing.
    """
    if not api_key:
        raise RuntimeError("Desmos API key required (pass --api-key or set DESMOS_API_KEY)")
    if not html_text or "apiKey=__API_KEY__" in html_text:
        raise RuntimeError("viewer HTML has no real Desmos API key")
    if width < 1 or height < 1:
        raise ValueError("screenshot dimensions must be positive")

    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "playwright is not installed; run `pip install -e '.[api]'` and "
            "`playwright install chromium`"
        ) from exc

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = None
        last_error: Exception | None = None
        for launch_kwargs in (
            {"headless": headless, "args": ["--no-sandbox"]},
            {"headless": headless, "channel": "chrome", "args": ["--no-sandbox"]},
            {"headless": headless, "channel": "chromium", "args": ["--no-sandbox"]},
        ):
            try:
                browser = p.chromium.launch(**launch_kwargs)
                break
            except PlaywrightError as exc:
                last_error = exc
        if browser is None:
            raise RuntimeError(f"could not launch a Chromium browser: {last_error}") from last_error
        try:
            context = browser.new_context(
                viewport={"width": width, "height": height},
                device_scale_factor=1,
            )
            page = context.new_page()
            page.set_content(html_text, wait_until="load", timeout=timeout_ms)
            page.wait_for_function("() => window.__RENDER_DONE__ === true", timeout=timeout_ms)
            page.evaluate(
                "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
            )
            # Desmos draws expressions asynchronously after setExpressions.
            page.wait_for_timeout(750)
            started = time.perf_counter()
            page.screenshot(
                path=str(target),
                clip={"x": 0, "y": 0, "width": width, "height": height},
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        finally:
            browser.close()

    with Image.open(target) as shot:
        if shot.size != (width, height):
            raise RuntimeError(f"desmos screenshot is {shot.size}, expected {(width, height)}")
    return elapsed_ms


def render_desmos(
    doc: Document,
    html_text: str,
    out_path: str | Path,
    *,
    api_key: str | None = None,
    timeout_ms: int = 30_000,
    headless: bool = True,
) -> float:
    """Render a document's viewer at the preprocessed reference resolution."""
    return render_desmos_html(
        html_text,
        out_path,
        width=doc.metadata.source.width_px,
        height=doc.metadata.source.height_px,
        api_key=api_key,
        timeout_ms=timeout_ms,
        headless=headless,
    )
