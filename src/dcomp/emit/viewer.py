"""Generate the self-contained ``viewer.html`` page."""

from __future__ import annotations

import html
import json

from dcomp.emit.base import Expression
from dcomp.ir.model import Document, ViewBounds

_API_PLACEHOLDER = "__API_KEY__"
_API_URL = "https://www.desmos.com/api/v1.11/calculator.js?apiKey="


def _script_json(value: object) -> str:
    """JSON safe to embed inside a <script> element."""
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def _bounds_dict(bounds: ViewBounds | dict[str, float]) -> dict[str, float]:
    if isinstance(bounds, ViewBounds):
        return {
            "left": bounds.left,
            "right": bounds.right,
            "bottom": bounds.bottom,
            "top": bounds.top,
        }
    return {
        "left": float(bounds["left"]),
        "right": float(bounds["right"]),
        "bottom": float(bounds["bottom"]),
        "top": float(bounds["top"]),
    }


def render_viewer_html_for_bounds(
    bounds: ViewBounds | dict[str, float],
    expressions: list[Expression],
    *,
    title: str | None = None,
    api_key: str | None = None,
    overlay_data_uri: str | None = None,
    screenshot: bool = False,
) -> str:
    """Render a self-contained viewer from graph bounds + expressions.

    ``api_key=None`` writes the placeholder string, never a real key.  When a
    key is supplied it is only embedded in the returned HTML (write such files
    under gitignored output paths).
    """
    key = api_key if api_key else _API_PLACEHOLDER
    bounds_obj = _bounds_dict(bounds)
    expr_json = _script_json([expr.to_dict() for expr in expressions])
    bounds_json = _script_json(bounds_obj)
    page_title = html.escape(title or f"dcomp viewer — {len(expressions)} expressions", quote=True)

    if screenshot:
        calc_options = (
            "        expressions: false,\n"
            "        settingsMenu: false,\n"
            "        border: false,\n"
            "        lockViewport: true,\n"
            "        folders: false,\n"
            "        keypad: false,\n"
            "        zoomButtons: false\n"
        )
    else:
        calc_options = (
            "        expressions: true,\n"
            "        settingsMenu: false,\n"
            "        border: false,\n"
            "        lockViewport: false,\n"
            "        folders: false\n"
        )

    overlay_markup = ""
    overlay_css = ""
    if overlay_data_uri:
        overlay_markup = (
            f'  <img id="overlay" src="{html.escape(overlay_data_uri, quote=True)}" '
            'alt="source overlay">\n'
        )
        overlay_css = (
            "    #overlay { position: fixed; inset: 0; width: 100%; height: 100%; "
            "object-fit: contain; opacity: 0.5; pointer-events: none; z-index: 1; }\n"
            "    #calc { position: relative; z-index: 0; }\n"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{page_title}</title>
  <style>
    html, body {{ margin: 0; height: 100%; font-family: system-ui, sans-serif; }}
    #calc {{ width: 100%; height: 100vh; }}
{overlay_css}    #error {{ padding: 1rem 1.25rem; background: #fee; color: #800; display: none; }}
  </style>
</head>
<body>
  <div id="error"></div>
{overlay_markup}  <div id="calc"></div>

  <script src="{_API_URL}{html.escape(key, quote=True)}"></script>
  <script>
    const EXPRESSIONS = {expr_json};
    const BOUNDS = {bounds_json};
    window.__EXPRESSIONS__ = EXPRESSIONS;
    window.__BOUNDS__ = BOUNDS;
    window.__RENDER_DONE__ = false;

    if (!window.Desmos) {{
      const box = document.getElementById("error");
      box.style.display = "block";
      box.textContent = "Desmos API script did not load. Provide a real API key via --api-key.";
    }} else {{
      const calc = Desmos.GraphingCalculator(document.getElementById("calc"), {{
{calc_options}      }});
      calc.setMathBounds(BOUNDS);
      calc.setExpressions(EXPRESSIONS);
      window.__CALC__ = calc;
      window.__RENDER_DONE__ = true;
    }}
  </script>
</body>
</html>
"""


def render_viewer_html(
    doc: Document,
    expressions: list[Expression],
    *,
    api_key: str | None = None,
    overlay_data_uri: str | None = None,
    screenshot: bool = False,
) -> str:
    """Return a self-contained viewer page for an IR document."""
    return render_viewer_html_for_bounds(
        doc.coordinate_system.view_bounds,
        expressions,
        title=f"dcomp viewer — {len(expressions)} expressions",
        api_key=api_key,
        overlay_data_uri=overlay_data_uri,
        screenshot=screenshot,
    )


__all__ = ["render_viewer_html", "render_viewer_html_for_bounds"]
