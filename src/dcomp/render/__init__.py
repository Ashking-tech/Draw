"""Stage 6 — render: IR -> pixels (fast self-render and Desmos screenshot)."""

from __future__ import annotations

from dcomp.render.desmos_api import (
    desmos_available,
    render_desmos,
    render_desmos_html,
)
from dcomp.render.selfrender import (
    render_self,
    render_self_array,
    save_self_render,
)

__all__ = [
    "desmos_available",
    "render_desmos",
    "render_desmos_html",
    "render_self",
    "render_self_array",
    "save_self_render",
]
