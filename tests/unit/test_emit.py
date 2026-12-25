from __future__ import annotations

import copy
from pathlib import Path

import pytest

from dcomp.emit import TierCEmitter, TierPEmitter, TierPlEmitter, emit_document, render_viewer_html
from dcomp.emit.latex import cubic_latex, cubic_power_basis, format_number, polygon_latex
from dcomp.ir.io import document_to_dict, load_document
from dcomp.ir.model import Document
from dcomp.ir.selection import select_tier

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "triangle_ir.json"


def test_format_number_rules() -> None:
    assert format_number(3.0, 3) == "3"
    assert format_number(1.23456, 3) == "1.235"
    assert format_number(-0.0001, 3) == "0"
    assert format_number(5.0, 0) == "5"
    assert format_number(-2.5, 1) == "-2.5"
    assert format_number(-0.0, 3) == "0"
    assert "e" not in format_number(0.00001, 3)


def test_polygon_latex_exact() -> None:
    latex = polygon_latex([(-3, -2), (3, -2), (0, 3)], precision=1)
    assert latex == (
        "\\operatorname{polygon}\\left("
        "\\left(-3,-2\\right),\\left(3,-2\\right),\\left(0,3\\right)\\right)"
    )
    with pytest.raises(ValueError, match="at least 3"):
        polygon_latex([(0, 0), (1, 1)])


def test_tier_p_emits_golden_triangle() -> None:
    doc = load_document(GOLDEN)
    result = emit_document(doc, tier="polygon", precision=3)
    assert len(result.expressions) == 1
    expr = result.expressions[0]
    assert expr.id == "r0001"
    assert expr.color == "#2e3b45"
    assert expr.latex == (
        "\\operatorname{polygon}\\left("
        "\\left(-3,-2\\right),\\left(3,-2\\right),\\left(0,3\\right)\\right)"
    )
    assert result.budget.expressions == 1
    assert result.budget.vertices == 3
    assert result.budget.curves == 0
    assert result.budget.fills == 1
    assert result.budget.estimated_state_bytes > 0
    assert result.text.splitlines()[0].startswith("# dcomp ")
    assert "tier=polygon" in result.text
    assert "# layer r0001 #2e3b45" in result.text
    assert expr.latex in result.text


def test_tier_p_is_deterministic() -> None:
    doc = load_document(GOLDEN)
    first = TierPEmitter(precision=2).emit(doc)
    second = TierPEmitter(precision=2).emit(doc)
    assert first == second


def test_tier_p_one_expression_per_outer_ring() -> None:
    data = copy.deepcopy(document_to_dict(load_document(GOLDEN)))
    ring = copy.deepcopy(data["layers"][0]["rings"][0])
    ring["id"] = "r0001/b"
    ring["area"] = 5.0
    for idx, vertex in enumerate(ring["vertices"]):
        ring["vertices"][idx] = [vertex[0] + 5.0, vertex[1]]
    data["layers"][0]["rings"].append(ring)
    data["layers"][0]["area"] = 20.0
    doc = Document.model_validate(data)

    result = emit_document(doc, tier="polygon", precision=3)
    assert len(result.expressions) == 2
    assert all("\\left[" not in expr.latex for expr in result.expressions)
    assert result.expressions[0].id == "r0001__r01"
    assert result.expressions[1].id == "r0001__r02"
    assert result.expressions[0].color == result.expressions[1].color
    assert result.budget.expressions == 2
    assert result.budget.fills == 2
    assert result.budget.vertices == 6


def test_unsupported_tier_rejected() -> None:
    doc = load_document(GOLDEN)
    with pytest.raises(NotImplementedError, match="text"):
        emit_document(doc, tier="text")


def test_cubic_power_basis_and_latex() -> None:
    p0, c1, c2, p1 = (2.5, -4.0), (1.0, -3.5), (3.0, -1.0), (5.0, 0.0)
    assert cubic_power_basis(p0, c1, c2, p1) == (
        -3.5,
        10.5,
        -4.5,
        2.5,
        -3.5,
        6.0,
        1.5,
        -4.0,
    )
    latex = cubic_latex(p0, c1, c2, p1)
    assert latex == (
        "\\left(-3.5t^{3}+10.5t^{2}-4.5t+2.5,"
        "-3.5t^{3}+6t^{2}+1.5t-4\\right)\\left\\{0\\le t\\le1\\right\\}"
    )


def test_tier_pl_and_curve_emit_fill_plus_cubics() -> None:
    doc = load_document(GOLDEN)
    pl_emitter = TierPlEmitter(precision=2)
    curve_emitter = TierCEmitter(precision=2)
    assert pl_emitter.tier == "pl"
    assert curve_emitter.tier == "curve"
    pl = pl_emitter.emit(doc)
    curve = curve_emitter.emit(doc)
    assert len(pl.expressions) == 1 + 3
    assert len(curve.expressions) == 1 + 3
    assert pl.budget.fills == 1
    assert pl.budget.curves == 3
    assert pl.budget.vertices == 3 + 4 * 3
    assert pl.expressions[0].latex.startswith("\\operatorname{polygon}")
    assert "0\\le t\\le1" in pl.expressions[1].latex
    assert "t" in pl.expressions[1].latex
    assert pl.expressions[1].fill is False
    assert pl.expressions[1].lines is True
    assert pl.text.splitlines()[0].startswith("# dcomp ")
    assert "| 1 layers |" in pl.text
    assert "tier=pl" in pl.text
    assert "tier=curve" in curve.text


def test_tier_selection_heuristic() -> None:
    assert select_tier(4, 100, budget_hint="minimal") == "polygon"
    # E7-lite: PL dominated C, so automatic selection defaults to PL.
    assert select_tier(4, 100) == "pl"
    assert select_tier(12, 400) == "pl"
    # Explicit crossover opt-in remains available for callers that want C.
    assert select_tier(4, 100, crossover=250) == "curve"


def test_viewer_html_inlines_and_key_handling() -> None:
    doc = load_document(GOLDEN)
    result = emit_document(doc, tier="polygon")
    placeholder = render_viewer_html(doc, result.expressions)
    assert "__API_KEY__" in placeholder
    assert "window.__EXPRESSIONS__" in placeholder
    assert "setExpressions(EXPRESSIONS)" in placeholder
    assert "\\operatorname{polygon}" in placeholder
    assert '"left": -10.0' in placeholder

    keyed = render_viewer_html(
        doc, result.expressions, api_key="SECRET123", overlay_data_uri="data:image/png;base64,AAA"
    )
    assert "apiKey=SECRET123" in keyed
    assert "__API_KEY__" not in keyed
    assert '<img id="overlay"' in keyed
    assert "data:image/png;base64,AAA" in keyed
