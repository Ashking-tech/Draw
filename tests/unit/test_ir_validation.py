from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dcomp.ir.io import document_to_dict, load_document
from dcomp.ir.model import Document

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "triangle_ir.json"


def valid_dict() -> dict[str, Any]:
    return copy.deepcopy(document_to_dict(load_document(GOLDEN)))


def rejects(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Document.model_validate(data)


def test_valid_cubic_segment_accepted() -> None:
    data = valid_dict()
    seg = data["layers"][0]["rings"][0]["segments"][2]
    seg.update({"kind": "cubic", "c1": [-0.5, 3.0], "c2": [-2.0, 0.0]})
    assert Document.model_validate(data).ir_version == "1.0"


def test_extra_field_rejected() -> None:
    data = valid_dict()
    data["unexpected"] = True
    rejects(data)

    data = valid_dict()
    data["layers"][0]["rings"][0]["segments"][0]["typo"] = 1
    rejects(data)


def test_cubic_requires_control_points() -> None:
    data = valid_dict()
    data["layers"][0]["rings"][0]["segments"][0] = {
        "kind": "cubic",
        "v0": 0,
        "v1": 1,
    }
    rejects(data)


def test_line_forbids_control_points() -> None:
    data = valid_dict()
    data["layers"][0]["rings"][0]["segments"][0]["c1"] = [0.0, 0.0]
    rejects(data)


def test_non_finite_coordinate_rejected() -> None:
    data = valid_dict()
    data["layers"][0]["rings"][0]["vertices"][0][0] = float("nan")
    rejects(data)


def test_segment_indices_must_follow_traversal_order() -> None:
    data = valid_dict()
    data["layers"][0]["rings"][0]["segments"][0] = {"kind": "line", "v0": 1, "v1": 0}
    rejects(data)


def test_ring_must_be_sorted_outer_first_then_area_descending() -> None:
    data = valid_dict()
    ring = data["layers"][0]["rings"][0]
    bigger = copy.deepcopy(ring)
    bigger["id"] = "r0001/z"
    bigger["area"] = 5.0
    # big outer (15) then smaller outer (5): valid
    data["layers"][0]["rings"] = [ring, bigger]
    Document.model_validate(data)
    # reversed: invalid
    data["layers"][0]["rings"] = [bigger, ring]
    rejects(data)


def test_hole_requires_existing_parent() -> None:
    data = valid_dict()
    ring = data["layers"][0]["rings"][0]
    ring["role"] = "hole"
    ring["parent"] = None
    rejects(data)

    ring["parent"] = "missing"
    rejects(data)


def test_outer_with_parent_rejected() -> None:
    data = valid_dict()
    data["layers"][0]["rings"][0]["parent"] = "r0001/a"
    rejects(data)


def test_duplicate_layer_ids_rejected() -> None:
    data = valid_dict()
    second = copy.deepcopy(data["layers"][0])
    second["z"] = 1
    second["rings"][0]["id"] = "r0001/b"
    data["layers"].append(second)
    rejects(data)


def test_layers_must_be_deterministically_sorted() -> None:
    data = valid_dict()
    second = copy.deepcopy(data["layers"][0])
    second["id"] = "r0002"
    second["z"] = -1
    second["rings"][0]["id"] = "r0002/a"
    data["layers"].append(second)
    rejects(data)

    data["layers"].reverse()
    Document.model_validate(data)


def test_bad_bbox_and_view_bounds_rejected() -> None:
    data = valid_dict()
    data["layers"][0]["bbox"] = [3.0, -2.0, -3.0, 3.0]
    rejects(data)

    data = valid_dict()
    data["coordinate_system"]["view_bounds"]["left"] = 10.0
    rejects(data)


def test_bad_source_digest_rejected() -> None:
    data = valid_dict()
    data["metadata"]["source"]["sha256"] = "not-a-digest"
    rejects(data)
