from __future__ import annotations

from pathlib import Path

import pytest

from dcomp.config import RunConfig, load_config, resolve_config


def test_defaults_and_metadata_subset() -> None:
    cfg = RunConfig()
    meta = cfg.to_metadata_config()
    assert set(meta) == {
        "output_mode",
        "line_threshold",
        "stroke_width",
        "colors",
        "epsilon",
        "tier",
        "vertices_per_region",
        "trace_backend",
        "fill_opacity",
        "bleed_px",
        "pl_top_layers",
        "max_expressions",
        "max_vertices",
        "seed",
    }
    assert cfg.output_mode == "line"
    assert cfg.line_threshold == 0
    assert cfg.stroke_width == 1.5
    assert meta["tier"] == "polygon"
    assert cfg.fill_opacity == 1.0
    assert cfg.bleed_px == 0.0
    assert cfg.pl_top_layers == 4
    assert cfg.max_expressions == 5000
    assert cfg.max_vertices == 70000
    assert cfg.max_side == 640
    assert RunConfig(tier="polyline").tier == "pl"


def test_load_yaml_and_unknown_key(tmp_path: Path) -> None:
    good = tmp_path / "good.yaml"
    good.write_text("colors: 8\nepsilon: 0.7\ntier: curve\n", encoding="utf-8")
    cfg = load_config(good)
    assert cfg.colors == 8
    assert cfg.epsilon == 0.7
    assert cfg.tier == "curve"

    bad = tmp_path / "bad.yaml"
    bad.write_text("colour: 8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config keys: colour"):
        load_config(bad)


def test_precedence_cli_over_yaml_over_defaults(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("colors: 16\nepsilon: 2.0\n", encoding="utf-8")
    cfg = resolve_config(
        config_path=path,
        overrides={"colors": 6, "epsilon": None, "tier": "polygon"},
    )
    assert cfg.colors == 6  # CLI wins
    assert cfg.epsilon == 2.0  # None ignored, YAML stays
    assert cfg.tier == "polygon"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"output_mode": "sketch"}, "output_mode"),
        ({"line_threshold": 256}, "line_threshold"),
        ({"stroke_width": 0.0}, "stroke_width"),
        ({"colors": 1}, "colors"),
        ({"epsilon": 0}, "epsilon"),
        ({"tier": "text"}, "tier"),
        ({"vertices_per_region": 2}, "vertices_per_region"),
        ({"fill_opacity": 1.5}, "fill_opacity"),
        ({"bleed_px": -0.1}, "bleed_px"),
        ({"pl_top_layers": 0}, "pl_top_layers"),
        ({"max_expressions": 0}, "max_expressions"),
        ({"max_vertices": 2}, "max_vertices"),
        ({"trace_backend": "magic"}, "trace_backend"),
    ],
)
def test_invalid_values_rejected(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RunConfig(**kwargs)  # type: ignore[arg-type]
