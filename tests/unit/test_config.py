from __future__ import annotations

from pathlib import Path

import pytest

from dcomp.config import RunConfig, load_config, resolve_config


def test_defaults_and_metadata_subset() -> None:
    cfg = RunConfig()
    meta = cfg.to_metadata_config()
    assert set(meta) == {
        "colors",
        "epsilon",
        "tier",
        "vertices_per_region",
        "trace_backend",
        "fill_opacity",
        "seed",
    }
    assert meta["tier"] == "polygon"
    assert cfg.max_side == 640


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
        ({"colors": 1}, "colors"),
        ({"epsilon": 0}, "epsilon"),
        ({"tier": "text"}, "tier"),
        ({"vertices_per_region": 2}, "vertices_per_region"),
        ({"fill_opacity": 1.5}, "fill_opacity"),
        ({"trace_backend": "magic"}, "trace_backend"),
    ],
)
def test_invalid_values_rejected(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RunConfig(**kwargs)  # type: ignore[arg-type]
