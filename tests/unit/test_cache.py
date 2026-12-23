from __future__ import annotations

from pathlib import Path

from dcomp.cache import Cache


def test_key_is_deterministic_and_order_independent() -> None:
    a = Cache.key("quantize", ["abc"], {"colors": 12, "epsilon": 1.0})
    b = Cache.key("quantize", ["abc"], {"epsilon": 1.0, "colors": 12})
    c = Cache.key("quantize", ["abc"], {"colors": 13})
    assert a == b
    assert a != c


def test_put_get_clear(tmp_path: Path) -> None:
    cache = Cache(tmp_path / ".cache")
    key = Cache.key("emit", ["abc"], {})
    assert cache.get(key) is None
    path = cache.put(key, {"expressions": 12})
    assert path.exists()
    assert cache.get(key) == {"expressions": 12}
    cache.clear()
    assert cache.get(key) is None
