from __future__ import annotations

import pytest

from dcomp.evaluate.experiments import e1_candidates, e2_agreement, run_e1


def test_e1_has_twelve_distinct_candidates() -> None:
    candidates = e1_candidates()
    assert len(candidates) == 12
    names = [candidate["name"] for candidate in candidates]
    assert len(set(names)) == 12
    for candidate in candidates:
        assert candidate["description"]
        assert candidate["expressions"]
        assert all({"id", "latex"} <= set(expr) for expr in candidate["expressions"])
    by_name = {candidate["name"]: candidate for candidate in candidates}
    multi = by_name["polygon_multi_lists"]["expressions"][0]["latex"]
    assert "\\operatorname{polygon}" in multi
    assert multi.count("\\left[") == 2


def test_e1_requires_api_key(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="API key"):
        run_e1(tmp_path / "e1", api_key=None)


def _rows(prefix: str, n: int, transform) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append(
            {
                "status": "ok",
                "image": f"img{i % 5}.png",
                "config": {"colors": i},
                "code_version": "0.1.0",
                "metrics": {"ssim": transform(i)},
            }
        )
    return rows


def test_e2_agreement_gate() -> None:
    self_rows = _rows("self", 35, lambda i: 0.5 + 0.01 * i)
    desmos_rows = _rows("desmos", 35, lambda i: 0.45 + 0.01 * i)
    result = e2_agreement(self_rows, desmos_rows)
    assert result["n_matched"] == 35
    assert result["pearson_r"] == pytest.approx(1.0)
    assert result["passed"] is True
    assert result["decision"] == "self-render allowed"

    few = e2_agreement(self_rows[:10], desmos_rows[:10])
    assert few["n_matched"] == 10
    assert few["passed"] is False
    assert "banned" in few["decision"]


def test_e2_detects_disagreement() -> None:
    n = 30
    self_rows = _rows("self", n, lambda i: 0.5 + 0.01 * i)
    desmos_rows = _rows("desmos", n, lambda i: 0.9 - 0.01 * i)
    result = e2_agreement(self_rows, desmos_rows)
    assert result["pearson_r"] == pytest.approx(-1.0)
    assert result["passed"] is False
