"""Stage 3 — fit: reduce geometry to the tier's representation.

Tier P uses arc-length resampling capped at ``vertices_per_region`` followed
by Douglas–Peucker at tolerance ``epsilon``. Tiers PL/C preserve/derive cubic
Bézier segments via a segment-merge pass (backend A) or recursive cubic fit
(line-only rings), while also preparing a coarse fill polygon capped at
``vertices_per_region``. A small outward polygon bleed closes anti-aliasing
seams between adjacent fills.
"""

from __future__ import annotations

from dcomp.fit.curves import fit_ring_cubics, offset_closed_polygon
from dcomp.fit.resample import simplify_ring
from dcomp.fit.validate import ring_self_intersects
from dcomp.trace.base import Region, TracedRing
from dcomp.trace.topology import polygon_signed_area

_CURVE_TIERS = {"pl", "curve"}


def _ring_suffix(idx: int) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    suffix = ""
    n = idx
    while n >= 0:
        suffix = letters[n % 26] + suffix
        n = n // 26 - 1
    return suffix


def _region_bbox(rings: list[TracedRing]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for ring in rings:
        points = ring.sampled if ring.sampled is not None else ring.vertices
        for x, y in points:
            xs.append(x)
            ys.append(y)
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def _region_area(rings: list[TracedRing]) -> float:
    outer = sum(r.area_px for r in rings if r.role == "outer")
    holes = sum(r.area_px for r in rings if r.role == "hole")
    return max(0.0, outer - holes)


def _apply_bleed(
    ring: TracedRing,
    *,
    tier: str,
    bleed_px: float,
    region_id: str,
    warnings: list[str],
) -> None:
    if bleed_px <= 0:
        return
    if tier == "polygon":
        original = list(ring.vertices)
        if len(original) < 3:
            return
        bled = offset_closed_polygon(original, bleed_px)
        area = abs(polygon_signed_area(bled))
        if area > 1e-9 and not ring_self_intersects(bled):
            ring.vertices = bled
            ring.area_px = area
        else:
            warnings.append(
                f"fit[{region_id}]: bleed skipped for ring {ring.id} (self-intersection)"
            )
    else:
        if ring.sampled is None or len(ring.sampled) < 3:
            return
        original = list(ring.sampled)
        bled = offset_closed_polygon(original, bleed_px)
        area = abs(polygon_signed_area(bled))
        if area > 1e-9 and not ring_self_intersects(bled):
            ring.sampled = bled
            ring.area_px = area
        else:
            warnings.append(
                f"fit[{region_id}]: bleed skipped for ring {ring.id} (self-intersection)"
            )


def fit_regions(
    regions: list[Region],
    *,
    tier: str = "polygon",
    epsilon: float = 1.0,
    vertices_per_region: int = 48,
    bleed_px: float = 0.0,
) -> tuple[list[Region], list[str]]:
    """Simplify/fit regions in pixel coordinates, then deterministically reindex."""
    if tier == "polyline":
        tier = "pl"
    if tier not in {"polygon", *_CURVE_TIERS}:
        raise ValueError(f"unknown tier: {tier!r}")
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")

    warnings: list[str] = []
    fitted: list[Region] = []

    for region in regions:
        new_rings: list[TracedRing] = []
        for ring in region.rings:
            if tier == "polygon":
                simplified, warning = simplify_ring(
                    ring,
                    epsilon=epsilon,
                    vertices_per_region=vertices_per_region,
                )
            else:
                simplified, warning = fit_ring_cubics(
                    ring,
                    epsilon=epsilon,
                    vertices_per_region=vertices_per_region,
                )
            if warning:
                warnings.append(f"fit[{region.id}]: {warning}")
            if simplified is not None:
                _apply_bleed(
                    simplified,
                    tier=tier,
                    bleed_px=bleed_px,
                    region_id=region.id,
                    warnings=warnings,
                )
                new_rings.append(simplified)

        kept_ids = {ring.id for ring in new_rings}
        filtered: list[TracedRing] = []
        for ring in new_rings:
            if ring.parent is not None and ring.parent not in kept_ids:
                warnings.append(
                    f"fit[{region.id}]: hole {ring.id} dropped with missing parent {ring.parent}"
                )
                continue
            filtered.append(ring)

        outers = [ring for ring in filtered if ring.role == "outer"]
        if not outers:
            warnings.append(f"fit[{region.id}]: region dropped (no outer rings)")
            continue
        for ring in filtered:
            if tier == "polygon":
                ring.area_px = abs(polygon_signed_area(ring.vertices))
            else:
                points = ring.sampled if ring.sampled is not None else ring.vertices
                ring.area_px = abs(polygon_signed_area(points))
        area = _region_area(filtered)
        if area <= 0:
            warnings.append(f"fit[{region.id}]: region dropped (zero area)")
            continue
        region.rings = filtered
        region.area_px = area
        region.bbox_px = _region_bbox([r for r in filtered if r.role == "outer"])
        fitted.append(region)

    # Deterministic reindex: regions by area desc, bbox y, bbox x, old id.
    fitted.sort(key=lambda r: (-r.area_px, r.bbox_px[1], r.bbox_px[0], r.id))

    reindexed: list[Region] = []
    for region_idx, region in enumerate(fitted, start=1):
        new_region_id = f"r{region_idx:04d}"
        # Rings must be ordered outer first, then area descending.
        region.rings.sort(key=lambda r: (0 if r.role == "outer" else 1, -r.area_px, r.id))
        old_ids = [ring.id for ring in region.rings]
        new_ids = [f"{new_region_id}/{_ring_suffix(i)}" for i in range(len(region.rings))]
        id_remap = dict(zip(old_ids, new_ids, strict=True))
        for ring, new_ring_id in zip(region.rings, new_ids, strict=True):
            old_parent = ring.parent
            ring.id = new_ring_id
            ring.parent = id_remap.get(old_parent) if old_parent is not None else None
        region.id = new_region_id
        reindexed.append(region)

    return reindexed, warnings
