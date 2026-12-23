#!/usr/bin/env python3
"""Build the pre-registered M0 sample corpus (10 images, max_side=640).

The list is fixed here so later tuning cannot quietly swap in flattering
images. Re-running this script reproduces the same files and manifest.

Sources:
  - scikit-image bundled data (BSD-3-Clause package; individual image licenses
    noted in skimage docs): astronaut, logo, horse, brick, camera, text, moon
  - Lorem Picsum / Unsplash photos, fetched at 640 px wide (ids 10 and 1015)
  - Two deterministic synthetic/derived images: low-contrast camera, bold graphic
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import skimage.data as skdata
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "samples"
MAX_SIDE = 640


def _save(img: Image.Image, filename: str) -> tuple[int, int, str]:
    if max(img.size) > MAX_SIDE:
        scale = MAX_SIDE / max(img.size)
        size = (round(img.width * scale), round(img.height * scale))
        img = img.resize(size, Image.Resampling.LANCZOS)
    path = OUT / filename
    img.save(path, format="PNG", optimize=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return img.width, img.height, digest


def _fetch(url: str, fallback: Path) -> Image.Image:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dcomp-corpus/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    except Exception as exc:  # pragma: no cover - network fallback
        if fallback.exists():
            print(f"warning: could not fetch {url} ({exc}); using existing {fallback.name}")
            return Image.open(fallback).convert("RGB")
        raise


def _build_graphic() -> Image.Image:
    img = Image.new("RGB", (640, 640), "#f3eee2")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 639, 639], outline="#111111", width=18)
    draw.ellipse([80, 80, 340, 340], fill="#d1362b", outline="#111111", width=10)
    draw.rectangle([300, 230, 590, 470], fill="#1c4f8a", outline="#111111", width=10)
    draw.polygon([(150, 560), (360, 350), (570, 560)], fill="#f2b31a", outline="#111111")
    draw.line([(80, 560), (560, 80)], fill="#111111", width=14)
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []

    def add(
        stem: str,
        category: str,
        img: Image.Image,
        source: str,
        license_: str,
        notes: str,
    ) -> None:
        filename = f"{stem}.png"
        w, h, sha = _save(img, filename)
        entries.append(
            {
                "id": stem,
                "file": f"assets/samples/{filename}",
                "category": category,
                "width_px": w,
                "height_px": h,
                "sha256": sha,
                "source": source,
                "license": license_,
                "notes": notes,
            }
        )
        print(f"  {filename:16} {category:22} {w}x{h}")

    print(f"writing corpus to {OUT}")

    # 1. portrait — real portrait, textured skin/background
    add(
        "portrait",
        "portrait",
        Image.fromarray(skdata.astronaut()),
        "scikit-image data.astronaut()",
        "Public domain (NASA)",
        "Eileen Collins portrait; canonical face/portrait case.",
    )

    # 2. logo/mark — flat graphic mark, few colors
    add(
        "logo",
        "logo/mark",
        Image.fromarray(skdata.logo()).convert("RGB"),
        "scikit-image data.logo()",
        "BSD-3-Clause (scikit-image)",
        "Scikit-image project logo; flat shapes, few colors.",
    )

    # 3. landscape — natural scene
    add(
        "landscape",
        "landscape",
        _fetch("https://picsum.photos/id/10/640/427", OUT / "landscape.png"),
        "Lorem Picsum id=10 (Paul Jarvis, Unsplash 6J--NXulQCs)",
        "Unsplash License",
        "Forest/lake landscape with smooth gradients and foliage.",
    )

    # 4. line art — synthetic outline of the scikit-image horse mask
    mask = ~skdata.horse()  # horse is False; background is True
    edge = ndimage.binary_dilation(mask, iterations=1) & ~ndimage.binary_erosion(mask, iterations=1)
    lineart = np.where(edge, 0, 255).astype(np.uint8)
    add(
        "lineart",
        "line art",
        Image.fromarray(lineart, mode="L"),
        "derived from scikit-image data.horse()",
        "CC0 / public domain (scikit-image data)",
        "Black outline on white; binary silhouette turned into line art.",
    )

    # 5. busy texture — many small high-frequency details
    add(
        "texture",
        "busy texture",
        Image.fromarray(skdata.brick(), mode="L"),
        "scikit-image data.brick()",
        "CC0 / public domain (scikit-image data)",
        "Grayscale brick wall; high-frequency repeating texture.",
    )

    # 6. low contrast — real scene with contrast compressed into [107, 158]
    cam = skdata.camera().astype(np.float32)
    low = np.clip(107 + (cam / 255.0) * (158 - 107), 0, 255).astype(np.uint8)
    add(
        "lowcontrast",
        "low contrast",
        Image.fromarray(low, mode="L"),
        "derived from scikit-image data.camera()",
        "CC0 / public domain (scikit-image data)",
        "Cameraman with intensity range compressed to [107, 158].",
    )

    # 7. high-contrast graphic — bold flat poster shapes
    add(
        "graphic",
        "high-contrast graphic",
        _build_graphic(),
        "synthetic (scripts/make_sample_corpus.py)",
        "CC0",
        "Bold red/blue/yellow/black flat shapes on off-white.",
    )

    # 8. text-heavy — scanned text lines
    add(
        "text",
        "text-heavy",
        Image.fromarray(skdata.text(), mode="L"),
        "scikit-image data.text()",
        "CC0 / public domain (scikit-image data)",
        "Scanned page of small text; tests text-like clutter (out of v1 scope to solve).",
    )

    # 9. near-monochrome — natural grayscale lunar scene
    add(
        "monochrome",
        "near-monochrome",
        Image.fromarray(skdata.moon(), mode="L"),
        "scikit-image data.moon()",
        "Public domain (NASA)",
        "Lunar surface; grayscale with low color diversity.",
    )

    # 10. wide aspect — 640x213 wide crop
    add(
        "wide",
        "wide aspect",
        _fetch("https://picsum.photos/id/1015/640/213", OUT / "wide.png"),
        "Lorem Picsum id=1015 (Alexey Topolyanskiy, Unsplash -oWyJoSqBRM)",
        "Unsplash License",
        "River valley in a ~3:1 wide aspect ratio.",
    )

    manifest = {
        "corpus_version": 1,
        "pre_registered": "2026-12-22",
        "max_side": MAX_SIDE,
        "count": len(entries),
        "images": entries,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'manifest.json'} ({len(entries)} images)")


if __name__ == "__main__":
    main()
