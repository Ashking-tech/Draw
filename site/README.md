# dcomp landing page

Static scrapbook-style landing page for the Desmos Compiler. No build step, no dependencies, no tracking.

## Run it

From the repository root (`draw/`), start any static server:

```bash
python3 -m http.server 8000
# open http://localhost:8000/site/
```

Or open `site/index.html` directly in a browser. Fonts and styles load from local files.

The "Read the spec" and footer links point at the Markdown docs in `../docs/` and `../README.md`. Serving from the repository root (or opening the file directly) keeps those links working.

## Files

```
site/
├── index.html          # markup, inline SVG artwork, chart
├── styles.css          # scrapbook system, responsive rules, motion
├── script.js           # demo playback, scroll reveals
└── assets/fonts/       # self-hosted Inter Tight, Caveat, JetBrains Mono
```

## Notes

- The chart and video card are illustrative sample targets from the spec, labelled as such. They are not measured results.
- The video card is a small interactive demo: press play to draw the sample curve while the expression count and SSIM counters advance.
- Motion respects `prefers-reduced-motion`.
