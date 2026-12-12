#!/usr/bin/env python
"""Paper intro figure (full width): photos of climbable and not-climbable rock, in one row.

    python scripts/model2d/v4_improvement/writeup/fig_rock_examples.py

Reads ``docs/results/model2d/writeup/photos/climbable_*.jpg`` and ``unclimbable_*.jpg`` (sorted by name), can blur
people's heads (``BLUR``, empty by default), centre-crops each photo to the same portrait aspect, letters the panels, and labels the two groups.
Writes ``docs/results/model2d/writeup/fig_intro_rock_examples.{pdf,png}``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "docs" / "results" / "model2d" / "writeup"
PHOTOS = OUT / "photos"
ASPECT = 3 / 4  # width / height of every panel
LETTERS = "abcdefghijkl"
GROUPS = [("climbable", "Climbable"), ("unclimbable", "Not climbable")]
INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
# people's heads to blur, as (centre x, centre y, radius) in the original photo's pixels
BLUR: dict[str, list[tuple[int, int, int]]] = {}  # off: faces are not recognisable at figure size


def blur_people(im: Image.Image, name: str) -> Image.Image:
    spots = BLUR.get(name, [])
    if not spots:
        return im
    blurred = im.filter(ImageFilter.GaussianBlur(14))
    mask = Image.new("L", im.size, 0)
    draw = ImageDraw.Draw(mask)
    for cx, cy, r in spots:
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    return Image.composite(blurred, im, mask.filter(ImageFilter.GaussianBlur(4)))


def load(path: Path) -> Image.Image:
    im = blur_people(Image.open(path).convert("RGB"), path.name)
    w, h = im.size
    if w / h > ASPECT:  # too wide: trim the sides
        nw = int(h * ASPECT)
        im = im.crop(((w - nw) // 2, 0, (w + nw) // 2, h))
    else:  # too tall: trim top and bottom
        nh = int(w / ASPECT)
        im = im.crop((0, (h - nh) // 2, w, (h + nh) // 2))
    return im.resize((600, int(600 / ASPECT)), Image.LANCZOS)


def main() -> None:
    groups = [(label, sorted(PHOTOS.glob(f"{key}_*.jpg"))) for key, label in GROUPS]
    groups = [(label, files) for label, files in groups if files]
    n = sum(len(f) for _, f in groups)
    gap = 0.35  # extra space between groups, in panel widths
    width_units = n + gap * (len(groups) - 1)
    fig_w = 7.1
    panel_w = fig_w * 0.985 / width_units
    fig_h = panel_w / ASPECT + 0.30
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=SURFACE)
    x = 0.0075
    k = 0
    top = 1 - 0.27 / fig_h
    for label, files in groups:
        x0 = x
        for f in files:
            ax = fig.add_axes([x, 0.01, panel_w / fig_w * 0.97, top - 0.01])
            ax.imshow(load(f))
            ax.set_axis_off()
            ax.text(0.04, 0.97, f"({LETTERS[k]})", transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
                    color=INK, fontweight="bold", bbox={"boxstyle": "round,pad=0.2", "fc": SURFACE, "ec": "none", "alpha": 0.85})
            k += 1
            x += panel_w / fig_w
        x1 = x - panel_w / fig_w * 0.03
        fig.add_artist(plt.Line2D([x0, x1], [top + 0.06 / fig_h, top + 0.06 / fig_h], color=INK2, lw=0.8, transform=fig.transFigure))
        fig.text((x0 + x1) / 2, top + 0.09 / fig_h, label, ha="center", va="bottom", fontsize=8, color=INK, fontweight="bold")
        x += gap * panel_w / fig_w
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_intro_rock_examples.{ext}", dpi=300, facecolor=SURFACE)
    print(f"-> {OUT / 'fig_intro_rock_examples.pdf'} ({n} photos)")


if __name__ == "__main__":
    main()
