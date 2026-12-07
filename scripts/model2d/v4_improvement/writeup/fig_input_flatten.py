#!/usr/bin/env python
"""Paper Figure 1 (2D section, one column): (a) what the model sees, (b) the flattening test's inputs.

    python scripts/model2d/v4_improvement/writeup/fig_input_flatten.py [--sample SAMPLE_ID]

(a) One climbable Red River Gorge test sample: height of the 12 m crop and the two gradient channels the model
    receives, with the 2.5 m disc around the point and the line between the uphill and downhill halves.
(b) The same input as slope (steepness from the two gradient channels), intact and with each region flattened:
    the flattening test sets both gradient channels to 0 (flat ground) in that region and re-scores the model
    (``scripts/model2d/v4_improvement/phase1/saliency.py: flattened_scores``; same masks).

Writes ``docs/results/model2d/writeup/fig_2d_input_flatten.{pdf,png}`` (both panels) and each panel alone:
``fig_2d_input.{pdf,png}`` (a; paper Figure 2) and ``fig_2d_flatten.{pdf,png}`` (b; appendix).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from crag import model2d_saliency as sal  # noqa: E402
from crag import model2d_train as m2  # noqa: E402
from crag.model2d_raster import CHANNELS  # noqa: E402

OUT = ROOT / "docs" / "results" / "model2d" / "writeup"
REF = "v4_improvement/phase0/0c-lr5e-4-wd0.05-full_discriminative-s0"
SAMPLE = "osm:node/7414697915"  # the same sample as before; a typical climbable wall-foot point
CENTRE_M = 2.5
FLATTENED = [("none", "intact"), ("centre", "point's\n2.5 m disc"), ("uphill", "uphill\nhalf"),
             ("downhill", "downhill\nhalf"), ("outside", "all beyond\n2.5 m")]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
DIV = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b52b2c"])


def draw_input(axes, full: np.ndarray, res: float) -> None:
    n, k = full.shape[-1], int(round(12 / res))
    a = (n - k) // 2
    dem = full[a : a + k, a : a + k]
    gy, gx = np.gradient(dem, res)  # rows run north -> south
    ge, gn = gx, -gy
    ue, un = sal.uphill_direction(full[None], res)[0]  # the direction the flattening test uses
    ext = [-6, 6, -6, 6]
    panels = [(dem - dem.min(), "Height (m)", "Greys_r", None), (ge, "East gradient", DIV, 4.0), (gn, "North gradient", DIV, 4.0)]
    for ax, (img, title, cmap, lim) in zip(axes, panels):
        kw = {"vmin": -lim, "vmax": lim} if lim else {}
        im = ax.imshow(img, cmap=cmap, extent=ext, origin="upper", interpolation="nearest", **kw)
        ax.plot(0, 0, "+", color="#ffffff" if lim is None else INK, ms=6, mew=1.4, zorder=5)
        ax.set_title(title, fontsize=6.5, color=INK, pad=2)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        cb = plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.07, pad=0.04, aspect=11)
        cb.ax.tick_params(labelsize=5.5, colors=INK2, length=1.5, pad=1)
        cb.outline.set_visible(False)
        if lim:
            cb.set_ticks([-lim, 0, lim])
    h = axes[0]
    t = np.linspace(0, 2 * np.pi, 100)
    h.plot(2.5 * np.cos(t), 2.5 * np.sin(t), color="#00b894", lw=1.3, zorder=4)  # slot 3
    px, py = -un, ue  # dividing line, at right angles to uphill
    h.plot([-8 * px, 8 * px], [-8 * py, 8 * py], color="#ffffff", lw=1, ls=(0, (3, 2)), zorder=4)
    h.set_xlim(-6, 6), h.set_ylim(-6, 6)
    h.annotate("", xy=(4.6 * ue, 4.6 * un), xytext=(0.4 * ue, 0.4 * un),
               arrowprops={"arrowstyle": "-|>", "color": "#f2a600", "lw": 1.4, "mutation_scale": 7}, zorder=5)  # slot 4
    h.text(4.9 * ue, 4.9 * un, "uphill", fontsize=5.5, color=INK, ha="center", va="center",
           bbox={"boxstyle": "round,pad=0.15", "fc": "#ffffff", "ec": "none", "alpha": 0.85}, zorder=6)


def draw_flattened(axes, full: np.ndarray, res: float) -> None:
    n, k = full.shape[-1], int(round(12 / res))
    a = (n - k) // 2
    dem = full[a : a + k, a : a + k]
    gy, gx = np.gradient(dem, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    u = sal.uphill_direction(full[None], res)
    e, nn = sal.pixel_offsets(k, res)
    up = sal.uphill_mask(u, k, res)[0]
    centre = np.hypot(e, nn) <= CENTRE_M
    masks = {"none": np.zeros_like(centre), "centre": centre, "uphill": up, "downhill": ~up, "outside": ~centre}
    t = np.linspace(0, 2 * np.pi, 100)
    ue, un = u[0]
    for ax, (key, label) in zip(axes, FLATTENED):
        img = np.where(masks[key], 0.0, slope)
        im = ax.imshow(img, cmap="Greys", vmin=0, vmax=90, extent=[-6, 6, -6, 6], origin="upper", interpolation="nearest")
        if key != "none":  # outline the flattened region
            ax.contour(np.flipud(masks[key].astype(float)), levels=[0.5], extent=[-6, 6, -6, 6], colors="#00b894", linewidths=1.0)
        ax.plot(0, 0, "+", color="#f2a600", ms=5, mew=1.3)
        ax.set_title(label, fontsize=6, color=INK, pad=2, linespacing=0.95)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=SAMPLE)
    args = ap.parse_args()
    cfg, pipe, _ = m2.load_run(m2.RUNS_DIR / REF, "cpu")
    images, index, _ = m2.load_data(cfg)
    full = images[index.set_index("sample_id").loc[args.sample, "row"]][CHANNELS.index("dem")].astype(float)

    fig = plt.figure(figsize=(3.4, 2.75), facecolor=SURFACE)
    top = fig.add_gridspec(1, 3, left=0.02, right=0.98, top=0.93, bottom=0.40, wspace=0.12)
    axa = [fig.add_subplot(top[i]) for i in range(3)]
    bot = fig.add_gridspec(1, 5, left=0.02, right=0.87, top=0.25, bottom=0.02, wspace=0.08)
    axb = [fig.add_subplot(bot[i]) for i in range(5)]
    draw_input(axa, full, pipe.res_m)
    im = draw_flattened(axb, full, pipe.res_m)
    cax = fig.add_axes([0.895, 0.03, 0.018, 0.21])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 45, 90])
    cb.ax.tick_params(labelsize=5.5, colors=INK2, length=1.5, pad=1)
    cb.outline.set_visible(False)
    cb.set_label("slope (°)", fontsize=5.5, color=INK2, labelpad=1)
    fig.text(0.02, 0.985, "(a) Model input: one climbable point (+), 12 m crop", fontsize=7, color=INK, fontweight="bold", va="top")
    fig.text(0.02, 0.35, "(b) Flattening test: one region set to flat ground", fontsize=7, color=INK,
             fontweight="bold", va="top")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_2d_input_flatten.{ext}", dpi=300, facecolor=SURFACE)
    print(f"-> {OUT / 'fig_2d_input_flatten.pdf'}")
    plt.close(fig)

    # The two panels on their own: (a) is the paper's Figure 2, (b) goes to the appendix.
    fa = plt.figure(figsize=(3.4, 1.5), facecolor=SURFACE)
    ga = fa.add_gridspec(1, 3, left=0.02, right=0.98, top=0.93, bottom=0.12, wspace=0.12)
    draw_input([fa.add_subplot(ga[i]) for i in range(3)], full, pipe.res_m)
    fb = plt.figure(figsize=(3.4, 0.95), facecolor=SURFACE)
    gb = fb.add_gridspec(1, 5, left=0.02, right=0.87, top=0.80, bottom=0.04, wspace=0.08)
    imb = draw_flattened([fb.add_subplot(gb[i]) for i in range(5)], full, pipe.res_m)
    cb = fb.colorbar(imb, cax=fb.add_axes([0.895, 0.10, 0.018, 0.66]))
    cb.set_ticks([0, 45, 90])
    cb.ax.tick_params(labelsize=5.5, colors=INK2, length=1.5, pad=1)
    cb.outline.set_visible(False)
    cb.set_label("slope (°)", fontsize=5.5, color=INK2, labelpad=1)
    for f, name in [(fa, "fig_2d_input"), (fb, "fig_2d_flatten")]:
        for ext in ("pdf", "png"):
            f.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor=SURFACE)
        print(f"-> {OUT / (name + '.pdf')}")


if __name__ == "__main__":
    main()
