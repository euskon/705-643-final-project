#!/usr/bin/env python
"""Phase 4 figure - Horseshoe vs each training area on six survey / terrain measures (median and quartiles).

    python scripts/model2d/v4_improvement/phase4/lidar_figure.py

Reads ``docs/results/model2d/v4_improvement/phase4/lidar_samples.csv`` (from ``lidar_diagnostics.py``)
and writes ``fig_lidar_by_area.png`` next to it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
DOCS = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase4"
HCR = "horseshoe-canyon-ranch"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e4e3df", "#ffffff"
HIGHLIGHT, OTHER = "#f47230", "#257de0"  # categorical slots 2 and 1 of the dataviz default palette
PANELS = [("returns_per_m2", "LiDAR returns per m²", "survey"), ("frac_filled", "share of cells with filled-in height", "survey"),
          ("frac_no_return", "share of cells with no return", "survey"), ("slope_mean", "mean slope (°)", "terrain"),
          ("frac_steep", "share of steep cells (> 45°)", "terrain"), ("terrain_above", "terrain above the point (0-1)", "terrain")]
NAMES = {HCR: "Horseshoe (test only)", "red-river-gorge": "Red River Gorge", "leavenworth": "Leavenworth", "the-gunks": "The Gunks",
         "red-rocks": "Red Rocks", "tahquitz-suicide-rocks": "Tahquitz", "saint-george": "Saint George", "lake-tahoe": "Lake Tahoe",
         "other areas (< 30 each)": "3 small areas"}


def main() -> None:
    d = pd.read_csv(DOCS / "lidar_samples.csv")
    n = d.groupby("area").size()
    order = [HCR] + [a for a in n.drop(HCR).sort_values(ascending=False).index]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), facecolor=SURFACE, sharey=True, gridspec_kw={"wspace": 0.12, "hspace": 0.45})
    for ax, (m, title, kind) in zip(axes.flat, PANELS):
        for y, a in enumerate(order):
            v = d.loc[d["area"] == a, m].dropna()
            c = HIGHLIGHT if a == HCR else OTHER
            ax.plot([v.quantile(0.25), v.quantile(0.75)], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(v.median(), y, "o", ms=8, color=c, mec=SURFACE, mew=2, zorder=3)
        rest = d.loc[d["area"] != HCR, m].median()
        ax.axvline(rest, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.set_title(f"{title}\n({kind})", fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if m == "returns_per_m2":
            ax.set_xscale("log")
            ax.set_xticks([3, 10, 30]), ax.set_xticklabels(["3", "10", "30"])
    axes[0, 0].set_yticks(range(len(order)), [f"{NAMES.get(a, a)} ({n[a]})" for a in order])
    axes[0, 0].invert_yaxis()
    for ax in axes[:, 0]:
        for t in ax.get_yticklabels():
            if t.get_text().startswith("Horseshoe"):
                t.set_color(HIGHLIGHT), t.set_fontweight("bold")
    fig.suptitle("Horseshoe vs the training areas, on the 12 m crop the reference model sees\n"
                 "dot = median, bar = middle half of samples, dashed line = median of all non-Horseshoe samples; (n) = samples",
                 fontsize=9.5, color=INK, x=0.06, ha="left")
    fig.subplots_adjust(left=0.16, right=0.98, top=0.84, bottom=0.06)
    out = DOCS / "fig_lidar_by_area.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
