#!/usr/bin/env python
"""Paper Figure 2 (2D section, full width): AUROC against crop size, ResNet-18 vs the rule on the same crop.

    python scripts/model2d/v4_improvement/writeup/fig_cropsize.py

Validation, Red River Gorge and Horseshoe (70 hand points) AUROC per crop size (2, 3, 5, 8, 12 m; 5 seeds each,
identical settings): ResNet-18 (mean of seeds, min-max as a band) and the "terrain above the point" rule on the
same crop; optionally the shared wall-geometry baseline (logistic regression on four wall measurements, the leak test's
group B in ``docs/results/v4/leak_test_v4.json``; one value per panel, it does not depend on the crop). 2-3 m (trained after the first Horseshoe look) drawn lighter;

Writes ``docs/results/model2d/writeup/fig_2d_cropsize.{pdf,png}`` and ``fig_2d_cropsize_numbers.csv``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crag import model2d_train as m2  # noqa: E402

OUT = ROOT / "docs" / "results" / "model2d" / "writeup"
P5 = ROOT / "scripts" / "model2d" / "v4_improvement" / "phase5" / "shortlist_summary.py"
V = "v4_improvement"
CROPS = {  # crop m -> run globs; 5 seeds each, identical settings (Phase 2 crop sweep)
    2: [f"{V}/phase2/2a-crop2m-full_discriminative-s*"],
    3: [f"{V}/phase2/2a-crop3m-full_discriminative-s*"],
    5: [f"{V}/phase2/2a-crop5m-full_discriminative-s*", f"{V}/phase5/5-r18-5m-full_discriminative-s*"],
    8: [f"{V}/phase2/2a-crop8m-full_discriminative-s*"],
    12: [f"{V}/phase0/0c-lr5e-4-wd0.05-full_discriminative-s*", f"{V}/phase5/5-r18-12m-full_discriminative-s*"],
}
EXPLORED: set[int] = set()  # all crops drawn alike (2-3 m are part of the Phase 2 sweep)
HCR_CROPS = {2, 3, 5, 8, 12}
PANELS = [("val", "Validation"), ("rrg", "Red River Gorge (test)"), ("hcr_hand", "Horseshoe (unseen area)")]

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
MODEL, RULE = "#257de0", "#f47230"  # categorical slots 1 and 2
WALL = "#4d4d4d"  # shared baseline, neutral ink
SHOW_WALL = False  # Experiment 1 compares against terrain above only; wall geometry stays in the numbers CSV
LEAK = ROOT / "docs" / "results" / "v4" / "leak_test_v4.json"
LEAK_KEYS = {"val": "val", "rrg": "rrg_test", "hcr_hand": "hcr_climb_vs_nc"}


def wall_geometry() -> dict[str, float]:
    b = json.loads(LEAK.read_text())["group_B"]
    return {k: b[v]["auroc"] for k, v in LEAK_KEYS.items()}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def numbers(sl) -> pd.DataFrame:
    rows = []
    for crop, globs in CROPS.items():
        bars = sl.bar_scores(crop)
        runs = sorted(r for g in globs for r in m2.RUNS_DIR.glob(g) if (r / "predictions_best.csv").exists())
        for run in runs:
            p = pd.read_csv(run / "predictions_best.csv")
            g = sl.groups(p)
            rows.append({"crop_m": crop, "who": "model", "run": run.name, **{k: sl.auroc(g[k]) for k, _ in PANELS}})
        q = pd.read_csv(runs[0] / "predictions_best.csv").drop(columns="score").set_index("sample_id").join(bars).reset_index()
        g = sl.groups(q)
        rows.append({"crop_m": crop, "who": "rule", "run": "terrain_above", **{k: sl.auroc(g[k], "terrain_above") for k, _ in PANELS}})
    d = pd.DataFrame(rows)
    d.loc[~d["crop_m"].isin(HCR_CROPS), "hcr_hand"] = np.nan
    return d


def draw_curves(axes, d: pd.DataFrame, wall: dict[str, float]) -> None:
    crops = sorted(CROPS)
    for ax, (k, title) in zip(axes, PANELS):
        if SHOW_WALL:
            ax.axhline(wall[k], color=WALL, lw=1.1, ls=(0, (6, 1.5, 1, 1.5)), zorder=2.5)
        m = d[d["who"] == "model"].groupby("crop_m")[k].agg(["mean", "min", "max"]).reindex(crops)
        r = d[d["who"] == "rule"].set_index("crop_m")[k].reindex(crops)
        for series, color, ls in [(m["mean"], MODEL, "-"), (r, RULE, (0, (3, 2)))]:
            s = series.dropna()
            main = s[[c not in EXPLORED for c in s.index]]
            expl = s.loc[[c for c in s.index if c in EXPLORED or c == min(main.index, default=99)]]
            ax.plot(main.index, main.values, color=color, lw=2, ls=ls, zorder=3)
            ax.plot(expl.index, expl.values, color=color, lw=1.5, ls=ls, alpha=0.45, zorder=3)
            for c, v in s.items():
                light = c in EXPLORED
                ax.plot(c, v, "o", ms=4.5, color=color, alpha=0.45 if light else 1, mec=SURFACE, mew=1.2, zorder=4)
        band = m.dropna()
        ax.fill_between(band.index, band["min"], band["max"], color=MODEL, alpha=0.13, lw=0, zorder=2)
        ax.axhline(0.5, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left", pad=3)
        ax.set_xticks(crops, [f"{c:g}" for c in crops])
        ax.set_xlim(1.3, 12.7)
        ax.set_ylim(0.40, 0.80)
        ax.set_xlabel("crop side (m)", fontsize=7, color=INK2, labelpad=1)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=6.5, colors=INK2, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if EXPLORED:
            ax.axvspan(1.3, 4, color="#f4f4f4", zorder=0, lw=0)
    axes[0].set_ylabel("AUROC", fontsize=7, color=INK2, labelpad=2)
    if EXPLORED:
        axes[0].text(2.65, 0.415, "explored\nlater", fontsize=5.5, color=INK2, ha="center", va="bottom")
    axes[0].text(12.4, 0.783, "ResNet-18", color=MODEL, fontsize=6.5, ha="right", va="bottom", fontweight="bold")
    axes[0].text(12.4, 0.648, "terrain above (baseline)", color=RULE, fontsize=6.5, ha="right", va="top", fontweight="bold")
    if SHOW_WALL:
        axes[0].text(4.3, wall["val"] + 0.006, "wall geometry", color=WALL, fontsize=6.5, ha="left", va="bottom", fontweight="bold")
    if 8 not in HCR_CROPS:
        axes[2].text(12.4, 0.415, "8 m not\nscored here", fontsize=5.5, color=INK2, ha="right", va="bottom")


def main() -> None:
    sl = _load("phase5_shortlist", P5)
    d = numbers(sl)
    wall = wall_geometry()
    d = pd.concat([d, pd.DataFrame([{"crop_m": np.nan, "who": "wall_geometry", "run": "leak_test_group_B", **wall}])])
    d.to_csv(OUT / "fig_2d_cropsize_numbers.csv", index=False)
    print(d.groupby(["crop_m", "who"])[[k for k, _ in PANELS]].mean().round(3).to_string())
    fig, axb = plt.subplots(1, 3, figsize=(7.1, 2.05), sharey=True, facecolor=SURFACE,
                            gridspec_kw={"wspace": 0.1, "left": 0.07, "right": 0.99, "top": 0.86, "bottom": 0.2})
    draw_curves(list(axb), d, wall)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_2d_cropsize.{ext}", dpi=300, facecolor=SURFACE)
    print(f"-> {OUT / 'fig_2d_cropsize.pdf'}")


if __name__ == "__main__":
    main()
