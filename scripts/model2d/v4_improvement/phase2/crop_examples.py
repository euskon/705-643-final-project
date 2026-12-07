#!/usr/bin/env python
"""Phase 2 - what the network actually sees at each crop size, before and after the resize to 224 pixels.

    python scripts/model2d/v4_improvement/phase2/crop_examples.py

For two Red River Gorge test samples (one climbable, one not), uses each crop size's trained pipeline
(seed 0) to build the validation / test input exactly as the model gets it: centred crop -> slope
channels -> normalisation -> bilinear resize to the network's input size (``Model2D.forward``).
Shows slope size (sqrt(east^2 + north^2) of the normalised input) before and after the resize,
plus the stored 20 m height image with each crop outlined.
Writes ``docs/results/model2d/v4_improvement/phase2/fig_crop_resize.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from crag import model2d_train as m2
from crag.model2d_raster import CHANNELS

OUT = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase2" / "fig_crop_resize.png"
RUNS = {2: "phase2/2a-crop2m", 3: "phase2/2a-crop3m", 5: "phase2/2a-crop5m", 8: "phase2/2a-crop8m", 12: "phase0/0c-lr5e-4-wd0.05"}
INK, INK2, SURFACE = "#2b2b29", "#6b6b67", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#6da7ec", "#256abf", "#104281"])
BOX = "#eb6834"


def pick(index: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """A confidently right climbable and not-climbable Red River Gorge test sample (12 m model, seed 0)."""
    p = pred[(pred["split"] == "test") & (pred["slug"] == "red-river-gorge")]
    ids = [p[p["label"] == 1].nlargest(1, "score")["sample_id"].iloc[0], p[p["label"] == 0].nsmallest(1, "score")["sample_id"].iloc[0]]
    return index.set_index("sample_id").loc[ids].reset_index()


def main() -> None:
    dev = "cpu"
    pipes = {}
    for crop, stem in RUNS.items():
        run = m2.RUNS_DIR / "v4_improvement" / f"{stem}-full_discriminative-s0"
        cfg, pipe, model = m2.load_run(run, dev)
        pipes[crop] = (pipe, model.input_size)
    images, index, _ = m2.load_data(cfg)
    pred = pd.read_csv(m2.RUNS_DIR / "v4_improvement" / f"{RUNS[12]}-full_discriminative-s0" / "predictions_best.csv")
    samples = pick(index, pred)
    stored = torch.from_numpy(np.ascontiguousarray(images[samples["row"].to_numpy()])).float()

    cols = len(RUNS) + 1
    fig, axes = plt.subplots(4, cols, figsize=(2.3 * cols, 9.6), facecolor=SURFACE,
                             gridspec_kw={"hspace": 0.45, "wspace": 0.25})
    for s, row in samples.iterrows():
        top, bottom = axes[2 * s], axes[2 * s + 1]
        dem = stored[s, CHANNELS.index("dem")].numpy()
        top[0].imshow(dem, cmap=SEQ, extent=(-10, 10, -10, 10))
        for crop in RUNS:
            top[0].add_patch(Rectangle((-crop / 2, -crop / 2), crop, crop, fill=False, lw=1, ec=BOX))
        top[0].plot(0, 0, "+", color=INK, ms=7)
        top[0].set_title("stored 20 m height\n(40 × 40 px, boxes = crops)", fontsize=7.5, color=INK)
        kind = "climbable" if row["label"] == 1 else "not climbable"
        top[0].set_ylabel(f"{kind}\nbefore resize", fontsize=8.5, color=INK)
        bottom[0].set_ylabel("after resize\n(what the network sees)", fontsize=8.5, color=INK)
        bottom[0].axis("off")
        with torch.no_grad():
            ins = {c: p(stored[s : s + 1]) for c, (p, _) in pipes.items()}
            outs = {c: F.interpolate(x, size=(n, n), mode="bilinear", align_corners=False) for (c, x), (_, n) in zip(ins.items(), pipes.values())}
        vmax = max(float(torch.linalg.vector_norm(x[0], dim=0).max()) for x in ins.values())
        for j, crop in enumerate(RUNS, start=1):
            for ax, x, label in ((top[j], ins[crop], "before"), (bottom[j], outs[crop], "after")):
                mag = torch.linalg.vector_norm(x[0], dim=0).numpy()
                h = crop / 2
                ax.imshow(mag, cmap=SEQ, vmin=0, vmax=vmax, extent=(-h, h, -h, h))
                ax.plot(0, 0, "+", color=BOX, ms=6)
                k = mag.shape[-1]
                ax.set_title(f"{crop:g} m: {k} × {k} px" + (f"\n{crop / k * 100:.0f} cm per px" if label == "before" else f"\n{crop / k * 100:.1f} cm per px"),
                             fontsize=7.5, color=INK)
        for ax in [*top, *bottom]:
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#e4e3df")
    fig.suptitle("Model input (slope size) at each crop size, before and after the bilinear resize to 224 × 224\n"
                 "Same colour scale within a sample; + = the labelled point; Red River Gorge test samples", fontsize=9, color=INK)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print(f"samples: {samples[['sample_id', 'label']].to_dict('records')}\n-> {OUT}")


if __name__ == "__main__":
    main()
