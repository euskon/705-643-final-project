#!/usr/bin/env python
"""Phase 2, later Horseshoe look - examples - Horseshoe hand points that the 12 m and 5 m ensembles get wrong and the 3 m ensemble gets right.

    python scripts/model2d/v4_improvement/phase2/crop_horseshoe_examples.py

"Right / wrong" uses each setup's 5-seed ensemble (mean score) and that ensemble's own cut-off, chosen on
validation (``crag.model2d_train.best_cutoff``, highest balanced accuracy). Nothing is tuned on Horseshoe.

Writes into ``docs/results/model2d/v4_improvement/phase2/horseshoe/``:

* ``examples_hcr_calls.csv``: every hand point, each setup's ensemble score, cut-off and call;
* ``fig_examples_3m.png``: terrain of the picked points (hillshade and slope of the 12 m crop, 5 m and 3 m boxes).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from crag import model2d_train as m2  # noqa: E402
from crag.hcr_points import hillshade  # noqa: E402
from crag.model2d_raster import CHANNELS, slope_deg  # noqa: E402

OUT = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase2" / "horseshoe"
SETUPS = {  # name -> (crop m, run globs)
    "12 m": (12, ["v4_improvement/phase0/0c-lr5e-4-wd0.05-full_discriminative-s*", "v4_improvement/phase5/5-r18-12m-full_discriminative-s*"]),
    "5 m": (5, ["v4_improvement/phase2/2a-crop5m-full_discriminative-s*", "v4_improvement/phase5/5-r18-5m-full_discriminative-s*"]),
    "3 m": (3, ["v4_improvement/phase2/2a-crop3m-full_discriminative-s*"]),
}
N_SHOW = 4
INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
BOX = {"5 m": "#f47230", "3 m": "#00b894"}  # categorical slots 2 and 3
RIGHT, WRONG = "#008a17", "#d03b3b"


def runs(globs: list[str]) -> list[Path]:
    return sorted(r for g in globs for r in m2.RUNS_DIR.glob(g) if (r / "predictions_best.csv").exists())


def ensemble(globs: list[str]) -> pd.DataFrame:
    ps = [pd.read_csv(r / "predictions_best.csv") for r in runs(globs)]
    assert len(ps) == 5, globs
    base = ps[0].drop(columns="score").set_index("sample_id")
    base["score"] = pd.concat([p.set_index("sample_id")["score"] for p in ps], axis=1).mean(axis=1)
    return base.reset_index()


def calls() -> pd.DataFrame:
    out = None
    for name, (_, globs) in SETUPS.items():
        e = ensemble(globs)
        cut = m2.best_cutoff(e[e["split"] == "val"])
        h = e[(e["split"] == "test") & (e["slug"] == m2.HCR) & e["source"].isin(m2.HAND_SOURCES)]
        h = h[["sample_id", "source", "label", "judge_result", "judge_confidence", "score"]].rename(columns={"score": f"score_{name}"})
        h[f"cut_{name}"] = cut
        h[f"right_{name}"] = (h[f"score_{name}"] >= cut).astype(int) == h["label"]
        out = h if out is None else out.merge(h[["sample_id", f"score_{name}", f"cut_{name}", f"right_{name}"]], on="sample_id")
    return out


def main() -> None:
    d = calls()
    d.to_csv(OUT / "examples_hcr_calls.csv", index=False)
    pick = d[~d["right_12 m"] & ~d["right_5 m"] & d["right_3 m"]].copy()
    rev = d[d["right_12 m"] & d["right_5 m"] & ~d["right_3 m"]]
    print(f"{len(d)} hand points; 3 m right where 12 m and 5 m wrong: {len(pick)} "
          f"(label 1: {int(pick['label'].sum())}, label 0: {int((pick['label'] == 0).sum())}); reverse: {len(rev)}")
    for k in SETUPS:
        print(f"  {k}: cut-off {d[f'cut_{k}'].iloc[0]:.3f}, right on {int(d[f'right_{k}'].sum())}/{len(d)}")
    # most convincing first: 3 m furthest past its cut-off in the right direction
    sign = np.where(pick["label"] == 1, 1, -1)
    pick["margin_3m"] = sign * (pick["score_3 m"] - pick["cut_3 m"])
    pick = pick.sort_values("margin_3m", ascending=False)
    # show both kinds if both exist
    show = pd.concat([pick[pick["label"] == 1].head(N_SHOW // 2), pick[pick["label"] == 0].head(N_SHOW // 2)])
    show = pd.concat([show, pick.drop(show.index)]).head(N_SHOW)
    print(pick[["sample_id", "source", "label", "score_12 m", "score_5 m", "score_3 m", "judge_result"]].to_string(index=False))

    cfg, pipe, _ = m2.load_run(runs(SETUPS["3 m"][1])[0], "cpu")
    images, index, meta = m2.load_data(cfg)
    res = pipe.res_m
    rows = index.set_index("sample_id").loc[show["sample_id"], "row"].to_numpy()
    dem_all = images[rows][:, CHANNELS.index("dem")].astype(float)
    n = dem_all.shape[-1]
    k12 = int(round(12 / res))
    a = (n - k12) // 2
    fig, axes = plt.subplots(2, len(show), figsize=(3.1 * len(show), 6.9), facecolor=SURFACE)
    axes = np.atleast_2d(axes).reshape(2, -1)
    ext = [-6, 6, -6, 6]
    for j, (_, s) in enumerate(show.iterrows()):
        dem = dem_all[j][a : a + k12, a : a + k12]
        hs = hillshade(dem, res)
        sl = slope_deg(dem[None], res)[0]
        for i, (img, cmap, vmax) in enumerate([(hs, "gray", None), (sl, "Greys", 90)]):
            ax = axes[i, j]
            im = ax.imshow(img, cmap=cmap, vmin=0 if vmax else None, vmax=vmax, extent=ext, origin="upper", interpolation="nearest")
            for name, c in BOX.items():
                h = SETUPS[name][0] / 2
                ax.plot([-h, h, h, -h, -h], [-h, -h, h, h, -h], color=c, lw=2)
            ax.plot(0, 0, "+", color="#257de0", ms=12, mew=2.5)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == 0:
                ax.set_ylabel(["shape (hillshade)", "steepness (slope, 0-90°)"][i], color=INK, fontsize=9)
        truth = "climbable" if s["label"] == 1 else "not climbable"
        src = "route point" if s["source"] == "handgathered" else "not-climbable point"
        lines = [f"truth: {truth}  ({src})"]
        for name in SETUPS:
            ok = bool(s[f"right_{name}"])
            lines.append((f"{name}: {s[f'score_{name}']:.2f} (cut {s[f'cut_{name}']:.2f}) {'right' if ok else 'wrong'}", ok))
        axes[0, j].set_title(lines[0], fontsize=9, color=INK, loc="left", pad=40)
        for t, (txt, ok) in enumerate(lines[1:]):
            axes[0, j].text(0, 1.02 + 0.075 * (2 - t), txt, transform=axes[0, j].transAxes, fontsize=8.5,
                            color=RIGHT if ok else WRONG, fontweight="bold" if ok else "normal")
        axes[1, j].set_xlabel(s["sample_id"], fontsize=7, color=INK2)
    fig.suptitle("Horseshoe points the 12 m and 5 m ensembles get wrong and the 3 m ensemble gets right\n"
                 "each panel = the 12 m crop around the point (+); orange box = 5 m crop, green box = 3 m crop; "
                 "score = P(climbable), cut-off chosen on validation", fontsize=9.5, color=INK, x=0.02, ha="left")
    fig.subplots_adjust(left=0.05, right=0.9, top=0.78, bottom=0.05, wspace=0.08, hspace=0.12)
    cax = fig.add_axes([0.915, 0.05, 0.012, 0.33])
    fig.colorbar(im, cax=cax, label="slope (°)")
    out = OUT / "fig_examples_3m.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
