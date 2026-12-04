#!/usr/bin/env python
"""Phase 1 - tables and figures from the saliency run (``saliency.py``).

    python scripts/model2d/v4_improvement/phase1/summarise.py

Reads ``docs/results/model2d/v4_improvement/phase1/saliency_samples.csv`` and the map files in
``runs/model2d/v4_improvement/phase1/``. Writes, next to the CSV:

* ``summary_where.csv``: share within r of the point and on the uphill half, per method, for the
  trained model (mean of the 3 seeds), the random-weight model, the input's own slope and the area;
* ``summary_sanity.csv``: map agreement between seeds, with the random model and with the input;
* ``summary_signed.csv``: signed attribution on the uphill / downhill half, by label;
* ``summary_flatten.csv``: AUROC and mean score after flattening each region, val and Red River Gorge;
* figures ``fig_uphill_frame.png``, ``fig_flatten.png``, ``fig_examples.png``.

Horseshoe is left out of every AUROC (the ground rules keep it for the final shortlist).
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
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from crag import model2d_saliency as sal
from crag import model2d_train as m2

DOCS = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase1"
MAPS = m2.RUNS_DIR / "v4_improvement" / "phase1"
RES_M = 0.5
RADII = [1.0, 2.0, 3.0, 4.0, 6.0]
REGIONS = ["uphill", "downhill", "outside", "centre", "uphill_disc", "downhill_disc"]
GROUPS = {"val": "Validation", "test_rrg": "Red River Gorge test"}
METHODS = {"occ": "Occlusion", "ig": "Integrated gradients", "sg": "SmoothGrad"}

# reference palette (dataviz skill): diverging blue <-> grey <-> red, sequential blue, ink colours
INK, INK2, GRID, SURFACE = "#2b2b29", "#6b6b67", "#e4e3df", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#104281", "#3987e5", "#f0efec", "#e66767", "#a32222"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#6da7ec", "#256abf", "#104281"])
BAR, BAR_REF = "#2a78d6", "#b9b8b3"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def trained(d: pd.DataFrame) -> pd.DataFrame:
    return d[~d["run"].str.startswith("random-")]


def per_seed_mean(d: pd.DataFrame, cols: list[str], by: list[str] | None = None) -> pd.DataFrame:
    """Mean over samples within each run, then mean +- std over the 3 seeds."""
    g = trained(d).groupby(["run", *(by or [])])[cols].mean()
    return g.groupby(level=list(range(1, 1 + len(by or [])))).agg(["mean", "std"]) if by else g.agg(["mean", "std"])


def where_table(d: pd.DataFrame) -> pd.DataFrame:
    _, area = sal.radial_share(np.ones((1, 24, 24)), RES_M, RADII)
    rows = [{"what": "area", **{f"within{r:g}m": a for r, a in zip(RADII, area)}, "uphill_share": 0.5}]
    rnd = d[d["run"].str.startswith("random-")]
    inp = trained(d)
    rows.append({"what": "input slope size", **{f"within{r:g}m": inp[f"input_within{r:g}m"].mean() for r in RADII},
                 "uphill_share": inp["input_uphill_share"].mean()})
    for m, label in METHODS.items():
        cols = [f"{m}_within{r:g}m" for r in RADII] + [f"{m}_uphill_share"]
        t = per_seed_mean(d, cols)
        rows.append({"what": f"{label}: trained", **{c.split("_", 1)[1]: t[c]["mean"] for c in cols}})
        rows.append({"what": f"{label}: random weights", **{c.split("_", 1)[1]: rnd[c].mean() for c in cols}})
    return pd.DataFrame(rows).round(3)


def sanity_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, label in METHODS.items():
        s = trained(d)
        seeds = s[s["run"].str.endswith(("s1", "s2"))][f"vs_seed0_{m}"].mean()
        rnd = d[d["run"].str.startswith("random-")][f"vs_seed0_{m}"].mean()
        inp = s[f"agree_{m}_input"].mean() if f"agree_{m}_input" in s else np.nan
        rows.append({"method": label, "seed 1/2 vs seed 0": seeds, "random weights vs seed 0": rnd, "trained vs input slope size": inp})
    agree = {k: trained(d)[k].mean() for k in ("agree_ig_occ", "agree_ig_sg", "agree_occ_sg")}
    out = pd.DataFrame(rows).round(3)
    out.attrs["between_methods"] = {k: round(v, 3) for k, v in agree.items()}
    return out


def signed_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in ("ig", "occ"):
        t = per_seed_mean(d[d["group"].isin(GROUPS)], [f"{m}_signed_up", f"{m}_signed_down"], ["label"])
        rnd = d[d["run"].str.startswith("random-") & d["group"].isin(GROUPS)].groupby("label")[[f"{m}_signed_up", f"{m}_signed_down"]].mean()
        for lab in (1, 0):
            rows.append({"method": METHODS[m], "label": "climbable" if lab else "not climbable",
                         "uphill half": f"{t.loc[lab, (f'{m}_signed_up', 'mean')]:.2f} ± {t.loc[lab, (f'{m}_signed_up', 'std')]:.2f}",
                         "downhill half": f"{t.loc[lab, (f'{m}_signed_down', 'mean')]:.2f} ± {t.loc[lab, (f'{m}_signed_down', 'std')]:.2f}",
                         "random: uphill / downhill": f"{rnd.loc[lab, f'{m}_signed_up']:.3f} / {rnd.loc[lab, f'{m}_signed_down']:.3f}"})
    return pd.DataFrame(rows)


def flatten_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    t = trained(d)
    for g, gname in GROUPS.items():
        for col, label in [("score", "none (as trained)"), *[(f"score_flat_{r}", "flat " + r.replace("_disc", " disc (2.5 m, 3.5 m off)")) for r in REGIONS], ("terrain_above", "terrain above point (no model)")]:
            per = []
            for run, x in t[t["group"] == g].groupby("run"):
                per.append({"auroc": roc_auc_score(x["label"], x[col]), "mean_score": x[col].mean(),
                            "rho_terrain": spearmanr(x[col], x["terrain_above"]).statistic})
            p = pd.DataFrame(per)
            rows.append({"group": gname, "flattened": label, "auroc": p["auroc"].mean(), "auroc_std": p["auroc"].std(),
                         "mean_score": p["mean_score"].mean(), "spearman_with_terrain_above": p["rho_terrain"].mean()})
    return pd.DataFrame(rows).round(3)


def load_maps() -> tuple[dict, dict]:
    tr, rnd = {}, None
    for p in sorted(MAPS.glob("maps_*.npz")):
        z = dict(np.load(p, allow_pickle=True))  # our own files; sample ids are strings
        if p.stem.startswith("maps_random-"):
            rnd = z
        else:
            tr[p.stem[5:]] = z
    return tr, rnd


def normalised(a: np.ndarray) -> np.ndarray:
    """Per-sample: divide by the sum of |a|, so every sample weighs the same in a mean map."""
    s = np.abs(a).reshape(len(a), -1).sum(1)
    return a / np.where(s > 0, s, 1.0)[:, None, None]


def fig_uphill_frame(tr: dict, rnd: dict, index: pd.DataFrame, out: Path) -> None:
    keep = index["group"].isin(GROUPS).to_numpy()
    lab = index["label"].to_numpy()
    rows = [("IG, trained", lambda z: z["ig"].sum(1), tr, True),
            ("Occlusion, trained", lambda z: z["occ"], tr, True),
            ("IG, random weights", lambda z: z["ig"].sum(1), {"r": rnd}, True),
            ("Input slope size", lambda z: np.abs(z["x"].astype(np.float32)).sum(1), {"r": next(iter(tr.values()))}, False)]
    fig, axes = plt.subplots(len(rows), 2, figsize=(6.4, 2.9 * len(rows)), facecolor=SURFACE)
    e, n = sal.pixel_offsets(24, RES_M)
    for i, (name, get, src, signed) in enumerate(rows):
        for j, (lv, lname) in enumerate([(1, "climbable"), (0, "not climbable")]):
            ms = [sal.to_uphill_frame(normalised(get(z)), z["u"])[keep & (lab == lv)].mean(0) for z in src.values()]
            m = np.mean(ms, 0)
            ax = axes[i, j]
            v = np.abs(m).max()
            im = ax.imshow(m, cmap=DIVERGING if signed else SEQUENTIAL, vmin=-v if signed else 0, vmax=v, extent=(-6, 6, -6, 6))
            ax.add_patch(plt.Circle((0, 0), 2.5, fill=False, ls="--", lw=0.8, color=INK2))
            ax.plot(0, 0, marker="+", color=INK, ms=8, mew=1.2)
            ax.set_xticks([-6, 0, 6]), ax.set_yticks([-6, 0, 6])
            style(ax)
            if i == 0:
                ax.set_title(f"{lname} (n = {int((keep & (lab == lv)).sum())})", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{name}\n← downhill   m   uphill →", fontsize=8, color=INK)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=6, colors=INK2)
            cb.outline.set_visible(False)
    fig.suptitle("Mean map, each sample turned so its uphill direction points up (IG = integrated gradients)\n"
                 "(signed rows: red = pushes the score up, blue = down; + = the point, dashed = 2.5 m)",
                 fontsize=9, color=INK)
    fig.tight_layout()
    fig.subplots_adjust(left=0.14)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_flatten(ft: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True, facecolor=SURFACE)
    for ax, (g, x) in zip(axes, ft.groupby("group", sort=False)):
        x = x.iloc[::-1]
        ref = x["flattened"].str.startswith(("none", "terrain"))
        ax.barh(x["flattened"], x["auroc"] - 0.5, left=0.5, xerr=x["auroc_std"].fillna(0), height=0.6,
                color=[BAR_REF if r else BAR for r in ref], error_kw={"ecolor": INK2, "lw": 0.8})
        for yi, a in enumerate(x["auroc"]):
            ax.text(a + 0.01, yi, f"{a:.3f}", va="center", fontsize=7, color=INK)
        ax.axvline(0.5, color=INK2, lw=0.8)
        ax.set_xlim(0.45, 0.85)
        ax.set_title(g, fontsize=9, color=INK)
        ax.set_xlabel("AUROC (0.5 = chance), mean of 3 seeds", fontsize=8, color=INK2)
        style(ax)
    fig.suptitle("Score after setting a region of the input to flat ground", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_examples(z: dict, index: pd.DataFrame, out: Path, per_class: int = 3) -> None:
    sub = index.assign(i=np.arange(len(index)))
    sub = sub[sub["group"] == "test_rrg"]
    pick = pd.concat([sub[sub["label"] == 1].nlargest(per_class, "score"), sub[sub["label"] == 0].nsmallest(per_class, "score"),
                      sub[sub["label"] == 0].nlargest(1, "score")])  # most confident mistake last
    cols = ["Height (m)", "Input slope size", "Integrated gradients", "Occlusion"]
    fig, axes = plt.subplots(len(pick), len(cols), figsize=(9.5, 2.3 * len(pick)), facecolor=SURFACE)
    for r, (_, row) in enumerate(pick.iterrows()):
        i = row["i"]
        ims = [(z["dem"][i], SEQUENTIAL, False), (np.abs(z["x"][i].astype(np.float32)).sum(0), SEQUENTIAL, False),
               (z["ig"][i].sum(0), DIVERGING, True), (z["occ"][i], DIVERGING, True)]
        u = z["u"][i]
        for c, (img, cmap, signed) in enumerate(ims):
            ax = axes[r, c]
            v = np.abs(img).max() or 1.0
            im = ax.imshow(img, cmap=cmap, vmin=-v if signed else img.min(), vmax=v if signed else img.max(), extent=(-6, 6, -6, 6))
            ax.annotate("", xy=(3.5 * u[0], 3.5 * u[1]), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.2})
            ax.plot(0, 0, marker="+", color=INK, ms=7)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            if r == 0:
                ax.set_title(cols[c], fontsize=9, color=INK)
            if c == 0:
                kind = "climbable" if row["label"] == 1 else "not climbable"
                ax.set_ylabel(f"{kind}\nscore {row['score']:.2f}", fontsize=8, color=INK)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=6, colors=INK2)
            cb.outline.set_visible(False)
    fig.suptitle("Red River Gorge test samples, seed 0 (north up, 12 m crop; arrow = uphill)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    d = pd.read_csv(DOCS / "saliency_samples.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    outs = {"where": where_table(d), "sanity": sanity_table(d), "signed": signed_table(d), "flatten": flatten_table(d)}
    for k, t in outs.items():
        t.to_csv(DOCS / f"summary_{k}.csv", index=False)
        print(f"\n== {k}\n{t.to_string(index=False)}")
    print("between methods (trained, mean Spearman):", outs["sanity"].attrs["between_methods"])
    print("IG completeness |error| / |f(x) - f(flat)|, median per run:\n", d.groupby("run")["ig_err_rel"].apply(lambda s: s.abs().median()).round(3).to_string())
    print("flat uphill direction (no slope near the point):", int(trained(d)["flat"].sum()), "of", len(trained(d)))

    tr, rnd = load_maps()
    first = next(iter(tr))
    index = d[d["run"] == first].reset_index(drop=True)
    for z in [*tr.values(), rnd]:
        assert (z["sample_id"] == index["sample_id"].to_numpy()).all()
    fig_uphill_frame(tr, rnd, index, DOCS / "fig_uphill_frame.png")
    fig_flatten(outs["flatten"], DOCS / "fig_flatten.png")
    fig_examples(tr[first], index, DOCS / "fig_examples.png")
    print(f"-> {DOCS}")


if __name__ == "__main__":
    main()
