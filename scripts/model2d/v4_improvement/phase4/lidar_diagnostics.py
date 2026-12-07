#!/usr/bin/env python
"""Phase 4 (diagnostics only) - does Horseshoe's LiDAR / terrain look different from the training areas?

    python scripts/model2d/v4_improvement/phase4/lidar_diagnostics.py

Nothing is trained, and no labels or data are changed. Uses only the stored images
(``data/raster/v4``: dem, count, dem_valid per 0.5 m cell) and the raster index. No model scores.

Per sample, on the 12 m crop the reference model sees (and the 2.5 m disc at the point):

* survey: returns per m^2 (all LiDAR returns), ground returns per m^2 (whole 20 m block, from the index),
  share of cells with no return at all, share of cells whose bare-earth height was filled in
  (``dem_valid`` = 0), the same two on steep cells (slope > 45 deg) and at the point;
* terrain: share of steep cells, mean and 90th-percentile slope, relief (highest - lowest cell),
  and the "terrain above the point" value (0..1).

Compares Horseshoe with the training areas (every non-Horseshoe sample, and each area with >= 30 samples):
medians and quartiles, the two-sample Kolmogorov-Smirnov distance (0 = same distribution, 1 = no overlap),
and where Horseshoe's median falls among the area medians. Also split by label.
Writes ``docs/results/model2d/v4_improvement/phase4/lidar_samples.csv``, ``lidar_by_area.csv``,
``lidar_hcr_vs_rest.csv``, ``lidar_by_label.csv`` and ``lidar_label_separation.csv`` (how well each measure
on its own separates climbable from not climbable: AUROC in the other areas vs on Horseshoe's 70 hand points;
0.5 = no separation, below 0.5 = the measure is lower for climbable points).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from crag import model2d_train as m2
from crag.model2d_raster import CHANNELS

OUT = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase4"
CROP_M, RES_M, STEEP_DEG, POINT_R_M = 12.0, 0.5, 45.0, 2.5
MIN_AREA_N = 30
HCR = m2.HCR

_spec = importlib.util.spec_from_file_location("model2d_baseline", ROOT / "scripts" / "model2d_baseline.py")
_baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_baseline)

# metric -> (label for tables, group)
METRICS = {
    "returns_per_m2": ("returns per m² (all)", "survey"),
    "ground_per_m2": ("ground returns per m² (20 m block)", "survey"),
    "frac_no_return": ("share of cells with no return", "survey"),
    "frac_filled": ("share of cells with filled-in height", "survey"),
    "steep_returns_per_m2": ("returns per m² on steep cells", "survey"),
    "steep_frac_filled": ("filled-in share on steep cells", "survey"),
    "point_frac_filled": ("filled-in share within 2.5 m of the point", "survey"),
    "frac_steep": ("share of steep cells (> 45°)", "terrain"),
    "slope_mean": ("mean slope (°)", "terrain"),
    "slope_p90": ("90th-percentile slope (°)", "terrain"),
    "relief_m": ("relief (m)", "terrain"),
    "terrain_above": ("terrain above the point (0-1)", "terrain"),
}


def per_sample(images: np.ndarray, index: pd.DataFrame) -> pd.DataFrame:
    n_full = images.shape[-1]
    k = int(round(CROP_M / RES_M))
    a = (n_full - k) // 2
    x = np.asarray(images[index["row"].to_numpy()], dtype=np.float64)
    dem_full = x[:, CHANNELS.index("dem")]
    gy, gx = np.gradient(dem_full, RES_M, axis=(-2, -1))  # same finite differences as the model's input
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))[:, a : a + k, a : a + k]
    crop = x[:, :, a : a + k, a : a + k]
    dem, count, valid = crop[:, CHANNELS.index("dem")], crop[:, CHANNELS.index("count")], crop[:, CHANNELS.index("dem_valid")]
    steep = slope > STEEP_DEG
    c = (np.arange(k) - (k - 1) / 2) * RES_M
    near = (np.hypot(*np.meshgrid(c, c)) <= POINT_R_M)[None]
    cell_m2 = RES_M**2

    def masked_mean(v, m):
        s = m.sum((1, 2))
        return np.where(s > 0, (v * m).sum((1, 2)) / np.maximum(s, 1), np.nan)

    out = index[["sample_id", "slug", "split", "label", "source"]].copy()
    out["returns_per_m2"] = count.mean((1, 2)) / cell_m2
    out["ground_per_m2"] = index["n_ground"].to_numpy() / (n_full * RES_M) ** 2
    out["frac_no_return"] = (count == 0).mean((1, 2))
    out["frac_filled"] = (valid == 0).mean((1, 2))
    out["steep_returns_per_m2"] = masked_mean(count, steep) / cell_m2
    out["steep_frac_filled"] = masked_mean(valid == 0, steep)
    out["point_frac_filled"] = masked_mean(valid == 0, np.broadcast_to(near, valid.shape))
    out["frac_steep"] = steep.mean((1, 2))
    out["slope_mean"] = slope.mean((1, 2))
    out["slope_p90"] = np.percentile(slope.reshape(len(slope), -1), 90, axis=1)
    out["relief_m"] = dem.max((1, 2)) - dem.min((1, 2))
    out["terrain_above"] = _baseline.terrain_above(dem)
    return out


def area_name(slug: str, n: int) -> str:
    return slug if slug == HCR or n >= MIN_AREA_N else "other areas (< 30 each)"


def main() -> None:
    images, index, meta = m2.load_data({"data": {"name": "v4"}})
    assert meta["config"]["res_m"] == RES_M
    d = per_sample(images, index)
    sizes = d["slug"].value_counts()
    d["area"] = [area_name(s, sizes[s]) for s in d["slug"]]
    OUT.mkdir(parents=True, exist_ok=True)
    d.round(5).to_csv(OUT / "lidar_samples.csv", index=False)

    q = lambda p: (lambda s: s.quantile(p))
    by_area = d.groupby("area")[list(METRICS)].agg(["median", q(0.25), q(0.75)])
    by_area.columns = [f"{m}_{s if isinstance(s, str) else ('q25' if i == 1 else 'q75')}" for (m, s), i in zip(by_area.columns, [0, 1, 2] * len(METRICS))]
    by_area.insert(0, "n", d.groupby("area").size())
    by_area.round(4).to_csv(OUT / "lidar_by_area.csv")

    hcr, rest = d[d["slug"] == HCR], d[d["slug"] != HCR]
    medians = d.groupby("area")[list(METRICS)].median()
    others = medians.drop(index=HCR)
    rows = []
    for m, (label, grp) in METRICS.items():
        h, r = hcr[m].dropna(), rest[m].dropna()
        hm = h.median()
        rows.append({"metric": m, "label": label, "group": grp, "hcr_median": hm, "hcr_q25": h.quantile(0.25), "hcr_q75": h.quantile(0.75),
                     "rest_median": r.median(), "rest_q25": r.quantile(0.25), "rest_q75": r.quantile(0.75),
                     "rrg_median": d.loc[d["slug"] == "red-river-gorge", m].median(),
                     "hcr_median_pct_of_rest": (r < hm).mean() * 100, "ks": ks_2samp(h, r).statistic,
                     "area_median_min": others[m].min(), "area_median_max": others[m].max(),
                     "hcr_outside_area_range": not (others[m].min() <= hm <= others[m].max())})
    vs = pd.DataFrame(rows)
    vs.round(4).to_csv(OUT / "lidar_hcr_vs_rest.csv", index=False)

    d["who"] = np.where(d["slug"] == HCR, "Horseshoe", "rest")
    by_label = d.groupby(["who", "label"])[list(METRICS)].median()
    by_label.insert(0, "n", d.groupby(["who", "label"]).size())
    by_label.round(4).to_csv(OUT / "lidar_by_label.csv")

    hand = d[(d["slug"] == HCR) & d["source"].isin(m2.HAND_SOURCES)]
    sep = pd.DataFrame([{"metric": m, "label": METRICS[m][0], "auroc_rest": roc_auc_score(rest.dropna(subset=[m])["label"], rest[m].dropna()),
                         "auroc_rrg": roc_auc_score(*(lambda q: (q["label"], q[m]))(d[(d["slug"] == "red-river-gorge")].dropna(subset=[m]))),
                         "auroc_hcr_hand": roc_auc_score(hand.dropna(subset=[m])["label"], hand[m].dropna())} for m in METRICS])
    sep.round(4).to_csv(OUT / "lidar_label_separation.csv", index=False)

    pd.set_option("display.width", 250)
    print(sep.drop(columns="label").round(3).to_string())
    print(by_area[["n"] + [f"{m}_median" for m in METRICS]].round(3).T.to_string())
    print(vs.drop(columns=["label", "group"]).round(3).to_string())
    print(by_label.round(3).T.to_string())
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
