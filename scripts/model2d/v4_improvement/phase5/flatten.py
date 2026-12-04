#!/usr/bin/env python
"""Phase 5 - Phase 1's region-flattening test on the shortlist, now including Horseshoe.

    python scripts/model2d/v4_improvement/phase5/flatten.py              # scores (GPU, a few minutes)
    python scripts/model2d/v4_improvement/phase5/flatten.py --summary    # tables only, from the CSV

For every run of the 3 shortlisted setups (5 seeds each; see ``shortlist_summary.py``), re-scores the
validation and test samples after setting a region of the input to flat ground, with the same regions
and code as Phase 1 (``phase1/saliency.py: flattened_scores``): the uphill half, the downhill half, the
2.5 m disc at the point, everything beyond it, and same-size discs 3.5 m uphill / downhill.
On the 5 m crop (2.5 m half-side) the disc covers nearly the whole crop and the control discs fall
outside it, so only the two halves are reported there.

Also records each sample's score and the "terrain above the point" bar on the model's own crop, to
measure how closely the model tracks that shortcut (Spearman rank correlation).

Writes ``docs/results/model2d/v4_improvement/phase5/flatten_samples.csv`` (one row per run x sample) and
``flatten_summary.csv`` (AUROC and rank correlation per setup x region x group, mean over seeds).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from crag import model2d_saliency as sal
from crag import model2d_train as m2
from crag.model2d_raster import CHANNELS


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HERE = Path(__file__).resolve().parent
P1 = _load("phase1_saliency", HERE.parent / "phase1" / "saliency.py")
SL = _load("phase5_shortlist", HERE / "shortlist_summary.py")
OUT = SL.OUT
SETUPS = {k: v for k, v in SL.SETUPS.items() if not k.startswith("Start")}
BATCH = 64
REGIONS = ("none", "uphill", "downhill", "centre", "outside", "uphill_disc", "downhill_disc")
GROUPS = {"val": lambda d: d["split"] == "val",
          "rrg": lambda d: (d["split"] == "test") & (d["slug"] == "red-river-gorge"),
          "hcr_hand": lambda d: (d["split"] == "test") & (d["slug"] == m2.HCR) & d["source"].isin(m2.HAND_SOURCES)}


def score_all() -> pd.DataFrame:
    rows, data = [], None
    for setup, (crop, globs) in SETUPS.items():
        for run in sorted(r for g in globs for r in m2.RUNS_DIR.glob(g) if (r / "best.pt").exists()):
            cfg, pipe, model = m2.load_run(run, "cuda")
            model.eval()
            if data is None:
                data = m2.load_data(cfg)
            images, index, _ = data
            sub = index[index["split"].isin(["val", "test"])].reset_index(drop=True)
            stored = torch.from_numpy(np.ascontiguousarray(images[sub["row"].to_numpy()])).cuda()
            dem_full = stored[:, CHANNELS.index("dem")].cpu().numpy()
            dem_crop = m2.centre_crop(stored, pipe.n, pipe.res_m)[:, CHANNELS.index("dem")].cpu().numpy()
            u = sal.uphill_direction(dem_full, pipe.res_m)
            score, flat = [], []
            with torch.no_grad():
                for i in range(0, len(stored), BATCH):  # batches: ConvNeXt nano at 224 px doesn't fit 793 samples in 6 GB
                    x = pipe(stored[i : i + BATCH]).float()
                    score.append(torch.sigmoid(model(x)).cpu().numpy())
                    flat.append(P1.flattened_scores(model, x, u[i : i + BATCH], pipe.res_m))
            score = np.concatenate(score)
            flat = {k: np.concatenate([f[k] for f in flat]) for k in flat[0]}
            rows.append(sub[["sample_id", "slug", "source", "label", "split"]].assign(
                setup=setup, crop_m=crop, run=run.name, seed=int(run.name[-1]), score_flat_none=score,
                terrain_above=P1._baseline.terrain_above(dem_crop), **flat))
            print(f"{setup}: {run.name}", flush=True)
            del model
            torch.cuda.empty_cache()
    return pd.concat(rows, ignore_index=True)


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (setup, run), dr in d.groupby(["setup", "run"], sort=False):
        crop = dr["crop_m"].iloc[0]
        regions = REGIONS if crop > 5 else ("none", "uphill", "downhill")
        for g, sel in GROUPS.items():
            q = dr[sel(dr)]
            for reg in regions:
                s = q[f"score_flat_{reg}"]
                rows.append({"setup": setup, "run": run, "group": g, "flattened": reg, "auroc": roc_auc_score(q["label"], s),
                             "mean_score": s.mean(), "rho_terrain_above": spearmanr(s, q["terrain_above"]).statistic})
    r = pd.DataFrame(rows)
    return r.groupby(["setup", "group", "flattened"], sort=False)[["auroc", "mean_score", "rho_terrain_above"]].agg(["mean", "std"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", action="store_true", help="only rebuild the summary from flatten_samples.csv")
    args = ap.parse_args()
    path = OUT / "flatten_samples.csv"
    if args.summary:
        d = pd.read_csv(path)
    else:
        d = score_all()
        OUT.mkdir(parents=True, exist_ok=True)
        d.round(5).to_csv(path, index=False)
    s = summarise(d)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.round(4).to_csv(OUT / "flatten_summary.csv")
    pd.set_option("display.width", 250)
    print(s[["auroc_mean", "auroc_std", "mean_score_mean", "rho_terrain_above_mean"]].round(3).unstack("group").to_string())
    print(f"-> {path}")


if __name__ == "__main__":
    main()
