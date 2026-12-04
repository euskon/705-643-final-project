#!/usr/bin/env python
"""Phase 1 - saliency maps of the Phase 0 reference model, summarised over all validation and test samples.

    python scripts/model2d/v4_improvement/phase1/saliency.py

For each run (default: the 3 seeds of the frozen reference, ``0c-lr5e-4-wd0.05-full_discriminative``)
and for a copy of seed 0 with random weights (the sanity check), computes three maps per sample
(occlusion, integrated gradients, SmoothGrad; see ``crag/model2d_saliency.py``) and summarises them:

* share of the map within r metres of the point (vs the share of the area);
* share on the uphill half of the crop (vs 0.5);
* for occlusion and integrated gradients, whose signs mean something: the summed signed
  attribution on the uphill and on the downhill half (> 0 = that half pushes the score up);
* agreement between methods and with the random-weight model (Spearman rank correlation of the maps);
* the same shares for the input's own slope size (|east| + |north| gradient), the reference a map
  that only follows the steep ground would match;
* region flattening: the score after setting whole regions of the input to flat ground (the uphill
  half, the downhill half, the disc within 2.5 m of the point, everything outside it, and two
  same-size controls: 2.5 m discs centred 3.5 m uphill and 3.5 m downhill of the point).
  ``--flatten-only`` recomputes just these scores and updates the existing samples CSV.

Also records each sample's score and the "terrain above the point" baseline on the same crop.

Writes ``docs/results/model2d/v4_improvement/phase1/saliency_samples.csv`` (one row per run x sample),
and maps for the figures to ``runs/model2d/v4_improvement/phase1/maps_<run>.npz``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from crag import model2d_saliency as sal
from crag import model2d_train as m2
from crag.model2d_raster import CHANNELS

OUT_DOCS = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase1"
OUT_RUNS = m2.RUNS_DIR / "v4_improvement" / "phase1"
RADII = [1.0, 2.0, 3.0, 4.0, 6.0]
CENTRE_M = 2.5  # the disc the max-slope baseline and the 3D model's centre cylinder use
CONTROL_OFFSET_M = 3.5  # control discs: same radius, centred this far up / down the slope (still inside the 6 m half-crop)

_spec = importlib.util.spec_from_file_location("model2d_baseline", ROOT / "scripts" / "model2d_baseline.py")
_baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_baseline)


def group_of(split: str, slug: str) -> str:
    if split == "val":
        return "val"
    return {"red-river-gorge": "test_rrg", m2.HCR: "test_horseshoe"}.get(slug, "test_other")


class Logit(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)


def maps_for(f, x: torch.Tensor, args, gen: torch.Generator) -> dict[str, torch.Tensor]:
    """occlusion (B, k, k), integrated gradients and SmoothGrad (B, C, k, k), in batches."""
    patch = int(round(args.patch_m / args.res_m))
    out = {"occ": [], "ig": [], "sg": [], "ig_err": []}
    for i in range(0, len(x), args.batch):
        xb = x[i : i + args.batch]
        out["occ"].append(sal.occlusion(f, xb, patch, args.stride).cpu())
        ig, err = sal.integrated_gradients(f, xb, steps=args.steps)
        out["ig"].append(ig.cpu())
        out["ig_err"].append(err.cpu())
        out["sg"].append(sal.smoothgrad(f, xb, n=args.sg_n, sigma_frac=args.sg_sigma, gen=gen).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def flattened_scores(f, x: torch.Tensor, u: np.ndarray, res_m: float) -> dict[str, np.ndarray]:
    """P(climbable) after setting each region of the input to 0 (flat ground)."""
    k = x.shape[-1]
    e, n = sal.pixel_offsets(k, res_m)
    up = torch.from_numpy(sal.uphill_mask(u, k, res_m)).to(x.device)[:, None]
    centre = torch.from_numpy(np.hypot(e, n) <= CENTRE_M).to(x.device)[None, None]
    def disc(sign):
        ce, cn = sign * CONTROL_OFFSET_M * u[:, 0, None, None], sign * CONTROL_OFFSET_M * u[:, 1, None, None]
        return torch.from_numpy(np.hypot(e[None] - ce, n[None] - cn) <= CENTRE_M).to(x.device)[:, None]

    regions = {"uphill": up, "downhill": ~up, "centre": centre.expand_as(up), "outside": ~centre.expand_as(up),
               "uphill_disc": disc(1.0), "downhill_disc": disc(-1.0)}
    return {f"score_flat_{r}": torch.sigmoid(f(x.masked_fill(m, 0.0))).cpu().numpy() for r, m in regions.items()}


def summarise(maps: dict, u: np.ndarray, res_m: float) -> dict[str, np.ndarray]:
    cols = {}
    up = sal.uphill_mask(u, maps["occ"].shape[-1], res_m)
    for name in ("occ", "ig", "sg", "input"):
        mag = sal.magnitude(maps[name])
        share, _ = sal.radial_share(mag, res_m, RADII)
        for j, r in enumerate(RADII):
            cols[f"{name}_within{r:g}m"] = share[:, j]
        cols[f"{name}_uphill_share"] = sal.uphill_share(mag, u, res_m)
        if name in ("occ", "ig"):  # signed: does each half push the score up or down?
            s = maps[name].numpy()
            s = s.sum(1) if s.ndim == 4 else s
            cols[f"{name}_signed_up"] = (s * up).sum((1, 2))
            cols[f"{name}_signed_down"] = (s * ~up).sum((1, 2))
    return cols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="v4_improvement/phase0/0c-lr5e-4-wd0.05-full_discriminative-s*", help="glob under runs/model2d/")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--patch-m", type=float, default=2.0, help="occlusion patch side (m)")
    ap.add_argument("--stride", type=int, default=2, help="occlusion stride (pixels)")
    ap.add_argument("--steps", type=int, default=64, help="integrated-gradients steps")
    ap.add_argument("--sg-n", type=int, default=32, help="SmoothGrad noisy copies")
    ap.add_argument("--sg-sigma", type=float, default=0.15, help="SmoothGrad noise, share of each input's range")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="first N samples only (quick check)")
    ap.add_argument("--flatten-only", action="store_true", help="only (re)compute the region-flattening scores into the existing CSV")
    args = ap.parse_args()
    dev = "cuda"
    runs = sorted(p for p in m2.RUNS_DIR.glob(args.runs) if (p / "best.pt").exists())
    if not runs:
        sys.exit(f"no runs match {args.runs}")
    OUT_DOCS.mkdir(parents=True, exist_ok=True)
    OUT_RUNS.mkdir(parents=True, exist_ok=True)

    rows, ref_maps = [], None
    for i, run in enumerate([*runs, None]):  # None = seed 0 with random weights
        cfg, pipe, model = m2.load_run(runs[0] if run is None else run, dev)
        name = f"random-{runs[0].name}" if run is None else run.name
        if run is None:
            model = sal.randomized_copy(model, seed=0).to(dev)
        model.eval()
        f = Logit(model)
        images, index, _ = m2.load_data(cfg)
        sub = index[index["split"].isin(args.splits.split(","))].reset_index(drop=True)
        if args.limit:
            sub = sub.iloc[: args.limit]
        stored = torch.from_numpy(np.ascontiguousarray(images[sub["row"].to_numpy()])).to(dev)
        args.res_m = pipe.res_m
        k = pipe.n
        with torch.no_grad():
            x = pipe(stored).float()
            score = torch.sigmoid(f(x)).cpu().numpy()
        dem_full = stored[:, CHANNELS.index("dem")].cpu().numpy()
        dem_crop = m2.centre_crop(stored, k, pipe.res_m)[:, CHANNELS.index("dem")].cpu().numpy()
        u = sal.uphill_direction(dem_full, pipe.res_m)

        if args.flatten_only:
            rows.append(pd.DataFrame({"run": name, "sample_id": sub["sample_id"], **flattened_scores(f, x, u, pipe.res_m)}))
            continue
        t0 = time.time()
        maps = maps_for(f, x, args, torch.Generator().manual_seed(0))
        maps["input"] = x.cpu()
        with torch.no_grad():
            delta = (f(x) - f(torch.zeros_like(x))).float().cpu().numpy()
        mags = {m: sal.magnitude(maps[m]) for m in ("occ", "ig", "sg")}
        d = sub[["sample_id", "slug", "source", "label", "split"]].assign(
            run=name, group=[group_of(s, g) for s, g in zip(sub["split"], sub["slug"])], score=score,
            terrain_above=_baseline.terrain_above(dem_crop), uphill_bearing=sal.angle_deg(u), flat=(np.abs(u).sum(1) == 0),
            ig_delta=delta, ig_err_rel=maps["ig_err"].numpy() / np.maximum(np.abs(delta), 1e-6),
            agree_ig_occ=sal.rank_corr(mags["ig"], mags["occ"]), agree_ig_sg=sal.rank_corr(mags["ig"], mags["sg"]),
            agree_occ_sg=sal.rank_corr(mags["occ"], mags["sg"]), agree_ig_input=sal.rank_corr(mags["ig"], sal.magnitude(x)),
            agree_occ_input=sal.rank_corr(mags["occ"], sal.magnitude(x)), **summarise(maps, u, pipe.res_m),
            **flattened_scores(f, x, u, pipe.res_m))
        if i == 0:
            ref_maps = mags
        if run is None or i > 0:  # same-method agreement with seed 0's maps: trained seeds vs the random model
            for m in ("occ", "ig", "sg"):
                d[f"vs_seed0_{m}"] = sal.rank_corr(mags[m], ref_maps[m])
        rows.append(d)
        np.savez_compressed(OUT_RUNS / f"maps_{name}.npz", sample_id=sub["sample_id"].to_numpy(), u=u, score=score,
                            dem=dem_crop.astype(np.float32), x=x.cpu().numpy().astype(np.float16),
                            **{m: maps[m].numpy().astype(np.float32) for m in ("occ", "ig", "sg")})
        print(f"{name}: {len(sub)} samples, {time.time() - t0:.0f} s, IG completeness error median {np.median(np.abs(d['ig_err_rel'])):.3f} of |f(x) - f(flat)|", flush=True)

    out = pd.concat(rows, ignore_index=True)
    if args.flatten_only:
        old = pd.read_csv(OUT_DOCS / "saliency_samples.csv")
        old = old.drop(columns=[c for c in out.columns if c.startswith("score_flat_") and c in old])
        out = old.merge(out, on=["run", "sample_id"], how="left", validate="one_to_one")
        assert out.filter(like="score_flat_").notna().all().all()
    _, area = sal.radial_share(np.ones((1, k, k)), args.res_m, RADII)
    path = OUT_DOCS / "saliency_samples.csv"
    out.round(5).to_csv(path, index=False)
    print("area share within", dict(zip(RADII, area.round(3))))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
