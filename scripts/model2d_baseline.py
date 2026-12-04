#!/usr/bin/env python
"""2D model - geometric baselines with no training, scored exactly like the trained runs.

A model has to beat these to show it learned more than "steep = climbable".
Each score is computed on the bare-earth height of the image, within the 3D
cylinder radius (2.5 m) of the centre:

* ``slope_mean``: mean steepness (degrees / 90);
* ``slope_max``: steepest cell (degrees / 90);
* ``relief``: highest minus lowest height in the whole image (metres);
* ``terrain_above``: 1 - position, where position = (centre height - lowest) /
  (highest - lowest) in the image. High when much of the image's terrain rises
  above the point. Centre height = mean of the 4 centre pixels (the centre
  pixel of an odd-sized crop, which resampling already made that mean).

With ``--crop-m``, every score is computed on the same centred crop the
trained models see (``crag.model2d_train.centre_crop``); the 2.5 m cylinder
fits in every crop from 5 m up.

    python scripts/model2d_baseline.py                 # data/raster/v3 -> runs/model2d/v3/baselines/<name>/
    python scripts/model2d_baseline.py --data v4       # data/raster/v4 -> runs/model2d/v4/baselines/<name>/
    python scripts/model2d_baseline.py --data v4 --crop-m 20,12,10,7.5,5 --out v4_improvement/phase0
        # -> runs/model2d/v4_improvement/phase0/baselines/<name>-crop<c>m/

Writes ``predictions_best.csv`` and ``eval_best.json`` per baseline, like
``scripts/model2d_eval.py``, so ``scripts/model2d_compare.py`` lists them too.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from crag import model2d_train as m2
from crag.cli import parse_list, setup_logging
from crag.model2d_raster import CHANNELS, slope_deg

log = logging.getLogger("model2d_baseline")
CYLINDER_M = 2.5  # crag.finetune_data.build_blocks(cyl_m=...)


def terrain_above(dem: np.ndarray) -> np.ndarray:
    """1 - (centre height - lowest) / (highest - lowest) per image (B, k, k); 0.5 for a flat image."""
    k = dem.shape[-1]
    c = slice(k // 2 - 1, k // 2 + 1) if k % 2 == 0 else slice(k // 2, k // 2 + 1)
    centre = dem[:, c, c].mean((1, 2))
    lo, hi = dem.min((1, 2)), dem.max((1, 2))
    span = hi - lo
    pos = np.where(span > 0, (centre - lo) / np.where(span > 0, span, 1.0), 0.5)
    return 1.0 - pos


def scores_for(dem: np.ndarray, res_m: float) -> dict[str, np.ndarray]:
    """Baseline scores of height images (B, k, k)."""
    k = dem.shape[-1]
    slope = slope_deg(dem, res_m)
    c = (np.arange(k) + 0.5 - k / 2) * res_m
    centre = np.hypot(*np.meshgrid(c, c)) <= CYLINDER_M
    return {
        "slope_mean": slope[:, centre].mean(1) / 90.0,
        "slope_max": slope[:, centre].max(1) / 90.0,
        "relief": dem.max((1, 2)) - dem.min((1, 2)),
        "terrain_above": terrain_above(dem),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="v3", help="data/raster/<name>")
    ap.add_argument("--crop-m", help="comma-separated crop sides in metres (e.g. 20,12,5); default: the whole image, old names")
    ap.add_argument("--out", help="folder under runs/model2d/ (default: <data>); baselines go to <out>/baselines/")
    args = ap.parse_args()
    setup_logging()

    images, index, meta = m2.load_data({"data": {"name": args.data}})
    index = index[index["split"].isin(["val", "test"])].reset_index(drop=True)
    res_m, n = meta["config"]["res_m"], meta["shape"][-1]
    stored = torch.from_numpy(np.ascontiguousarray(images[index["row"].to_numpy()]))
    root = (m2.RUNS_DIR / args.out if args.out else m2.runs_root(args.data)) / m2.BASELINES
    crops = [float(c) for c in parse_list(args.crop_m)] if args.crop_m else [None]
    for crop in crops:
        k = m2.crop_pixels({"data": {"crop_m": crop}}, n, res_m)
        dem = m2.centre_crop(stored, k, res_m)[:, CHANNELS.index("dem")].numpy()
        suffix = "" if crop is None else f"-crop{crop:g}m"
        for name, s in scores_for(dem, res_m).items():
            run_dir = root / f"{name}{suffix}"
            run_dir.mkdir(parents=True, exist_ok=True)
            res = m2.write_eval(run_dir, m2.predictions(index, s), {"run": f"baseline-{name}{suffix}", "pretrain": "baseline", "strategy": "baseline",
                                                                    "input": name, "crop_m": crop})
            h = res.get("horseshoe", {})
            log.info("%-26s val AUROC %.3f | test AUROC %.3f hard %.3f | Horseshoe AUROC %.3f, hand Climb vs Nc %.3f", f"{name}{suffix}",
                     res["splits"]["val"].get("sample_auroc", np.nan), res["splits"]["test"].get("sample_auroc", np.nan),
                     res["splits"]["test"].get("sample_auroc_hard", np.nan), h.get("auroc", np.nan), h.get("hand_auroc", np.nan))


if __name__ == "__main__":
    main()
