#!/usr/bin/env python
"""Phase 2 - crop size (2a) and small-crop network input (2b): accuracy vs each crop's no-training bars,
how closely each model tracks the shortcut, and training-sample scores (plain centred crops, averaged weights).

    python scripts/model2d/v4_improvement/phase2/crop_summary.py

Runs: ``runs/model2d/v4_improvement/phase2/2a-crop*`` and ``2b-*``, plus the 12 m Phase 0 reference
(``0c-lr5e-4-wd0.05``) and the Phase 5 seeds 3-4 of 5 m and 12 m (identical settings). Bars: ``runs/model2d/v4_improvement/phase0/baselines/<baseline>-crop<c>m``.
Writes ``docs/results/model2d/v4_improvement/phase2/crop_runs.csv`` (per run) and ``crop_summary.csv`` (per setting).
Horseshoe is not used here (ground rules); see ``crop_horseshoe.py`` for the later Horseshoe look.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from crag import model2d_train as m2

OUT = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase2"
P0 = m2.RUNS_DIR / "v4_improvement" / "phase0"
# setting -> (crop m, run-name stems under runs/model2d/v4_improvement/). Main sweep: 2, 3, 5, 8, 12 m, 5 seeds each,
# identical settings (5 m and 12 m seeds 3-4 were trained in Phase 5 with the same configs). 7.5 m (odd 15-px crop,
# the only one not cut as an exact slice) and 10 m are the original 3-seed runs, kept for the record.
RUNS = {"2 m": (2, ["phase2/2a-crop2m"]), "3 m": (3, ["phase2/2a-crop3m"]),
        "5 m": (5, ["phase2/2a-crop5m", "phase5/5-r18-5m"]), "8 m": (8, ["phase2/2a-crop8m"]),
        "12 m": (12, ["phase0/0c-lr5e-4-wd0.05", "phase5/5-r18-12m"]),
        "7.5 m (old)": (7.5, ["phase2/2a-crop7.5m"]), "10 m (old)": (10, ["phase2/2a-crop10m"]),
        "5 m, input 112": (5, ["phase2/2b-crop5m-in112"]), "5 m, input 224, no max-pool": (5, ["phase2/2b-crop5m-in224-nomp"]),
        "5 m, input 112, no max-pool": (5, ["phase2/2b-crop5m-in112-nomp"]), "5 m, input 64, no max-pool": (5, ["phase2/2b-crop5m-in64-nomp"])}
GROUPS = {"val": lambda p: p["split"] == "val", "rrg": lambda p: (p["split"] == "test") & (p["slug"] == "red-river-gorge")}


def auroc(p: pd.DataFrame, col: str = "score") -> float:
    return roc_auc_score(p["label"], p[col])


def main() -> None:
    rows = []
    for setting, (crop, stems) in RUNS.items():
        bars = {b: pd.read_csv(P0 / "baselines" / f"{b}-crop{crop:g}m" / "predictions_best.csv").set_index("sample_id")["score"]
                for b in ("terrain_above", "slope_max")}
        for run in sorted(r for stem in stems for r in (m2.RUNS_DIR / "v4_improvement").glob(f"{stem}-full_discriminative-s*")):
            p = pd.read_csv(run / "predictions_best.csv")
            p["terrain_above"] = p["sample_id"].map(bars["terrain_above"])
            p["slope_max"] = p["sample_id"].map(bars["slope_max"])
            log = pd.read_csv(run / "log.csv")
            best = log[log["best"].astype(bool)].iloc[-1]
            cfg, pipe, model = m2.load_run(run, "cuda")
            images, index, _ = m2.load_data(cfg)
            tr = index[index["split"] == "train"]
            x = torch.from_numpy(np.ascontiguousarray(images[tr["row"].to_numpy()])).cuda()
            r = {"setting": setting, "crop_m": crop, "run": run.name, "train_auroc": roc_auc_score(tr["label"], m2.predict(pipe, model, x)), "seed": int(run.name[-1]), "best_epoch": int(best["epoch"]), "epochs_run": len(log),
                 "train_loss_best": best["train_loss"], "jump_val_auroc": log["val_sample_auroc"].diff().abs().mean(),
                 "val_auroc_hard": json.loads((run / "eval_best.json").read_text())["splits"]["val"]["sample_auroc_hard"]}
            for g, sel in GROUPS.items():
                q = p[sel(p)]
                r[f"{g}_auroc"] = auroc(q)
                r[f"{g}_bar_terrain_above"] = auroc(q, "terrain_above")
                r[f"{g}_bar_slope_max"] = auroc(q, "slope_max")
                r[f"{g}_rho_terrain_above"] = spearmanr(q["score"], q["terrain_above"]).statistic
                r[f"{g}_rho_slope_max"] = spearmanr(q["score"], q["slope_max"]).statistic
            rows.append(r)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(OUT / "crop_runs.csv", index=False)
    d["train_minus_val_auroc"] = d["train_auroc"] - d["val_auroc"]
    cols = [c for c in d.columns if c not in ("setting", "run", "seed", "crop_m")]
    s = d.groupby("setting", sort=False)[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.round(4).to_csv(OUT / "crop_summary.csv")
    pd.set_option("display.width", 250)
    show = ["train_auroc", "val_auroc", "val_auroc_hard", "val_bar_terrain_above", "val_bar_slope_max", "rrg_auroc", "rrg_bar_terrain_above", "rrg_bar_slope_max",
            "val_rho_terrain_above", "rrg_rho_terrain_above", "val_rho_slope_max", "train_loss_best", "best_epoch", "jump_val_auroc"]
    print(d.groupby("setting", sort=False)[show].mean().round(3).to_string())
    print(d.groupby("setting", sort=False)[["val_auroc", "rrg_auroc"]].std().round(3).to_string())
    print(d.pivot(index="setting", columns="seed", values=["val_auroc", "rrg_auroc"]).round(3).to_string())
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
