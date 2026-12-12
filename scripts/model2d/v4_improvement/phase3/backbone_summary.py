#!/usr/bin/env python
"""Phase 3 - backbone x learning-rate grid at the 12 m reference settings (3a) and on the 5 m crop (3b).

    python scripts/model2d/v4_improvement/phase3/backbone_summary.py

Runs: ``runs/model2d/v4_improvement/phase3/3{a,b}-<backbone>-lr<lr>``, plus ResNet-18 runs reused with identical
settings: at 12 m, 2e-4 and 5e-4 (Phase 0 ``0c-lr{2e-4,5e-4}-wd0.05``); at 5 m, 5e-4 (Phase 2 ``2a-crop5m``).
Reports validation (choice), Red River Gorge test and each crop's no-training bar, training-sample AUROC (plain centred crop, averaged weights), selected epoch and
epoch-to-epoch jumps. Writes ``docs/results/model2d/v4_improvement/phase3/backbone_runs.csv`` and
``backbone_summary.csv``. Horseshoe is not used (ground rules).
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

OUT = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase3"
V4 = m2.RUNS_DIR / "v4_improvement"
BACKBONES = {"resnet18": "ResNet-18", "resnet34": "ResNet-34", "resnet50": "ResNet-50", "cnv2atto": "ConvNeXt V2 atto", "cnv2nano": "ConvNeXt V2 nano"}
LRS = ("2e-4", "5e-4", "1e-3")
GROUPS = {"val": lambda p: p["split"] == "val", "rrg": lambda p: (p["split"] == "test") & (p["slug"] == "red-river-gorge")}


def stem(crop: int, bb: str, lr: str) -> str:
    if crop == 12:
        return f"phase0/0c-lr{lr}-wd0.05" if bb == "resnet18" and lr != "1e-3" else f"phase3/3a-{bb}-lr{lr}"
    return "phase2/2a-crop5m" if (bb, lr) == ("resnet18", "5e-4") else f"phase3/3b-{bb}-lr{lr}"


def score_run(run: Path, crop: int, name: str, lr: str, bar: pd.Series, data: tuple) -> dict:
    p = pd.read_csv(run / "predictions_best.csv")
    p["terrain_above"] = p["sample_id"].map(bar)
    log = pd.read_csv(run / "log.csv")
    best = log[log["best"].astype(bool)].iloc[-1]
    cfg, pipe, model = m2.load_run(run, "cuda")
    images, index, _ = data
    tr = index[index["split"] == "train"]
    x = torch.from_numpy(np.ascontiguousarray(images[tr["row"].to_numpy()])).cuda()
    r = {"crop_m": crop, "backbone": name, "lr": lr, "run": run.name, "seed": int(run.name[-1]),
         "params_m": sum(q.numel() for q in model.parameters()) / 1e6,
         "train_auroc": roc_auc_score(tr["label"], m2.predict(pipe, model, x)),
         "best_epoch": int(best["epoch"]), "epochs_run": len(log), "jump_val_auroc": log["val_sample_auroc"].diff().abs().mean(),
         "val_auroc_hard": json.loads((run / "eval_best.json").read_text())["splits"]["val"]["sample_auroc_hard"]}
    for g, sel in GROUPS.items():
        q = p[sel(p)]
        r[f"{g}_auroc"] = roc_auc_score(q["label"], q["score"])
        r[f"{g}_bar_terrain_above"] = roc_auc_score(q["label"], q["terrain_above"])
        r[f"{g}_rho_terrain_above"] = spearmanr(q["score"], q["terrain_above"]).statistic
    del model
    torch.cuda.empty_cache()
    return r


def main() -> None:
    rows, data = [], None
    for crop in (12, 5):
        bar = pd.read_csv(V4 / "phase0" / "baselines" / f"terrain_above-crop{crop}m" / "predictions_best.csv").set_index("sample_id")["score"]
        for bb, name in BACKBONES.items():
            for lr in LRS:
                for run in sorted(V4.glob(f"{stem(crop, bb, lr)}-full_discriminative-s*")):
                    if data is None:
                        data = m2.load_data(m2.load_run(run, "cpu")[0])
                    rows.append(score_run(run, crop, name, lr, bar, data))
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(OUT / "backbone_runs.csv", index=False)
    d["train_minus_val_auroc"] = d["train_auroc"] - d["val_auroc"]
    keys = ["crop_m", "backbone", "lr"]
    cols = [c for c in d.columns if c not in (*keys, "run", "seed")]
    s = d.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.round(4).to_csv(OUT / "backbone_summary.csv")
    pd.set_option("display.width", 250)
    show = ["params_m", "train_auroc", "val_auroc", "val_auroc_hard", "rrg_auroc", "val_rho_terrain_above", "rrg_rho_terrain_above", "best_epoch", "epochs_run", "jump_val_auroc"]
    g = d.groupby(keys, sort=False)
    print(g[show].mean().round(3).to_string())
    print(g[["val_auroc", "rrg_auroc", "train_minus_val_auroc"]].agg(["mean", "std"]).round(3).to_string())
    print(d.pivot_table(index=keys, columns="seed", values=["val_auroc", "rrg_auroc"], sort=False).round(3).to_string())
    print(d.groupby("crop_m")[["val_bar_terrain_above", "rrg_bar_terrain_above"]].first().round(3).to_string())
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
