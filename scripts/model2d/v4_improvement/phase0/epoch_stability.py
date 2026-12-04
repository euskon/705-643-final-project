#!/usr/bin/env python
"""Phase 0 - how much training jumps between epochs, and how far validation pulls away from training.

    python scripts/model2d/v4_improvement/phase0/epoch_stability.py --runs v4/no_pseudolabel --label before
    python scripts/model2d/v4_improvement/phase0/epoch_stability.py --runs v4_improvement/phase0 --label 0b

Reads every ``runs/model2d/<runs>/*/log.csv`` (one row per epoch) and gives, per run:

* ``jump_val_loss`` / ``jump_val_auroc``: mean absolute change between consecutive epochs, over all epochs run;
* ``gap_best`` / ``gap_last``: validation loss - training loss, at the selected epoch and at the last epoch;
* ``best_epoch``, ``epochs_run``, and the lowest / highest validation AUROC over the epochs.

With EMA on, training loss comes from the weights being trained and validation from the averaged copy.
Writes ``docs/results/model2d/v4_improvement/phase0/epoch_stability_<label>.csv`` (per run) and prints
the mean +- standard deviation per setup (the run name without ``-s<seed>``).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pandas as pd

from crag import model2d_train as m2
from crag.paths import PROJECT_DIR

OUT_DIR = PROJECT_DIR / "docs" / "results" / "model2d" / "v4_improvement" / "phase0"
MEASURES = ["jump_val_loss", "jump_val_auroc", "gap_best", "gap_last", "best_epoch", "epochs_run", "val_auroc_min", "val_auroc_max"]


def stability(log: pd.DataFrame) -> dict:
    best = log.index[log["best"].astype(bool)]
    b = log.loc[best[-1]] if len(best) else log.iloc[-1]
    last = log.iloc[-1]
    return {
        "jump_val_loss": float(log["val_loss"].diff().abs().mean()),
        "jump_val_auroc": float(log["val_sample_auroc"].diff().abs().mean()),
        "gap_best": float(b["val_loss"] - b["train_loss"]),
        "gap_last": float(last["val_loss"] - last["train_loss"]),
        "best_epoch": int(b["epoch"]),
        "epochs_run": len(log),
        "val_auroc_min": float(log["val_sample_auroc"].min()),
        "val_auroc_max": float(log["val_sample_auroc"].max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="folder under runs/model2d/ holding run folders")
    ap.add_argument("--label", required=True, help="output file suffix, e.g. before / 0b")
    ap.add_argument("--exclude", default="checks", help="skip run folders under this sub-folder name")
    args = ap.parse_args()

    rows = []
    for p in sorted((m2.RUNS_DIR / args.runs).glob("*/log.csv")):
        if p.parent.parent.name == args.exclude:
            continue
        rows.append({"run": p.parent.name, "setup": re.sub(r"-s\d+$", "", p.parent.name), **stability(pd.read_csv(p))})
    if not rows:
        sys.exit(f"no log.csv under {m2.RUNS_DIR / args.runs}")
    d = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"epoch_stability_{args.label}.csv"
    d.round(4).to_csv(out, index=False)

    g = d.groupby("setup")[MEASURES]
    summary = g.mean().round(3).astype(str) + " +- " + g.std().round(3).astype(str)
    summary.insert(0, "runs", g.size())
    pd.set_option("display.width", 250)
    print(summary.reset_index().to_string(index=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
