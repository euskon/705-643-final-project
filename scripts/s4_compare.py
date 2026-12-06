#!/usr/bin/env python
"""Step 4 - compare fine-tuning runs (reads every runs/finetune/*/eval_best.json)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from crag import wandb_utils
from crag.paths import RUNS_DIR

COLS = [
    "sample_auroc", "single_pass_auroc", "sample_ap",
    "sample_acc", "sample_bal_acc", "sample_precision", "sample_f1",
    "sample_acc_cal", "sample_bal_acc_cal", "sample_precision_cal", "sample_f1_cal",
    "sample_auroc_hard", "loss", "bal_loss", "iou_climbable",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=RUNS_DIR / "finetune")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", type=Path)
    wandb_utils.add_cli(ap, default="disabled")
    args = ap.parse_args()

    rows = []
    for f in sorted(args.runs.glob(f"*/eval_{args.ckpt}.json")):
        r = json.loads(f.read_text())
        row = {"run": f.parent.name, "strategy": r.get("strategy"), "epoch": r.get("epoch"), "tta_views": r.get("tta_views", 1)}
        for split in ("val", "test"):
            for c in COLS:
                row[f"{split}_{c}"] = r.get(split, {}).get(c)
        t = r.get("test", {})
        rrg = t.get("per_area", {}).get("red-river-gorge", {})
        row["rrg_test_auroc"] = rrg.get("sample_auroc")
        row["rrg_test_acc_cal"] = rrg.get("sample_acc_cal")
        row["rrg_test_prec_cal"] = rrg.get("sample_precision_cal")
        row["rrg_test_f1_cal"] = rrg.get("sample_f1_cal")
        for k in ("hcr_climb_vs_nc", "hcr_climb_vs_nc_high_medium"):
            row[f"{k}_auroc"] = t.get(k, {}).get("sample_auroc")
        hcr = t.get("hcr_climb_vs_nc", {})
        row["hcr_acc_cal"] = hcr.get("sample_acc_cal")
        row["hcr_prec_cal"] = hcr.get("sample_precision_cal")
        row["hcr_f1_cal"] = hcr.get("sample_f1_cal")
        row["hcr_pair_acc"] = hcr.get("pair_acc")
        row["hcr_pair_n"] = hcr.get("pair_n")
        rows.append(row)
    if not rows:
        sys.exit(f"no eval_{args.ckpt}.json under {args.runs} - run s4_eval_finetune.py first")
    df = pd.DataFrame(rows).sort_values("val_sample_auroc", ascending=False)
    out = args.out or (args.runs / "comparison.csv")
    df.to_csv(out, index=False)
    disp_cols = [
        "run", "epoch", "val_sample_auroc", "val_sample_f1_cal",
        "test_sample_auroc", "test_sample_acc_cal", "test_sample_precision_cal", "test_sample_f1_cal",
        "rrg_test_auroc", "rrg_test_f1_cal",
        "hcr_climb_vs_nc_auroc", "hcr_acc_cal", "hcr_prec_cal", "hcr_f1_cal",
    ]
    disp_cols = [c for c in disp_cols if c in df.columns]
    with pd.option_context("display.width", 240, "display.max_columns", 25, "display.float_format", "{:.3f}".format):
        print(df[disp_cols].to_string(index=False))
    print(f"\nselected by val AUROC: {df.iloc[0]['run']}  (wrote {out})")
    run = wandb_utils.init(args.wandb, args.wandb_project, job_type="analysis", name="finetune-comparison", group="finetune-eval")
    if run is not None:
        import wandb

        run.log({"finetune/comparison": wandb.Table(dataframe=df)})
        run.finish()


if __name__ == "__main__":
    main()
