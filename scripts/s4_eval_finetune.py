#!/usr/bin/env python
"""Step 4 - evaluate a fine-tuned checkpoint (best by default) on val and test.

Reports per-point metrics (per-sample loss, IoU) and per-sample metrics (AUROC, AP,
accuracy, balanced accuracy, precision, recall, F1 — both at 0.50 and with prior-balanced
Platt calibration fitted on validation only), overall and per area, with optional
multi-view Test-Time Augmentation (``--tta-views``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from crag import finetune, models, wandb_utils
from crag.cli import setup_logging
from crag.finetune_data import FT_CLASSES
from crag.paths import PROJECT_DIR, add_import_paths
from crag.train import cfg_get, run_eval

add_import_paths()
from openpoints.utils import EasyConfig  # noqa: E402

log = logging.getLogger("eval_finetune")


def _enrich_split_metrics(res: dict, p: pd.DataFrame, threshold: float, cal: dict | None) -> None:
    res.update(finetune.sample_metrics(p, threshold, cal=cal))
    res["per_area"] = {slug: finetune.sample_metrics(g, threshold, cal=cal) for slug, g in p.groupby("slug")}
    hand = p[(p["slug"] == "horseshoe-canyon-ranch") & p["source"].isin(["handgathered", "handgathered_nc"])]
    if len(hand):
        res["hcr_climb_vs_nc"] = finetune.sample_metrics(hand, threshold, cal=cal)
        hm = hand[hand.get("judge_confidence", pd.Series("", index=hand.index)).astype(str) != "low"]
        res["hcr_climb_vs_nc_high_medium"] = finetune.sample_metrics(hm, threshold, cal=cal)
        res["hcr_all"] = res["per_area"].get("horseshoe-canyon-ranch", {})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--pool-mode", default="logit_mean", choices=["prob_mean", "logit_mean", "logit_trimmed"])
    ap.add_argument("--tta-views", type=int, default=8, help="number of deterministic TTA views (1 = single pass)")
    ap.add_argument("--out-tag", default="", help="optional suffix on eval_<ckpt><tag>.json / predictions_<ckpt><tag>.csv")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    wandb_utils.add_cli(ap, default="disabled")
    args = ap.parse_args()
    setup_logging()

    run = args.run if args.run.is_absolute() else PROJECT_DIR / args.run
    ck = torch.load(run / args.ckpt, map_location="cpu", weights_only=False)
    cfg = EasyConfig()
    cfg.update(ck["cfg"])
    model = models.build_model(cfg.model)
    model.load_state_dict(ck["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    data = finetune.build_datasets(cfg)
    ign = int(cfg_get(cfg, "ignore_index", -1))
    per_sample = str(cfg_get(cfg, "loss_weighting", "per_point")) == "per_sample"

    requested = [s.strip() for s in args.splits.split(",") if s.strip()]
    # Always evaluate val first if available so calibration comes strictly from val
    eval_order = (["val"] if "val" not in requested and len(data["val"]) > 0 else []) + requested

    results = {
        "checkpoint": str(run / args.ckpt),
        "epoch": ck.get("epoch"),
        "strategy": cfg_get(cfg, "strategy"),
        "train_best_val_loss": ck.get("best_val_loss"),
        "monitor": ck.get("monitor", "loss"),
        "pool_mode": args.pool_mode,
        "tta_views": args.tta_views,
    }
    preds = []
    cal = None
    for split in eval_order:
        ds = data[split]
        if len(ds) == 0:
            log.warning("split %s empty", split)
            continue
        hook = finetune.SampleScoreHook(ds, args.threshold, pool_mode=args.pool_mode)
        res = run_eval(
            model, DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers),
            FT_CLASSES, ign, device, hook=hook, per_sample=per_sample,
        )
        res.pop("confusion", None)
        p_single = hook.last_predictions
        res["single_pass_auroc"] = float(res.get("sample_auroc", float("nan")))

        if args.tta_views > 1:
            p = finetune.run_tta_predictions(
                model, ds, n_views=args.tta_views, batch_size=args.batch_size,
                device=device, pool_mode=args.pool_mode,
            )
        else:
            p = p_single

        if split == "val":
            cal = finetune.calibrate_on_val(p)
            results["calibration"] = cal

        if cal is not None:
            p = p.assign(score_cal=finetune.apply_calibration(p, cal))

        if split not in requested:
            continue

        _enrich_split_metrics(res, p, args.threshold, cal)
        preds.append(p)
        results[split] = res
        log.info(
            "%s (tta=%d): loss %.4f | AUROC %.3f (1-pass %.3f)  AP %.3f | @0.50: Acc %.3f Prec %.3f F1 %.3f | @cal: Acc %.3f BalAcc %.3f Prec %.3f F1 %.3f",
            split, args.tta_views, res["loss"],
            res.get("sample_auroc", float("nan")), res.get("single_pass_auroc", float("nan")), res.get("sample_ap", float("nan")),
            res.get("sample_acc", float("nan")), res.get("sample_precision", float("nan")), res.get("sample_f1", float("nan")),
            res.get("sample_acc_cal", float("nan")), res.get("sample_bal_acc_cal", float("nan")),
            res.get("sample_precision_cal", float("nan")), res.get("sample_f1_cal", float("nan")),
        )
        if "hcr_climb_vs_nc" in res:
            h = res["hcr_climb_vs_nc"]
            log.info(
                "  Horseshoe Climb vs Nc (n=%d): AUROC %.3f (high+med %.3f) | @0.50 F1 %.3f | @cal Acc %.3f Prec %.3f Rec %.3f F1 %.3f",
                h["sample_n"], h.get("sample_auroc", float("nan")),
                res["hcr_climb_vs_nc_high_medium"].get("sample_auroc", float("nan")),
                h.get("sample_f1", float("nan")),
                h.get("sample_acc_cal", float("nan")), h.get("sample_precision_cal", float("nan")),
                h.get("sample_recall_cal", float("nan")), h.get("sample_f1_cal", float("nan")),
            )

    stem = Path(args.ckpt).stem + args.out_tag
    if preds:
        pd.concat(preds).to_csv(run / f"predictions_{stem}.csv", index=False)
    (run / f"eval_{stem}.json").write_text(json.dumps(results, indent=1, default=float))
    log.info("wrote %s", run / f"eval_{stem}.json")
    wb = wandb_utils.init(args.wandb, args.wandb_project, name=f"{run.name}-eval{args.out_tag}", job_type="eval", group="finetune-eval", config={"run": run.name, "strategy": results["strategy"]})
    if wb is not None:
        wb.summary.update({f"{s}/{k}": v for s in ("val", "test") if s in results for k, v in results[s].items() if isinstance(v, (int, float))})
        wb.finish()


if __name__ == "__main__":
    main()
