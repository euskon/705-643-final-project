#!/usr/bin/env python
"""Evaluate TTA, validation-only Platt calibration, and Experiment 3 3D corruptions
on a directory of fine-tuned checkpoints (e.g. runs/archive-v4/finetune or runs/finetune).

    python scripts/v4_1_robustness_and_tta.py --runs-dir runs/archive-v4/finetune --tag v4_archived
    python scripts/v4_1_robustness_and_tta.py --runs-dir runs/finetune --tag v4_1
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

from crag import finetune, models
from crag.cli import setup_logging
from crag.finetune_data import FT_CLASSES
from crag.paths import PROJECT_DIR, add_import_paths
from crag.train import cfg_get, run_eval

add_import_paths()
from openpoints.utils import EasyConfig  # noqa: E402

log = logging.getLogger("v4_1_eval")

MAIN_STRATEGIES = (
    "pointnet2-scratch",
    "pointnet2-decoder_head",
    "pointnet2-full_discriminative",
    "pointnet2-gradual_unfreeze",
    "pointnext-s-scratch",
    "pointnext-s-decoder_head",
    "pointnext-s-full_discriminative",
    "pointnext-s-gradual_unfreeze",
)

CORRUPTIONS = [
    ("clean", None),
    ("rot_90", {"kind": "rotate", "deg": 90}),
    ("rot_180", {"kind": "rotate", "deg": 180}),
    ("rot_270", {"kind": "rotate", "deg": 270}),
    ("drop_25", {"kind": "drop_global", "frac": 0.25}),
    ("drop_50", {"kind": "drop_global", "frac": 0.50}),
    ("drop_75", {"kind": "drop_global", "frac": 0.75}),
    ("voxel_0.35m", {"kind": "voxel", "voxel_m": 0.35}),
    ("voxel_0.50m", {"kind": "voxel", "voxel_m": 0.50}),
    ("voxel_0.75m", {"kind": "voxel", "voxel_m": 0.75}),
    ("patch_2x2m", {"kind": "patch_drop", "n_patches": 2, "radius_m": 2.0}),
    ("patch_4x2m", {"kind": "patch_drop", "n_patches": 4, "radius_m": 2.0}),
    ("patch_6x2m", {"kind": "patch_drop", "n_patches": 6, "radius_m": 2.0}),
    ("jitter_5cm", {"kind": "jitter", "sigma_m": 0.05}),
    ("jitter_10cm", {"kind": "jitter", "sigma_m": 0.10}),
    ("jitter_20cm", {"kind": "jitter", "sigma_m": 0.20}),
    ("scale_0.80", {"kind": "scale", "scale": 0.80}),
    ("scale_1.20", {"kind": "scale", "scale": 1.20}),
]


def _extract_summary(run_name: str, mode: str, val_p: pd.DataFrame, test_p: pd.DataFrame) -> dict:
    cal = finetune.calibrate_on_val(val_p)
    vm = finetune.sample_metrics(val_p, 0.5, cal=cal)
    tm = finetune.sample_metrics(test_p, 0.5, cal=cal)
    rrg = finetune.sample_metrics(test_p[test_p["slug"] == "red-river-gorge"], 0.5, cal=cal)
    hcr = finetune.sample_metrics(
        test_p[(test_p["slug"] == "horseshoe-canyon-ranch") & test_p["source"].isin(["handgathered", "handgathered_nc"])],
        0.5, cal=cal,
    )
    return {
        "run": run_name,
        "eval_mode": mode,
        "val_auroc": vm.get("sample_auroc"),
        "val_acc_05": vm.get("sample_acc"),
        "val_f1_05": vm.get("sample_f1"),
        "val_acc_cal": vm.get("sample_acc_cal"),
        "val_prec_cal": vm.get("sample_precision_cal"),
        "val_f1_cal": vm.get("sample_f1_cal"),
        "test_auroc": tm.get("sample_auroc"),
        "test_acc_05": tm.get("sample_acc"),
        "test_prec_05": tm.get("sample_precision"),
        "test_f1_05": tm.get("sample_f1"),
        "test_acc_cal": tm.get("sample_acc_cal"),
        "test_bal_acc_cal": tm.get("sample_bal_acc_cal"),
        "test_prec_cal": tm.get("sample_precision_cal"),
        "test_rec_cal": tm.get("sample_recall_cal"),
        "test_f1_cal": tm.get("sample_f1_cal"),
        "rrg_auroc": rrg.get("sample_auroc"),
        "rrg_f1_05": rrg.get("sample_f1"),
        "rrg_acc_cal": rrg.get("sample_acc_cal"),
        "rrg_prec_cal": rrg.get("sample_precision_cal"),
        "rrg_f1_cal": rrg.get("sample_f1_cal"),
        "hcr_auroc": hcr.get("sample_auroc"),
        "hcr_acc_05": hcr.get("sample_acc"),
        "hcr_f1_05": hcr.get("sample_f1"),
        "hcr_acc_cal": hcr.get("sample_acc_cal"),
        "hcr_prec_cal": hcr.get("sample_precision_cal"),
        "hcr_rec_cal": hcr.get("sample_recall_cal"),
        "hcr_f1_cal": hcr.get("sample_f1_cal"),
    }


def load_run_model(run_dir: Path, device: torch.device):
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = EasyConfig()
    cfg.update(ck["cfg"])
    model = models.build_model(cfg.model)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True, type=Path)
    ap.add_argument("--runs", help="comma-separated run folder names (default: main 8 strategies or v41-* runs)")
    ap.add_argument("--corruption-runs", help="comma-separated subset of runs for corruption sweep")
    ap.add_argument("--tta-views", type=int, default=12)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "docs" / "results" / "v4.1")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    setup_logging()

    runs_dir = args.runs_dir if args.runs_dir.is_absolute() else PROJECT_DIR / args.runs_dir
    out_dir = args.out_dir if args.out_dir.is_absolute() else PROJECT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.runs:
        run_names = [x.strip() for x in args.runs.split(",") if x.strip()]
    else:
        avail = sorted(p.parent.name for p in runs_dir.glob("*/best.pt"))
        run_names = [r for r in MAIN_STRATEGIES if r in avail] or [r for r in avail if not r.startswith("chk-") and "-hcr-" not in r]

    tta_rows = []
    tta_preds_store = {}
    for name in run_names:
        rdir = runs_dir / name
        if not (rdir / "best.pt").exists():
            continue
        log.info("=== TTA & calibration eval: %s ===", name)
        model, cfg = load_run_model(rdir, device)
        data = finetune.build_datasets(cfg)
        ign = int(cfg_get(cfg, "ignore_index", -1))

        # 1. Single pass (prob_mean - exact V4 protocol)
        hv = finetune.SampleScoreHook(data["val"], 0.5, pool_mode="prob_mean")
        ht = finetune.SampleScoreHook(data["test"], 0.5, pool_mode="prob_mean")
        run_eval(model, DataLoader(data["val"], batch_size=16, num_workers=4), FT_CLASSES, ign, device, hook=hv, per_sample=True)
        run_eval(model, DataLoader(data["test"], batch_size=16, num_workers=4), FT_CLASSES, ign, device, hook=ht, per_sample=True)
        tta_rows.append(_extract_summary(name, "1pass_prob_mean", hv.last_predictions, ht.last_predictions))

        # 2. Multi-view TTA (logit_mean)
        pv_tta = finetune.run_tta_predictions(model, data["val"], n_views=args.tta_views, batch_size=16, device=device, pool_mode="logit_mean")
        pt_tta = finetune.run_tta_predictions(model, data["test"], n_views=args.tta_views, batch_size=16, device=device, pool_mode="logit_mean")
        tta_rows.append(_extract_summary(name, f"tta{args.tta_views}_logit_mean", pv_tta, pt_tta))
        tta_preds_store[name] = (pv_tta, pt_tta)

    tta_df = pd.DataFrame(tta_rows)
    tta_csv = out_dir / f"{args.tag}_tta_calibration.csv"
    tta_df.to_csv(tta_csv, index=False)
    log.info("wrote %s", tta_csv)

    # Corruption benchmark on selected runs
    if args.corruption_runs:
        c_names = [x.strip() for x in args.corruption_runs.split(",") if x.strip()]
    else:
        c_names = [r for r in ("pointnet2-scratch", "pointnext-s-scratch") if (runs_dir / r / "best.pt").exists()]
        if not c_names:
            c_names = run_names[:4]

    corr_rows = []
    for name in c_names:
        rdir = runs_dir / name
        if not (rdir / "best.pt").exists():
            continue
        log.info("=== Corruption suite: %s ===", name)
        model, cfg = load_run_model(rdir, device)
        ign = int(cfg_get(cfg, "ignore_index", -1))
        # Fit calibration on clean validation once (real deployment has no corrupted calibration set)
        clean_data = finetune.build_datasets(cfg)
        hv_clean = finetune.SampleScoreHook(clean_data["val"], 0.5, pool_mode="logit_mean")
        run_eval(model, DataLoader(clean_data["val"], batch_size=16, num_workers=2), FT_CLASSES, ign, device, hook=hv_clean, per_sample=True)
        cal_clean = finetune.calibrate_on_val(hv_clean.last_predictions)

        for cname, cspec in CORRUPTIONS:
            ds_c = finetune.build_datasets(cfg, corruption=cspec)
            ht = finetune.SampleScoreHook(ds_c["test"], 0.5, pool_mode="logit_mean")
            run_eval(model, DataLoader(ds_c["test"], batch_size=16, num_workers=2), FT_CLASSES, ign, device, hook=ht, per_sample=True)
            tp = ht.last_predictions
            tm = finetune.sample_metrics(tp, 0.5, cal=cal_clean)
            rrg = finetune.sample_metrics(tp[tp["slug"] == "red-river-gorge"], 0.5, cal=cal_clean)
            hcr = finetune.sample_metrics(
                tp[(tp["slug"] == "horseshoe-canyon-ranch") & tp["source"].isin(["handgathered", "handgathered_nc"])],
                0.5, cal=cal_clean,
            )
            corr_rows.append({
                "run": name,
                "corruption": cname,
                "test_auroc": tm.get("sample_auroc"),
                "test_acc_cal": tm.get("sample_acc_cal"),
                "test_prec_cal": tm.get("sample_precision_cal"),
                "test_f1_cal": tm.get("sample_f1_cal"),
                "rrg_auroc": rrg.get("sample_auroc"),
                "rrg_f1_cal": rrg.get("sample_f1_cal"),
                "hcr_auroc": hcr.get("sample_auroc"),
                "hcr_f1_cal": hcr.get("sample_f1_cal"),
            })

    corr_df = pd.DataFrame(corr_rows)
    corr_csv = out_dir / f"{args.tag}_corruptions.csv"
    corr_df.to_csv(corr_csv, index=False)
    log.info("wrote %s", corr_csv)
    with pd.option_context("display.width", 220, "display.max_rows", 100, "display.float_format", "{:.3f}".format):
        print("\n=== TTA & CALIBRATION ===")
        print(tta_df[["run", "eval_mode", "val_auroc", "val_f1_05", "val_f1_cal", "test_auroc", "test_f1_05", "test_acc_cal", "test_prec_cal", "test_f1_cal", "rrg_auroc", "rrg_f1_cal", "hcr_auroc", "hcr_acc_cal", "hcr_prec_cal", "hcr_f1_cal"]].to_string(index=False))
        print("\n=== CORRUPTIONS ===")
        print(corr_df.to_string(index=False))


if __name__ == "__main__":
    main()
