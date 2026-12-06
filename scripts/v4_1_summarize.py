#!/usr/bin/env python
"""Aggregate V4.1 multi-seed runs into 3-seed mean ± s.d. tables, 3-seed ensembles,
and validation-selected cross-backbone ensembles under docs/results/v4.1/.

    python scripts/v4_1_summarize.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from crag import finetune
from crag.paths import PROJECT_DIR, RUNS_DIR

OUT_DIR = PROJECT_DIR / "docs" / "results" / "v4.1"


def _group_prefix(run_name: str) -> str:
    return re.sub(r"-s\d+$", "", run_name)


def _eval_pred_df(val_p: pd.DataFrame, test_p: pd.DataFrame) -> dict:
    cal = finetune.calibrate_on_val(val_p)
    vm = finetune.sample_metrics(val_p, 0.5, cal=cal)
    tm = finetune.sample_metrics(test_p, 0.5, cal=cal)
    rrg = finetune.sample_metrics(test_p[test_p["slug"] == "red-river-gorge"], 0.5, cal=cal)
    hand = test_p[(test_p["slug"] == "horseshoe-canyon-ranch") & test_p["source"].isin(["handgathered", "handgathered_nc"])]
    hcr = finetune.sample_metrics(hand, 0.5, cal=cal)
    hm = finetune.sample_metrics(hand[hand.get("judge_confidence", pd.Series("", index=hand.index)).astype(str) != "low"], 0.5, cal=cal)
    return {
        "val_auroc": vm.get("sample_auroc"),
        "val_ap": vm.get("sample_ap"),
        "val_acc_cal": vm.get("sample_acc_cal"),
        "val_prec_cal": vm.get("sample_precision_cal"),
        "val_f1_cal": vm.get("sample_f1_cal"),
        "rrg_auroc": rrg.get("sample_auroc"),
        "rrg_acc_cal": rrg.get("sample_acc_cal"),
        "rrg_prec_cal": rrg.get("sample_precision_cal"),
        "rrg_f1_cal": rrg.get("sample_f1_cal"),
        "test_auroc": tm.get("sample_auroc"),
        "test_ap": tm.get("sample_ap"),
        "test_acc_05": tm.get("sample_acc"),
        "test_f1_05": tm.get("sample_f1"),
        "test_acc_cal": tm.get("sample_acc_cal"),
        "test_bal_acc_cal": tm.get("sample_bal_acc_cal"),
        "test_prec_cal": tm.get("sample_precision_cal"),
        "test_rec_cal": tm.get("sample_recall_cal"),
        "test_f1_cal": tm.get("sample_f1_cal"),
        "hcr_auroc": hcr.get("sample_auroc"),
        "hcr_hm_auroc": hm.get("sample_auroc"),
        "hcr_acc_05": hcr.get("sample_acc"),
        "hcr_f1_05": hcr.get("sample_f1"),
        "hcr_acc_cal": hcr.get("sample_acc_cal"),
        "hcr_bal_acc_cal": hcr.get("sample_bal_acc_cal"),
        "hcr_prec_cal": hcr.get("sample_precision_cal"),
        "hcr_rec_cal": hcr.get("sample_recall_cal"),
        "hcr_f1_cal": hcr.get("sample_f1_cal"),
    }


def _ensemble_predictions(run_dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine multiple runs by averaging standardized validation-calibrated log-odds."""
    dfs = []
    for rd in run_dirs:
        p = pd.read_csv(rd / "predictions_best.csv")
        val_sub = p[p["split"] == "val"]
        cal = finetune.calibrate_on_val(val_sub)
        sc = np.clip(finetune.apply_calibration(p, cal), 1e-6, 1.0 - 1e-6)
        cal_logit = np.log(sc / (1.0 - sc))
        p = p.assign(cal_logit=cal_logit)
        dfs.append(p.set_index(["split", "sample_id"]))

    base = dfs[0].copy()
    mean_lo = np.mean([d.loc[base.index, "cal_logit"].to_numpy() for d in dfs], axis=0)
    base["logit"] = mean_lo
    base["score"] = 1.0 / (1.0 + np.exp(-np.clip(mean_lo, -30.0, 30.0)))
    merged = base.reset_index()
    return merged[merged["split"] == "val"].copy(), merged[merged["split"] == "test"].copy()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ft_dir = RUNS_DIR / "finetune"
    eval_files = sorted(ft_dir.glob("v4.1-*/eval_best.json"))
    if not eval_files:
        sys.exit("No v4.1-*/eval_best.json runs found under runs/finetune")

    per_run = []
    by_group: dict[str, list[Path]] = {}
    for ef in eval_files:
        rdir = ef.parent
        name = rdir.name
        grp = _group_prefix(name)
        by_group.setdefault(grp, []).append(rdir)
        p = pd.read_csv(rdir / "predictions_best.csv")
        ev = json.loads(ef.read_text())
        m = _eval_pred_df(p[p["split"] == "val"], p[p["split"] == "test"])
        per_run.append({"run": name, "group": grp, "epoch": ev.get("epoch"), **m})

    run_df = pd.DataFrame(per_run)
    run_df.to_csv(OUT_DIR / "v4_1_all_runs.csv", index=False)

    # 1. Per-group mean & std across seeds
    metric_cols = [c for c in run_df.columns if c not in ("run", "group", "epoch")]
    grp_rows = []
    ens_rows = []
    for grp, rdirs in sorted(by_group.items()):
        sub = run_df[run_df["group"] == grp]
        row = {"setup": grp, "n_seeds": len(sub)}
        for c in metric_cols:
            row[f"{c}_mean"] = float(sub[c].mean())
            row[f"{c}_std"] = float(sub[c].std(ddof=1)) if len(sub) > 1 else 0.0
        grp_rows.append(row)

        if len(rdirs) >= 2:
            vp, tp = _ensemble_predictions(rdirs)
            ens_rows.append({"ensemble": f"{grp} ({len(rdirs)}-seed ensemble)", **_eval_pred_df(vp, tp)})

    grp_df = pd.DataFrame(grp_rows).sort_values("val_auroc_mean", ascending=False)
    grp_df.to_csv(OUT_DIR / "v4_1_seed_summary.csv", index=False)

    # 2. Cross-backbone ensembles selected strictly by validation AUROC
    main_grps = grp_df[~grp_df["setup"].str.contains("-abl")]
    best_per_arch = []
    for arch_tag in ("v4.1-pointnet2-", "v4.1-pointnext-s-", "v4.1-pointnet2-msg-"):
        cand = main_grps[main_grps["setup"].str.startswith(arch_tag)]
        if len(cand):
            best_per_arch.append(cand.iloc[0]["setup"])

    if len(best_per_arch) >= 2:
        combo_dirs = [rd for g in best_per_arch for rd in by_group[g]]
        vp, tp = _ensemble_predictions(combo_dirs)
        ens_rows.append({"ensemble": f"Top-Val Multi-Backbone ({' + '.join(best_per_arch)})", **_eval_pred_df(vp, tp)})

    top3_setups = main_grps.head(3)["setup"].tolist()
    if len(top3_setups) >= 2:
        combo_dirs = [rd for g in top3_setups for rd in by_group[g]]
        vp, tp = _ensemble_predictions(combo_dirs)
        ens_rows.append({"ensemble": f"Top-3 Val Setups ({' + '.join(top3_setups)})", **_eval_pred_df(vp, tp)})

    ens_df = pd.DataFrame(ens_rows).sort_values("val_auroc", ascending=False) if ens_rows else pd.DataFrame()
    if len(ens_df):
        ens_df.to_csv(OUT_DIR / "v4_1_ensembles.csv", index=False)

    with pd.option_context("display.width", 240, "display.max_columns", 25, "display.float_format", "{:.3f}".format):
        print("\n=== V4.1 3-SEED MEAN SUMMARY (sorted by Val AUROC) ===")
        cols = ["setup", "n_seeds", "val_auroc_mean", "val_auroc_std", "val_f1_cal_mean", "rrg_auroc_mean", "rrg_f1_cal_mean", "test_auroc_mean", "test_acc_cal_mean", "test_prec_cal_mean", "test_f1_cal_mean", "hcr_auroc_mean", "hcr_auroc_std", "hcr_acc_cal_mean", "hcr_prec_cal_mean", "hcr_f1_cal_mean"]
        print(grp_df[cols].to_string(index=False))
        if len(ens_df):
            print("\n=== V4.1 ENSEMBLES ===")
            ecols = ["ensemble", "val_auroc", "val_f1_cal", "rrg_auroc", "rrg_f1_cal", "test_auroc", "test_acc_cal", "test_prec_cal", "test_f1_cal", "hcr_auroc", "hcr_hm_auroc", "hcr_acc_cal", "hcr_prec_cal", "hcr_f1_cal"]
            print(ens_df[ecols].to_string(index=False))


if __name__ == "__main__":
    main()
