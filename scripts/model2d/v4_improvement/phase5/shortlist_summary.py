#!/usr/bin/env python
"""Phase 5 - the shortlist on Horseshoe, 5 seeds each, with bootstrap ranges.

    python scripts/model2d/v4_improvement/phase5/shortlist_summary.py

Setups (seeds 0-2 from the phase that chose them, seeds 3-4 from ``runs/.../phase5``):

* ResNet-18, 12 m (the reference)  - phase0/0c-lr5e-4-wd0.05 + phase5/5-r18-12m
* ResNet-18, 5 m                   - phase2/2a-crop5m        + phase5/5-r18-5m
* ConvNeXt V2 nano, 12 m           - phase3/3a-cnv2nano-lr5e-4 + phase5/5-nano-12m
* for comparison, the starting point: old V4 ResNet-18 on 20 m (``runs/model2d/v4/no_pseudolabel/
  gradient-full_discriminative-nopos-s{0,1,2}``, 3 seeds only).

Horseshoe measure: AUROC on the 70 hand points (as the plan's ground rules), plus the 58 with high or
medium judge confidence and all 74 test samples (with the 4 far-cliff negatives). Each setup's value is the
mean over its seeds (a model trained once, typically). Also the 5-seed ensemble: average the seeds'
scores per sample, then one AUROC (all seeds used together as the final model). The 95% range comes from resampling the 70 points (2000 times, the same resample for
every model and bar), so the differences between setups and against a bar are paired.

Bars (no training): "terrain above the point" and max slope, on each crop.
Writes ``docs/results/model2d/v4_improvement/phase5/shortlist_runs.csv`` (per run),
``shortlist_summary.csv`` (per setup), ``shortlist_ensemble.csv`` (ensemble AUROC per setup) and
``shortlist_bootstrap.csv`` (ranges and paired differences, for the seed mean and the ensemble).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crag import model2d_train as m2

OUT = ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase5"
V4I = m2.RUNS_DIR / "v4_improvement"
REF = "ResNet-18, 12 m"
# setup -> (crop m, run globs under runs/model2d/)
SETUPS = {
    REF: (12, ["v4_improvement/phase0/0c-lr5e-4-wd0.05-full_discriminative-s*", "v4_improvement/phase5/5-r18-12m-full_discriminative-s*"]),
    "ResNet-18, 5 m": (5, ["v4_improvement/phase2/2a-crop5m-full_discriminative-s*", "v4_improvement/phase5/5-r18-5m-full_discriminative-s*"]),
    "ConvNeXt V2 nano, 12 m": (12, ["v4_improvement/phase3/3a-cnv2nano-lr5e-4-full_discriminative-s*", "v4_improvement/phase5/5-nano-12m-full_discriminative-s*"]),
    "Start: old V4 ResNet-18, 20 m": (20, ["v4/no_pseudolabel/gradient-full_discriminative-nopos-s*"]),
}
BARS = ("terrain_above", "slope_max")
N_BOOT = 2000


def groups(p: pd.DataFrame) -> dict[str, pd.DataFrame]:
    h = p[(p["split"] == "test") & (p["slug"] == m2.HCR)]
    hand = h[h["source"].isin(m2.HAND_SOURCES)]
    return {"val": p[p["split"] == "val"], "rrg": p[(p["split"] == "test") & (p["slug"] == "red-river-gorge")],
            "hcr_all": h, "hcr_hand": hand, "hcr_hm": hand[hand["judge_confidence"].astype(str) != "low"]}


def auroc(q: pd.DataFrame, col: str = "score") -> float:
    return roc_auc_score(q["label"], q[col])


def bar_scores(crop: int) -> pd.DataFrame:
    """Each bar's score per sample on one crop (20 m = the old V4 baselines)."""
    cols = {}
    for b in BARS:
        path = (m2.RUNS_DIR / "v4" / "baselines" / b if crop == 20 else V4I / "phase0" / "baselines" / f"{b}-crop{crop:g}m") / "predictions_best.csv"
        cols[b] = pd.read_csv(path).set_index("sample_id")["score"]
    return pd.DataFrame(cols)


def main() -> None:
    rows, preds, bars = [], {}, {}
    for setup, (crop, globs) in SETUPS.items():
        runs = sorted(r for g in globs for r in m2.RUNS_DIR.glob(g) if (r / "predictions_best.csv").exists())
        bars[crop] = bar_scores(crop)
        for run in runs:
            p = pd.read_csv(run / "predictions_best.csv")
            e = json.loads((run / "eval_best.json").read_text())
            log = pd.read_csv(run / "log.csv")
            r = {"setup": setup, "crop_m": crop, "run": str(run.relative_to(m2.RUNS_DIR)), "seed": int(run.name[-1]),
                 "best_epoch": int(e["epoch"]), "epochs_run": len(log)}
            for g, q in groups(p).items():
                r[f"{g}_auroc"] = auroc(q)
            h = e["horseshoe"]
            r.update(hcr_bal_acc_valcut=h["bal_acc_valcut"], hcr_climb_found=h["climb_found"], hcr_nc_rejected=h["nc_rejected"])
            rows.append(r)
            preds[(setup, r["seed"])] = p.set_index("sample_id")["score"]
    d = pd.DataFrame(rows)

    # bars on each crop, same groups
    p0 = pd.read_csv(m2.RUNS_DIR / SETUPS[REF][1][0].replace("*", "0") / "predictions_best.csv")
    bar_rows = []
    for crop, b in bars.items():
        q = p0.drop(columns="score").join(b, on="sample_id")
        for name in BARS:
            bar_rows.append({"bar": name, "crop_m": crop, **{f"{g}_auroc": auroc(x, name) for g, x in groups(q).items()}})
    bar_tab = pd.DataFrame(bar_rows)

    # ensemble: mean score over a setup's seeds, then one AUROC
    ens = {k: pd.concat([v for (st, _), v in preds.items() if st == k], axis=1).mean(axis=1) for k in SETUPS}
    ens_tab = pd.DataFrame([{"setup": k, "n_seeds": sum(st == k for st, _ in preds),
                             **{f"{g}_auroc": auroc(x) for g, x in groups(p0.drop(columns="score").join(v.rename("score"), on="sample_id")).items()}}
                            for k, v in ens.items()])

    # paired bootstrap over the 70 hand points
    hand = groups(p0)["hcr_hand"].set_index("sample_id")
    ids, y = hand.index.to_numpy(), hand["label"].to_numpy()
    rng = np.random.default_rng(0)
    idx = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)) if len(np.unique(y[i])) == 2]
    def boot(score: np.ndarray) -> np.ndarray:
        return np.array([roc_auc_score(y[i], score[i]) for i in idx])
    booted = {"seed_mean": {k: np.mean([boot(v.loc[ids].to_numpy()) for (st, _), v in preds.items() if st == k], axis=0) for k in SETUPS},
              "ensemble": {k: boot(v.loc[ids].to_numpy()) for k, v in ens.items()}}
    point = {"seed_mean": d.groupby("setup")["hcr_hand_auroc"].mean(), "ensemble": ens_tab.set_index("setup")["hcr_hand_auroc"]}
    bar_boot = {(n, c): boot(bars[c].loc[ids, n].to_numpy()) for c in bars for n in BARS}
    brows = []
    for kind, vals in booted.items():
        for setup, (crop, _) in SETUPS.items():
            v = vals[setup]
            r = {"kind": kind, "setup": setup, "hand_auroc": point[kind][setup], "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5)}
            others = {"vs_ref": vals[REF], "vs_terrain_above": bar_boot[("terrain_above", crop)], "vs_slope_max": bar_boot[("slope_max", crop)]}
            if setup == REF:
                others.pop("vs_ref")
            for name, other in others.items():
                diff = v - other
                r.update({f"{name}_mean": diff.mean(), f"{name}_lo": np.percentile(diff, 2.5), f"{name}_hi": np.percentile(diff, 97.5), f"{name}_p_above0": (diff > 0).mean()})
            brows.append(r)
    for (n, c), v in bar_boot.items():
        brows.append({"kind": "bar", "setup": f"bar: {n}, {c} m", "hand_auroc": bar_tab.query("bar == @n and crop_m == @c")["hcr_hand_auroc"].iloc[0],
                      "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5)})
    bt = pd.DataFrame(brows)

    OUT.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(OUT / "shortlist_runs.csv", index=False)
    cols = [c for c in d.columns if c not in ("setup", "crop_m", "run", "seed")]
    s = d.groupby("setup", sort=False)[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.insert(0, "n_seeds", d.groupby("setup", sort=False).size())
    s.round(4).to_csv(OUT / "shortlist_summary.csv")
    bt.round(4).to_csv(OUT / "shortlist_bootstrap.csv", index=False)
    bar_tab.round(4).to_csv(OUT / "bars.csv", index=False)
    ens_tab.round(4).to_csv(OUT / "shortlist_ensemble.csv", index=False)

    pd.set_option("display.width", 250)
    show = ["val_auroc", "rrg_auroc", "hcr_hand_auroc", "hcr_hm_auroc", "hcr_all_auroc", "hcr_bal_acc_valcut", "hcr_climb_found", "hcr_nc_rejected", "best_epoch"]
    print(d.groupby("setup", sort=False)[show].mean().round(3).to_string())
    print(d.groupby("setup", sort=False)[["val_auroc", "rrg_auroc", "hcr_hand_auroc"]].std().round(3).to_string())
    print(d.pivot_table(index="setup", columns="seed", values=["val_auroc", "hcr_hand_auroc"], sort=False).round(3).to_string())
    print(bar_tab.round(3).to_string())
    print(ens_tab.round(3).to_string())
    print(bt.round(3).to_string())
    print(f"bootstrap resamples used: {len(idx)}\n-> {OUT}")


if __name__ == "__main__":
    main()
