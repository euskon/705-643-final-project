# Phase 2: crop size

Part of [the v4_improvement plan](../PLAN.md). Status: **done** (2a crop size, 2b small-crop network input).

**Revised 2026-12-05.** The crop sweep is now 2, 3, 5, 8 and 12 m, all with 5 seeds and identical settings.
- **8 m replaces 7.5 m.** 7.5 m (15 px) was the only crop that couldn't be cut as an exact slice of the stored image, and it gave an unexplained dip.
- **2 and 3 m complete the sweep** (first run as "Phase 8", now part of 2a with identical settings). The crop sweep on Horseshoe is in Appendix F.
- **The original 7.5 m and 10 m runs** (3 seeds) are kept for the record in Appendix A.

## Key findings

- **Validation rises steadily with crop size:** 0.667 (2 m), 0.700 (3 m), 0.730 (5 m), 0.758 (8 m), 0.771 (12 m). 12 m stays best.
- **The "terrain above" rule rises much faster than the model.** On Red River Gorge, the model minus its own rule is +0.10 at 2 m, +0.05 at 3 m and +0.04 at 5 m (above the rule in every seed), but 0.00 at 8 m and 12 m. Large crops mostly feed the shortcut.
- **The smaller the crop, the less the model follows the shortcut:** rank correlation with "terrain above" on validation goes from 0.73 at 12 m to 0.65 at 5 m and 0.22 at 2 m.
- **How the 5 m crop enters the network doesn't matter (2b).** A smaller input, no first max-pool, or both all land within noise of plain 5 m.
- **The limit isn't fitting.** At every size, training AUROC is only 0.02 above validation, and training longer lowers validation. The model is weakest at telling a route from unclimbed rock on the same wall (Appendix E).

## Problem

Phase 1 showed the 12 m model mostly reads the terrain above the point, a shortcut worth 0.744 on Red River Gorge. A smaller crop removes that context. Does the model then find something at the point itself?

## Method

All runs use the frozen Phase 0 reference settings (`phase0/reference.yaml`) with full fine-tune. Only the crop changes. Each crop is compared with its own bars ("terrain above the point" and steepest slope), computed on the same crop.

- **2a, crop size:** 2, 3, 5, 8 and 12 m, with 5 seeds each.
  - Every crop is an exact slice of the stored 40 × 40 px image (4–24 px).
  - 12 m reuses the Phase 0 reference runs; 5 m and 12 m seeds 3–4 come from Phase 5. Both used identical configs.
- **2b, network input for the 5 m crop** (3 seeds each). By default, the crop's 10 × 10 pixels are stretched to 224 × 224 (Appendix D). The four settings:
  - input 112;
  - no first max-pool;
  - both;
  - input 64 with no max-pool.

  `model.no_maxpool` is a new setting. The max-pool has no weights, so checkpoints still match.

## Results

AUROC, mean ± std (5 seeds for 2a, 3 for 2b). Horseshoe isn't used here.

| Setting | Val | Red River Gorge | Bar: terrain above (val / Red River Gorge) |
| --- | --- | --- | --- |
| **2a** 2 m | 0.667 ± 0.011 | 0.674 ± 0.009 | 0.527 / 0.572 |
| 3 m | 0.700 ± 0.008 | 0.689 ± 0.010 | 0.627 / 0.641 |
| 5 m | 0.730 ± 0.011 | 0.715 ± 0.009 | 0.663 / 0.676 |
| 8 m | 0.758 ± 0.006 | 0.732 ± 0.015 | 0.692 / 0.730 |
| **12 m** (reference) | **0.771 ± 0.009** | **0.742 ± 0.019** | 0.706 / 0.744 |
| **2b** 5 m, input 112 | 0.704 ± 0.021 | 0.718 ± 0.017 | 0.663 / 0.676 |
| 5 m, no max-pool | 0.735 ± 0.012 | 0.711 ± 0.023 | |
| 5 m, input 112, no max-pool | 0.726 ± 0.009 | 0.712 ± 0.009 | |
| 5 m, input 64, no max-pool | 0.710 ± 0.003 | 0.720 ± 0.024 | |

- **Crop size (2a):** from 2 to 12 m, the model gains 0.07 on Red River Gorge, while its bar gains 0.17. On validation, the model stays 0.06–0.14 above its bar at every size, because validation's bar is weaker.
- **Network input (2b):**
  - Removing the max-pool gives +0.005 on validation and −0.004 on Red River Gorge, so no clear effect.
  - A smaller input on its own (112) is slightly worse.
  - Every 2b setting still beats the 5 m bar on Red River Gorge.
- **By the validation-only rule, the crop stays at 12 m and input 224.** At the time, 5 m was the smallest crop tried, and it went on the Phase 5 shortlist as the one model that clearly beats its shortcut.

---

## Appendix

### A. Per seed (`crop_runs.csv`)

Validation / Red River Gorge:

| Setting | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- | --- |
| 2 m | 0.653 / 0.674 | 0.662 / 0.664 | 0.662 / 0.670 | 0.674 / 0.689 | 0.682 / 0.674 |
| 3 m | 0.691 / 0.691 | 0.711 / 0.688 | 0.695 / 0.683 | 0.701 / 0.705 | 0.700 / 0.680 |
| 5 m | 0.725 / 0.717 | 0.743 / 0.724 | 0.717 / 0.719 | 0.727 / 0.713 | 0.740 / 0.701 |
| 8 m | 0.756 / 0.727 | 0.766 / 0.726 | 0.752 / 0.749 | 0.763 / 0.713 | 0.752 / 0.744 |
| 12 m | 0.775 / 0.718 | 0.770 / 0.739 | 0.777 / 0.767 | 0.778 / 0.731 | 0.756 / 0.756 |

- **Original runs, 3 seeds, no longer in the sweep:**
  - 7.5 m: validation 0.682 ± 0.011, Red River Gorge 0.721 ± 0.045.
  - 10 m: validation 0.765 ± 0.009, Red River Gorge 0.738 ± 0.013.
- **The 7.5 m dip:** its training samples, cut the same way, scored normally (train 0.770), so resampling blur wasn't the cause. The cause is unknown; 8 m, cut as an exact slice, shows no dip.

### B. More measures (`crop_summary.csv`)

| Setting | Train AUROC | Val, hard | Bar: steepest slope (val / Red River Gorge) | Spearman with terrain above (val / Red River Gorge) | Selected epoch |
| --- | --- | --- | --- | --- | --- |
| 2 m | 0.689 | 0.657 | 0.502 / 0.557 | 0.22 / 0.22 | 25 |
| 3 m | 0.716 | 0.691 | 0.639 / 0.627 | 0.54 / 0.63 | 30 |
| 5 m | 0.751 | 0.738 | 0.667 / 0.644 | 0.65 / 0.71 | 27 |
| 8 m | 0.776 | 0.761 | 0.665 / 0.643 | 0.70 / 0.76 | 17 |
| 12 m | 0.788 | 0.771 | 0.665 / 0.643 | 0.73 / 0.77 | 15 |

- **Stability:** validation AUROC moves about 0.005 per epoch in every setting.
- **Training vs validation:** each saved model is scored on training samples the same way as on validation (plain centred crop, averaged weights). The gap is 0.016–0.022 at every size. Training loss keeps falling after the saved epoch while validation drops, and early stopping keeps the epoch just before the two diverge.
- **Small crops train longer:** the best epoch is 25–30 at 2–5 m against 15–17 at 8–12 m. Three of the five 3 m runs hit the 40-epoch limit.

### C. The rule at small crops

At 2 m, both bars fall to chance or below: steepest slope 0.50 on validation, terrain above 0.53. Within 1 m of the point, the model still scores 0.667. At Horseshoe, both 2 m bars fall below 0.5 (Appendix F): flatter ground right at the point goes with routes, which fits route points sitting at the foot of the wall.

### D. What the network sees at each crop size

![crop and resize](fig_crop_resize.png)

Two Red River Gorge test samples: a climbable point at the edge of a steep face, and a not-climbable point on flat ground. Shown for each:

- the stored 20 m height image, with the crops outlined;
- the model input (slope size) at 0.5 m per pixel;
- the same input after the resize to 224 × 224.

What it shows:

- **The resize adds no detail:** a 5 m crop's 10 × 10 values become smooth blobs.
- **Small crops lose context:** the not-climbable crop is almost blank up to 5 m.

### E. Label confidence: where the model fails (`auroc_by_label_confidence.csv`)

AUROC of all climbable points against each group of negatives (12 m reference, mean of 3 seeds):

| Negatives | n (val) | Train | Val |
| --- | --- | --- | --- |
| band, confidence < 0.7 | 97 | 0.849 | 0.821 |
| band, confidence 0.7–0.9 | 106 | 0.815 | 0.750 |
| band, confidence ≥ 0.9 | 29 | 0.756 | 0.712 |
| far cliff (confidence 0.4) | 26 | 0.757 | 0.766 |

- **What confidence is:** "band" negatives are unclimbed cliff between known routes. Their confidence is a prior (`crag/negatives.py`): it's higher when routes are on both sides and the wall is well mapped, not a measured accuracy.
- **What the table shows:** the model is worst on the most trustworthy band negatives, which sit on the same wall right between routes. Its main failure is telling a route from unclimbed rock next to it, which fits Phase 1's finding that it detects "foot of a wall with terrain above". The 5 m model shows the same drop on validation (0.787 → 0.692).
- **Why this can't measure label noise:** confidence tracks how much a spot resembles a route spot.
- **Direct evidence on label noise** ([step3 doc](../../../../step3-routes-and-hard-negatives.md)):
  - At Horseshoe, at realistic documentation levels, 75–87% of band negatives were truly not climbable, from only 5–9 checkable negatives per repeat.
  - Band negatives are about 40% of training, so very roughly 5–10% of training labels may be wrong.

### F. The crop sweep on Horseshoe (files in `horseshoe/`)

Reported as a trend, not used to choose a model. Timing, for the record: 12 m and 5 m were scored in Phase 5; 2 m and 3 m were trained and scored afterwards, as a pair fixed in advance; 8 m was scored last (2026-12-06), once the sweep was final.

| Crop | Horseshoe (70 hand points) [95% range] | Ensemble | Bar: terrain above |
| --- | --- | --- | --- |
| 12 m | 0.606 [0.47–0.74] | 0.611 | 0.659 |
| 8 m | 0.561 [0.43–0.69] | 0.565 | 0.661 |
| 5 m | 0.669 [0.53–0.81] | 0.682 | 0.679 |
| 3 m | **0.701** [0.57–0.82] | **0.710** | 0.603 |
| 2 m | 0.638 [0.50–0.76] | 0.640 | 0.426 |

- **8 m is as poor as 12 m:** 0.561 ± 0.018, below its own bar (0.661). 8 m minus 12 m is −0.046 [−0.14, +0.04] (ensembles), so the two can't be told apart; 8 m minus 5 m is −0.119 [−0.23, −0.01]. The drop from 5 m to the large crops is not gradual, but both large crops are worse.
- **Horseshoe peaks at 3–5 m, then drops at 2 m.** 3 m minus 5 m is +0.029 [−0.12, +0.19], so the two can't be told apart on 70 points.
- **3 m is the only 2D model above every terrain-above bar there** (the best bar is 0.679, at 5 m). The margin is well inside the uncertainty. Against its own bar: +0.10 [−0.03, +0.24].
- **2 m has too little to go on:** at the validation cut-off it finds 86% of routes but rejects only 19% of not-climbable points.
- **Examples** (`horseshoe/fig_examples_3m.png`): 15 hand points are right only at 3 m, and 7 go the other way. In the clear cases, routes sit on flat ground at a wall's foot and not-climbable points on the slope itself. Part of the 3 m gain comes from its lower validation cut-off (0.57 vs 0.67 and 0.73).
- **CSVs:** `horseshoe/shortlist_*.csv` (bootstrap, ensembles), `flatten_*.csv`, `examples_hcr_calls.csv`, `bars.csv`.

### G. Files and how to reproduce (GPU venv)

- **Configs:** `cfgs/model2d/v4_improvement/phase2/`:
  - `2a-crop{2,3,5,8}m.yaml` (plus the original `2a-crop7.5m`, `2a-crop10m`), layered on `phase0/reference.yaml`;
  - `2b-crop5m-*.yaml`, layered on top of those two.
- **Runs:** `runs/model2d/v4_improvement/phase2/`. The 2 and 3 m runs were first trained as `phase8/8-crop{2,3}m` and renamed; their saved configs were updated to match.

```bash
R=cfgs/model2d/v4_improvement
python scripts/model2d_baseline.py --data v4 --crop-m 20,12,10,8,7.5,5,3,2 --out v4_improvement/phase0   # bars
for v in 2a-crop2m 2a-crop3m 2a-crop5m 2a-crop8m; do
  python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2,3,4 \
    --cfg $R/phase0/reference.yaml --cfg $R/phase2/$v.yaml
done
for v in 2b-crop5m-in112 2b-crop5m-in224-nomp 2b-crop5m-in112-nomp 2b-crop5m-in64-nomp; do
  python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2 \
    --cfg $R/phase0/reference.yaml --cfg $R/phase2/2a-crop5m.yaml --cfg $R/phase2/$v.yaml
done
python scripts/model2d/v4_improvement/phase2/crop_summary.py              # tables A-B (also scores training samples)
python scripts/model2d/v4_improvement/phase2/crop_examples.py             # figure D
python scripts/model2d/v4_improvement/phase2/crop_horseshoe.py            # F: Horseshoe tables + flattening
python scripts/model2d/v4_improvement/phase2/crop_horseshoe_examples.py   # F: example points
```

- 5 m seeds 3–4 were trained as `phase5/5-r18-5m` with the same settings. The sweep above with `--seeds 0,1,2,3,4` reproduces them under Phase 2 names.
- `train_vs_val.csv` (with losses) and the label-confidence table (E) were computed with one-off snippets for the original 3-seed runs. Their CSVs are in this folder.
