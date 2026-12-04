# Phase 2: crop size

Part of [the v4_improvement plan](../PLAN.md). Status: **done** (2a crop size, 2b small-crop network input).

## Key findings

- **The 12 m crop stays best on validation** (0.774), with 10 m close behind (0.765).
- **Only the 5 m crop clearly beats its own no-training bar on Red River Gorge** (0.720 vs 0.676, in all 3 seeds). At 10 and 12 m the bar rises to about 0.745, and the models only match it. Larger crops mostly feed the shortcut.
- **Changing how the 5 m crop enters the network doesn't help (2b).** A smaller input, no first max-pool, or both all land within noise of the plain 5 m runs.
- **The limit isn't fitting.** At every size, training AUROC is only about 0.01–0.02 above validation (0.09 at 7.5 m), and training longer lowers validation. The model is weakest at telling a route from unclimbed rock on the same wall (Appendix E).

## Problem

Phase 1 showed the 12 m model mostly reads the terrain above the point, a shortcut worth 0.744 on Red River Gorge. A smaller crop removes that context. Does the model then find something at the point itself?

## Method

All runs use the frozen Phase 0 reference settings (`phase0/reference.yaml`) with full fine-tune and 3 seeds. Each is compared with its own crop's bars ("terrain above the point" and max slope).

- **2a, crop size:** 5, 7.5 and 10 m (9 new runs). 12 m reuses the Phase 0 reference runs, which have identical settings.
- **2b, network input for the 5 m crop** (12 runs). By default, the crop's 10 × 10 pixels are stretched to 224 × 224 (Appendix D). The four settings:
  - input 112;
  - no first max-pool;
  - both;
  - input 64 with no max-pool.

  `model.no_maxpool` is a new setting. The max-pool has no weights, so checkpoints still match.

## Results

AUROC, mean ± std over 3 seeds. Horseshoe is not used.

| Setting | Val | Red River Gorge | Bar: terrain above (val / Red River Gorge) |
| --- | --- | --- | --- |
| **2a** 5 m | 0.728 ± 0.013 | 0.720 ± 0.003 | 0.663 / 0.676 |
| 7.5 m | 0.682 ± 0.011 | 0.721 ± 0.045 | 0.686 / 0.724 |
| 10 m | 0.765 ± 0.009 | 0.738 ± 0.013 | 0.702 / 0.745 |
| **12 m** (reference) | **0.774 ± 0.004** | 0.741 ± 0.024 | 0.706 / 0.744 |
| **2b** 5 m, input 112 | 0.704 ± 0.021 | 0.718 ± 0.017 | 0.663 / 0.676 |
| 5 m, no max-pool | 0.735 ± 0.012 | 0.711 ± 0.023 | |
| 5 m, input 112, no max-pool | 0.726 ± 0.009 | 0.712 ± 0.009 | |
| 5 m, input 64, no max-pool | 0.710 ± 0.003 | 0.720 ± 0.024 | |

- **Crop size (2a):** Red River Gorge barely moves (0.720 → 0.741 from 5 to 12 m), while its bar moves a lot (0.676 → 0.744).
- **Network input (2b):**
  - Removing the max-pool gives +0.007 on validation and −0.009 on Red River Gorge, so no clear effect.
  - A smaller input on its own (112) is slightly worse.
  - The combination matches plain 5 m.
  - Every 2b setting still beats the 5 m bar on Red River Gorge.
- **7.5 m is low for reasons we don't know.** Resampling blur was ruled out: its training samples, cut the same way, score normally (Appendix C).
- **By the validation-only rule, the crop stays at 12 m and input 224.** The plain 5 m model goes on the Phase 5 shortlist as the one model that clearly beats its shortcut.

---

## Appendix

### A. Per seed (`crop_runs.csv`)

| Setting | Val, seeds 0 / 1 / 2 | Red River Gorge, seeds 0 / 1 / 2 |
| --- | --- | --- |
| 5 m | 0.725 / 0.743 / 0.717 | 0.717 / 0.724 / 0.719 |
| 7.5 m | 0.670 / 0.689 / 0.688 | 0.670 / 0.746 / 0.748 |
| 10 m | 0.768 / 0.773 / 0.755 | 0.734 / 0.754 / 0.728 |
| 12 m | 0.775 / 0.770 / 0.777 | 0.718 / 0.739 / 0.767 |
| 5 m, input 112 | 0.680 / 0.718 / 0.715 | 0.700 / 0.735 / 0.719 |
| 5 m, no max-pool | 0.732 / 0.749 / 0.724 | 0.716 / 0.685 / 0.731 |
| 5 m, input 112, no max-pool | 0.720 / 0.736 / 0.721 | 0.714 / 0.703 / 0.719 |
| 5 m, input 64, no max-pool | 0.707 / 0.713 / 0.708 | 0.695 / 0.724 / 0.742 |

### B. More measures (mean of 3 seeds; `crop_summary.csv`)

| Setting | Train AUROC | Val, hard | Bar: max slope (val / Red River Gorge) | Spearman with terrain above (val / Red River Gorge) | Spearman with max slope (val) | Selected epoch |
| --- | --- | --- | --- | --- | --- | --- |
| 5 m | 0.752 | 0.735 | 0.667 / 0.644 | 0.66 / 0.72 | 0.64 | 25 |
| 7.5 m | 0.770 | 0.666 | 0.662 / 0.653 | 0.72 / 0.73 | 0.59 | 9 |
| 10 m | 0.778 | 0.765 | 0.665 / 0.643 | 0.72 / 0.79 | 0.55 | 15 |
| 12 m | 0.786 | 0.775 | 0.665 / 0.643 | 0.73 / 0.77 | 0.52 | 14 |
| 5 m, input 112 | 0.761 | 0.707 | | 0.69 / 0.73 | 0.65 | 20 |
| 5 m, no max-pool | 0.756 | 0.736 | | 0.70 / 0.73 | 0.66 | 30 |
| 5 m, input 112, no max-pool | 0.747 | 0.731 | | 0.67 / 0.72 | 0.65 | 24 |
| 5 m, input 64, no max-pool | 0.751 | 0.717 | | 0.65 / 0.72 | 0.62 | 24 |

- **Stability:** validation AUROC moves about 0.005 per epoch in every setting.
- **Shortcut tracking:** the 5 m models track "terrain above" less (0.65–0.70) and max slope at the point more (0.62–0.66) than the 12 m model (0.73 / 0.52).

### C. Training vs validation (`train_vs_val.csv`)

Each saved model is scored on training samples the same way as on validation: plain centred crop, averaged weights. The logged training loss uses augmented images and raw weights, so it can't be compared.

| Crop | AUROC: train | AUROC: val | Loss: train | Loss: val |
| --- | --- | --- | --- | --- |
| 5 m | 0.752 | 0.728 | 0.591 | 0.643 |
| 7.5 m | 0.770 | 0.682 | 0.576 | 0.624 |
| 10 m | 0.778 | 0.765 | 0.579 | 0.644 |
| 12 m | 0.786 | 0.774 | 0.588 | 0.663 |

- **Training doesn't stall.** In every run, training loss keeps falling after the saved epoch while validation AUROC drops (12 m: 0.775 → 0.765 over 10 more epochs). Early stopping keeps the epoch just before the two diverge.
- **7.5 m:** only the validation samples score low; training samples cut the same way score normally. So the blur from its odd 15-pixel crop is not the cause. The cause is unknown; seeds vary a lot (training AUROC 0.73–0.80).

### D. What the network sees at each crop size

![crop and resize](fig_crop_resize.png)

Two Red River Gorge test samples: a climbable point at the edge of a steep face, and a not-climbable point on flat ground. Shown for each:

- the stored 20 m height image, with the crops outlined;
- the model input (slope size) at 0.5 m per pixel;
- the same input after the resize to 224 × 224.

What it shows:

- **The resize adds no detail:** a 5 m crop's 10 × 10 values become smooth blobs.
- **Small crops lose context:** the not-climbable 5 m crop is almost blank.

Script: `scripts/model2d/v4_improvement/phase2/crop_examples.py`.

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

### F. Files and how to reproduce (GPU venv)

- **Configs:** `cfgs/model2d/v4_improvement/phase2/`:
  - `2a-crop{5,7.5,10}m.yaml`, layered on `phase0/reference.yaml`;
  - `2b-crop5m-*.yaml`, layered on top of those two.
- **Runs:** `runs/model2d/v4_improvement/phase2/`.

```bash
R=cfgs/model2d/v4_improvement
for v in 2a-crop5m 2a-crop7.5m 2a-crop10m; do
  python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2 \
    --cfg $R/phase0/reference.yaml --cfg $R/phase2/$v.yaml
done
for v in 2b-crop5m-in112 2b-crop5m-in224-nomp 2b-crop5m-in112-nomp 2b-crop5m-in64-nomp; do
  python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2 \
    --cfg $R/phase0/reference.yaml --cfg $R/phase2/2a-crop5m.yaml --cfg $R/phase2/$v.yaml
done
python scripts/model2d/v4_improvement/phase2/crop_summary.py      # tables A-C (also scores training samples)
python scripts/model2d/v4_improvement/phase2/crop_examples.py     # figure D
```

The train-vs-validation losses (C) and the label-confidence table (E) were computed with one-off snippets during the session. Their CSVs are in this folder.
