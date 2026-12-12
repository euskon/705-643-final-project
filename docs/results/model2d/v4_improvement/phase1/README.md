# Phase 1: saliency on the Phase 0 reference model

Part of [the v4_improvement plan](../PLAN.md). Status: **done.** Model: the Phase 0 reference, runs `0c-lr5e-4-wd0.05-full_discriminative-s{0,1,2}`.

## Key findings

- **The model judges the terrain around and above the point, not the ground at it.** Flattening the point's own 2.5 m barely changes accuracy (validation 0.774 → 0.767). Flattening the uphill half drops it to 0.58.
- **Its score closely tracks the "terrain above the point" shortcut** (rank correlation 0.73–0.77), which explains why it doesn't beat that bar.
- **Simple "where is the heat" maps fail the sanity check:** a model with random weights gives the same picture. Only the signed maps and the region-flattening test are informative.

## Problem

The reference model gets 0.741 AUROC on Red River Gorge, level with the no-training "terrain above the point" bar (0.744). Does it judge the ground *at* the point, or mostly the terrain above it?

## Method

Code is in `crag/model2d_saliency.py` and tested on toy models with known answers. The methods run on all 793 validation and test samples, for 3 seeds. Details are in Appendix A.

- **Maps:**
  - **occlusion:** flatten a 2 m patch and see how much the score drops;
  - **integrated gradients:** split the score into per-pixel parts, starting from flat ground;
  - **SmoothGrad:** the gradient, averaged over noisy copies of the image.
- **Region flattening:** set a whole region to flat ground and re-score. The regions are:
  - the uphill half and the downhill half;
  - the point's own 2.5 m disc, and everything beyond it;
  - **same-size controls:** 2.5 m discs centred 3.5 m uphill and 3.5 m downhill.
- **Sanity check:** repeat everything on a copy of the model with random weights. A result counts only if the trained model differs from the random one.

## Results

### Where the heat lies: fails the sanity check

About 73% of the slope in a crop lies uphill of the point, because points sit at the foot of walls. Random-weight maps put the same share of their weight there as trained ones: 0.74 vs 0.74 for integrated gradients. So these shares show where the walls are, not what the model learned. SmoothGrad is noise here: maps from two seeds barely agree (rank correlation 0.09). Numbers are in Appendix B.

### Signed maps: the trained model differs from random

![uphill frame](fig_uphill_frame.png)

Each sample's map is turned so uphill points up, then averaged.

- **Occlusion:** slopes about 1–4 m uphill push the score up, across the whole crop width.
- **Integrated gradients:** climbable samples get positive totals and not-climbable ones negative totals.
- **Random model:** totals near 0, plus a ring pattern that comes from the network's structure.

### Region flattening: broad context, not the point

![region flattening](fig_flatten.png)

| Flattened | Val | Red River Gorge |
| --- | --- | --- |
| nothing | 0.774 | 0.741 |
| **the point's 2.5 m disc** | **0.767** | **0.738** |
| same-size disc, 3.5 m uphill / downhill | 0.767 / 0.782 | 0.751 / 0.751 |
| uphill half | 0.582 | 0.606 |
| everything beyond 2.5 m | 0.569 | 0.652 |

AUROC, mean of 3 seeds. Horseshoe is left out.

- **The ground at the point barely matters.** Flattening it does no more than flattening any other 2.5 m disc.
- **Large areas carry the skill,** especially uphill.
- **The score tracks the shortcut.** Its rank correlation with "terrain above" is 0.73 on validation and 0.77 on Red River Gorge. It falls to 0.07 once the terrain beyond 2.5 m is flattened.

**Answer:** the model mostly uses the terrain around and above the point. It acts like a smoother "terrain above the point", which is why it doesn't beat that bar. Flattened images are out of distribution, so the size of the drops is rough. The same-size controls make the comparison between regions fair.

**For Phase 2:** a 5 m crop removes the context this model relies on. Beating the 5 m bar (0.663 val, 0.676 Red River Gorge) would be the first sign of a model that goes beyond the shortcut.

---

## Appendix

### A. Methods and settings

All maps explain the model's **logit** (the score before the sigmoid) with respect to its input:

- the input is the two slope channels (east, north) of the 12 m crop, 24 × 24 pixels at 0.5 m;
- zero in that input means flat ground, the reference for occlusion and integrated gradients;
- the methods are written directly (Captum isn't installed);
- tests are in `tests/test_model2d_saliency.py`.

**Map methods:**

- **Occlusion** (Zeiler & Fergus 2014):
  - Set a 4 × 4 pixel (2 m) patch to 0 and record the drop in the logit. Patches slide by 2 pixels, and each pixel gets the mean drop of the patches covering it.
  - Positive = that area's slopes push the score up.
  - It's direct and needs no gradients.
- **Integrated gradients** (Sundararajan et al. 2017):
  - Average the gradient over 64 steps from flat ground to the image (midpoint rule), then multiply by the input.
  - The attributions add up to f(image) − f(flat); measured error is a median 3.4–4.1% per seed.
- **SmoothGrad** (Smilkov et al. 2017): the gradient averaged over 32 copies with Gaussian noise of standard deviation 15% of each input's range. It shows sensitivity, not contribution.

**Summaries:**

- **Uphill direction:** smooth the stored 20 m height image with a Gaussian of standard deviation 2 m, then average its slope over the 2.5 m around the point. The line through the point at right angles to it splits the crop into an uphill and a downhill half.
- **Shares:** the share of a map within r metres of the point, or on the uphill half. Compared with the share of the area and with the input's own slope size.
- **Uphill frame:** each map is divided by its own total size, turned so uphill points up, and averaged.
- **Region flattening:** AUROC and mean score after setting a region to 0. The control discs at 3.5 m offset stay inside the 6 m half-crop.

**Sanity check** (Adebayo et al. 2018): a copy of seed 0 with every layer re-initialised and batch-norm statistics reset.

### B. Shares and agreement (`summary_where.csv`, `summary_sanity.csv`)

| | Within 1 m | Within 2 m | Within 4 m | Uphill half |
| --- | --- | --- | --- | --- |
| Area (an even spread) | 0.021 | 0.090 | 0.361 | 0.50 |
| Input slope size | 0.021 | 0.102 | 0.412 | 0.73 |
| Integrated gradients: trained / random | 0.026 / 0.017 | 0.123 / 0.106 | 0.493 / 0.427 | 0.74 / 0.74 |
| Occlusion: trained / random | 0.026 / 0.026 | 0.111 / 0.109 | 0.420 / 0.409 | 0.66 / 0.71 |
| SmoothGrad: trained / random | 0.027 / 0.018 | 0.112 / 0.101 | 0.404 / 0.403 | 0.52 / 0.56 |

Agreement between maps (Spearman rank correlation, per sample, averaged):

| Method | Seed 1 or 2 vs seed 0 | Random vs seed 0 | Trained vs input slope size |
| --- | --- | --- | --- |
| Integrated gradients | 0.60 | 0.53 | 0.63 |
| Occlusion | 0.42 | 0.34 | 0.38 |
| SmoothGrad | 0.09 | 0.03 | |

- **Between methods:** integrated gradients vs occlusion 0.32; SmoothGrad vs either 0.05–0.06.
- **Near the point:** trained maps are slightly more concentrated there than random ones (within 4 m: 0.49 vs 0.43 for integrated gradients). That's a small effect.

### C. Signed totals per half (`summary_signed.csv`; validation and Red River Gorge)

Integrated gradients, mean ± std over 3 seeds:

| Label | Uphill half | Downhill half |
| --- | --- | --- |
| climbable | +0.58 ± 0.07 | +0.38 ± 0.05 |
| not climbable | −0.27 ± 0.11 | −0.11 ± 0.06 |

- **Random model:** about 0.00 on both halves.
- **Close to the point:** slopes 1–3 m directly uphill push the score *down* for both classes, and slopes farther out push it up.
- **Speckle:** integrated-gradients maps are speckled pixel to pixel, so only averages mean anything.

### D. Full flattening table (`summary_flatten.csv`; mean ± std over 3 seeds)

| Flattened | Val | Red River Gorge | Mean score (val) | Spearman with terrain above (val) |
| --- | --- | --- | --- | --- |
| nothing | 0.774 ± 0.004 | 0.741 ± 0.024 | 0.54 | 0.73 |
| uphill half | 0.582 ± 0.028 | 0.606 ± 0.029 | 0.35 | 0.16 |
| downhill half | 0.728 ± 0.010 | 0.677 ± 0.019 | 0.61 | 0.52 |
| everything beyond 2.5 m | 0.569 ± 0.042 | 0.652 ± 0.026 | 0.41 | 0.07 |
| the point's 2.5 m disc | 0.767 ± 0.003 | 0.738 ± 0.014 | 0.58 | 0.73 |
| 2.5 m disc, 3.5 m uphill | 0.767 ± 0.010 | 0.751 ± 0.009 | 0.55 | 0.76 |
| 2.5 m disc, 3.5 m downhill | 0.782 ± 0.004 | 0.751 ± 0.032 | 0.52 | 0.71 |
| *terrain above (no model)* | *0.706* | *0.744* | | *1* |

Flattening the uphill side lowers the mean score, and flattening the downhill side raises it. Rising ground above a point makes the model more confident the point is climbable.

### E. Examples

![examples](fig_examples.png)

Red River Gorge test, seed 0:

- **Rows:** the 3 most confident correct climbable samples, the 3 most confident correct not-climbable ones, and the most confident mistake (bottom).
- **What to look for:** the arrow points uphill, and occlusion lights up the wall above the point.
- **The mistake:** a point labelled not climbable, at the foot of a steep band, scored 0.99. Occlusion shows the band driving the score.

### F. Caveats

- These results describe what the model *uses*, not what routes look like. Relying on context can be reasonable: a route needs a wall above it.
- Horseshoe isn't used here. Phase 5 repeats this analysis on the final model.

### G. Files and how to reproduce

Files:

- `saliency_samples.csv`: one row per seed × sample;
- `summary_*.csv`: the tables above;
- `fig_*.png`: the figures;
- `runs/model2d/v4_improvement/phase1/maps_*.npz`: the maps.

Commands (GPU venv; about 28 min for 4 models × 793 samples on an RTX 3060 Laptop GPU):

```bash
python scripts/model2d/v4_improvement/phase1/saliency.py                  # maps + per-sample summaries
python scripts/model2d/v4_improvement/phase1/saliency.py --flatten-only   # region flattening only (~1 min)
python scripts/model2d/v4_improvement/phase1/summarise.py                 # tables + figures
pytest tests/test_model2d_saliency.py
```
