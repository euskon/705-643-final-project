# Phase 7: heavier augmentation on the 5 m model

Part of [the v4_improvement plan](../PLAN.md). Status: **done.** Added after Phase 6 because the 5 m model held up best on Horseshoe, so the Horseshoe numbers here are a **third look at the test set**. One combined setting was fixed in advance.

## Key findings

- **Heavier augmentation doesn't help the 5 m model; it's slightly worse everywhere.**
  - Validation: 0.712 vs 0.730.
  - Red River Gorge: 0.704 vs 0.715.
  - Horseshoe: 0.650 vs 0.669, a difference of −0.021 [−0.11, +0.07]. The 5-model ensembles almost tie (0.678 vs 0.682).
- **It makes training less steady:** validation spreads from 0.684 to 0.739 across seeds (std 0.022, against 0.011).
- **It pushes the model back towards the shortcut.** Its score tracks "terrain above" more closely: rank correlation 0.71 on validation (vs 0.65) and 0.48 on Horseshoe (vs 0.28).
- **By the pre-set rule, the plain 5 m model stays,** and the two parts (shift, stretch) aren't separated, since that was planned only if the combination helped.

## Problem

The 5 m model, which sees the least context, holds up best on Horseshoe (0.669, at its bar of 0.679). Does pushing its augmentation further help?

## Method

One combined change on the plain 5 m model (`phase0/reference.yaml` + `phase2/2a-crop5m.yaml`), with 5 seeds:

| Augmentation | Plain 5 m | Heavy (this phase) |
| --- | --- | --- |
| Random shift of the crop | up to 12.5% of the side (0.6 m) | up to 50% (2.5 m) |
| Height stretch | × U(0.7, 1.3) | × U(0.5, 1.5) |
| Rotation, flips | any angle, mirror half the time | unchanged |

- **Why these two** (Appendix A):
  - **Shift:** training labels come from mapped route points that can be a few metres off, so a large shift teaches the model not to depend on exactly where the point falls.
  - **Stretch:** a wider stretch covers gentler and steeper terrain than the training areas have; Phase 4 found Horseshoe gentler.
- **Scoring:** the same scripts as Phases 5–6.

## Results

AUROC. Validation and Red River Gorge: mean ± std over 5 seeds. Horseshoe (70 hand points): mean of the separate models [95% range], and the 5-model ensemble.

| Setup | Val | Red River Gorge | Horseshoe | Horseshoe, ensemble |
| --- | --- | --- | --- | --- |
| **ResNet-18, 5 m** | **0.730 ± 0.011** | **0.715 ± 0.009** | **0.669** [0.53–0.81] | **0.682** |
| ResNet-18, 5 m + heavy augmentation | 0.712 ± 0.022 | 0.704 ± 0.011 | 0.650 [0.53–0.77] | 0.678 |
| ResNet-18, 12 m (reference) | 0.771 ± 0.009 | 0.742 ± 0.019 | 0.606 [0.47–0.74] | 0.611 |
| *Bar: terrain above, 5 m* | *0.663* | *0.676* | *0.679* | |

- **Validation:** −0.018, about 1.5 times the seed spread. Not a large effect, but nothing suggests a gain.
- **Horseshoe:** −0.021 [−0.11, +0.07], above zero in 32% of resamples. The ensembles are level (−0.005). Heavier augmentation doesn't close the remaining gap to the bar.
- **Shortcut tracking:** with heavier augmentation the model relies *more* on the terrain-above pattern, not less. A plausible reason: a 2.5 m shift often moves the point off the foot of the wall, and the stretch changes slope sizes, which leaves the broad up/down shape of the crop as the most stable cue. This explanation wasn't tested.

**Answer:** pushing augmentation harder on the 5 m model doesn't help. On the evidence so far, the 5 m model's advantage on Horseshoe comes from seeing less context, not from augmentation, and no change tried in Phases 6–7 has moved a 2D model above the "terrain above" bar there.

---

## Appendix

### A. The augmentations: what and why

Both are existing settings (`augment.shift_frac`, `augment.stretch` in `crag/model2d_train.py: augment_batch`), only with larger ranges.

- **Shift:**
  - The crop's centre moves to a random point in a disc of radius `shift_frac` × crop side around the labelled point, uniform over the disc.
  - At 50% of a 5 m crop that's up to 2.5 m, so the point can sit anywhere from the centre to the crop's edge.
  - The stored 20 m image leaves room for this at any rotation (checked by `check_crop_fits`).
- **Stretch:**
  - All heights in the crop are multiplied by one random factor, which scales every slope by the same factor.
  - U(0.5, 1.5) halves or adds half to the slopes.
  - A limit: Phase 4 found Horseshoe gentler mainly because there's more flat ground around equally steep walls. A uniform stretch doesn't mimic that well.

### B. Per seed, bootstrap and flattening (CSVs in this folder)

Validation / Horseshoe per seed (`shortlist_runs.csv`):

| Setup | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- | --- |
| 5 m | 0.725 / 0.605 | 0.743 / 0.690 | 0.717 / 0.726 | 0.727 / 0.623 | 0.740 / 0.700 |
| 5 m + heavy augmentation | 0.696 / 0.625 | 0.719 / 0.703 | 0.684 / 0.652 | 0.720 / 0.587 | 0.739 / 0.681 |

Paired bootstrap on the 70 hand points (`shortlist_bootstrap.csv`), heavy augmentation:

| Comparison | Mean of the separate models | Ensemble |
| --- | --- | --- |
| Minus plain 5 m | −0.021 [−0.11, +0.07] | −0.005 [−0.11, +0.09] |
| Minus the 5 m terrain-above bar | −0.027 [−0.15, +0.10] | +0.002 [−0.14, +0.14] |

Region flattening (`flatten_summary.csv`; at 5 m only the halves are meaningful):

| Flattened | 5 m: val / Horseshoe | Heavy: val / Horseshoe |
| --- | --- | --- |
| nothing | 0.730 / 0.669 | 0.711 / 0.650 |
| uphill half | 0.675 / 0.552 | 0.650 / 0.516 |
| downhill half | 0.673 / 0.634 | 0.689 / 0.569 |

Spearman with "terrain above" on intact inputs (val / Red River Gorge / Horseshoe): plain 5 m 0.65 / 0.71 / 0.28; heavy 0.71 / 0.73 / 0.48.

- **Training length:** best epoch 24 on average (27 for plain 5 m).
- **AMP rounding:** the "nothing" row is recomputed in full precision, so it can differ from the training-time evaluation in the third decimal (0.711 vs 0.712).

### C. Files and how to reproduce (GPU venv)

```bash
R=cfgs/model2d/v4_improvement
python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2,3,4 \
  --cfg $R/phase0/reference.yaml --cfg $R/phase2/2a-crop5m.yaml --cfg $R/phase7/7-crop5m-heavyaug.yaml
python scripts/model2d/v4_improvement/phase7/heavyaug_summary.py   # tables + flattening (reuses the Phase 5 scripts)
```

- **Runs:** `runs/model2d/v4_improvement/phase7/` (log: `sweep_7.log`).
- **Config check:** the merged config matches the plain 5 m runs' saved config except for `augment`.
