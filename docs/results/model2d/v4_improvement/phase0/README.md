# Phase 0: stable, less overfit training

Part of [the v4_improvement plan](../PLAN.md). Status: **done.** Frozen reference: `cfgs/model2d/v4_improvement/phase0/reference.yaml`.

## Key findings

- **EMA made training stable.** Validation AUROC now moves 0.003–0.005 between epochs instead of 0.026–0.032, so the saved checkpoint is no longer luck.
- **A 12 m crop plus the new augmentation gives the best, most consistent model:** validation 0.769 ± 0.003, against 0.754 ± 0.014 before.
- **No model clearly beats the no-training "terrain above the point" bar on Red River Gorge** (best 0.741–0.755 vs 0.744).
- **Learning rate and weight decay barely matter. Scratch underfits and is set aside.**

## Problem

The V4 2D runs had two problems (18 runs, gradient input, `epoch_stability_before.csv`):

- **Checkpoint picking was partly luck.** The checkpoint was picked by lowest validation loss, which jumps between epochs. Validation AUROC moved 0.026–0.032 per epoch, about its own sampling error (±0.025 at 391 samples). Within one run it ranged over about 0.10.
- **Full fine-tune memorised the training set.** By the last epoch, validation loss was 0.89 above training loss.

## Method

**0a: setup, no training.** New config settings, whose defaults reproduce the old runs exactly (details in Appendix A):

- **crop size:** cut a smaller square from the stored 20 m image;
- **new augmentation:** shift the crop, turn it by any angle, stretch heights;
- **EMA:** score a running average of the weights, not the current ones;
- **new selection rule:** pick by the 3-epoch mean of validation AUROC instead of lowest loss;
- **timm backbones;**
- **run naming.**

Also: a "terrain above the point" baseline at every crop size, and a stability script.

**0b: crop, augmentation and EMA**, at the old learning rates. Full fine-tune and scratch, 3 seeds each. All three setups use EMA and the new rule.

| Setup | Crop | Augmentation | Isolates |
| --- | --- | --- | --- |
| A | 20 m | quarter turns + flips (old) | EMA + new rule, vs old V4 |
| B | 12 m | old | the smaller crop (B vs A) |
| C | 12 m | shift + any angle + vertical stretch | the new augmentation (C vs B) |

**0c: learning rate × weight decay on setup C.**

- Full fine-tune: 1e-4, 2e-4, 5e-4. Scratch: 1e-3, 2e-3, 4e-3. Both with weight decay 1e-4 or 0.05.
- 36 runs: 30 new, plus the 2 current settings reused from 0b-C.
- Scratch's range went *up* because it underfit in 0b.

## Results

All numbers are AUROC, mean over 3 seeds. Choices are made on validation only, and Horseshoe isn't used.

### 0a

- **Defaults reproduce the old runs to every printed digit.** All 17 old tests and 20 new ones pass.
- **Cropping makes the shortcut stronger.** On Red River Gorge, "terrain above the point" scores 0.717 at 20 m and 0.744 at 12 m (full table in Appendix D). So 12 m runs must beat 0.744 there.

### 0b

| Setup | Full fine-tune: val | Full fine-tune: Red River Gorge | Scratch: val | Scratch: Red River Gorge |
| --- | --- | --- | --- | --- |
| Old V4 | 0.754 ± 0.014 | 0.718 ± 0.022 | 0.744 ± 0.006 | 0.739 ± 0.033 |
| A | 0.754 ± 0.025 | 0.750 ± 0.007 | 0.717 ± 0.004 | 0.719 ± 0.007 |
| B | 0.719 ± 0.011 | 0.742 ± 0.018 | 0.706 ± 0.007 | 0.741 ± 0.004 |
| **C** | **0.769 ± 0.003** | **0.755 ± 0.015** | 0.686 ± 0.008 | 0.696 ± 0.007 |
| *Bar: terrain above (20 / 12 m)* | *0.701 / 0.706* | *0.717 / 0.744* | | |

- **EMA ends the jumps.** Validation AUROC now moves 0.003–0.005 per epoch instead of 0.026–0.032.
- **EMA + the new rule don't raise accuracy (A vs old).** Full fine-tune is unchanged. Scratch drops, and we can't tell which of the two changes causes it.
- **The smaller crop alone hurts (B vs A):** full fine-tune validation is lower in all 3 seeds.
- **The new augmentation helps (C vs B):** full fine-tune validation is +0.04 to +0.06 in all 3 seeds.
- **C's main gain over A is consistency.** Its validation spread is ±0.003, but by seed C vs A is mixed (−0.011, +0.023, +0.033).
- **Nothing clearly beats the Red River Gorge bar.** C is 0.755 vs 0.744, a margin smaller than its seed spread.
- **Validation loss misleads.** For full fine-tune it is lowest at epochs 0–4 and then rises, while AUROC keeps improving for 10–20 more epochs. The model ranks better but grows overconfident.
- **Scratch underfits with the new augmentation.** Its training loss stays at 0.64.

### 0c

| Full fine-tune | Weight decay 1e-4 | Weight decay 0.05 | | Scratch | Weight decay 1e-4 | Weight decay 0.05 |
| --- | --- | --- | --- | --- | --- | --- |
| 1e-4 | 0.757 | 0.755 | | 1e-3 | 0.686 | 0.693 |
| 2e-4 | 0.765 | 0.770 | | 2e-3 | 0.693 | 0.695 |
| 5e-4 | 0.769 | **0.774** | | 4e-3 | 0.697 | 0.688 |

Validation AUROC. Red River Gorge and training loss are in Appendix F.

- **Lower rates don't help full fine-tune.** 5e-4, the highest rate tried, is best. The best rate may lie above the grid.
- **Weight decay makes no measurable difference.** The top settings are within noise of each other.
- **The validation winner scores 0.741 on Red River Gorge,** still under the 0.744 bar.
- **Higher rates don't rescue scratch.** It stays below the no-training validation bar (0.706). Learning rate isn't what limits it.

### Frozen reference

- **Settings:** full fine-tune, 12 m crop, new augmentation, EMA, the new selection rule, learning rate 5e-4, weight decay 0.05 (`reference.yaml`).
- **Scores:** validation 0.774 ± 0.004, Red River Gorge 0.741 ± 0.024 (runs `0c-lr5e-4-wd0.05-*`).
- **Why this one:** it's the validation winner, as the ground rules require, though its lead is within noise.
- **Scratch is set aside.**

---

## Appendix

### A. New config settings (`crag/model2d_train.py`, `cfgs/model2d/default.yaml`)

| Setting | What it does | Default (= original) |
| --- | --- | --- |
| `data.crop_m` | side of the square cut from the stored 20 m image; val / test use a plain centred crop | `null` (whole image) |
| `augment` | `true` = quarter turns + flips; or `{rotate: none / quarter / any, flip, shift_frac, stretch}` | `true` |
| `model.arch`, `model.drop_path` | torchvision ResNet, or `timm:<name>` (e.g. ConvNeXt V2) | `resnet18` |
| `ema.enabled`, `ema.decay` | score and save a moving average of the weights | off, 0.999 |
| `selection.rule`, `selection.window` | `val_loss` or `val_auroc_ma` (highest mean val AUROC over the last `window` epochs); early stopping (patience 10) follows it | `val_loss`, 3 |
| `output.dir`, `output.tag` | run folder under `runs/model2d/`, run name `<tag>-<strategy>-s<seed>` | old folders and names |

Phase variants are small YAML files passed with `--cfg` and merged after the strategy file.

Tooling:

- `scripts/model2d_compare.py --runs <folder>` reads any run folder.
- `scripts/model2d/v4_improvement/phase0/epoch_stability.py` gives the jump and gap numbers.

### B. Crops and augmentation

For each training sample, every time it's drawn:

1. shift the crop centre by a random point in a disc of radius `shift_frac` × crop side (12.5%);
2. mirror half the time, then turn by a random angle;
3. resample bilinearly from the stored image;
4. multiply heights by a random factor from U(0.7, 1.3);
5. compute the gradient channels.

**Edge rule.** Resampling can only use stored pixel centres, which reach 9.75 m from the image centre. With any angle, (crop − 0.5) × 0.707 + shift ≤ 9.75 m, so 12 m is the largest crop that allows full augmentation (`crag/model2d_raster.max_shift_m`). Training refuses any setting that breaks this.

Tests check two things:

- 4,000 turned, fully shifted crops at every size from 5 to 12 m stay inside the stored pixels;
- a refused setting really would read outside.

### C. EMA and the selection rule

- **What EMA is:** a second copy of the weights, updated after every step: average = d × average + (1 − d) × current. Validation, checkpoint picking, `best.pt` and test scoring use the averaged copy. The training loss in `log.csv` comes from the normal weights.
- **Why EMA:** scoring the raw weights catches them wherever the last few batches left them, which causes much of the jumpiness. An average smooths this out and usually generalises slightly better.
- **Library:** `timm.utils.ModelEmaV3` (timm 1.0.30). It also averages the batch-norm running statistics, so they match the averaged weights.
- **Warm-up:** d = k/(k+1) at step k, so the copy is a plain average of all steps so far, until d reaches 0.999 at step 1,000 (about 4 epochs). Without warm-up, the copy would still be 37% starting weights after 1,000 steps, exactly when full fine-tune is at its best. timm settings: `use_warmup=True, warmup_gamma=1, warmup_power=1`.
- **Selection rule `val_auroc_ma`:** the mean validation AUROC of epochs t−2 to t. When it's the best so far, the averaged weights at epoch t are saved.

### D. Bars to beat per crop size (`baselines_by_crop.csv`)

| Crop | Terrain above: val | Terrain above: Red River Gorge | Terrain above: Horseshoe hand points | Max slope: val | Max slope: Red River Gorge |
| --- | --- | --- | --- | --- | --- |
| 20 m | 0.701 | 0.717 | 0.658 | 0.665 | 0.643 |
| 12 m | 0.706 | 0.744 | 0.659 | 0.665 | 0.643 |
| 10 m | 0.702 | 0.745 | 0.665 | 0.665 | 0.643 |
| 7.5 m | 0.686 | 0.724 | 0.660 | 0.662 | 0.653 |
| 5 m | 0.663 | 0.676 | 0.679 | 0.667 | 0.644 |

- **Terrain above** = 1 − (centre height − lowest) / (highest − lowest) within the crop. The 20 m row matches the V4 README.
- **Why cropping strengthens it:** in a smaller square, the lowest and highest heights come from the wall right next to the point.
- **Max slope** uses only the 2.5 m around the point, so it barely changes with crop size.

### E. 0b stability (`epoch_stability_0b.csv`)

| Setup | Strategy | Jump in val loss | Jump in val AUROC | Train loss, selected | Val − train, selected | Val − train, last | Selected epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Old V4 | full fine-tune | 0.080 | 0.026 | | 0.02 | 0.89 | 0, 1, 3 |
| | scratch | 0.071 | 0.032 | | −0.02 | 0.05 | 3, 8, 17 |
| A | full fine-tune | 0.038 | 0.004 | 0.10 | 1.03 | 1.60 | 18 ± 5 |
| | scratch | 0.004 | 0.003 | 0.58 | 0.02 | 0.07 | 18 ± 2 |
| B | full fine-tune | 0.033 | 0.004 | 0.34 | 0.43 | 1.17 | 10 ± 2 |
| | scratch | 0.003 | 0.003 | 0.57 | 0.07 | 0.10 | 36 ± 4 |
| C | full fine-tune | 0.005 | 0.005 | 0.55 | 0.11 | 0.19 | 15 ± 1 |
| | scratch | 0.003 | 0.004 | 0.64 | −0.03 | 0.01 | 6 ± 1 |

0b caveats:

- **EMA's smaller jumps are partly by construction:** an average moves slowly.
- **The gaps can't be compared across augmentations.** Training loss is measured on augmented images with the raw weights, so harder augmentation shrinks the gap by itself.
- **AUROC at the selected epoch is slightly optimistic,** because validation AUROC also chose that epoch.
- **Bundled changes, as agreed:**
  - A vs old V4 changes both EMA and the selection rule.
  - C vs B changes shift, angle and stretch together.
- **Not tested:** the new augmentation at 20 m, which doesn't fit inside the stored image.
- **By seed, full fine-tune:**
  - B − A on validation: −0.062, −0.040, −0.003;
  - C − B on validation: +0.051, +0.063, +0.036;
  - C − B on Red River Gorge: −0.020, +0.035, +0.024.

### F. Full 0c table (mean ± std over 3 seeds; `epoch_stability_0c.csv`)

| Strategy | Rate | Weight decay | Val | Val, hard | Red River Gorge | Train loss, selected | Selected epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full fine-tune | 1e-4 | 1e-4 | 0.757 ± 0.002 | 0.757 | 0.720 ± 0.023 | 0.54 | 22 |
| | 1e-4 | 0.05 | 0.755 ± 0.007 | 0.755 | 0.732 ± 0.015 | 0.54 | 26 |
| | 2e-4 | 1e-4 | 0.765 ± 0.003 | 0.766 | 0.739 ± 0.039 | 0.54 | 19 |
| | 2e-4 | 0.05 | 0.770 ± 0.009 | 0.769 | 0.738 ± 0.022 | 0.53 | 17 |
| | 5e-4 | 1e-4 (= 0b-C) | 0.769 ± 0.003 | 0.768 | 0.755 ± 0.015 | 0.55 | 15 |
| | 5e-4 | 0.05 | 0.774 ± 0.004 | 0.775 | 0.741 ± 0.024 | 0.54 | 14 |
| scratch | 1e-3 | 1e-4 (= 0b-C) | 0.686 ± 0.008 | 0.661 | 0.696 ± 0.007 | 0.64 | 6 |
| | 1e-3 | 0.05 | 0.693 ± 0.015 | 0.671 | 0.702 ± 0.019 | 0.63 | 13 |
| | 2e-3 | 1e-4 | 0.693 ± 0.005 | 0.670 | 0.718 ± 0.003 | 0.63 | 14 |
| | 2e-3 | 0.05 | 0.695 ± 0.005 | 0.671 | 0.707 ± 0.004 | 0.63 | 16 |
| | 4e-3 | 1e-4 | 0.697 ± 0.008 | 0.675 | 0.719 ± 0.012 | 0.62 | 24 |
| | 4e-3 | 0.05 | 0.688 ± 0.006 | 0.664 | 0.705 ± 0.006 | 0.63 | 15 |

- **Weight decay 0.05 minus 1e-4 at 5e-4, by seed:** +0.004, −0.002, +0.012 on validation; −0.020, −0.020, −0.002 on Red River Gorge.
- **Untested reasons scratch may underfit:** augmentation strength, EMA decay, the selection rule, the crop.

### G. How to reproduce (GPU venv `deep-learning-pytorch/.venv`)

```bash
python scripts/model2d/v4_improvement/phase0/epoch_stability.py --runs v4/no_pseudolabel --label before
python scripts/model2d_baseline.py --data v4 --crop-m 20,12,10,7.5,5 --out v4_improvement/phase0
python scripts/model2d_baseline.py --data v4                      # standing baselines, now with terrain_above
# 0b (18 runs, ~1 h):
for v in A B C; do python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative,scratch \
    --seeds 0,1,2 --cfg cfgs/model2d/v4_improvement/phase0/0b-$v.yaml; done
# 0c (30 new runs): each setting layered on 0b-C; rates up to 5e-4 = full_discriminative, from 1e-3 = scratch, e.g.
python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2 \
    --cfg cfgs/model2d/v4_improvement/phase0/0b-C.yaml --cfg cfgs/model2d/v4_improvement/phase0/0c-lr5e-4-wd0.05.yaml
python scripts/model2d_compare.py --data v4 --runs v4_improvement/phase0
python scripts/model2d/v4_improvement/phase0/epoch_stability.py --runs v4_improvement/phase0 --label 0c   # reads every run in the folder
# reproduction check of the defaults:
python scripts/model2d_train.py --strategy full_discriminative data.name=v4 seed=0 \
    output.dir=v4_improvement/phase0/checks --name repro-old-gradient-full_discriminative-s0 --no-eval
pytest tests/test_model2d_train.py tests/test_model2d_raster.py tests/test_model2d_v4_improvement.py
```
