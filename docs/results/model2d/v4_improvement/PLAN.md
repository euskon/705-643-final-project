# Plan: improving the 2D model on V4 labels (`v4_improvement`)

Revised 2026-11-28. Starting point: [`../v4/README.md`](../v4/README.md) (ResNet-18 on 20 m gradient images, V4 labels).

## Agreed conventions

**Folder layout:** one folder per phase, the same pattern everywhere.

```
scripts/model2d/v4_improvement/phaseN/
cfgs/model2d/v4_improvement/phaseN/
runs/model2d/v4_improvement/phaseN/        # sub-step in the run name, e.g. 0b-C-full_discriminative-s0
docs/results/model2d/v4_improvement/phaseN/
```

- **Shared code** (crop, augmentation, EMA, backbones, selection rule) goes into `crag/model2d_train.py` and `crag/model2d_raster.py` as config settings. Their defaults reproduce today's behaviour, so the old V4 runs can still be reproduced and the existing tests still pass.
- **Input data stays `data/raster/v4`**, since cropping happens at load time. A run-output-folder setting (`output.dir`, relative to `runs/model2d/`) replaces today's `runs/model2d/<data.name>/<pretrain group>/<name>` when set.
- **Phase scripts** live two folders deeper than today's scripts, so their `sys.path` line uses `parents[4]` instead of `parents[1]`.
- **Run names:** `<sub-step>-<variant>-<strategy>-s<seed>`, where `<strategy>` is the strategy config's file name (`full_discriminative`, `scratch`), e.g. `0b-C-full_discriminative-s0`. Set by `output.tag` (here `0b-C`).
- **Dropped from the old sweep:** the in-between input (zmin, zmax, count) and the linear probe. Both were behind the gradient input and full fine-tune / scratch on V4 validation. Everything below uses the gradient input.

**Every phase README has three short parts, in this order:**

1. **Problem:** what's wrong and the numbers that show it.
2. **Method:** what changed, and how each run isolates one change.
3. **Results:** a table, and bullets on what it shows and doesn't.

**Ground rules:**

- Make every choice on validation (391 samples). Score Horseshoe's 70 hand points only for the final shortlist: one run's AUROC there has a 95% range of about ±0.15.
- Report 3-seed means for the phases, and 5-seed means for the final shortlist.
- Bars to beat, no training needed: terrain above the point (0.717 Red River Gorge, 0.658 Horseshoe) and wall geometry (0.764 / 0.690).
- Change one thing per step. Two accepted exceptions, in 0b: run A vs the old V4 numbers changes both EMA and the selection rule, and run C vs B changes three augmentations at once.

## Why Phase 0 comes first

- **Checkpoint picking is noisy.** The checkpoint is chosen by lowest validation loss (binary cross-entropy), which jumps between epochs: 0.674 → 0.703 → 0.583 → 0.807 → 0.644 for gradient full fine-tune seed 0.
- **Full fine-tune overfits.** Its best epochs are 0, 1 and 3. Training loss falls from 0.61 to 0.18 while validation loss rises from 0.58 to 1.16.
- **Scratch is jumpy without overfitting.** Its training loss only goes from 0.67 to 0.57, and validation AUROC moves between 0.65 and 0.74 throughout.
- **Validation AUROC alone isn't a fix.** It's noisy too (about ±0.025 standard error at n = 391), and taking the best of about 15 epochs is optimistic.
- **The old V4 numbers are not a fair reference** once the selection rule changes. Phase 0 sets a new one.

## How inputs are built from Phase 0 on

Every image is a crop cut from the stored 20 m image (40 × 40 pixels at 0.5 m).

**Training**, every sample, every draw, with new random amounts each time:

1. shift the crop centre by up to **12.5% of the crop side** (a random point in a disc of that radius, so the shift is the same in every direction): ±1.5 m at 12 m, ±0.625 m at 5 m
2. turn by any angle (0–360°), plus a mirror flip half the time
3. cut out the crop, resampling heights bilinearly
4. multiply heights by a random factor in 0.7–1.3 (vertical stretch)
5. compute the east and north gradient channels from the result

**Validation and test:** a plain crop centred on the point, with no random changes.

**Size limit (no reading past the stored pixels).** Bilinear resampling can only use stored pixel *centres*, which span 0.25–19.75 m, i.e. 9.75 m either side of the image centre. The crop's own pixel centres span (crop − 0.5 m), so a crop turned by any angle and shifted by s needs

> (crop − 0.5) × 0.707 + s ≤ 9.75 m

(for quarter turns only: (crop − 0.5) / 2 + s ≤ 9.75 m). Training refuses a setting that breaks this, and a test checks that a turned, maximally shifted crop never samples outside the stored pixel centres. With the 12.5% shift, 12 m is the largest crop that allows full augmentation (8.13 + 1.5 = 9.63 m). At 14 m any angle allows only 0.2 m of shift.

No clipping and no noise in Phase 0.

**EMA (exponential moving average of the weights)**, using `timm.utils.ModelEmaV3` (timm 1.0.30, in the GPU venv):

- Keep a second copy of the weights. After every step: avg = d × avg + (1 − d) × current.
- d ramps up: d = k / (k + 1) at step k (`use_warmup=True, warmup_gamma=1, warmup_power=1`), so the copy is the plain average of all steps so far, until d reaches 0.999 at step 1,000 (about 4 epochs at 250 steps per epoch). After that it covers roughly the last 1,000 steps.
- Why the ramp: without it, d = 0.999 from step 1 leaves the copy at about 37% starting weights after 1,000 steps. Full fine-tune is at its best in exactly those first ~4 epochs, so the copy would be scored before it had caught up.
- Why `ModelEmaV3`: it averages the batch-norm running statistics along with the weights. Averaging only the weights would pair them with statistics from a different set of weights.
- Training updates the normal weights. Validation, checkpoint picking and test scoring use the averaged copy, and `best.pt` stores the averaged copy.

**Checkpoint selection (new rule):** the trailing 3-epoch mean of validation AUROC. At epoch t it is the mean of epochs t−2, t−1 and t, so it exists from epoch 2 on. When it is the best so far, the weights at epoch t (the averaged copy, itself a summary of the last ~4 epochs) are saved. Early stopping uses the same quantity: stop after 10 epochs without a new best.

## Phase 0: stable, less overfit training

**0a. Setup (no training)**

- Config settings:
  - crop size (`data.crop_m`) and shift (`augment.shift_frac`)
  - rotation (`augment.rotate`: quarter / any), flip, vertical-stretch range (`augment.stretch`)
  - backbone (`model.arch`: a torchvision name, or `timm:<name>`)
  - EMA on/off and decay (`ema.enabled`, `ema.decay`)
  - weight decay (`optimizer.weight_decay`, already there)
  - selection rule (`selection.rule`: `val_loss` = current, `val_auroc_ma` = new; `selection.window`)
  - run output folder and run-name tag (`output.dir`, `output.tag`)
- Baseline: add "terrain above the point" (1 − position) to `scripts/model2d_baseline.py`, computed for each crop size. Position = (centre height − lowest) / (highest − lowest), using the mean of the 4 centre pixels (the centre pixel itself for odd-sized crops, which is the same thing after resampling).
- Comparison table: `scripts/model2d_compare.py` gets a `--runs` option to read any folder under `runs/model2d/` (e.g. `v4_improvement/phase0`).
- Tests: cover the crop, rotation, stretch, EMA and selection rule, plus a check that the defaults give unchanged behaviour.
- **"Before" number**, measured on the 18 existing `runs/model2d/v4/no_pseudolabel/*/log.csv` and later on every new run with the same script:
  - **jump in validation loss** and **jump in validation AUROC**: the mean absolute change between consecutive epochs, over all epochs run
  - **gap**: validation loss − training loss, at the selected epoch and at the last epoch

**0b. Crop + augmentation + EMA, at the current learning rates.** Gradient input, full fine-tune and scratch, 3 seeds each, 18 runs (about 1 h):

| Run | Crop | Augmentation | Shows |
| --- | --- | --- | --- |
| A | 20 m | quarter-turns + flips (old) | EMA + new selection alone, vs the old V4 numbers |
| B | 12 m | quarter-turns + flips (old) | effect of the smaller crop (B vs A) |
| C | 12 m | shift + any angle + stretch (new) | effect of the new augmentation (C vs B) |

Check: training and validation loss pull apart less, and the epoch-to-epoch jumps shrink compared with 0a.

**0c. Learning rate and weight decay** (on setup C), 30 runs (about 1.5 h)

- Current settings: full fine-tune head rate 5e-4 with the backbone at 0.1×; scratch 1e-3; weight decay 1e-4; 2 warm-up epochs, then cosine decay.
- Grid:
  - full fine-tune head rate 1e-4, 2e-4 or 5e-4, backbone at 0.1 × head
  - scratch 1e-3, 2e-3 or 4e-3 (revised after 0b: scratch underfits under the full augmentation, so its range goes up, not down)
  - weight decay 1e-4 or 0.05
  - 3 seeds each (12 settings × 3 = 36 runs; the two current settings are the 0b-C runs, so 30 new runs)
- Freeze the winner as the new reference.
- If training loss stays high, the augmentation is too strong; then apply each change only part of the time.

## Phase 1: saliency on the Phase 0 model (idea 5, used as a diagnosis)

- Methods: occlusion (flatten 2 × 2 m patches), integrated gradients from flat ground (zero gradient), SmoothGrad. Written directly; captum isn't installed.
- Summarise over all test samples:
  - share of attribution within r metres of the point
  - uphill vs downhill side. **Uphill** is the direction of steepest rise of the height, smoothed with a 2 m Gaussian, averaged over the 2.5 m around the point. The image is split by the line through the point at right angles to it: the half it points into is uphill, the other half downhill.
- Sanity check: the maps must change when the model's weights are randomised.
- Question it answers: does the model use the ground at the point, or the terrain above it?

## Phase 2: crop size (idea 1)

- Full augmentation (shift = 12.5% of the crop) at 5, 7.5, 10 and 12 m, under the frozen Phase 0c settings; full fine-tune only (scratch set aside in Phase 0); 3 seeds. 12 m is the Phase 0 reference itself (identical settings), so 9 new runs (about 30 min).
- For small crops, also try a smaller network input (64 or 112) or no first max-pool, instead of enlarging to 224.
- Dropped: a 14 m point with quarter turns only. It changes crop and augmentation at once, and Phase 1 shows a larger crop mostly feeds the terrain-above shortcut. 20 m run A (0b) remains as a loose reference.
- Re-rasterise at about 28 m only if results keep improving towards larger sizes.
- Expect possible losses at 5 m, since OpenStreetMap points can be a few metres off. That would still be informative.
- **Revised 2026-12-05** ([phase2/README.md](phase2/README.md)): the sweep is now 2, 3, 5, 8 and 12 m, 5 seeds each, identical settings. 8 m replaces 7.5 m (the only crop not cut as an exact slice, with an unexplained dip). The 2 and 3 m runs (first trained as Phase 8) are part of the sweep; the sweep on Horseshoe (now including 8 m, scored 2026-12-06: 0.561) is in the Phase 2 appendix. Validation rises steadily with crop size (0.667 → 0.771); crops of 5 m and smaller beat their own rule on Red River Gorge, 8 and 12 m only match it.

*Order changed 2026-12-01: backbones (was Phase 4) now come before the Horseshoe gap (was Phase 3), so we see how other architectures handle the fine-tune dataset before asking how the best ones carry over to Horseshoe.*

## Phase 3: backbones (ideas 3 and 4)

- ResNet-34 and ResNet-50, full fine-tune.
- ConvNeXt V2 atto and nano, from timm. ImageNet weights, a 2-channel first layer, lower learning rates for earlier layers, and drop-path 0.1. Tiny only if those look promising.
- Each new backbone gets its own learning-rate check (2–3 values).
- On the Phase 0 reference settings (12 m crop); chosen on validation, with Red River Gorge and the per-crop bars reported as in Phase 2.
- **3a done** ([phase3/README.md](phase3/README.md)): no backbone beats ResNet-18 on validation; ConvNeXt V2 nano is best on Red River Gorge and joins the Phase 5 shortlist. Tiny is not run.
- **3b done:** the full grid again on the 5 m crop. ResNet-18 stays best (0.732 validation); ConvNeXt is about 0.04 lower there. ResNet-18 at 12 m stays the reference.

## Phase 4: closing the auto-labelled vs hand-gathered gap (idea 2)

*Fixes skipped (decided 2026-12-02). The first step, the LiDAR / terrain comparison, was run afterwards as diagnostics only (2026-12-05; no training, no data or label changes): [phase4/README.md](phase4/README.md). Horseshoe's survey is not unusual; its terrain is gentler and its not-climbable points sit at wall feet like its climbable ones.*

- First, compare Horseshoe's LiDAR with the training areas: point density, share of filled-in cells (`dem_valid`), and slope distributions.
- Then add, one at a time, on the best Phase 3 setup:
  - small scale changes
  - sparser-LiDAR simulation, only if Horseshoe turns out to be sparser
  - label smoothing, against noisy auto-labels

## Phase 5: final evaluation and writeup

*Evaluation done 2026-12-02 ([phase5/README.md](phase5/README.md)): on Horseshoe no shortlisted model beats the terrain-above bar; the 5 m ResNet-18 does best. Write-up update on hold until the next steps are decided.*

- Shortlist 2–3 setups from validation and run 5 seeds each.
- Score them on Horseshoe with bootstrap ranges.
- No Horseshoe folds (`v4-hcr-a` / `v4-hcr-b`, which move 30 or 44 Horseshoe samples into training). All Horseshoe samples stay in test, as in the main V4 split, so Horseshoe remains an area the model has never seen.
- Re-run saliency on the final model and compare with Phase 1.
- Update `docs/results/model2d/writeup/results_2d.tex` and `appendix_2d.tex`.

## Phase 6: context dropout (added 2026-12-05)

Added after Phase 5 because of its Horseshoe result: the 12 m models lean on broad context that carries little signal at Horseshoe (Phase 5 flattening test), and Horseshoe's negatives sit at wall feet like its routes (Phase 4).

- **One change on the 12 m reference:** in training, for half of the samples, flatten (set to 0 slope) every pixel farther than a random radius r ~ U(2.5, 6) m from the crop centre. Settings fixed in advance; no search.
- **5 seeds.** Judged on validation first, with Red River Gorge and the bars as in earlier phases.
- **Horseshoe:** read once at the end. This is a second look at the test set (the first was Phase 5), and the write-up says so.
- **Done 2026-12-05** ([phase6/README.md](phase6/README.md)): no change on intact inputs (validation 0.767 vs 0.771, Horseshoe 0.609 vs 0.606). The model copes far better without context (0.695 vs 0.564 on validation with everything beyond 2.5 m flattened) but still uses context when it's there. The reference stays.

## Phase 7: heavier augmentation on the 5 m model (added 2026-12-05)

Asked for after Phase 6: the 5 m model holds up best on Horseshoe, so does pushing augmentation harder help it?

- **One combined setting on the 5 m model:** shift up to 50% of the crop side (2.5 m, was 0.6 m), and height stretch U(0.5, 1.5) (was U(0.7, 1.3)). Rotation and flips unchanged. Settings fixed in advance. If it helps on validation, the two parts are separated afterwards.
- **5 seeds,** judged on validation against the plain 5 m model (0.730).
- **Horseshoe:** a third look at the test set, and the write-up says so.
- **Done 2026-12-05** ([phase7/README.md](phase7/README.md)): slightly worse everywhere (validation 0.712 vs 0.730, Horseshoe 0.650 vs 0.669), and it tracks the terrain-above shortcut more. The plain 5 m model stays; the parts aren't separated.

## Phase 8: merged into Phase 2 (2026-12-05)

The 2 m and 3 m crops (run after Phase 7 as a pre-set pair, scored on Horseshoe as the fourth look) are now part of the Phase 2 crop sweep. Their Horseshoe result is in [the Phase 2 appendix](phase2/README.md#f-the-crop-sweep-on-horseshoe-files-in-horseshoe): Horseshoe peaks at 3 m (0.701, ensemble 0.710), within noise of 5 m (+0.03 [−0.12, +0.19]), and drops at 2 m (0.638).

**Compute:** about 7–9 GPU hours in total, about 2.5 of them in Phase 0. One run takes 2–4 minutes (about 7.5 s per epoch). Use the GPU venv `deep-learning-pytorch/.venv`.
