# Phase 5: the shortlist on Horseshoe

Part of [the v4_improvement plan](../PLAN.md). Status: **evaluation done.** The 2D write-ups (`results_2d.tex`, `appendix_2d.tex`) are not updated yet; next steps are still to be decided.

## Key findings

- **On Horseshoe, no shortlisted model beats the no-training "terrain above the point" bar.** The 12 m reference scores 0.606 on the 70 hand points, below its bar (0.659) and below the old V4 starting model (0.653). Its validation gains from Phases 0–3 don't carry over.
- **The 5 m ResNet-18 does best on Horseshoe** (0.669; 0.682 as a 5-model ensemble). It's 0.065 above the reference, but the 95% range of that difference is −0.03 to +0.16. That's suggestive, not conclusive, and it only matches its own bar (0.679).
- **ConvNeXt V2 nano's Red River Gorge lead doesn't hold on Horseshoe** (0.602, the same as the reference).
- **Why the 12 m model fails there:** the context it learned elsewhere carries little signal at Horseshoe. Its score barely follows "terrain above" there (rank correlation 0.43, vs 0.73–0.77 on validation and Red River Gorge). Flattening everything beyond 2.5 m barely changes its Horseshoe AUROC (0.606 → 0.588), while on validation it collapses (0.771 → 0.564).
- **With 70 points, a setup's 95% range is about ±0.14.** Differences under about 0.1 can't be told apart. The ensemble adds 0.005–0.025 over the average single model.

## Problem

Phases 0–3 chose every setting on validation and never looked at Horseshoe, the one area with hand-gathered labels and no training samples. Do the chosen models generalise there?

## Method

- **Shortlist** (Phases 2–3):
  - ResNet-18, 12 m crop: the reference, best on validation;
  - ResNet-18, 5 m crop: the one setup that clearly beats its own bar on Red River Gorge;
  - ConvNeXt V2 nano, 12 m crop: best on Red River Gorge at 12 m.

  All at head rate 5e-4 with full fine-tune and the Phase 0 settings.
- **5 seeds each:** seeds 0–2 come from the phase that chose the setup. Seeds 3–4 are new, with identical configs (`cfgs/model2d/v4_improvement/phase5/`).
- **Starting point, for comparison:** the old V4 ResNet-18 on the 20 m crop, before Phase 0 (3 seeds).
- **Measure:** AUROC on Horseshoe's 70 hand points: 50 climbable, 20 judged not climbable. All Horseshoe samples stay in test.
- **Two summaries per setup:**
  - **mean of the separate models:** what one training run typically gives;
  - **ensemble:** average the 5 models' scores per point, then one AUROC. This is what you'd get by keeping all 5 as the final model.
- **95% ranges:** resample the 70 points 2000 times, with the same resamples for every model and bar, so differences are paired (Appendix B).
- **Saliency:** Phase 1's region-flattening test, repeated on all 15 runs, now including Horseshoe (Appendix C).

## Results

AUROC. Validation and Red River Gorge: mean ± std over seeds. Horseshoe: mean of the separate models ± seed std [95% range], and the ensemble.

| Setup | Val | Red River Gorge | Horseshoe | Horseshoe, ensemble | Bar: terrain above, own crop (Horseshoe) |
| --- | --- | --- | --- | --- | --- |
| ResNet-18, 12 m (reference) | **0.771 ± 0.009** | 0.742 ± 0.019 | 0.606 ± 0.024 [0.47–0.74] | 0.611 | 0.659 |
| **ResNet-18, 5 m** | 0.730 ± 0.011 | 0.715 ± 0.009 | **0.669 ± 0.052** [0.53–0.81] | **0.682** | 0.679 |
| ConvNeXt V2 nano, 12 m | 0.760 ± 0.009 | **0.761 ± 0.009** | 0.602 ± 0.033 [0.46–0.74] | 0.608 | 0.659 |
| *Start: old V4 ResNet-18, 20 m (3 seeds)* | *0.754 ± 0.014* | *0.718 ± 0.022* | *0.653 ± 0.066 [0.51–0.78]* | *0.678* | *0.658* |

Earlier references on the same 70 points (from [the V4 README](../../v4/README.md)): the teammate's wall-geometry baseline scores 0.690, and the 8 3D runs range from 0.60 to 0.75.

- **Validation picks the wrong model for Horseshoe.** The ranking reverses: the reference is best on validation and ties for worst on Horseshoe, while the 5 m model is worst on validation and best on Horseshoe. Red River Gorge doesn't predict Horseshoe either (nano).
- **Paired differences** (Appendix B):
  - 5 m minus reference: +0.065 [−0.03, +0.16], above 0 in 91% of resamples;
  - reference minus its bar: −0.051 [−0.20, +0.11];
  - 5 m minus its bar: −0.005 [−0.19, +0.18].
- **Start vs now:** the old V4 runs used a different checkpoint rule, so their validation number isn't directly comparable. On Horseshoe, Phases 0–3 brought no gain at 12 m (0.606 vs 0.653, within the ranges).
- **Saliency:** on validation the 5-seed reference repeats Phase 1 (flattening the uphill half: 0.771 → 0.568). On Horseshoe, flattening the uphill half pushes it below chance (0.43), while flattening everything beyond 2.5 m barely matters (0.59). So the model still reacts to the uphill terrain, but the way it reads it doesn't separate Horseshoe's climbable points from the rest.

**Answer:** the validation-chosen 12 m model doesn't generalise to Horseshoe. The shortcut it learned elsewhere doesn't transfer, and the plain "terrain above" rule does at least as well. The 5 m model, which relies less on context, holds up best but doesn't beat its bar. Nothing here clearly beats a no-training baseline on Horseshoe.

**Open questions for the next step** (not acted on):

- Why the learned context doesn't transfer to Horseshoe: different terrain, a different LiDAR survey, or different labels. This is what the skipped Phase 4 would have measured.
- Whether to report the 5 m model or the validation-chosen 12 m model as the final 2D result.

---

## Appendix

### A. Per seed (`shortlist_runs.csv`)

Validation / Horseshoe (70 hand points):

| Setup | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- | --- |
| ResNet-18, 12 m | 0.775 / 0.628 | 0.770 / 0.585 | 0.777 / 0.624 | 0.778 / 0.615 | 0.756 / 0.576 |
| ResNet-18, 5 m | 0.725 / 0.605 | 0.743 / 0.690 | 0.717 / 0.726 | 0.727 / 0.623 | 0.740 / 0.700 |
| ConvNeXt V2 nano, 12 m | 0.768 / 0.554 | 0.755 / 0.599 | 0.764 / 0.608 | 0.765 / 0.602 | 0.747 / 0.646 |
| Start, 20 m | 0.764 / 0.578 | 0.738 / 0.704 | 0.758 / 0.678 | | |

- **Seeds 3–4 hold up on validation:** for the reference, 0.778 and 0.756, against 0.770–0.777 for seeds 0–2. The validation picks weren't inflated much by luck.
- **Within a setup, a higher validation score doesn't mean a higher Horseshoe score** (for example, nano seed 4 is lowest on validation and highest on Horseshoe).

More measures (mean over seeds; `shortlist_summary.csv`):

| Setup | Horseshoe, high + medium judge confidence (58) | Horseshoe, all 74 | Balanced accuracy at validation cutoff | Climbable found | Not-climbable rejected |
| --- | --- | --- | --- | --- | --- |
| ResNet-18, 12 m | 0.590 | 0.602 | 0.565 | 0.60 | 0.53 |
| ResNet-18, 5 m | 0.662 | 0.636 | 0.605 | 0.74 | 0.52 |
| ConvNeXt V2 nano, 12 m | 0.575 | 0.598 | 0.566 | 0.61 | 0.52 |
| Start, 20 m | 0.660 | 0.626 | 0.564 | 0.59 | 0.55 |

At the cutoff chosen on validation, every model rejects only about half of Horseshoe's not-climbable points.

### B. Bootstrap ranges and paired differences (`shortlist_bootstrap.csv`)

2000 resamples of the 70 hand points, with the same resamples for every model and bar. For a setup, each resample's value is the mean over its seeds (or the ensemble). Values: mean difference [95% range], share of resamples above 0.

| Setup | Minus reference | Minus terrain-above bar | Minus max-slope bar |
| --- | --- | --- | --- |
| ResNet-18, 12 m | | −0.051 [−0.20, +0.11], 26% | +0.042 [−0.17, +0.24], 67% |
| ResNet-18, 5 m | +0.065 [−0.03, +0.16], 91% | −0.005 [−0.19, +0.18], 48% | +0.098 [−0.10, +0.28], 84% |
| ConvNeXt V2 nano, 12 m | −0.004 [−0.08, +0.07], 44% | −0.055 [−0.20, +0.09], 22% | +0.037 [−0.15, +0.22], 65% |
| Start, 20 m | +0.048 [−0.07, +0.18], 79% | −0.004 [−0.12, +0.12], 48% | +0.090 [−0.10, +0.27], 83% |

- **Ensembles:** the same pattern, a little higher. 5 m minus reference is +0.073 [−0.04, +0.18], 90%.
- **Why the setup-vs-setup ranges are narrower** than a single setup's (±0.14): the models share the same hard points, so much of the resampling noise cancels in a paired difference.

Bars on each crop (`bars.csv`):

| Bar | Crop | Val | Red River Gorge | Horseshoe (70) |
| --- | --- | --- | --- | --- |
| terrain above | 12 m | 0.706 | 0.744 | 0.659 |
| terrain above | 5 m | 0.663 | 0.676 | 0.679 |
| terrain above | 20 m | 0.701 | 0.717 | 0.658 |
| max slope | 12 m / 5 m / 20 m | 0.665 / 0.667 / 0.665 | 0.643 / 0.644 / 0.643 | 0.566 / 0.575 / 0.566 |

### C. Region flattening, including Horseshoe (`flatten_summary.csv`)

The same regions and code as Phase 1. AUROC, mean over 5 seeds. "Spearman" is the rank correlation between the model's score and the "terrain above" bar on its own crop.

| Setup | Flattened | Val | Red River Gorge | Horseshoe | Spearman (val / Red River Gorge / Horseshoe) |
| --- | --- | --- | --- | --- | --- |
| ResNet-18, 12 m | nothing | 0.771 | 0.742 | 0.606 | 0.73 / 0.77 / 0.43 |
| | uphill half | 0.568 | 0.611 | 0.426 | |
| | downhill half | 0.728 | 0.685 | 0.582 | |
| | the point's 2.5 m disc | 0.766 | 0.742 | 0.615 | |
| | everything beyond 2.5 m | 0.564 | 0.641 | 0.588 | |
| | 2.5 m disc, 3.5 m uphill / downhill | 0.763 / 0.779 | 0.753 / 0.751 | 0.589 / 0.612 | |
| ResNet-18, 5 m | nothing | 0.730 | 0.715 | 0.669 | 0.65 / 0.71 / 0.28 |
| | uphill half | 0.675 | 0.653 | 0.552 | |
| | downhill half | 0.673 | 0.688 | 0.634 | |
| ConvNeXt V2 nano, 12 m | nothing | 0.760 | 0.761 | 0.602 | 0.74 / 0.77 / 0.53 |
| | uphill half | 0.545 | 0.499 | 0.466 | |
| | downhill half | 0.703 | 0.698 | 0.569 | |
| | the point's 2.5 m disc | 0.766 | 0.743 | 0.585 | |
| | everything beyond 2.5 m | 0.576 | 0.561 | 0.592 | |

- **The point itself still barely matters** for the 12 m models, on Horseshoe as elsewhere.
- **On Horseshoe, removing the broad context costs almost nothing** (12 m: 0.606 → 0.588; nano: 0.602 → 0.592). That context is where both models get their skill on validation and Red River Gorge.
- **5 m crop:** the 2.5 m disc covers almost the whole crop and the control discs fall outside it, so only the halves are shown.
- **Caveat:** flattened images are out of distribution, so the size of the drops is rough (as in Phase 1).

### D. Files and how to reproduce (GPU venv)

- **Configs:** `cfgs/model2d/v4_improvement/phase5/5-{r18-12m,r18-5m,nano-12m}.yaml`, layered on `phase0/reference.yaml`. Each matches the original setup's saved config apart from the output location.
- **Runs:**
  - seeds 3–4 in `runs/model2d/v4_improvement/phase5/` (log: `sweep_5.log`);
  - seeds 0–2 in the phase0, phase2 and phase3 folders.

```bash
R=cfgs/model2d/v4_improvement
for t in 5-r18-12m 5-r18-5m 5-nano-12m; do
  python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 3,4 \
    --cfg $R/phase0/reference.yaml --cfg $R/phase5/$t.yaml
done
python scripts/model2d/v4_improvement/phase5/shortlist_summary.py   # tables A-B (reads saved predictions; seconds)
python scripts/model2d/v4_improvement/phase5/flatten.py             # table C (about 5 min)
```

Horseshoe is scored with the same fixed path as validation: centred crop, slope channels, normalisation and resize, with no augmentation at test time.
