# Phase 6: context dropout

Part of [the v4_improvement plan](../PLAN.md). Status: **done.** Added after Phase 5 because of its Horseshoe result, so the Horseshoe numbers here are a **second look at the test set**. The settings were fixed in advance and only one version was run.

## Key findings

- **Context dropout changes nothing on intact inputs.** Validation is 0.767 vs 0.771 for the reference, Red River Gorge is 0.742 for both, and Horseshoe is 0.609 vs 0.606. All within noise; on Horseshoe the difference is +0.004 [−0.05, +0.05].
- **It did teach the model to cope without context.** With everything beyond 2.5 m flattened, validation drops only to 0.695, against 0.564 for the reference. With the uphill half flattened, it's 0.696 vs 0.568.
- **But when the context is there, the model still uses it.** On intact inputs its score tracks "terrain above" as closely as before (rank correlation 0.72 on validation). It learned a second, local mode instead of replacing the first.
- **By the validation rule, the reference stays.** No version of the 12 m model beats the "terrain above" bar on Horseshoe.
- **Exploratory observation, not used to choose anything:** the context-dropout model scores 0.664 on Horseshoe when it sees only the terrain within 2.5 m, against 0.609 with everything. That's close to the 5 m model (0.669). Both ways of hiding the broad context (a 5 m crop, or flattening it) help on Horseshoe and hurt on validation. It isn't a simple "less is better" curve: the old 20 m model (0.653) also beat the 12 m models there.

## Problem

The 12 m model leans on broad terrain context, and that context carries little signal at Horseshoe:

- Phase 5: flattening the context there costs almost nothing;
- Phase 4: Horseshoe's not-climbable points sit at wall feet like its routes.

Does training the model to work without that context make it do better there?

## Method

One change on the 12 m reference (`phase0/reference.yaml`), with 5 seeds:

- **Context dropout:** during training, for a random half of the samples, set the input to flat ground (0 slope) beyond a random radius between 2.5 and 6 m from the crop centre (Appendix A).
- **Settings fixed in advance:** p = 0.5, r ~ U(2.5, 6) m. No search.
- **Scoring:** validation, Red River Gorge and Horseshoe exactly as in Phase 5, with the same scripts, bootstrap and flattening test.

The comparison setups are the Phase 5 runs:

- the 12 m reference, 5 seeds;
- the 5 m ResNet-18, 5 seeds.

## Results

AUROC. Validation and Red River Gorge: mean ± std over 5 seeds. Horseshoe (70 hand points): mean of the separate models [95% range], and the 5-model ensemble.

| Setup | Val | Red River Gorge | Horseshoe | Horseshoe, ensemble |
| --- | --- | --- | --- | --- |
| ResNet-18, 12 m (reference) | **0.771 ± 0.009** | 0.742 ± 0.019 | 0.606 [0.47–0.74] | 0.611 |
| **ResNet-18, 12 m + context dropout** | 0.767 ± 0.007 | 0.742 ± 0.011 | 0.609 [0.48–0.74] | 0.610 |
| ResNet-18, 5 m | 0.730 ± 0.011 | 0.715 ± 0.009 | **0.669** [0.53–0.81] | **0.682** |
| *Bar: terrain above, 12 m / 5 m* | *0.706 / 0.663* | *0.744 / 0.676* | *0.659 / 0.679* | |

What the model does without context (region flattening, Appendix B):

| Flattened | Reference: val | Reference: Horseshoe | Context dropout: val | Context dropout: Horseshoe |
| --- | --- | --- | --- | --- |
| nothing | 0.771 | 0.606 | 0.767 | 0.609 |
| everything beyond 2.5 m | 0.564 | 0.588 | **0.695** | **0.664** |
| uphill half | 0.568 | 0.426 | **0.696** | 0.551 |

- **The training change worked as intended.** The model can now judge a point from its surroundings within 2.5 m: it loses 0.07 on validation without context, not 0.21.
- **It doesn't change the model's behaviour on full inputs.** Given the whole crop, it uses the broad context as before, so its validation, Red River Gorge and Horseshoe scores are unchanged. Its local mode only shows when the context is removed.
- **The exploratory pattern:** on Horseshoe, the local-only score (0.664) is about as high as the 5 m model's (0.669), and on validation it's about as low (0.695 vs 0.730). These are two different ways of hiding context, and they land in the same place. Using this to choose a model would mean tuning on the test set, so it's reported, not acted on.
- **Validation rule:** context dropout doesn't beat the reference (−0.004, within noise), so the reference stays.

**Answer:** forcing the model to cope without context doesn't stop it from using context when context is available, and only removing the context changes its Horseshoe result. The evidence keeps pointing the same way: the context that helps on validation and Red River Gorge doesn't help on Horseshoe. Validation can't detect that trade-off, because it is 84% Red River Gorge.

---

## Appendix

### A. Context dropout: what, why, settings

- **What:** a training-only change to the model input, applied after the usual augmentation and normalisation.
  - A random share p of each batch is selected.
  - For each selected sample, both slope channels are set to 0 beyond a radius r from the crop centre, with r drawn uniformly from [r_min, r_max].
  - In the normalised slope input, 0 means flat ground, so the outer terrain simply disappears.
  - Validation and test inputs are never changed.
- **Why:** Phases 1 and 5 showed the 12 m model relies on terrain several metres from the point, and Phase 5 showed that terrain carries little signal at Horseshoe. Dropping it in half the samples should force the model to also learn the local cues. It's the same idea as Cutout or random erasing (DeVries & Taylor 2017; Zhong et al. 2020), aimed at the outer ring rather than at random patches.
- **Settings:**
  - p = 0.5: half the samples keep their full context, so the model still learns from it;
  - r_min = 2.5 m: matches the "point's own disc" in the flattening test;
  - r_max = 6 m: the crop's half-side, so even the largest radius still removes the corners.
- **Centre:** the disc is centred on the crop, not on the point. After the random shift augmentation, the point can be up to 1.5 m off-centre.
- **Code:** `crag/model2d_train.py: context_dropout`, set by the `context_dropout` block in the config.
  - Off by default (p = 0), with no random draws when off, so older runs reproduce exactly.
  - Gradient input only, since 0 isn't flat ground for the other input.
  - Test: `tests/test_model2d_v4_improvement.py::test_context_dropout`.

### B. Per seed, bootstrap and flattening (CSVs in this folder)

Validation / Horseshoe per seed (`shortlist_runs.csv`):

| Setup | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- | --- |
| Reference | 0.775 / 0.628 | 0.770 / 0.585 | 0.777 / 0.624 | 0.778 / 0.615 | 0.756 / 0.576 |
| Context dropout | 0.764 / 0.630 | 0.767 / 0.586 | 0.766 / 0.617 | 0.779 / 0.596 | 0.759 / 0.619 |

Paired bootstrap on the 70 hand points (`shortlist_bootstrap.csv`), context dropout:

| Comparison | Mean of the separate models | Ensemble |
| --- | --- | --- |
| Minus the reference | +0.004 [−0.05, +0.05] | −0.001 [−0.06, +0.06] |
| Minus the terrain-above bar | −0.047 [−0.18, +0.09] | −0.047 [−0.19, +0.10] |

Full flattening table (`flatten_summary.csv`), context dropout, mean of 5 seeds:

| Flattened | Val | Red River Gorge | Horseshoe | Spearman with terrain above (val / Red River Gorge / Horseshoe) |
| --- | --- | --- | --- | --- |
| nothing | 0.767 | 0.742 | 0.609 | 0.72 / 0.78 / 0.53 |
| uphill half | 0.696 | 0.703 | 0.551 | 0.47 / 0.57 / 0.36 |
| downhill half | 0.726 | 0.713 | 0.609 | 0.59 / 0.71 / 0.51 |
| the point's 2.5 m disc | 0.764 | 0.734 | 0.593 | 0.74 / 0.79 / 0.54 |
| everything beyond 2.5 m | 0.695 | 0.697 | 0.664 | 0.63 / 0.75 / 0.50 |
| 2.5 m disc, 3.5 m uphill / downhill | 0.764 / 0.767 | 0.750 / 0.748 | 0.591 / 0.611 | |

- **Without context, the model still follows the bar on Red River Gorge.** Its local-only score keeps a 0.75 rank correlation with "terrain above" there: the slope near the point already says much of what "terrain above" says.
- **Training cost:** best epoch 17 on average (14.6 for the reference). The time per epoch is unchanged (about 7 s).

### C. Files and how to reproduce (GPU venv)

```bash
R=cfgs/model2d/v4_improvement
python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2,3,4 \
  --cfg $R/phase0/reference.yaml --cfg $R/phase6/6-ctxdrop.yaml
python scripts/model2d/v4_improvement/phase6/ctxdrop_summary.py   # tables + flattening (reuses the Phase 5 scripts)
```

- **Runs:** `runs/model2d/v4_improvement/phase6/` (log: `sweep_6.log`).
- **Config check:** the merged config matches the reference's saved config except for `context_dropout`.
