# Research notes: Experiment 2, 3D Exploration

Source material for `sec/results_exp2.tex`. Everything here comes from the V4 runs
(`docs/results/v4/README.md`, `docs/results/v4/finetune_comparison.csv`,
`runs/finetune/*/config.json`, `runs/finetune/*/eval_best.json`, `cfgs/finetune/*.yaml`).

## 0. How to match Yixian's Experiment 1 section

Experiment 1 (`sec/results_exp1.tex`) is short and dense:

* **Three paragraphs**: *Setup* (about 6 lines), *Results* (3 short paragraphs), *Next
  directions to try* (a 5-item numbered list, one sentence each).
* Details go to the **appendix** ("Appendix~\ref{sec:appendix} gives ... full results").
* Numbers are given in the text as "0.754 against 0.752", with leading zeros left out in tables.
* Each claim is followed by what it means in one plain sentence ("so they use more than local
  steepness").
* The shared AUROC table (`tab:2d-auroc`) **already contains the 3D numbers** (best 3D run and
  the range of all 8 runs) and the wall-geometry baseline. Experiment 2 should reference that
  table instead of repeating it, and add only a 3D-specific table (the 8 runs) if needed.

**Things Experiment 1 already says about 3D, which Experiment 2 must agree with:**

| Exp. 1 statement | Value in the run files | OK? |
|---|---|---|
| Best 3D: PointNet++ scratch, .752 / .724 / .754 | 0.752 / 0.724 / 0.754 | yes |
| All 8 runs: val .68-.75 | 0.675-0.752 | yes |
| All 8 runs: auto-labelled .67-.72 | 0.669-0.724 | yes |
| All 8 runs: hand-gathered .60-.75 | 0.603-0.754 | yes |
| Wall geometry .760 / .764 / .690 | 0.76 / 0.764 / 0.69 | yes |
| "one run's 95% bootstrap interval spans about ±0.15" (hand-gathered) | the V4 README says "about ±0.12" | **check: pick one figure and use it in both sections** |

**Label mismatch to fix:** Experiment 1 cites `Section~\ref{sec:results-3d}`, but
`results_exp2.tex` defines `\label{sec:results_exp2}`. Either change the label in Experiment 2 to
`sec:results-3d` or change the reference in Experiment 1, otherwise LaTeX prints "??".

## 1. Setup (what to say in the *Setup* paragraph)

**Task.** Same samples and splits as Experiment 1: each sample is a spot at the foot of a rock
wall, labelled climbable or not climbable. The network labels points; a sample's score is the
mean predicted probability of "climbable" over that sample's labelled points.

**Input: one point cloud per sample.**

* A 20 x 20 m block of aircraft LiDAR (laser scanning) centred on the foot of the wall, thinned
  to at most one point per 0.25 m cube, then resampled to **4,096 points**.
* The labelled points are a strip of the wall face, 2.5 m either side of the sample along the
  wall, from the foot to the wall top, picked as **4 height bands x up to 12 points** (at most
  48). The rest of the block is context only (it gets no label).
* Each point has its position (used only for finding neighbours and their relative offsets)
  and **4 feature channels**: height above the local ground, verticality of the surface normal
  (1 = flat, 0 = vertical wall), planarity (flat face vs. leaves or branches) and laser
  intensity ranked within the block (removes per-survey brightness). These were chosen by a
  channel test (Section 4 of the V4 README; also in `docs/results/v4/confirmation_runs.csv`).
* Neighbourhood size: coordinates are scaled so the first neighbour search radius is **1.5 m**
  on the ground (3, 6, 12 m in later stages). Chosen by a scale test (V4 README, Section 3).

**Backbones.** Two point-cloud segmentation networks from the OpenPoints library:
**PointNet++** (Qi et al., 2017) and **PointNeXt-S** (Qian et al., 2022), each with a new
2-class output layer.

**Pretraining (optional stage).** Each backbone is first trained to label 4 terrain classes
made by simple rules (ground, vegetation, steep terrain, cliff) over many LiDAR areas, using
height above ground + planarity, starting from the published S3DIS indoor-scan weights. Cliff
IoU (overlap score) after pretraining: about 0.50 on validation and 0.56 on test for both
backbones.

**Four fine-tuning strategies** (x 2 backbones = 8 runs, 1 seed each):

| Strategy | Start | What trains | Learning rate | Max epochs |
|---|---|---|---|---|
| Scratch | random weights | everything | 1e-3 | 60 |
| Decoder + head | pretrained | encoder frozen; decoder + head train | 1e-3 | 40 |
| Full, discriminative | pretrained | everything; encoder 0.1x, decoder 0.5x, head 1x the LR | 5e-4 | 40 |
| Gradual unfreezing | pretrained | head first, decoder from epoch 5, encoder from epoch 10 (same LR multipliers) | 5e-4 | 40 |

**Shared training details** (good for the appendix): cross-entropy where every sample counts
once (each labelled point is weighted 1 / number of labelled points in its sample), AdamW
(weight decay 1e-4), batch 16, 2-epoch warm-up then cosine decay to 1e-6, gradient clipping at
10, mixed precision. Each epoch draws 4,000 training samples with replacement, half from each
class and weighted by label confidence (same as the 2D models). The checkpoint with the lowest
validation loss is kept; training stops after 10 epochs without improvement. Augmentation is
described in the Experiment 3 notes.

**Data sizes (V4 set).** 2,522 samples: train 1,729 (927 climbable / 802 not), validation 391
(133 / 258), test 402 (191 / 211). The test results use two subsets, as in Experiment 1:
276 Red River Gorge samples (auto-labelled test) and 70 Horseshoe Canyon points (hand-gathered
test, 50 climbable / 20 not).

## 2. Results (the main numbers)

AUROC (0.5 = guessing, 1 = perfect). Single runs.

| Backbone | Strategy | Best epoch | Val | Auto-lab. test (RRG) | Hand-gath. (Horseshoe) | Hand-gath., high + medium confidence only |
|---|---|---|---|---|---|---|
| PointNet++ | Scratch | 4 | **.752** | **.724** | **.754** | .761 |
| PointNet++ | Full, discriminative | 9 | .721 | .669 | .720 | .765 |
| PointNet++ | Gradual unfreezing | 17 | .729 | .679 | .676 | .714 |
| PointNet++ | Decoder + head | 3 | .704 | .710 | .683 | .693 |
| PointNeXt-S | Scratch | 4 | .751 | .688 | .670 | .706 |
| PointNeXt-S | Decoder + head | 15 | .723 | .710 | .616 | .657 |
| PointNeXt-S | Full, discriminative | 15 | .708 | .705 | .603 | .626 |
| PointNeXt-S | Gradual unfreezing | 15 | .675 | .717 | .683 | .722 |
| *No network* | Wall geometry | - | .760 | .764 | .690 | - |

Horseshoe split test (train on one part of Horseshoe, test on the other; Scratch only):

| Fold (tested on) | PointNeXt-S | PointNet++ | Wall geometry on the same points |
|---|---|---|---|
| A: North Forty + West Side (25 climb / 15 not) | .555 | .611 | .757 |
| B: East Side (25 / 5) | .448 | .456 | .528 |

## 3. Key findings (one sentence each, for the *Results* paragraph)

1. **No 3D run beats the wall-geometry baseline on validation or the auto-labelled test.**
   Best 0.752 / 0.724 against 0.760 / 0.764. The baseline is a logistic regression on four wall
   measurements with no shape information, so the networks see little beyond wall height and
   steepness yet.
2. **Only the hand-gathered test shows a lead, and it is not reliable.** PointNet++ from scratch
   scores 0.754 against 0.690, but with 70 points the 95% bootstrap interval is about ±0.12 to
   ±0.15, the 8 runs span 0.60-0.75, and both Horseshoe split tests fall below the baseline.
3. **Pretraining does not help.** Training from scratch is best for both backbones on
   validation (0.752 and 0.751). No pretrained run beats scratch on the hand-gathered test by
   0.05 or more. The pretraining task (cliff / not cliff) is learned well (cliff IoU about
   0.5), but knowing where cliffs are does not tell climbable from non-climbable rock. On
   Horseshoe the pretrained model's cliff probability scores only 0.55 AUROC for Climb vs. not.
4. **PointNet++ and PointNeXt-S are close.** Scratch: 0.752 vs. 0.751 on validation; the larger
   differences on test are within the noise of one seed.
5. **Runs peak early** (best checkpoint at epochs 3-17, most at 3-4 for Scratch): the training set
   (1,729 samples) is small for these models, and they overfit quickly.
6. **3D vs. 2D (link to Exp. 1).** The best 3D and best 2D runs are level on validation
   (0.752 vs. 0.754) and the auto-labelled test (0.724 vs. 0.739). Neither beats wall
   geometry. The 3D lead on Horseshoe (0.754 vs. 0.653 for 2D full fine-tune) is the only
   difference, and it is within the noise.
7. **The threshold is off on the hand-gathered test.** At a 0.5 cut-off, PointNet++ scratch gets
   95% of Horseshoe "not climbable" points right but only 28% of "climbable" ones (balanced
   accuracy 0.615), even though it ranks them well (AUROC 0.754). Scores at Horseshoe sit lower
   than in training areas, which suggests a shift between areas (Horseshoe is darker and sparser:
   0.45 m point spacing vs. 0.31 m overall). This leads into Experiment 3.

## 4. Why V4 numbers are lower than earlier versions (one line, optional)

In V3 the best validation AUROC was 0.785, but a six-number summary of how samples were cut
(no rock information) scored 0.905: the model was learning how samples were built. V4 uses one
labelling rule for every sample, and that summary now carries nothing beyond wall height
(leak test 0.66 on validation). V4's lower scores are the honest ones. V3 and V4 numbers are
not directly comparable.

## 5. Candidate "Next directions to try" (pick 4-5, one sentence each)

1. **Better "not climbable" examples.** Automatic band negatives are right only 42-68% of the
   time when checked against Horseshoe; the 20 Horseshoe points are the only checked ones. This
   is now the main limit.
2. **More hand-labelled sites.** With 70 points, differences under about 0.1 cannot be ranked.
3. **More seeds per run** (the 2D section used 3), since single 3D runs differ by up to 0.15 on
   Horseshoe.
4. **A pretraining task closer to climbing** (e.g. predicting wall height or face shape), since
   cliff detection did not transfer.
5. **Full normal direction as input** (which way the face points, overhang vs. slab); this needs
   the rotation augmentation to rotate normals too (see Experiment 3 notes).
6. **Augmentation for robustness across areas** (Experiment 3).

## 6. Citations needed (check they are in `main.bib`)

* PointNet++: Qi, Yi, Su, Guibas, "PointNet++: Deep Hierarchical Feature Learning on Point Sets
  in a Metric Space", NeurIPS 2017.
* PointNeXt: Qian et al., "PointNeXt: Revisiting PointNet++ with Improved Training and Scaling
  Strategies", NeurIPS 2022 (also the OpenPoints library).
* S3DIS: Armeni et al., "3D Semantic Parsing of Large-Scale Indoor Spaces", CVPR 2016.
* ULMFiT (gradual unfreezing, discriminative learning rates): Howard and Ruder, ACL 2018.
