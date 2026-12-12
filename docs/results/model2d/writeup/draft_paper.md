# Paper draft: structure, flow, Introduction and Experiment 1

Format: CVPR two-column, 4 pages of main text (references and appendix are extra). Supersedes `draft_2d.md` (Experiment 1 below is that draft, revised to fit the paper).

---

## Part A. The paper's argument in one paragraph

We ask whether deep networks can find climbable rock in free airborne LiDAR, and whether raw 3D points are worth their cost over a top-down elevation image. There are no labels for this, so we build them from climbers' route GPS. **Experiment 1 (2D)** shows that a CNN learns a non-shape cue carried by these labels, "how much terrain rises above the point", which at Red River Gorge stands in for wall height because documented routes sit on taller walls. It scores well on unseen crags of the training regions, but falls below a free baseline in an unseen region with hand-gathered labels, where walls are uniformly short. Removing wide context (smaller crops) weakens the shortcut and transfers better. **Experiment 2 (3D)** tests a model whose evidence is local by design: point networks that label points on the wall face from small neighbourhoods. It matches wall geometry in-region and leads on the unseen region, consistent with Experiment 1, but too few hand labels exist to separate it reliably from the baseline. **General Discussion:** in-region validation built from auto-labels rewards label-geography shortcuts; local evidence, whether 2D or 3D, transfers better; hand-labelled unseen regions are the bottleneck.

## Part B. Section map and page budget

| Section | Pages | What it does | Figures / tables |
|---|---|---|---|
| Abstract | 0.15 | question, data, two findings, take-away | – |
| 1. Introduction | 0.5 | motivation, the 2D vs 3D question, the label problem, related work (folded in), contributions | – |
| 2. Data and Labelling | 0.9 (Table 1) | areas, positives from route GPS, negatives on the same walls, Horseshoe hand points, splits, **GPS drift and LLM judges for snapping** | Fig: labelling on one wall (exists: `docs/figures/wall-dem-methods.png`?); Table: dataset counts |
| 3. Experiment 1: 2D | 1.1 | 3.1 Method, 3.2 Results (shortcut, crop size, transfer), 3.3 Discussion (recap, wall-height cause, bridge to Exp 2) | Fig. 2 (1 col), Table 2 (1 col) |
| 4. Experiment 2: 3D | 0.8 | local 3D model; does local evidence transfer? does pretraining help? | Table 3 (one small table) |
| 5. General Discussion | 0.4 | 2D vs 3D side by side; three lessons; limits; next steps | maybe one combined Horseshoe plot |
| References | extra | | |
| Appendix | extra | A training details, B occlusion details, C crop / backbone table, D Horseshoe statistics and wall heights (incl. one sentence: the 2, 3 and 8 m crops were scored on Horseshoe after the 5 and 12 m crops), E 3D strategies and Horseshoe folds, F explored, not adopted (2D Phases 6–7) | |

### How each section hands off to the next

- **Intro → Data:** "the main challenge is that we have to make our own labels."
- **Data → Exp 1:** Data ends with the two evaluation settings (unseen crags of the training regions; Horseshoe, with judged hand labels), which Exp 1 then uses.
- **Exp 1 → Exp 2:** "if transfer depends on local evidence, a model that reasons over the points of the wall face itself should transfer at least as well." This turns the proposal's 2D-vs-3D question into a test of Experiment 1's finding.
- **Exp 2 → General Discussion:** both modalities are at or below wall geometry in-region; only the unseen region separates them, and it is too small.

### Decisions needed for consistency between Experiments 1 and 2

1. **Baselines: decided.** *Wall geometry* (logistic regression fitted on training samples, on four wall measurements: wall height, wall top, block height, rock share; leak test group B, `docs/results/v4/leak_test_v4.json`) is introduced in Experiment 2 (no longer in Section 2) and used there: .760 / .764 / .690 (Horseshoe 95% CI .54–.83), on exactly the samples the 2D and 3D models are scored on. *Terrain above* stays in Exp 1 only as a diagnostic. Revised: wall geometry is used in Section 2 and Experiment 2 only; Experiment 1 compares against terrain above alone (no wall geometry in its text, Table 1 or Figure 2).
2. **Same test names in both.** "Red River Gorge test" and "Horseshoe" (not "auto-labelled" / "hand-gathered" in one and area names in the other).
3. **Seeds.** 2D reports 5 seeds; 3D runs are single-seed. Either rerun the best 3D setting with 3–5 seeds, or say it plainly in Exp 2.
4. **Horseshoe interval.** Use one figure in both sections (2D: ±0.14 for one AUROC; V4 README: ±0.12).
5. **Experiment 3 (robustness) from the progress report** has no place in the new structure. Proposal: augmentation goes into each experiment's training details in the appendix.
6. **Horseshoe labels:** say exactly how they were gathered (on site? snapped and judged how?) in Data, since "hand-gathered" carries the paper's argument.

---

## Part C. Draft text

### Abstract (sketch only)

Can deep networks find climbable rock in public airborne LiDAR? We also ask whether the raw point cloud is worth its cost over a top-down elevation image. No labelled data exist, so we build 2,522 samples across 11 US climbing areas from climbers' route GPS. We also hold out one region with 70 hand-gathered points. A 2D CNN scores well on unseen crags in its training regions. However, it mainly learns how much terrain rises above a point. This cue stands in for wall height and fails in the new region. Smaller crops weaken the shortcut and transfer better. A 3D point network, which uses only local neighbourhoods, matches a wall-geometry baseline within the training regions. It also leads in the new region, though not decisively. Validation drawn from the training regions cannot detect these trade-offs.

### 1. Introduction

Rock climbers find new cliffs by word of mouth and by exploring on foot. Guidebooks and websites list the routes that result. They do not list the rock that no one has examined. Finding it is not simple, because not every steep wall is climbable (Fig. 1). A model that predicts where climbable rock lies would let climbers search a map rather than a hillside. The same model could also locate cliff habitat for nesting raptors.

Airborne LiDAR makes such a model possible. An aircraft fires laser pulses and times their reflections, producing a 3D point cloud of the terrain. Most of the United States has been scanned this way, and the USGS 3D Elevation Program releases the data freely [usgs3dep]. The data can be represented in two ways. The raw points preserve overhangs and face texture. Point networks such as PointNet++ [qi2017pointnetplusplus] and PointNeXt [qian2022pointnext] process them directly, and already classify buildings, vegetation and ground in airborne scans [li2021]. Alternatively, a digital elevation model (DEM) flattens the points into an image of ground height. This image is compact and suits standard image networks. DEM gradients have been used to detect archaeological ruins [albrecht] and sinkholes [rafique]. However, these are gentle landforms. Cliffs are steep, so flattening them should lose the most information. We therefore train both kinds of model and compare them.

The main obstacle is the lack of labels. No dataset marks climbable rock. Climbing databases record only where people do climb. Their positions are often several metres off the rock, and they contain no examples of unclimbable rock. Easy negatives, such as the flat ground above a cliff, would make the task look easier than it is. We therefore build labels from route GPS and draw negatives from the same walls. We evaluate in two settings: unseen crags within the training regions, and an unseen region with hand-gathered labels.

Our contributions are:
- a dataset of 2,522 labelled samples from 11 US climbing areas, built by snapping drifting route GPS to the rock;
- 70 hand-gathered points in a held-out region, with positions checked by LLM judges;
- a comparison of a 2D CNN and 3D point networks against simple geometric baselines;
- evidence that the 2D model learns a shortcut that stands in for wall height;
- evidence that local terrain transfers better to a new region, and that validation within the training regions misses this.

**Figure 1** (full width; `fig_intro_rock_examples.pdf`). **Steep rock is not always climbable.** (a–c) Walls with established routes. (d–f) Walls that climbers avoid: (d) smooth surface with few holds, (e) mossy face, (f) crumbly rock.

*(~390 words. Trim target ~330: the raptor sentence and the li2021 clause are the easiest cuts.)*

### 2. Data and Labelling

#### 2.1 Data

We use airborne LiDAR from the USGS 3D Elevation Program [usgs3dep]. From the points the provider classifies as ground, we build a bare-earth elevation grid, which removes vegetation. The 2D model reads this grid, and the 3D model reads the points directly.

**Training data.** Route positions come from two climbing databases. Mountain Project lists routes with names, grades and lengths, but its coordinates mark whole walls and are often tens of metres off. OpenStreetMap, edited through OpenClimbing [openclimbing], records where individual routes start. We take each route's position from OpenStreetMap and keep the route only if it matches a documented Mountain Project route, by direct link or by name and grade. The data cover ten US climbing areas, and Red River Gorge, Kentucky, supplies most samples.

**Holdout data.** Horseshoe Canyon Ranch, Arkansas, has no route data in OpenStreetMap. We recorded GPS waypoints there on site. This region is never used for training or model selection.

#### 2.2 Labels

**Automatic labels.** Each matched route is a climbable sample. Unclimbable rock is never recorded, so negatives must be inferred. *Band negatives* lie on the same cliff as documented routes, 10–40 m from the nearest one. We keep them only on well-documented walls, where unclimbed rock is more likely poor rock than an unmapped route. *Far-cliff negatives* are steep walls more than 300 m from any known route. These negatives remain noisy. Tested at Horseshoe, band negatives were correct only 42–68% of the time.

**Hand labels.** At Horseshoe, each waypoint was labelled on site as climbable or unclimbable. These are the only verified negatives in the dataset.

**Snapping and LLM judges.** Database and GPS coordinates both drift several metres from the rock. We detect walls as steep cells on the bare-earth grid and snap every point to the foot of the nearest wall at least 6 m tall (Appendix). Every sample, climbable or not, is centred on its wall foot, so its position does not reveal its label. For the Horseshoe points, LLM judges (Claude subagents) reviewed every snap using a map image and measurements. Two judges independently examined each of the three wall sections, and a third judge per section settled disagreements (nine judges in total). They agreed on 89% of points, moved 15 points (median 3.1 m) and dropped 13 that had no suitable wall.

#### 2.3 Splits

Nearby samples share terrain, so a random split would leak information. We therefore group crags within 150 m of each other and assign whole groups to training, validation or test (Table 1). The *Red River Gorge test* contains unseen crags in the main training region. *Horseshoe* is an unseen region with hand labels.

**Table 1.** **Only the holdout region is labelled by hand.** Each sample is one individual climbable route or one unclimbable spot on a wall. Automatic unclimbable samples combine band and far-cliff negatives. Test results use the 276 test samples from Red River Gorge.

| Type | Source | Label generation | # climbable | # unclimbable |
| --- | --- | --- | --- | --- |
| Train | OpenStreetMap + Mountain Project | automatic | 927 | 802 |
| Val | OpenStreetMap + Mountain Project | automatic | 133 | 258 |
| Test | OpenStreetMap + Mountain Project | automatic | 141 | 187 |
| Holdout (test only) | Horseshoe waypoints | hand | 50 | 20 |

*(~370 words plus Table 1, down from ~540. Moved to the appendix: the documentation thresholds for band negatives (≥3 routes within 75 m, ≥60% of the wall's Mountain Project routes mapped), the snap-direction detail, the judges' calibration on 31 control points. Counts from `data/finetune/v4/index.csv`; the 4 far-cliff samples at Horseshoe are not scored and are left out.)*

### 3. Experiment 1: 2D Exploration

We first test the cheaper of the two representations. Experiment 1 asks whether a 2D elevation image is enough to identify climbable rock. It also asks whether what the model learns generalises to an unseen region with harder, hand-gathered labels.

#### 3.1 Method

**Model.** Our 2D model treats each sample as a small image of the surrounding ground. We cut a square crop of the 0.5 m bare-earth DEM, centred on the sample. Following Rafique et al. [rafique], the network receives the east and north gradients rather than raw elevation (Fig. 2a). Gradients describe the shape of the terrain, which should determine whether rock is climbable. They also remove absolute elevation, which varies between regions for unrelated reasons. The network is an ImageNet-pretrained ResNet-18. We fine-tune it with weight averaging, AUROC-based checkpoint selection, and augmentation by rotation, shift and height stretch (Appendix A). All choices were made on validation, and Horseshoe was never used to select a model. We report the mean and standard deviation over five seeds.

**Baseline.** A high AUROC alone does not show that a model has learned about rock. Simple cues, such as the point's position on the slope, may already separate the labels. We therefore compare each model with a baseline we call *terrain above*. It is the fraction of the crop's elevation range that lies above the sample, computed on the model's own crop. It needs no training and uses only relative elevation. It works because climbs start at the foot of rock walls. A point with much higher terrain around it is therefore likely to sit below a cliff, while a point near the top of its crop is more likely on the flat ground above one. A model that does no better has learned little beyond where the point sits on the slope.

**Cropping.** To control how much surrounding terrain the model sees, we train with crops of 2, 3, 5, 8 and 12 m. All other settings are identical. 12 m is the largest crop that fits within the stored 20 m images when crops are rotated by any angle.

#### 3.2 Results

After tuning, the 12 m model has the highest validation AUROC of all crops (Table 2). On the Red River Gorge test, however, it does no better than terrain above. This suggests it has learned little beyond the point's position on the slope. Occlusion saliency maps point the same way: the model attends to terrain several metres uphill of a point rather than to the point itself (Appendix B). We test this directly with *region flattening*. We set the gradients in one region of the crop to zero, which turns it into flat ground, and re-score the model on every sample (Fig. 2b). Flattening the 2.5 m around the point, where the rock itself lies, leaves accuracy unchanged (Appendix B). In contrast, flattening the uphill half or everything beyond 2.5 m brings accuracy close to chance. Without this context, the model's scores also no longer follow terrain above. The model therefore judges a point mainly by how much terrain rises above it, not by the rock at the point.

If this shortcut depends on wide context, smaller crops should weaken it. They do, but validation does not reward the change. As the crop shrinks, terrain above loses much more accuracy than the model (Table 2). The smaller models therefore make real use of local shape. Validation accuracy, however, rises steadily with crop size. Selecting on validation thus always favours the model with the most context and the strongest shortcut. Larger backbones show the same pattern: they fit the training data better but do not improve validation (Appendix C).

Choosing the largest crop has a cost, but it appears only in the unseen region. On Horseshoe the ranking reverses. The 8 and 12 m models fall below terrain above, while crops of 3–5 m perform best (Table 2). Flattening helps explain this. At Horseshoe, removing everything beyond 2.5 m barely changes the 12 m model's accuracy (Appendix B). The context it relies on therefore carries little signal there. Context cannot shrink without limit. At 2 m, performance falls again, because a route position that is a metre or two off leaves too little terrain to judge. With only 70 points, no single difference is decisive (5 m vs. 12 m: +0.065, 95% CI [−0.03, 0.16]). Nevertheless, the pattern is consistent across crop sizes.

#### 3.3 Discussion

Local evidence transfers better than wide context. Within the training regions, the 2D model gains accuracy from the surrounding terrain, mainly through a relative-elevation shortcut. Validation rewards this shortcut, so model selection favours the largest crop. In a new region, the context no longer helps, and models limited to the few metres around the point perform best. This raises the question for Experiment 2: does a model that works directly on the 3D points of the wall face transfer even better?

The shortcut likely works in one region and not the other because Red River Gorge and Horseshoe differ. Red River Gorge makes up most of the validation set. There, routes sit on taller walls than the unclimbed rock between them (median 28 m vs. 20 m). Terrain above therefore acts as a proxy for wall height (ρ = 0.72). At Horseshoe, all walls are short (median 18 m vs. 15 m), so this cue carries little information. Horseshoe also has gentler terrain (mean slope 39° vs. 44–49°). In addition, its labels were gathered by hand, so its negatives are verified rather than assumed. With only one hand-labelled region, we cannot tell which of these differences matters most.

*(Method ~330, Results ~330, Discussion ~190 words; ~70 over the 2D budget. The context-dropout / heavier-augmentation result moved to Appendix F only. ConvNeXt V2-nano and the earlier 20 m model now appear only in the appendix.)*

**Table 2** (one column). **Smaller crops weaken the shortcut and transfer better.** AUROC, mean ± s.d. over five seeds; terrain above has no seed variation. Auto-lab.: Red River Gorge test (276 samples, automatic labels). Hand-gath.: Horseshoe (70 points, hand-gathered labels).

| Model | Val | Test: Auto-lab. | Test: Hand-gath. |
| --- | --- | --- | --- |
| ***2 m crop*** | | | |
| ResNet-18 | .667 ± .011 | .674 ± .009 | .638 ± .018 |
| Terrain above | .527 | .572 | .426 |
| ***3 m crop*** | | | |
| ResNet-18 | .700 ± .008 | .689 ± .010 | **.701 ± .041** |
| Terrain above | .627 | .641 | .603 |
| ***5 m crop*** | | | |
| ResNet-18 | .730 ± .011 | .715 ± .009 | .669 ± .052 |
| Terrain above | .663 | .676 | .679 |
| ***8 m crop*** | | | |
| ResNet-18 | .758 ± .006 | .732 ± .015 | .561 ± .018 |
| Terrain above | .692 | .730 | .661 |
| ***12 m crop*** | | | |
| ResNet-18 | **.771 ± .009** | **.742 ± .019** | .606 ± .024 |
| Terrain above | .706 | .744 | .659 |

*(LaTeX layout as in the progress-report table: booktabs; "Test" spanning Auto-lab. and Hand-gath. with a cmidrule; italic section rows per crop separated by \midrule; model rows indented with \quad; leading zeros omitted. Bold: best ResNet-18 per column. Source: `fig_2d_cropsize_numbers.csv`.)*

**Figure 2** (one column). **Region flattening removes one part of the terrain at a time.** (a) Input for a climbable point (+): 12 m height crop and its east and north gradients. Circle: 2.5 m around the point; dashed line: uphill/downhill divide. (b) Each region set to flat ground (outlined); results in Table 2.


### 4. Experiment 2: 3D Exploration (plan; Zach's section)

Framing: the proposal's question (is raw 3D worth it?), sharpened by Experiment 1 (does local evidence transfer?).

- **Setup (from the progress report):** 20 × 20 m blocks centred on the wall foot, 4,096 points; labels on a face strip 2.5 m either side, up to the wall top; first neighbourhood radius 1.5 m; four channels (height above ground, verticality, planarity, intensity rank); PointNet++ and PointNeXt-S; scratch vs. three ways of fine-tuning a terrain-pretrained backbone.
- **Finding 1, in-region:** no 3D run beats wall geometry (best 0.752 / 0.724 vs. 0.760 / 0.764), the same ceiling as 2D.
- **Finding 2, transfer:** PointNet++ from scratch scores 0.754 on Horseshoe vs. 0.690 for wall geometry and 0.669–0.701 for the best 2D crops, in line with Experiment 1. Caveats: single seed, the 8 runs span 0.60–0.75, and both Horseshoe folds fall below the baseline.
- **Finding 3, pretraining:** terrain pretraining learns cliffs (IoU 0.50 / 0.56) but not climbability (AUROC 0.55 on Horseshoe) and does not beat scratch.
- **Open question for Zach:** can we test "local" directly in 3D, e.g. a smaller block or scoring with a smaller labelled strip, to mirror Experiment 1's crop sweep? Even one contrast would tie the two experiments together.

### 5. General Discussion (plan)

- One small side-by-side: best 2D (12 m, 5 m, 3 m) and best 3D against wall geometry, in both settings.
- Three lessons: (1) compare with a free geometric baseline on the same input; (2) validate on held-out regions, not just held-out crags, since auto-labels carry regional structure; (3) local evidence transfers better than wide context.
- Practical recommendation, stated as a range and not a winner: for a new region, use a 2D crop of about 3–5 m (on Horseshoe 3 m and 5 m can't be told apart, and choosing one by its Horseshoe score would bias it). Validation alone would pick 12 m.
- Limits: one hand-labelled region of 70 points; automatic negatives right only 42–68% of the time at Horseshoe.
- Next: more hand-labelled regions, better negatives, a pretraining task closer to climbing.

---

## Appendix tables (drafts)

### B. Region flattening

**Table B1.** **The 12 m model relies on the context uphill of a point, not the point itself.** AUROC of ResNet-18 (12 m crop; mean ± s.d. over five seeds) with one region of each input flattened; ρ: Spearman correlation with terrain above (validation).

| Flattened region | Val | Red River Gorge | Horseshoe | ρ with terrain above (val) |
| --- | --- | --- | --- | --- |
| nothing | .771 ± .009 | .742 ± .019 | .606 ± .024 | .73 ± .01 |
| point's 2.5 m disc | .766 ± .004 | .742 ± .012 | .615 ± .037 | .72 ± .01 |
| downhill half | .728 ± .017 | .684 ± .017 | .582 ± .016 | .51 ± .04 |
| uphill half | .568 ± .028 | .611 ± .030 | .426 ± .050 | .14 ± .08 |
| everything beyond 2.5 m | .564 ± .031 | .641 ± .025 | .588 ± .048 | .05 ± .05 |

*(Source: `v4_improvement/phase5/flatten_summary.csv`. Same-size control discs 3.5 m uphill / downhill (val .763 / .779) go in Appendix B.)*

