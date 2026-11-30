# Research notes: Experiment 3, Robustness Considerations (augmentation for 3D point clouds)

Source material for `sec/results_exp3.tex`. Part A explains in detail what the project does
**today** to augment point clouds during training and testing, read from the code. Part B
covers how augmentation is used in the literature to make point-cloud models more robust, and
what would suit this project.

Code read: `crag/datasets.py`, `crag/models.py` (the rotation transform), `crag/finetune.py`,
`crag/finetune_data.py`, `crag/gt_eval.py`, `crag/crop.py`, `cfgs/finetune/default.yaml`,
`cfgs/pretrain/default.yaml`, the OpenPoints transforms in
`third_party/PointNeXt/openpoints/transforms/point_transformer_gpu.py`, and the saved run
configs `runs/finetune/*/config.json` (these confirm the V4 runs used exactly the settings
below).

---

## Part A. How augmentation works in the project today

### A.1 Short version (for the paper)

During fine-tuning every training block gets, each time it is drawn: (1) a new random choice of
which points fill the 4,096 slots, in random order; (2) one random overall scale factor between
0.9 and 1.1; (3) re-centring; (4) a random rotation about the vertical axis (any angle); and
(5) small random noise on each coordinate (standard deviation 3 cm, capped at 12 cm). The
four feature channels (height above ground, verticality, planarity, intensity rank) are **not**
changed by any of these. Validation, test and the hand-gathered points get **no random
augmentation**: a fixed point choice, the same re-centring, no rotation, no scaling, no noise,
and one forward pass (no test-time averaging). Two other augmentations are written but switched
off (random point dropping, and synthetic "not climbable" walls).

### A.2 Where the point cloud comes from (fixed, before any augmentation)

Built once by `scripts/s3_build_finetune_set.py` → `crag/finetune_data.py:build_blocks`:

1. Crop a 20 x 20 m square of LiDAR centred on the sample's wall foot.
2. Thin to at most one point per 0.25 m cube (`crag/crop.py:voxel_block`). Which point survives
   in each cube is random, but the random seed comes from the sample ID, so it is **the same
   every time**: this is not an augmentation.
3. Store local coordinates in metres: x and y relative to the wall foot, z above the lowest point
   in the block.
4. Store the per-point channels, computed from the whole area **before** the block is cut
   (`crag/channels.py`), so they do not depend on where the block edges fall.
5. Store label codes: the sample's own labelled strip (up to 48 points, 4 height bands x 12) and
   "ignore" for everything else.

### A.3 What happens each time a training block is loaded

`crag/datasets.py:BlockDataset.__getitem__` with `train=True`, then `make_item`. In order:

| Step | Where | What it does | Settings (fine-tuning = pretraining unless noted) |
|---|---|---|---|
| 0. Random seed | `__getitem__` | A new random generator per item, drawn from the worker's seeded stream, so runs can be repeated for a given seed | `seed: 42` |
| 1. Random window | `_window` | **Pretraining only.** Instead of the fixed 20 m grid block, cut a 20 m window at a random offset, stitched from the block and its 8 neighbours; half the time centred on a random cliff point. So a cliff is not always cut where the grid falls | `block_size_m 20`, `rock_center_prob 0.5`. Off in fine-tuning (blocks are already centred on the sample) |
| 2. Random thinning | `__getitem__` | With probability `prob`, drop a random 0 to `max_frac` share of the points; labelled points are never dropped | **Off** in both (`thin: {}`); suggested values in the config comment: `{prob: 0.5, max_frac: 0.4}` |
| 3. Resample to 4,096 | `resample_keep` | Keep every labelled point once, fill the rest with a random choice of the other points (repeats only if the block has too few), then shuffle the order. New choice each time | `num_points 4096`. The comment says 4,096 is "about the real block size, so few copies", so this mostly changes order and which few points are left out or repeated |
| 4. Scale to network units | `__getitem__` | Multiply coordinates by a fixed 0.067 so the first neighbour search radius (0.1) is 1.5 m on the ground | `coord_scale 0.067` (fixed, not random) |
| 5. `PointsToTensor` | OpenPoints | Convert arrays to tensors | - |
| 6. `PointCloudScaling` | OpenPoints | Multiply all three coordinates by **one** random factor drawn uniformly from [0.9, 1.1] | `scale [0.9, 1.1]`, `anisotropic: False`; mirroring off (default `mirror [0,0,0]`) |
| 7. `PointCloudXYZAlign` | OpenPoints | Subtract the mean point (x, y and z), then shift z so the lowest point is at 0 | `gravity_dim 2` |
| 8. `PointCloudRotationZ` | `crag/models.py` (our own) | Rotate about the vertical axis by an angle drawn uniformly from 0 to 360°. Gravity stays down | - |
| 9. `PointCloudJitter` | OpenPoints | Add Gaussian noise to every coordinate of every point, clipped | `jitter_sigma 0.002` (= 3 cm), `jitter_clip 0.008` (= 12 cm), in network units |
| 10. Build features | `make_item` | Put the stored channels in order. `intensity_rank` is the intensity's rank within the 4,096 chosen points (0 to 1) | `feature_keys: hag,vert,planarity,intensity_rank` |

Config (`cfgs/finetune/default.yaml`, the same in `cfgs/pretrain/default.yaml`):

```yaml
datatransforms:
  train: [PointsToTensor, PointCloudScaling, PointCloudXYZAlign, PointCloudRotationZ, PointCloudJitter]
  val:   [PointsToTensor, PointCloudXYZAlign]
  kwargs:
    gravity_dim: 2
    scale: [0.9, 1.1]
    anisotropic: False      # isotropic: anisotropic z-scaling would change slopes (= the labels)
    jitter_sigma: 0.002     # scaled units: 0.03 m x coord_scale
    jitter_clip: 0.008      # 0.12 m x coord_scale
```

### A.4 Each augmentation in more detail

**Rotation about the vertical axis (any angle).**
* Why: a wall facing north and a wall facing east should be judged the same way. The data
  has no reason to prefer one direction, and without rotation the model could learn which way
  the walls in one crag happen to face.
* Only about the vertical axis: aircraft LiDAR always has gravity pointing down, and "how steep"
  and "how high" are what separate a wall from a slope. Tilting the cloud would change the
  labels.
* The original OpenPoints `PointCloudRotation` breaks on Python 3.10 or later (it uses
  `collections.Iterable`), so the project has its own z-only version.
* It rotates only the coordinates. That is fine for the current channels: verticality (the
  vertical part of the normal) and planarity do not change under a vertical-axis rotation.
  It would **not** be fine for the full normal direction (its two horizontal parts would have
  to rotate too); see `docs/fable-investigation-input-channels.md`.
* Note: the rotation is centred on the block's mean point (after re-centring), not on the wall
  foot. Because the network uses only relative offsets between points, this makes no
  difference.

**Scaling (one factor, 0.9 to 1.1).**
* Why: makes the model less tied to exact sizes, e.g. a 30 m wall may look like 27 to 33 m.
* One factor for all three axes keeps every slope angle the same. Scaling only z, or each axis
  differently, would turn a 70° face into a different angle, and angle is close to what
  defines "cliff" in the labels, so that is deliberately avoided.
* Known, accepted mismatch (`crag/datasets.py` docstring): scaling changes the geometry but not
  the height-above-ground channel, so a point 30 m up may now sit 33 m up in shape while its
  channel still says 30 m.
* Side effect: neighbour searches use a fixed radius, so scaling by 0.9 to 1.1 also changes how
  many points fall in each 1.5 m ball by roughly ±20% (radius fixed, area changes with the square
  of scale). This is a mild point-density augmentation.

**Jitter (3 cm noise, capped at 12 cm).**
* Why: LiDAR positions carry measurement error; small noise stops the model from relying on exact
  point positions.
* Applied to x, y and z alike. For comparison, airborne survey LiDAR typically has vertical
  error around 10 cm (e.g. USGS 3DEP quality level 2: vertical RMSE ≤ 10 cm; check before citing),
  so 3 cm is mild.
* These values are the OpenPoints defaults (σ = 0.01, clip 0.05 in unit-sphere objects)
  rescaled to metres for this data.

**Re-centring (`PointCloudXYZAlign`, train and test).**
* Not random. It makes every block start from the same reference (mean at the origin, lowest
  point at z = 0), so the same cloud gives the same input in training and testing.

**Random point choice and order (resampling to 4,096).**
* Why order matters: the neighbour search keeps the *first* 32 points it finds in a ball, in
  stored order. Shuffling stops it from always picking the same neighbours.
* Labelled points are always kept, so every sample keeps its full label every time.
* Each epoch draws 4,000 samples with replacement (class-balanced), so a sample is seen many
  times across training, each time with a different rotation, scale, noise and point choice.

### A.5 What is not augmented

* **The feature channels.** Height above ground, verticality and planarity are fixed per point.
  Intensity rank changes only a little, through which points are chosen.
* **No mirror flip.** The 2D model in Experiment 1 uses 90° rotations *and* mirror flips. The 3D
  model uses any-angle rotation but no flip. A flip is physically fine for terrain (a mirrored
  cliff is still a plausible cliff). Note that OpenPoints' scaling transform only allows mirroring
  when `anisotropic: True` (it has an `assert`), and that would also change slopes, so a flip
  would need a small custom transform.
* **No point dropping** (`thin`) in the V4 runs.
* **No synthetic negatives.** `crag/finetune_data.py:augment_negative` can turn a climbable wall
  into a fake "not climbable" one by squashing it to 1/5 height (`squash`) or laying it back to
  about 45° (`layback`). It is off and blocked: the code refuses (unless `--allow-stale-aug`)
  because the reshaped points would keep their old channels (height above ground, verticality),
  so the inputs would contradict the shape. `docs/results/v4/finetune_set_report.json` has
  `"aug": ""`, and earlier sets (V1 and V2) did not use it either.
* **No changes between areas** (survey brightness, point density, sensor). Intensity rank
  removes overall brightness differences; nothing simulates a sparser or differently-angled
  survey.

### A.6 Testing: what happens at validation, test and Horseshoe time

* Validation and test blocks (`train=False`): the random generator is seeded by the item's index,
  so **the same 4,096 points in the same order every epoch and every evaluation**. Transforms:
  `PointsToTensor` + `PointCloudXYZAlign` only. No rotation, scale or noise: each block is seen
  once, north up, at its true size.
* Synthetic samples (`source` starting `aug_`) are removed from validation and test
  (`crag/finetune.py:build_datasets`), so only real samples are scored.
* Hand-gathered Horseshoe points (`crag/gt_eval.py:score_waypoints`): each point is centred on its
  wall foot and built exactly like a fine-tuning sample (same block, strip, 4 x 12 pick), with
  the random generator seeded by the point's index and the same `val` transforms.
* **No test-time augmentation.** One forward pass per sample; the score is the mean P(climbable)
  over the sample's labelled points. Many point-cloud papers instead average predictions over
  several rotations or scales ("voting").
* Model selection (best checkpoint, early stopping) uses validation loss on these un-augmented
  blocks.

### A.7 What this setup does and does not protect against

| Possible difference between training and new data | Covered today? |
|---|---|
| Wall faces a different direction | Yes: random vertical rotation (training). Test uses only one direction, so the model's sensitivity to direction is never measured |
| Slightly different wall size | Partly: scale 0.9-1.1 in geometry, but height above ground is not scaled |
| Small position errors in the LiDAR | Yes, mildly: 3 cm noise |
| Point order / which points are chosen | Yes: random choice and order |
| **Sparser survey / fewer points on steep rock** | **No.** Horseshoe has 0.45 m spacing against 0.31 m overall (`docs/fable-investigation-neighbourhood-scale.md`), and steep rock is sparser still. Thinning is coded but off |
| Gaps in the wall (trees in front, shadowed overhangs) | No: nothing removes a patch of points |
| Different sensor brightness | Partly: intensity is ranked within each block |
| Mirror-image layouts | No (the 2D model has this) |

**Evidence of a shift between areas** (from `runs/finetune/pointnet2-scratch/eval_best.json`): on
Horseshoe the best 3D run ranks points well (AUROC 0.754) but at the 0.5 cut-off it calls only
28% of climbable points climbable (95% of not-climbable points correct; balanced accuracy 0.615).
Scores are lower overall in the new area, which fits a change in input data (darker, sparser
survey) more than a failure to rank. This is a natural motivation for the robustness section.

---

## Part B. Augmentation for robustness: what the literature does and what suits this project

### B.1 The standard recipe (what the project already uses)

* **PointNet / PointNet++** (Qi et al., CVPR 2017 / NeurIPS 2017): random rotation about the
  up axis + Gaussian jitter (σ 0.01, clip 0.05) for ModelNet; random point dropout in PointNet++.
  The project's pipeline is this recipe adapted to metres.
* **PointNeXt** (Qian et al., NeurIPS 2022): showed that much of the gain of newer models over
  PointNet++ comes from training choices, **data augmentation included** (scaling, rotation,
  jitter, colour dropping, height appending, point resampling), and that the best augmentations
  differ between datasets. Useful point for the paper: "augmentation is not a fixed recipe; it
  must suit the data".

### B.2 Stronger or learned augmentations (mostly object classification)

* **PointAugment** (Li et al., CVPR 2020): a small network learns the augmentation together with
  the classifier.
* **PointMixup** (Chen et al., ECCV 2020), **PointCutMix** (Zhang et al., 2021/2022),
  **RSMix** (Lee et al., CVPR 2021): mix two point clouds and their labels.
* **PointWOLF** (Kim et al., ICCV 2021): several small local transformations blended smoothly,
  so parts of a shape deform differently.
* Fit here: **weak.** Mixing two walls makes an unclear label (the label belongs to a 5 m strip
  of one wall). Local deformations could change the very steepness and height that decide the
  label.

### B.3 Measuring robustness: corruption benchmarks

* **ImageNet-C** (Hendrycks and Dietterich, ICLR 2019): the method: apply a fixed set of
  corruptions at several strengths to the test set only, and report the drop in accuracy.
* **ModelNet40-C** (Sun et al., ICLR 2023) and **ModelNet-C** (Ren, Pan and Liu, ICML 2022):
  the same for point clouds: noise, dropping points globally or
  locally, adding outliers, scaling, rotation, density changes. Both found that mixing and
  local-deformation augmentations (e.g. PointWOLF, RSMix, and ModelNet-C's combination WOLFMix)
  improve robustness to corruptions, and that robustness differs a lot between architectures.
* **Robo3D** (Kong et al., ICCV 2023): corruptions for LiDAR scans (fog, snow, missing laser
  beams, **cross-sensor** = a sensor with fewer beams, incomplete echoes). The cross-sensor and
  density corruptions are the closest match to "a new survey area".
* LiDAR scene augmentation: **PolarMix** (Xiao et al., NeurIPS 2022) and **LaserMix** (Kong et
  al., CVPR 2023) mix parts of driving scans. Designed for car-mounted scanners, so fit here is
  limited.

(All citations from memory: check titles, years and venues before adding them to `main.bib`.)

### B.4 Augmentations that suit this project (ranked by cost and fit)

What makes a change safe here: it must not change the label. Climbability depends on wall height,
steepness and face shape, so **keep gravity down, keep slopes, keep size roughly true**. Changes
that match real survey differences (density, gaps, noise, direction) are the most useful.

| Idea | What it simulates | Effort | Notes |
|---|---|---|---|
| **Random thinning** (`dataset.thin: {prob: 0.5, max_frac: 0.4}`) | Sparser surveys (Horseshoe is ~1.5x sparser) | Config only | Already coded; labelled points are never dropped. Could go further: thin until spacing matches 0.45 m |
| **Coarser voxel at random** (e.g. 0.25-0.5 m) | A different sensor / flight height | Small code change | Closer to how real density differs than random dropping |
| **Patch removal** (drop all points within a 1-3 m ball, away from the labelled strip, or partly inside it) | Trees in front of the rock, shadowed overhangs | Small code change | Like ModelNet-C "drop local" |
| **Mirror flip** (x → -x) | Mirror-image walls | Small custom transform | Matches the 2D model; safe for terrain |
| **Stronger jitter** (σ 5-10 cm) | Real LiDAR error (~10 cm vertical) | Config only | Check that thin features (ledges, cracks) are not washed out |
| **Intensity noise** / per-block brightness shift | Different sensor brightness | Small | Rank already removes most of this |
| **Scale the height channel together with the geometry** | Fixes the known mismatch | Small | Then scaling truly says "a different-sized wall" |
| Synthetic negatives (squash / layback) | More "not climbable" walls | Larger: channels must be recomputed after reshaping | Addresses the main data limit (weak negatives), but risky: the model may learn the edit itself |
| Mixing (PointMixup / CutMix) | - | Medium | Poor fit (see B.2) |

**Things to avoid:** tilting the cloud (breaks gravity), scaling only z or each axis differently
(changes slopes, i.e. the labels), and any change that could leave a trace of the edit (e.g.
reshaping only around the sample, which leaves a notch: the reason `augment_negative` reshapes
the whole wall above the base).

### B.5 A possible Experiment 3 design

Fits the page budget of the Experiment 1 style, and needs little new code.

**Part 1: test the current models under corruption (no retraining).** Take the 8 V4 checkpoints
(`runs/finetune/*/best.pt`) and score validation, the Red River Gorge test and Horseshoe with
corruptions added at test time only, at 3 strengths each:
* rotation by fixed angles (0°, 90°, 180°, 270°): should change nothing if rotation
  augmentation worked;
* point dropping (25 / 50 / 75%) and coarser voxels (density, the Horseshoe shift);
* patch removal (occlusion);
* jitter (5 / 10 / 20 cm);
* scaling (0.8 / 1.2), outside the training range.

Report AUROC against strength, next to the wall-geometry baseline (which only uses wall
measurements, so it is unaffected by most of these). Use the 276-sample Red River Gorge test as
the main measure: Horseshoe's 70 points are too few to see small drops.

**Part 2: test-time augmentation.** Average each sample's score over e.g. 8 rotations x 3
scales. It is cheap and shows whether single-pass scores depend on direction. It may also
reduce the seed-to-seed spread.

**Part 3 (if time): retrain with robustness augmentations.** Scratch, both backbones, 2-3
seeds: (a) today's setup, (b) + thinning, (c) + thinning + patch removal + mirror. Compare on
clean and corrupted tests and on Horseshoe. Expectation to state honestly: augmentation can make
models more stable across areas, but it cannot fix noisy "not climbable" labels, which is the
main limit found in Experiment 2.

**Where the code would go:** corruptions as new transforms registered like
`PointCloudRotationZ` in `crag/models.py` (point dropping and patches must also drop the matching
rows of the feature channels, so they belong in `BlockDataset.__getitem__` next to `thin`,
before `resample_keep`); test-time averaging in `SampleScoreHook` / `crag/gt_eval.py`.

### B.6 Sentences that could go straight into the paper

* "All 3D models are trained with the standard point-cloud augmentations: rotation about the
  vertical axis by any angle, one random scale factor in [0.9, 1.1], and 3 cm Gaussian noise
  (clipped at 12 cm), together with a new random choice and order of points each time. Scaling
  is the same on all axes, so slope angles, which define the labels, are kept."
* "Evaluation uses no augmentation and a single forward pass."
* "None of these simulates the differences between LiDAR surveys, such as point density
  (0.45 m spacing at Horseshoe Canyon against 0.31 m overall) or gaps behind vegetation."
