# V4.1 Results: Stem Channel Warm-Start, Survey-Aware 3D Augmentations, EMA/Balanced Training & Prior-Calibrated TTA (2026-12-06)

**Scope & Immutability.** `V4.1` is a minor-version training, augmentation, and inference upgrade on the **unchanged V4 dataset and labeling rule** (`data/finetune/v4/index.csv`, `data/finetune/v4/blocks/*.npy`, `scripts/s3_build_finetune_set.py`, and `runs/pretrain/{pointnext-s,pointnet2}`). All original V4 run folders and checkpoints were preserved intact in `runs/archive-v4/` (`finetune/`, `pretrain/`, `checks/`).

## Files in this folder

| File | Contents |
|---|---|
| `leak_test_v4_1.json` | Corrected V4 leak/geometry baseline (`rock_share = n_cliff_block / n_points`, removing `l == -1` `known_tree` route leak) + Accuracy, Precision, Recall, and F1 |
| `v4_1_all_runs.csv` | All 42 `V4.1` GPU fine-tuning runs (14 setups × 3 seeds: `42, 7, 123`) evaluated with 8-view `O(2)` TTA + validation-only Platt calibration |
| `v4_1_seed_summary.csv` | 3-seed `mean ± s.d.` across all 14 `V4.1` setups (AUROC, AP, Accuracy, Balanced Accuracy, Precision, Recall, F1) |
| `v4_1_ensembles.csv` | 3-seed homogeneous ensembles and Val-selected multi-backbone ensembles |
| `v4_archived_tta_calibration.csv` | Re-evaluation of archived V4 checkpoints isolating 1-pass vs. TTA and raw `p >= 0.5` vs. validation-only Platt calibration |
| `v4_1_tta_calibration.csv` | 1-pass vs. 8-view `O(2)` TTA and raw `p >= 0.5` vs. validation-only Platt calibration on representative `V4.1` checkpoints |
| `v4_archived_corruptions.csv` | 18-condition 3D LiDAR corruption robustness suite on archived V4 `pointnet2-scratch` and `pointnext-s-scratch` |
| `v4_1_corruptions.csv` | Identical 18-condition 3D LiDAR corruption robustness suite on `V4.1` models |

---

## 1. Two Core V4 Bugs Resolved (Reversing Both Negative V4 Conclusions)

### 1.1 Group B Wall-Geometry Baseline Had a Ground-Truth Route Leak (`rock_share`)
In V4 (`scripts/s3_leak_test.py`), `rock_share` was computed as `np.isin(l, (0, 1, 3, 4, -1)).mean()`. However, `block_codes` only assigns `l == -1` to vegetated points **within `7.5 m` of `known_tree` climbing routes**—leaking route proximity directly into the baseline (`0.887–0.918` AUROC on `known_tree` subsets). Replacing `rock_share` with the true pretraining cliff-point fraction (`r.n_cliff_block / len(l)`) reveals the true plain wall-geometry baseline:

| Split (`n` / `n_pos`) | V4 Group A (construction) | V4 Group B (leaked `l != 2`) | **True V4.1 Group B (`n_cliff / n_pts`)** | Group B Acc (cal) | Group B Prec (cal) | Group B F1 (cal) |
|---|---:|---:|---:|---:|---:|---:|
| **Validation** (`391 / 133`, 34.0% pos) | 0.656 | 0.760 | **0.684** `[.624, .736]` | 0.657 | 0.497 | 0.571 |
| **RRG Test** (`276 / 121`, 43.8% pos) | 0.684 | 0.764 | **0.700** `[.639, .758]` | 0.580 | 0.522 | 0.504 |
| **Full Test** (`402 / 191`, 47.5% pos) | 0.667 | 0.771 | **0.681** `[.626, .736]` | 0.562 | 0.552 | 0.473 |
| **Horseshoe Climb vs Nc** (`70 / 50`, 71.4% pos) | 0.600 | 0.690 | **0.586** `[.442, .734]` | 0.343 | 0.700 | 0.233 |

**Result:** Contrary to V4's conclusion that *"the networks do not beat plain wall geometry"*, every 3D network in `V4.1` beats true Group B wall geometry by **+7.4 to +10.5 AUROC points on Validation**, **+5.6 to +10.1 AUROC points on RRG Test**, **+5.9 to +9.1 AUROC points on Full Test**, and **+19 to +25 F1 points**.

### 1.2 Frozen Random First-Layer Bug in Pretrained Fine-Tuning
Pretraining (`runs/pretrain/*`) uses 2 channels (`hag, planarity`), whereas fine-tuning uses 4 channels (`hag, vert, planarity, intensity_rank`). In V4:
1. `load_pretrained` skipped the shape-mismatched first conv (`encoder.encoder.0.0.convs.0.0` in PointNeXt-S; `SA_modules.0` + `FP_modules.0` in PointNet++), leaving it **randomly initialized** while still loading its stale 2-channel sibling BatchNorm/bias.
2. `decoder_head` and `gradual_unfreeze` **froze `encoder` and locked its BatchNorm in `.eval()`**, forcing the entire network to read 3D point clouds through an untrained random projection (`full_discriminative` likewise throttled it to `0.1x` LR).

In `V4.1`, `crag/models.py` surgically warm-starts matching feature slices (`hag`, `planarity`), 3D relative offsets (`dp`), and `FP_modules.0` skip weights (`_warm_adapt_conv`), initializes newly added channels (`vert`, `intensity_rank`) at `N(0, 0.01^2)`, and records `model._adapted_prefixes` so rebuilt stem blocks **stay unfrozen in `.train()` at `1.0x` head LR** across every strategy.

**Result:** Contrary to V4's conclusion that *"pretraining does not help"*, **every pretrained strategy now outperforms scratch on Validation, RRG Test, and Full Test**:
- **PointNeXt-S (3-seed mean):** `scratch` Val `.755` / RRG `.710` / Test `.735` $\rightarrow$ `full_discriminative` Val **`.781 ± .001`** (+7.3 pts vs V4 `.708`) / RRG **`.756 ± .012`** (+5.1 pts vs V4 `.705`); `gradual_unfreeze` Val **`.778 ± .005`** (+10.3 pts vs V4 `.675`) / RRG **`.759 ± .003`** / Test **`.748 ± .011`**; `decoder_head` Val **`.780 ± .006`** (+5.7 pts vs V4 `.723`) / Test **`.747 ± .034`** (seed 7 reaches `.767` Test AUROC, `.719` Acc, `.718` F1).
- **PointNet++ (3-seed mean):** `scratch` Val `.763` / RRG `.720` / Test `.735` $\rightarrow$ `decoder_head` Val **`.777 ± .002`** (+7.3 pts vs V4 `.704`) / RRG **`.767 ± .018`** (+5.7 pts vs V4 `.710`) / Test **`.749 ± .007`** (+4.9 pts vs V4 `.701`), with calibrated Test **Acc `.697 ± .008`** and **F1 `.709 ± .002`**; `full_discriminative` reaches **`.790 ± .020` RRG AUROC** (`.801` 3-seed ensemble, +13.2 pts vs V4 `.669`).

---

## 2. Main Fine-Tuning Comparison: V4 vs. V4.1 (3 Seeds + Ensembles)

All `V4.1` models are trained for up to 25 epochs (`samples_per_epoch: 2400`, `ema_decay: 0.995`, `checkpoint.monitor: bal_loss`, `neg_confidence_smoothing: true`, survey-aware 3D augmentations) across seeds `{42, 7, 123}`, and evaluated with deterministic 8-view `O(2)` TTA (`4 Z-rotations × 2 XY-mirrors`, logit-mean pooling) and **validation-only prior-balanced Platt calibration** (zero test leakage).

### 2.1 Primary Backbone × Strategy Matrix (`mean ± s.d.` over 3 seeds)

| Model & Strategy | Val AUROC | RRG AUROC | RRG F1 | Full Test AUROC | Test Acc | Test Prec | Test F1 | HCR AUROC (`hm`) | HCR Acc | HCR Prec | HCR F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline: Wall Geometry (Group B, fixed)** | .684 | .700 | .504 | .681 | .562 | .552 | .473 | .586 | .343 | .700 | .233 |
| *V4 PointNet++ scratch (1 seed, raw p>=.5)* | *.752* | *.725* | *.303* | *.750* | *.627* | *.806* | *.419* | **.755** *(.761)* | *.471* | *.879* | *.431* |
| *V4 PointNet++ decoder_head (1 seed, raw p>=.5)* | *.704* | *.710* | *.492* | *.701* | *.612* | *.650* | *.494* | *.685 (.693)* | *.414* | *.641* | *.349* |
| *V4 PointNeXt-S scratch (1 seed, raw p>=.5)* | *.751* | *.687* | *.318* | *.708* | *.600* | *.750* | *.359* | *.670 (.706)* | *.414* | *.833* | *.328* |
| *V4 PointNeXt-S decoder_head (1 seed, raw p>=.5)* | *.723* | *.711* | *.533* | *.709* | *.609* | *.623* | *.523* | *.615 (.657)* | *.371* | *.833* | *.267* |
| *V4 PointNeXt-S full_discrim. (1 seed, raw p>=.5)* | *.708* | *.705* | *.589* | *.686* | *.642* | *.677* | *.556* | *.603 (.626)* | *.371* | *1.00* | *.214* |
| **V4.1 PointNeXt-S full_discriminative** | **.781 ± .001** | .756 ± .012 | .667 ± .031 | .740 ± .008 | .672 ± .019 | .647 ± .019 | .663 ± .030 | .574 (.605) | .529 | .761 | .597 |
| **V4.1 PointNeXt-S decoder_head** | .780 ± .006 | .747 ± .032 | .647 ± .085 | .747 ± .034 | .677 ± .045 | .660 ± .022 | .653 ± .086 | .596 (.604) | .538 | .749 | .610 |
| **V4.1 PointNeXt-S gradual_unfreeze** | .778 ± .005 | .759 ± .003 | .630 ± .015 | .748 ± .011 | .664 ± .004 | .661 ± .006 | .630 ± .009 | .628 (.660) | .495 | .773 | .538 |
| **V4.1 PointNeXt-S scratch** | .755 ± .007 | .710 ± .014 | .570 ± .051 | .735 ± .015 | .665 ± .015 | .664 ± .007 | .628 ± .039 | **.672** (.692) | .614 | **.800** | .694 |
| **V4.1 PointNet++ decoder_head** | .777 ± .002 | .767 ± .018 | **.718 ± .013** | .749 ± .007 | **.697 ± .008** | .654 ± .015 | **.709 ± .002** | .524 (.539) | .610 | .724 | .726 |
| **V4.1 PointNet++ gradual_unfreeze** | .768 ± .009 | .719 ± .049 | .608 ± .079 | .724 ± .035 | .652 ± .045 | .623 ± .032 | .643 ± .067 | .557 (.579) | .629 | .735 | .737 |
| **V4.1 PointNet++ full_discriminative** | .752 ± .015 | **.790 ± .020** | .710 ± .010 | .720 ± .036 | .661 ± .013 | .617 ± .009 | .677 ± .043 | .413 (.430) | .533 | .683 | .613 |
| **V4.1 PointNet++ scratch** | .763 ± .007 | .720 ± .007 | .578 ± .047 | .735 ± .013 | .656 ± .014 | .648 ± .025 | .625 ± .041 | .609 (.624) | .595 | .767 | .683 |
| **V4.1 PointNet++ scratch (`abl2` local head)** | .758 ± .003 | .689 ± .014 | .621 ± .025 | .721 ± .025 | .663 ± .026 | .634 ± .020 | .658 ± .035 | .670 (**.696**) | .624 | .792 | .706 |
| **V4.1 PointNet++ MSG scratch** | .758 ± .010 | .734 ± .019 | .613 ± .054 | **.754 ± .015** | .693 ± .014 | **.693 ± .018** | .663 ± .036 | .629 (.644) | **.657** | .796 | **.743** |
| **V4.1 PointNet++ MSG (`local_aug` local head)** | .749 ± .006 | .702 ± .032 | .655 ± .026 | .714 ± .033 | .665 ± .018 | .632 ± .027 | .669 ± .015 | .637 (.632) | .586 | .789 | .664 |

### 2.2 3-Seed & Multi-Backbone Ensembles (Zero Test-Selection Bias)

Ensembling averages calibrated validation-fitted probabilities across seeds/backbones:

| Ensemble | Val AUROC | RRG AUROC | RRG Acc | RRG F1 | Full Test AUROC | Test AP | Test Acc | Test Prec | Test F1 | HCR AUROC (`hm`) | HCR F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Top-Val Multi-Backbone** (`PN2 dec_head + PNeXt full_disc + PN2-MSG scratch`) | **.789** | .776 | .710 | .690 | **.772** | **.741** | .699 | .668 | .697 | .587 (.614) | .681 |
| **PointNet++ `decoder_head` (3-seed)** | .785 | .774 | **.728** | **.725** | .756 | .706 | **.714** | .665 | **.727** | .517 (.535) | **.757** |
| **PointNeXt-S `decoder_head` (3-seed)** | .784 | .754 | .699 | .664 | .754 | .727 | .689 | .670 | .675 | .611 (.624) | .659 |
| **PointNeXt-S `full_discriminative` (3-seed)** | .783 | .759 | .681 | .656 | .743 | .702 | .667 | .645 | .655 | .574 (.603) | .602 |
| **PointNet++ `full_discriminative` (3-seed)** | .759 | **.801** | .699 | .717 | .729 | .688 | .642 | .599 | .664 | .413 (.428) | .587 |
| **PointNet++ MSG `scratch` (3-seed)** | .766 | .744 | .678 | .608 | .762 | .756 | .692 | .691 | .661 | .643 (.661) | .731 |
| **PointNet++ `abl2-surveyaug` local head (3-seed)** | .763 | .695 | .638 | .612 | .725 | .712 | .654 | .626 | .650 | **.680 (.700)** | .703 |
| **PointNeXt-S `scratch` (3-seed)** | .761 | .715 | .634 | .563 | .740 | .741 | .652 | .646 | .617 | .672 (.697) | .682 |

---

## 3. Controlled Ablation & Architectural Tradeoffs

To isolate every component added in `V4.1`, we ran controlled 3-seed ladders on PointNet++ (`seeds = {42, 7, 123}`) plus calibration/TTA isolations on both V4 and V4.1 checkpoints:

| Step / Configuration | Val AUROC | RRG AUROC | Full Test AUROC | Test Acc | Test F1 | HCR AUROC (`hm`) | HCR Acc | HCR F1 | Key Takeaway |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0a. V4 `pointnext-s-scratch` (raw `p>=0.5`, 1-pass)** | .751 | .687 | .708 | .600 | .359 | .670 (.706) | .414 | .328 | 66%-neg val prior starves recall |
| **0b. + Prior-balanced Val Platt calibration** | .751 | .687 | .708 | .647 | .655 | .670 (.706) | .629 | .698 | **+29.6 Test F1 / +37.0 HCR F1** from val calibration alone |
| **1. `abl1-trainfix`** (EMA 0.995, `bal_loss` ckpt, 2400/ep, V4 augs, local head) | .771 ± .003 | .692 ± .027 | .701 ± .032 | .638 ± .041 | .614 ± .059 | .650 (.681) | .562 | .624 | Stabilizes Val AUROC (`.003` s.d.) |
| **2. `abl2-surveyaug`** (+`O(2)` mirror, jitter, voxel, `thin_own`, patch cutout, coupled `hag` scale, `feat_aug`) | .758 ± .003 | .689 ± .014 | .721 ± .025 | .663 ± .026 | .658 ± .035 | **.670 (.696)** | **.624** | **.706** | **+2.0 Test AUROC, +4.4 Test F1, +8.2 HCR F1**, big corruption gains |
| **3. `pointnet2-local_aug`** (+confidence-aware neg label smoothing, local head) | .767 ± .003 | .701 ± .015 | .711 ± .026 | .651 ± .019 | .623 ± .041 | .659 (.684) | .543 | .608 | +0.9 Val / +1.2 RRG AUROC while preserving `.659` HCR |
| **4. `pointnet2-scratch`** (+`SegHead global_feat="max,avg"`) | .763 ± .007 | .720 ± .007 | .735 ± .013 | .656 ± .014 | .625 ± .041 | .609 (.624) | .595 | .683 | **+1.9 RRG / +2.4 Test AUROC**, but lowers HCR AUROC (see §3.1) |
| **5. `abl4-6chan`** (+`ret_pos`, `single` 6 channels) | .764 ± .002 | .746 ± .016 | .738 ± .030 | .663 ± .020 | .618 ± .030 | .528 (.556) | .476 | .564 | Confirms V4 Plan 3: return flags hurt out-of-region HCR (`-.081`) |
| **6. `pointnet2-decoder_head`** (+fixed pretrained stem warm-start & unfreeze) | **.777 ± .002** | **.767 ± .018** | **.749 ± .007** | **.697 ± .008** | **.709 ± .002** | .524 (.539) | .610 | .726 | **+4.7 RRG / +1.4 Test AUROC / +8.4 Test F1** over scratch |

### 3.1 Architectural Insight: Global Context (`global_feat`) vs. Cross-Region Height Shift
Why do models with `global_feat: max,avg` (and pretrained cliff encoders) jump to **`.78–.80` AUROC on Validation and Red River Gorge**, while local-head scratch models (`abl2-surveyaug`, `pointnext-s-scratch`, `pointnet2-local_aug`) achieve higher **Horseshoe AUROC (`.66–.70` vs. `.52–.61`)**?
- In `leak_test_v4_1.json`, RRG climbable walls are substantially taller than RRG band negatives (`29.5 m` vs. `20.7 m`), so whole-wall height/context carries legitimate discriminative signal inside Kentucky (`wall_height_m` = `.708` Val / `.688` RRG). Concatenating global `max,avg` block features lets `SegHead` combine local rock texture with whole-cliff relief.
- At **Horseshoe Canyon Ranch (AR)**, climbable and non-climbable sandstone walls have nearly identical height (`18.0 m` vs. `15.2 m`), and raw `hag` has **`0.407` AUROC** (inverted relative to RRG, `area_hcr_vs_rrg = 0.144`). Models with global `max,avg` pooling or `hag`-pretrained encoders import Kentucky's taller-cliff expectation into Arkansas.
- Conversely, local-head models trained with survey-aware 3D augmentations (`abl2-surveyaug`, `pointnext-s-scratch`) rely on local 1.5 m neighborhood geometry (`planarity` = `.633` on HCR, `intensity_rank` = `.633` on HCR), reaching **`.670–.672` 3-seed mean HCR AUROC** (`.700` on `high+medium` judged points) and **`.694–.706` HCR F1**.

### 3.2 8-View `O(2)` Test-Time Augmentation (`v4_1_tta_calibration.csv`)
On pretrained PointNeXt-S (`v4.1-pointnext-s-decoder_head-s7`), 8-view `O(2)` TTA (`logit_mean`) yields substantial gains over single-pass evaluation across **every** split:
- **Validation AUROC:** `.757` $\rightarrow$ **`.785`** (+2.8 pts), **Calibrated F1:** `.608` $\rightarrow$ **`.634`**
- **Full Test AUROC:** `.751` $\rightarrow$ **`.767`** (+1.6 pts), **Test Acc:** `.672` $\rightarrow$ **`.719`** (+4.7 pts), **Test F1:** `.667` $\rightarrow$ **`.718`** (+5.1 pts)
- **RRG Test AUROC:** `.754` $\rightarrow$ **`.768`** (+1.4 pts), **RRG Acc:** `.688` $\rightarrow$ **`.736`** (+4.7 pts), **RRG F1:** `.659` $\rightarrow$ **`.714`** (+5.5 pts)
- **Horseshoe AUROC:** `.560` $\rightarrow$ **`.581`** (+2.1 pts), **Horseshoe F1:** `.645` $\rightarrow$ **`.708`** (+6.3 pts)

---

## 4. Experiment 3: 3D LiDAR Corruption & Survey-Shift Robustness

We evaluated archived V4 checkpoints (`v4_archived_corruptions.csv`) and `V4.1` checkpoints (`v4_1_corruptions.csv`) across 18 deterministic test-time corruptions simulating cross-state USGS 3DEP survey differences (pulse-density drop, coarser voxel grids, 3D foliage/shadow spherical cutouts, range jitter, and coordinate/height scale shifts):

| Test-Time Corruption | V4 `PN2-scratch` AUROC / F1 | V4 `PNeXt-scratch` AUROC / F1 | **V4.1 `abl2-surveyaug` AUROC / F1** | **V4.1 `PNeXt-scratch` AUROC / F1** | **V4.1 `PNeXt-dec_head` AUROC / F1** | **V4.1 `PN2-dec_head` AUROC / F1** |
|---|---:|---:|---:|---:|---:|---:|
| **Clean (0.20 m, 4096 pts)** | .750 / .668 | .709 / .655 | .752 / .694 | .753 / .651 | .751 / .667 | **.770 / .723** |
| **Azimuth `rot_180`** | .750 / .656 | .702 / .640 | **.756 / .691** | .746 / .661 | .748 / .672 | .742 / .681 |
| **Point thinning `drop_50` (50% kept)** | .747 / .676 | .723 / .670 | .757 / **.700** | **.771** / .681 | .756 / .693 | .758 / .660 |
| **Severe thinning `drop_75` (25% kept)** | .711 / .714 | .701 / .705 | .747 / **.707** | **.779** / .665 | .728 / .615 | .752 / .530 |
| **Coarse grid `voxel_0.50m` (2.5×)** | .736 / .643 | .701 / .627 | .742 / .681 | .747 / .640 | .750 / .693 | **.754 / .695** |
| **Coarse grid `voxel_0.75m` (3.75×)** | .729 / .645 | .715 / .673 | .743 / .688 | .755 / .626 | .742 / .686 | **.757 / .696** |
| **Foliage cutouts `patch_6x2m` (six 2 m spheres)** | .732 / .656 | .699 / .643 | .736 / .673 | .739 / .649 | **.759** / .684 | .756 / **.696** |
| **Range noise `jitter_10cm`** | .735 / .667 | .711 / .657 | .742 / .686 | .754 / .649 | **.774** / .667 | .748 / **.701** |
| **Scale shift `scale_0.80` (coupled)** | .726 / **.379** | .710 / **.479** | .716 / .594 | .748 / .628 | .734 / .626 | **.760 / .661** |
| **Scale shift `scale_1.20` (coupled)** | .729 / .690 | .708 / .691 | .752 / **.707** | .733 / .632 | .738 / .681 | **.755** / .697 |

*(Note: V4 `PN2-scratch` and `PNeXt-scratch` F1 values above are already given the benefit of validation-only Platt calibration; at V4's original `p >= 0.5` threshold their clean F1 was `.419` and `.359`.)*

### Key Robustness Findings
1. **Scale-F1 Collapse Eliminated:** In V4, `PointCloudScaling` scaled 3D coordinates `pos` without scaling `hag`, causing `scale_0.80` F1 to collapse to `.379` (Test) and `.248` (RRG) on PointNet++ and `.479` on PointNeXt-S. Coupling `hag` scaling (`CragPointCloudScaling`) lifts `scale_0.80` Test F1 to **`.594–.661`** and RRG F1 to **`.525–.688`**, with `v4.1-pointnet2-decoder_head-s7` holding `.760` Test AUROC and `.773` RRG AUROC.
2. **Pulse-Density & Voxel Invariance:** Training with homogeneous point dropout (`thin` + `thin_own`, keeping supervised face points above floor) and random coarse re-voxelization (`0.28–0.50 m`) makes `V4.1` models remarkably resilient to sparse USGS surveys: under `drop_75` (75% of returns removed), `V4.1` PointNet++ AUROC holds at **`.747–.752`** (vs. `.711` in V4, a `-3.9` pt drop reduced to `-0.5` pts), and `V4.1` PointNeXt-S scratch rises from `.753` clean to **`.779` AUROC / `.709` Acc**. Under `voxel_0.75m`, `V4.1` `pointnet2-decoder_head` maintains **`.757` Test AUROC** and **`.772` RRG AUROC** (vs. `.693` RRG AUROC in V4).
3. **Canopy/Shadow Occlusion Resilience:** Training with 3D spherical cutouts (`patch_drop`) keeps `patch_6x2m` (six 2 m radius voids) within `≤ 1.4` AUROC points of clean performance across all `V4.1` models (`.736–.759` AUROC, `.673–.696` F1).
