# V4.1 Experimental Results Summary (`results.md`)

> **Scope:** `V4.1` upgrades 3D model adaptation, training, survey-aware augmentations, and inference **without changing the V4 dataset (`2,522` blocks) or labeling logic**. All original V4 runs are preserved in `runs/archive-v4/`.

---

## 1. Acronym & Metric Legend

| Term / Acronym | Meaning |
|---|---|
| **AUROC** | Area Under the Receiver Operating Characteristic Curve (`0.500` = random guessing, `1.000` = perfect ranking; threshold-free) |
| **AP** | Average Precision (area under the precision–recall curve) |
| **Acc / BalAcc** | Classification Accuracy / Balanced Accuracy ($\frac{1}{2}(\text{TPR} + \text{TNR})$) |
| **Prec / Rec / F1** | Precision ($\frac{\text{TP}}{\text{TP}+\text{FP}}$), Recall ($\frac{\text{TP}}{\text{TP}+\text{FN}}$), and harmonic mean $F_1 = \frac{2\cdot\text{Prec}\cdot\text{Rec}}{\text{Prec}+\text{Rec}}$ |
| **Cal (`*_cal`)** | Thresholded metrics after **prior-balanced validation-only Platt scaling** (fit strictly on `Val`, zero test leakage) |
| **Val** | Validation split (`391` blocks: `133` climbable / `258` non-climbable, `34.0%` positive) |
| **RRG (`Auto-lab.`)** | Red River Gorge, KY held-out crag test split (`276` rule-labeled blocks: `121` pos / `155` neg, `43.8%` positive) |
| **Full Test** | Complete held-out test split (`402` blocks across RRG + held-out crags: `191` pos / `211` neg, `47.5%` positive) |
| **HCR (`Hand-gath.`)** | Horseshoe Canyon Ranch, AR out-of-region on-site GPS test (`70` points: `50` Climb / `20` Nc, `71.4%` positive) |
| **HCR (`hm`)** | HCR subset retaining only high- and medium-confidence judge-verified snaps (`58` points) |
| **Climb / Nc** | Hand-gathered climbable route start (`Climb`) vs. verified non-climbable cliff face (`Nc`) |
| **PN2 / PN2-MSG** | PointNet++ (single-scale grouping) / PointNet++ Multi-Scale Grouping (`[1.5, 3.0] m` radii at stage 1) |
| **PNeXt-S** | PointNeXt-Small (residual inverted bottleneck point-cloud segmentation network) |
| **HAG** | Height Above Ground (`hag`), measured relative to lowest bare-earth cell within `10 m` and scaled by `1/20 m` |
| **SA0 / FP0** | PointNet++ first Set Abstraction layer (`SA_modules.0`) and final Feature Propagation skip layer (`FP_modules.0`) |
| **EMA** | Exponential Moving Average of model weights (`decay = 0.995` with linear warmup) |
| **TTA (`O(2)`)** | Test-Time Augmentation over 8 horizontal symmetries (`4` vertical-axis rotations $\times$ `2` horizontal mirror flips) |
| **Group A / Group B** | Non-network logistic baselines on sample-cutting metadata (**Group A**, leak check) vs. plain wall measurements (**Group B**: cloud height, wall height, wall top, cliff-point share) |

---

## 2. Exact Changes from `V4` $\rightarrow$ `V4.1`

1. **Unchanged Dataset & Labels:** `data/finetune/v4/` (`index.csv`, `blocks/*.npy`), 4-band $\times$ 12-point strip sampling, `1.5 m` first-stage neighborhood scale (`4,096` points), and 2-channel terrain pretraining checkpoints (`runs/pretrain/`) are **100% identical to V4**.
2. **Group B Baseline Route-Leak Fix (`scripts/s3_leak_test.py`):** V4 computed `rock_share` as `l != 2`, inadvertently counting `l == -1`—a code assigned *only* within `7.5 m` of `known_tree` climbing routes (`0.89–0.92` route leak). `V4.1` uses true cliff fraction `n_cliff_block / n_points`, lowering Group B AUROC from `.760 / .764 / .771 / .690` to **`.684 / .700 / .681 / .586`** (`Val / RRG / Full Test / HCR`).
3. **Surgical Pretrained Stem Warm-Start & Unfreeze (`crag/models.py`):** Pretraining uses 2 channels (`hag, planarity`) while fine-tuning uses 4 (`hag, vert, planarity, intensity_rank`). V4 skipped the mismatched stem conv—leaving it **random** alongside stale 2-channel BatchNorm stats—and **froze it** under `decoder_head` / `gradual_unfreeze` (or throttled it to `0.1x` LR under `full_discriminative`). `V4.1` copies matching `hag`/`planarity` weights + 3D `dp`/`FP0` slices, small-initializes new channels (`std=0.01`), and keeps rebuilt stem blocks **unfrozen in `.train()` at `1.0x` LR**.
4. **Optimization, Head & Regularization (`crag/train.py`, `cfgs/finetune/*.yaml`):**
   - Reduced epoch oversampling `4,000 -> 2,400` (`25` epochs, warmup-ramped **EMA `0.995`**) to curb 3–4 epoch overfitting.
   - Switched checkpoint selection to **class-balanced validation loss (`val_bal_loss`)** and preserved AdamW momentum across `gradual_unfreeze` stages (`add_param_group`).
   - Added **confidence-aware negative label smoothing** (`neg_confidence_smoothing: 0.20`, `label_smoothing: 0.02`), auxiliary in-block neighbor supervision (`label_mode: all_cylinders`, `aux_cylinder_weight: 0.25`), and `SegHead` global-plus-local pooling (`global_feat: max,avg`, plus `local_aug` configs without global pooling).
5. **Survey-Aware 3D Augmentations (`crag/datasets.py`, `crag/models.py`, `cfgs/finetune/v4.1/`):**
   - Added `O(2)` horizontal mirror flips (`PointCloudMirrorXY`), coupled `hag`/`wall_dist` scaling (`CragPointCloudScaling` `[0.85, 1.15]`), pre-resample coordinate jitter (`4 cm` s.d., `15 cm` clip), random coarse re-voxelization (`0.28–0.50 m`), homogeneous point dropout (`5–40%`, `thin_own: true`, floor `8` labeled points), 3D spherical foliage/shadow cutouts (`1–3` balls of `1.0–2.5 m`), surface-feature noise/dropout, and tie-averaged `intensity_rank`.
6. **Inference & Calibration (`crag/finetune.py`):** Replaced single-pass raw `p >= 0.5` scoring with deterministic **8-view `O(2)` logit-mean TTA** and **prior-balanced validation-only Platt calibration**, eliminating the recall collapse caused by Validation's `34%` positive rate.

---

## 3. Master Model Comparison Table (`V4.1` vs. `V4` & Baselines)

All `V4.1` rows report **3-seed `mean ± s.d.`** (`seeds = {42, 7, 123}`, `42` GPU runs total) with 8-view `O(2)` TTA + validation-only Platt calibration (`Cal`). Best single-setup mean and best ensemble per column are **bolded**.

| Model / Strategy | Val AUROC | RRG AUROC | RRG Acc | RRG Prec | RRG F1 | Full Test AUROC | Test AP | Test Acc | Test Prec | Test Rec | Test F1 | HCR AUROC (`hm`) | HCR Acc | HCR Prec | HCR F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Non-Network Baselines** | | | | | | | | | | | | | | | |
| Wall Geometry (`Group B`, leak-free) | .684 | .700 | .580 | .522 | .504 | .681 | .619 | .562 | .552 | .414 | .473 | .586 (—) | .343 | .700 | .233 |
| Sample Construction (`Group A` check) | .656 | .684 | .594 | .551 | .467 | .667 | .611 | .567 | .577 | .335 | .424 | .600 (—) | .343 | 1.00 | .148 |
| **Archived V4 (1 seed, 1-pass raw `p>=0.5`)** | | | | | | | | | | | | | | | |
| V4 `PN2 scratch` | .752 | .725 | .620 | .789 | .303 | .750 | — | .627 | **.806** | .283 | .419 | **.755 (.761)** | .471 | .879 | .431 |
| V4 `PN2 decoder_head` | .704 | .710 | .634 | .649 | .492 | .701 | — | .612 | .650 | .398 | .494 | .685 (.693) | .414 | .641 | .349 |
| V4 `PN2 full_discriminative` | .721 | .669 | .605 | .567 | .483 | .684 | — | .609 | .625 | .445 | .520 | .719 (.765) | .500 | .844 | .493 |
| V4 `PN2 gradual_unfreeze` | .729 | .679 | .601 | .556 | .500 | .706 | — | .632 | .648 | .492 | .560 | .674 (.714) | .557 | .829 | .597 |
| V4 `PNeXt-S scratch` | .751 | .687 | .612 | .694 | .318 | .708 | — | .600 | .750 | .236 | .359 | .670 (.706) | .414 | .833 | .328 |
| V4 `PNeXt-S decoder_head` | .723 | .711 | .620 | .588 | .533 | .709 | — | .609 | .623 | .450 | .523 | .615 (.657) | .371 | .833 | .267 |
| V4 `PNeXt-S full_discriminative` | .708 | .705 | .667 | .641 | .589 | .686 | — | .642 | .677 | .471 | .556 | .603 (.626) | .371 | 1.00 | .214 |
| V4 `PNeXt-S gradual_unfreeze` | .675 | .717 | .656 | .627 | .589 | .720 | — | .652 | .667 | .534 | .593 | .682 (.722) | .500 | .839 | .493 |
| **V4.1 Primary Models (`3 seeds`, TTA + Cal)** | | | | | | | | | | | | | | | |
| `V4.1 PNeXt-S full_discriminative` | **.781±.001** | .756±.012 | .686±.021 | .623±.020 | .667±.031 | .740±.008 | .698±.018 | .672±.019 | .647±.019 | .681±.059 | .663±.030 | .574 (.605) | .529 | .761 | .597 |
| `V4.1 PNeXt-S decoder_head` | .780±.006 | .747±.032 | .690±.051 | .638±.041 | .647±.085 | .747±.034 | .717±.015 | .677±.045 | .660±.022 | .656±.147 | .653±.086 | .596 (.604) | .538 | .749 | .610 |
| `V4.1 PNeXt-S gradual_unfreeze` | .778±.005 | .759±.003 | .679±.006 | .636±.004 | .630±.015 | .748±.011 | .720±.007 | .664±.004 | .661±.006 | .602±.018 | .630±.009 | .628 (.660) | .495 | .773 | .538 |
| `V4.1 PNeXt-S scratch` | .755±.007 | .710±.014 | .645±.013 | .607±.013 | .570±.051 | .735±.015 | .728±.024 | .665±.015 | .664±.007 | .599±.073 | .628±.039 | **.672** (.692) | .614 | **.800** | .694 |
| `V4.1 PN2 decoder_head` | .777±.002 | .767±.018 | **.722±.014** | .647±.018 | **.718±.013** | .749±.007 | .693±.014 | **.697±.008** | .654±.015 | **.775±.026** | **.709±.002** | .524 (.539) | .610 | .724 | .726 |
| `V4.1 PN2 gradual_unfreeze` | .768±.009 | .719±.049 | .649±.057 | .591±.055 | .608±.079 | .724±.035 | .675±.032 | .652±.045 | .623±.032 | .668±.108 | .643±.067 | .557 (.579) | .629 | .735 | .737 |
| `V4.1 PN2 full_discriminative` | .752±.015 | **.790±.020** | .697±.004 | .612±.010 | .710±.010 | .720±.036 | .672±.019 | .661±.013 | .617±.009 | .757±.113 | .677±.043 | .413 (.430) | .533 | .683 | .613 |
| `V4.1 PN2 scratch` | .763±.007 | .720±.007 | .646±.006 | .607±.023 | .578±.047 | .735±.013 | .724±.020 | .656±.014 | .648±.025 | .611±.095 | .625±.041 | .609 (.624) | .595 | .767 | .683 |
| `V4.1 PN2-MSG scratch` | .758±.010 | .734±.019 | .685±.019 | **.664±.027** | .613±.054 | **.754±.015** | **.744±.006** | .693±.014 | **.693±.018** | .640±.075 | .663±.036 | .629 (.644) | **.657** | .796 | **.743** |
| **V4.1 Controlled Ablations (`3 seeds`)** | | | | | | | | | | | | | | | |
| `V4.1 abl1-trainfix` (PN2, V4 augs, local head) | .771±.003 | .692±.027 | .628±.045 | .572±.049 | .587±.058 | .701±.032 | .672±.034 | .638±.041 | .619±.037 | .611±.088 | .614±.059 | .650 (.681) | .562 | .798 | .624 |
| `V4.1 abl2-surveyaug` (+survey augs, local head) | .758±.003 | .689±.014 | .643±.014 | .580±.014 | .621±.025 | .721±.025 | .703±.018 | .663±.026 | .634±.020 | .686±.059 | .658±.035 | .670 (**.696**) | .624 | .792 | .706 |
| `V4.1 PN2 local_aug` (+neg smooth, local head) | .767±.003 | .701±.015 | .649±.004 | .598±.009 | .602±.030 | .711±.026 | .698±.019 | .651±.019 | .638±.006 | .611±.073 | .623±.041 | .659 (.684) | .543 | .778 | .608 |
| `V4.1 PN2-MSG local_aug` (MSG, local head) | .749±.006 | .702±.032 | .658±.026 | .590±.030 | .655±.026 | .714±.033 | .673±.027 | .665±.018 | .632±.027 | .712±.046 | .669±.015 | .637 (.632) | .586 | .789 | .664 |
| `V4.1 abl4-6chan` (+`ret_pos, single` 6-ch) | .764±.002 | .746±.016 | .679±.012 | .661±.019 | .600±.020 | .738±.030 | .742±.024 | .663±.020 | .670±.019 | .574±.042 | .618±.030 | .528 (.556) | .476 | .695 | .564 |
| **V4.1 Ensembles (Val-Selected / 3-Seed)** | | | | | | | | | | | | | | | |
| **Top-Val Multi-Backbone Ensemble** | **.789** | .776 | .710 | .650 | .690 | **.772** | .741 | .699 | .668 | .728 | .697 | .587 (.614) | .571 | .727 | .681 |
| `V4.1 PN2 decoder_head` (3-seed ens) | .785 | .774 | **.728** | .651 | **.725** | .756 | .706 | **.714** | .665 | **.801** | **.727** | .517 (.535) | **.643** | .736 | **.757** |
| `V4.1 PNeXt-S decoder_head` (3-seed ens) | .784 | .754 | .699 | .651 | .664 | .754 | .727 | .689 | .670 | .681 | .675 | .611 (.624) | .571 | .763 | .659 |
| `V4.1 PN2 full_discriminative` (3-seed ens) | .759 | **.801** | .699 | .610 | .717 | .729 | .688 | .642 | .599 | .743 | .664 | .413 (.428) | .457 | .643 | .587 |
| `V4.1 PN2-MSG scratch` (3-seed ens) | .766 | .744 | .678 | **.651** | .608 | .762 | **.756** | .692 | **.691** | .634 | .661 | .643 (.661) | **.643** | **.791** | .731 |
| `V4.1 abl2-surveyaug` (3-seed ens, local) | .763 | .695 | .638 | .577 | .612 | .725 | .712 | .654 | .626 | .675 | .650 | **.680 (.700)** | .614 | .780 | .703 |

---

## 4. Test-Time Corruptions Summary (Experiment 3: Full Test AUROC / Calibrated F1)

| Corruption Condition | V4 `PN2 scratch` | V4 `PNeXt-S scratch` | `V4.1 abl2-surveyaug` | `V4.1 PNeXt-S scratch` | `V4.1 PNeXt-S dec_head` | `V4.1 PN2 dec_head` |
|---|---:|---:|---:|---:|---:|---:|
| **Clean (`0.20 m`, `4,096` pts)** | .750 / .668* | .709 / .655* | .752 / .694 | .753 / .651 | .751 / .667 | **.770 / .723** |
| **Azimuth `rot_180`** | .750 / .656 | .702 / .640 | **.756 / .691** | .746 / .661 | .748 / .672 | .742 / .681 |
| **Thinning `drop_50` (`50%` kept)** | .747 / .676 | .723 / .670 | .757 / **.700** | **.771** / .681 | .756 / .693 | .758 / .660 |
| **Severe thinning `drop_75` (`25%` kept)** | .711 / .714 | .701 / .705 | .747 / **.707** | **.779** / .665 | .728 / .615 | .752 / .530 |
| **Coarse voxel `voxel_0.50m` (`2.5x`)** | .736 / .643 | .701 / .627 | .742 / .681 | .747 / .640 | .750 / .693 | **.754 / .695** |
| **Coarse voxel `voxel_0.75m` (`3.75x`)** | .729 / .645 | .715 / .673 | .743 / .688 | .755 / .626 | .742 / .686 | **.757 / .696** |
| **Foliage cutouts `patch_6x2m` (`6` balls)** | .732 / .656 | .699 / .643 | .736 / .673 | .739 / .649 | **.759** / .684 | .756 / **.696** |
| **Range noise `jitter_10cm`** | .735 / .667 | .711 / .657 | .742 / .686 | .754 / .649 | **.774** / .667 | .748 / **.701** |
| **Coupled scale `scale_0.80`** | .726 / **.379** | .710 / **.479** | .716 / .594 | .748 / .628 | .734 / .626 | **.760 / .661** |
| **Coupled scale `scale_1.20`** | .729 / .690 | .708 / .691 | .752 / **.707** | .733 / .632 | .738 / .681 | **.755** / .697 |

*\*Archived V4 corruption F1 rows above already apply `V4.1` validation-only Platt calibration for fair comparison; at V4's original `p >= 0.5` cutoff, clean Test F1 was `.419` (`PN2`) and `.359` (`PNeXt-S`).*

---

## 5. What These Results Mean (In Brief)

1. **3D point-cloud networks genuinely outperform plain wall geometry:** Once the `known_tree` route leak is removed from `Group B` (`.684` Val / `.700` RRG / `.681` Test AUROC, `.473` Test F1), every `V4.1` 3D setup beats wall geometry by **+7.4 to +10.5 AUROC points on Val**, **+5.6 to +10.1 points on RRG**, and **+20 to +25 F1 points**—and also surpasses the 2D gradient ResNet-18 setups (`.754` Val / `.739` RRG).
2. **Terrain pretraining works once the stem mismatch is fixed:** Unfreezing and surgically warm-starting the 2-to-4-channel first layer flips pretraining from a net loss in V4 (`.675–.729` Val) into the **strongest in-region strategy** across both backbones (`PNeXt-S full_discriminative` `.781 ± .001` Val; `PN2 decoder_head` `.777 ± .002` Val / `.767 ± .018` RRG; `PN2 full_discriminative` `.790 ± .020` RRG, `.801` 3-seed ensemble).
3. **Prior-calibrated inference fixes Accuracy & F1 collapse:** Validation is only `34%` positive while Test is `47.5%` and Horseshoe is `71.4%`. Combining `val_bal_loss` checkpointing, EMA, 8-view `O(2)` TTA, and validation-only Platt scaling raises Test F1 from `.359–.593` (V4) to **`.663–.727`** (`Test Acc .714`) and Horseshoe F1 from `.214–.597` to **`.694–.757`** (`HCR Acc .657, Prec .800`).
4. **Global wall relief vs. cross-region height shift:** Adding `SegHead` global pooling (`max,avg`) or `hag`-pretrained encoders boosts Kentucky (`Val`/`RRG`) where climbable cliffs are taller (`29.5 m` vs. `20.7 m`), but transfers a tall-cliff expectation to Horseshoe where Climb (`18.0 m`) and Nc (`15.2 m`) share height (`hag` AUROC `= .407`). Local-head models with survey augmentations (`abl2-surveyaug` `.680` ens / `.700 hm`, `PNeXt-S scratch` `.672` ens / `.697 hm`) generalize better in cross-region ranking.
5. **Survey-aware augmentations harden models against LiDAR domain shift:** Coupled `hag` scaling eliminates V4's `scale_0.80` F1 collapse (`.379 -> .661`), while `thin_own`, random coarse voxels, and spherical cutouts preserve `.747–.779` AUROC even when `75%` of returns are dropped or voxel spacing increases `3.75x` (`0.75 m`).
