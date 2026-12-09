# V4.1 Ensembles & $O(2)$ Test-Time Augmentation (TTA) Explainer

> **Purpose:** Plain-English and technical reference explaining the **V4.1 Ensembles** table in `Final_Project___Progress_Report/results.md` and the **8-view $O(2)$ TTA** inference strategy, designed for synthesizing the final report and presentation slides.

---

## 1. Quick Context: What the Project Does

The project trains 3D point-cloud neural networks to inspect USGS LiDAR scans of cliffs and predict whether a patch of rock is a **climbable rock-climbing crag** (positive) or a **non-climbable cliff face** (negative).

In `V4.1`, the team evaluated three distinct 3D architectures (**backbones**):
- **`PN2`** — PointNet++ (single-scale grouping)
- **`PNeXt-S`** — PointNeXt-Small
- **`PN2-MSG`** — PointNet++ with Multi-Scale Grouping

To ensure results are not due to random training luck, **every model setup** (architecture + training recipe) was trained **3 separate times** with different random seeds (`42`, `7`, and `123`).
- In the *Primary Models* and *Controlled Ablations* sections of `results.md`, each row shows the **average single-model performance** (`mean ± s.d.` across the 3 seeds).

---

## 2. V4.1 Ensembles Explained

### What Is an Ensemble?
Instead of relying on a single trained model to judge a cliff, an **ensemble** asks **multiple trained models** to score the exact same cliff and **averages their predictions** ("wisdom of the crowd"). Different random seeds and different architectures make slightly different errors, so averaging them cancels out variance and improves ranking and accuracy.

### Important Clarification: How the Table Rows Relate
The 6 rows in the **V4.1 Ensembles** section of `Final_Project___Progress_Report/results.md` are **6 separate ensembles**—the 5 rows below the top row were **not** combined to produce the top row:

1. **Rows 2–6 (`3-seed ens`):** **Same-setup, 3-model ensembles.**
   - Each row averages the predictions of the **3 seeds** trained with the *exact same* architecture and training recipe (e.g., `V4.1 PN2 decoder_head (3-seed ens)` averages the 3 seeds of `V4.1 PN2 decoder_head`).
   - These 5 rows are selected highlights from all 14 three-seed ensembles saved in `docs/results/v4.1/v4_1_ensembles.csv`.

2. **Row 1 (`Top-Val Multi-Backbone Ensemble`):** **Cross-architecture, 9-model ensemble.**
   - Built automatically in `scripts/v4_1_summarize.py` by picking the **single best training setup for each of the 3 backbones using strictly Validation AUROC** (`val_auroc_mean`)—never peeking at any test split (zero test leakage).
   - The 3 validation-selected winners were:
     1. `V4.1 PN2 decoder_head` (Val AUROC `.777`) — 3 seeds
     2. `V4.1 PNeXt-S full_discriminative` (Val AUROC `.781`) — 3 seeds *(note: its standalone 3-seed ensemble is not one of the 5 rows printed below in `results.md`)*
     3. `V4.1 PN2-MSG scratch` (Val AUROC `.758`) — 3 seeds
   - All **9 trained models** (3 backbones × 3 seeds) are pooled into one unweighted committee.

### How Predictions Are Combined (Step-by-Step)
Implemented in `_ensemble_predictions()` (`scripts/v4_1_summarize.py`):

1. **Individual 8-view TTA scoring:** Each model produces its own 8-view $O(2)$ TTA predictions on `Val` and `Test`.
2. **Validation-only Platt calibration per model:** Before combining, each model's raw probabilities are Platt-calibrated strictly on the `Val` split so all models sit on the same well-calibrated probability scale (correcting for `Val`'s 34% positive rate).
3. **Average in log-odds space:** Each model's calibrated probability $p$ is converted to log-odds ($\ell = \ln\frac{p}{1-p}$), and the **simple unweighted mean** $\bar{\ell}$ is taken across all models in the ensemble (3 models for a 3-seed ensemble; 9 models for the Multi-Backbone ensemble).
4. **Convert back & evaluate:** $\bar{\ell}$ is passed through the sigmoid function $\sigma(\bar{\ell}) = \frac{1}{1 + e^{-\bar{\ell}}}$ to yield the final ensemble probability, which is then evaluated across all splits.

### Reading the Columns & Key Results

| Split / Metric | Plain-English Meaning |
|---|---|
| **Val** | Validation split (`391` blocks, `34.0%` pos) — used strictly for model selection and calibration. |
| **RRG** | Red River Gorge, KY (`276` blocks, `43.8%` pos) — held-out in-region climbing area (rule-labeled). |
| **Full Test** | Complete held-out test set (`402` blocks, `47.5%` pos) across RRG + other held-out crags. |
| **HCR (`hm`)** | Horseshoe Canyon Ranch, AR (`70` on-site GPS points, `71.4%` pos; `hm` = `58` high/med-confidence snaps) — **out-of-region** generalization test. |
| **AUROC** | Threshold-free ranking quality (`0.500` = random, `1.000` = perfect). |
| **Acc / Prec / Rec / F1** | Thresholded yes/no classification metrics after validation-only Platt calibration. |

**Headline Takeaways from the Ensembles Section:**
- **Ensembling consistently beats single models:** Every 3-seed ensemble improves over its single-model mean (e.g., `PN2 decoder_head` improves from `.749` → `.756` Full Test AUROC and `.709` → `.727` Test F1).
- **Best overall ranking (`Top-Val Multi-Backbone Ensemble`):** Mixing all 3 architectures achieves the highest **Val AUROC (`.789`)** and highest **Full Test AUROC (`.772`)** in the entire project.
- **Best in-region ranking & thresholded classification:**
  - `PN2 full_discriminative (3-seed ens)` reaches the highest **RRG AUROC (`.801`)**.
  - `PN2 decoder_head (3-seed ens)` reaches the highest **Full Test Accuracy (`.714`)** and **Test F1 (`.727`)**.
- **Cross-region trade-off (HCR / Arkansas):** Because the Top-Val Multi-Backbone Ensemble was selected on Kentucky validation cliffs (where climbable walls are much taller than non-climbable ones), it carries a tall-cliff prior to Arkansas where climbable and non-climbable walls have similar heights (`18.0 m` vs. `15.2 m`). Local-head models trained with survey augmentations (`abl2-surveyaug 3-seed ens`) rank best out-of-region (**`.680` / `.700 hm` HCR AUROC**).

---

## 3. 8-View $O(2)$ Test-Time Augmentation (TTA) Explained

### What Is TTA?
At inference time (with model weights frozen), instead of scoring each cliff block once, **Test-Time Augmentation (TTA)** creates **8 physically valid geometric views** of the exact same cliff block, runs the model on all 8 views, and averages the results.

### What Does "$O(2)$" Mean?
**$O(2)$** is the **2D orthogonal group**—the set of all **rotations and mirror reflections in the horizontal ($X, Y$) plane**:
- **Compass orientation is a symmetry:** A cliff facing North, East, South, or West is equally climbable $\rightarrow$ rotating around the vertical $Z$-axis preserves the label.
- **Left/right reflection is a symmetry:** Mirroring $x \mapsto -x$ produces an equally valid rock face.
- **Gravity is *not* a symmetry:** We never rotate in full 3D ($O(3)$) or flip upside down, because overhangs, ledges, ground level, and height-above-ground (`hag`) depend on $+Z$ pointing up.

### Exact Construction of the 8 Views
Implemented in `run_tta_predictions()` (`crag/finetune.py`) and `get_view()` / `make_item()` (`crag/datasets.py`):

1. **8 evenly spaced azimuth rotations + alternating mirror flips:**
   For view index $v \in \{0, 1, \dots, 7\}$:
   - **Rotation around $Z$:** $\theta_v = \frac{2\pi v}{8} \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ, 180^\circ, 225^\circ, 270^\circ, 315^\circ\}$:
     $$
     \begin{bmatrix} x' \\ y' \\ z' \end{bmatrix} =
     \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix}
     \begin{bmatrix} x \\ y \\ z \end{bmatrix}
     $$
   - **Horizontal mirror flip:** Even views ($v = 0, 2, 4, 6$) are **unmirrored**; odd views ($v = 1, 3, 5, 7$) are **mirrored** ($x \mapsto -x$) prior to rotation. View `0` is always the clean original orientation.

2. **Deterministic 4,096-point resampling per view:**
   - Each view draws its `4,096`-point subset (`resample_keep`) using a fixed deterministic RNG seed (`i` for view `0`, `i * 1009 + v * 37 + 17` for views `1..7`).
   - This makes TTA **100% reproducible** while simultaneously smoothing out both **orientation sensitivity** and **point-subsampling jitter**.

3. **Invariant surface features:**
   - All 4 per-point input channels (`hag`, `vert`, `planarity`, `intensity_rank`) are invariant to horizontal rotations and flips, so they remain physically valid across all 8 views.

### How the 8 Views Are Pooled (`logit_mean`)
1. Within each view $v$, `_pool_sample_logits()` computes the per-point log-odds (`logit[climb] - logit[non_climb]`) and averages them over the labeled center strip (`center` points) to get one scalar log-odds $\ell_v$.
2. Across all 8 views, `run_tta_predictions()` averages the log-odds and converts back to a probability:
   $$
   \bar{\ell} = \frac{1}{8}\sum_{v=0}^{7}\ell_v, \qquad p_{\text{TTA}} = \sigma(\bar{\ell}) = \frac{1}{1 + e^{-\bar{\ell}}}
   $$
   - Averaging in **logit (log-odds) space** avoids sigmoid saturation squashing confident views before averaging, and feeds cleanly into validation-only Platt calibration.

### Why $O(2)$ TTA Matters
3D point-cloud architectures (PointNet++, PointNeXt) are **not naturally rotation- or reflection-invariant** because their local spatial filters operate on raw $(dx, dy, dz)$ offsets. Pairing $O(2)$ training augmentations with **8-view $O(2)$ TTA**:
- Makes inference orientation- and mirror-consistent (confirmed by flat `rot_180` scores in Experiment 3).
- Smooths out random variance from `4,096`-point subsampling.
- Acts as a "free mini-ensemble" from a single model without extra training.

---

## 4. Presentation & Report Talking Points

- **One-liner for Ensembles:** *"Averaging 3 random seeds of the same model consistently boosts accuracy and F1, while combining the top validation-selected setup from each of our 3 distinct 3D backbones (9 models total, zero test leakage) achieves our highest overall ranking score (`.789` Val / `.772` Full Test AUROC)."*
- **One-liner for $O(2)$ TTA:** *"Because climbability doesn't depend on which compass direction a cliff faces—but does depend on gravity—we evaluate every cliff across 8 deterministic horizontal rotations and mirror flips ($O(2)$ symmetries) with fresh 4,096-point resamples, averaging their log-odds before validation-only Platt calibration."*
- **Key Source Files:**
  - Results table: `Final_Project___Progress_Report/results.md`
  - Ensemble aggregation & CSV: `scripts/v4_1_summarize.py`, `docs/results/v4.1/v4_1_ensembles.csv`
  - TTA & logit pooling: `crag/finetune.py` (`run_tta_predictions`, `_pool_sample_logits`), `crag/datasets.py` (`get_view`, `make_item`)
