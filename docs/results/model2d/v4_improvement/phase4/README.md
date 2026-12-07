# Phase 4: Horseshoe diagnostics (no training)

Part of [the v4_improvement plan](../PLAN.md). Status: **done.** This is the diagnostic step of the original Phase 4 only: nothing is trained, and no labels or data are changed. The planned fixes (scale changes, sparser-LiDAR simulation, label smoothing) were not run.

## Key findings

- **Horseshoe's LiDAR is not unusual.** Point density (5.6 returns per m²) and the share of filled-in heights (56%) are both within the range of the training areas. Horseshoe's bare-earth heights are actually *more* often real measurements than at Red River Gorge (81% filled in), which supplies 84% of the training samples. So "blurrier data" doesn't explain the gap.
- **Horseshoe's terrain is gentler around the point.** Mean slope in the crop is 39°, against 44–49° in every training area, and 37% of cells are steep, against 47–59%. Both are outside the range of all training areas. The walls themselves are just as steep (90th-percentile slope 79°, the same as elsewhere); there is simply more gentle ground around them.
- **At Horseshoe, the not-climbable points look like climbable ones on the cues the model relies on.** On "terrain above the point" they score 0.85, about the same as climbable points in training (0.85) and far from training negatives (0.73). As a result, the cues that separate the classes elsewhere work less well there: terrain above 0.75 → 0.66 AUROC, relief 0.70 → 0.58. Mean slope even reverses, to 0.32. Only the steepness of the steepest part (90th-percentile slope) keeps its meaning (0.71 → 0.69).
- **So the gap is about the terrain and the labels, not the survey.** Which one can't be separated here: Horseshoe's hand-judged negatives sit at the foot of walls, and Horseshoe is also the only area with hand-judged labels.

## Problem

Phase 5 showed that the 12 m models fall below the "terrain above" bar on Horseshoe, and that the broad context they learned elsewhere carries little signal there. Is Horseshoe's LiDAR survey different (sparser, more filled-in), or its terrain, or its labels?

## Method

These are descriptive statistics of the stored inputs (`data/raster/v4`). No model scores are used. Per sample, on the 12 m crop the reference model sees:

- **Survey:**
  - LiDAR returns per m²;
  - ground returns per m² (whole 20 m block);
  - share of cells with no return;
  - share of cells whose bare-earth height was filled in rather than measured;
  - the same on steep cells, and within 2.5 m of the point.
- **Terrain:**
  - share of steep cells (slope > 45°);
  - mean and 90th-percentile slope;
  - relief (highest minus lowest cell);
  - "terrain above the point".

Horseshoe (74 samples) is compared with every non-Horseshoe sample and with each area of at least 30 samples (Appendix A). Each measure is also checked for how well it alone separates climbable from not climbable: AUROC in the other areas vs on Horseshoe's 70 hand points (Appendix B). This uses Horseshoe labels the same way the no-training bars already do, with no model involved.

## Results

![Horseshoe vs training areas](fig_lidar_by_area.png)

| Measure (median) | Horseshoe | All other samples | Range of area medians | Horseshoe outside that range? |
| --- | --- | --- | --- | --- |
| LiDAR returns per m² | 5.6 | 8.2 | 5.0–49 | no |
| Share of filled-in heights | 0.56 | 0.79 | 0.11–0.81 | no |
| Share of cells with no return | 0.24 | 0.16 | 0.00–0.23 | just (highest) |
| Mean slope (°) | 39 | 48 | 44–49 | **yes (lowest)** |
| Share of steep cells | 0.37 | 0.48 | 0.47–0.59 | **yes (lowest)** |
| 90th-percentile slope (°) | 79 | 79 | 66–80 | no |
| Relief (m) | 20 | 27 | 15–29 | no |
| Terrain above the point | 0.86 | 0.81 | 0.65–0.82 | **yes (highest)** |

- **Survey:** training areas already vary widely (returns per m² from 5 to 49; filled-in share from 11% to 81%), and Horseshoe falls inside that spread. Since the training set is mostly Red River Gorge, it's also worth comparing with that area directly: Horseshoe has fewer returns overall (5.6 vs 7.8 per m²) but more ground returns (2.3 vs 1.0 per m²), so fewer heights are interpolated.
- **Terrain:** a Horseshoe crop contains a wall about as steep as anywhere, but less of the crop is wall. Its points also sit lower in the crop.
- **Labels:** at Horseshoe, the two classes differ much less on the cues that work elsewhere (Appendix B). Not-climbable points there sit at the foot of walls with plenty of terrain above them, like climbable points. In training, the negatives sit noticeably lower on that scale.

**What it means for the next step:**

- A LiDAR fix (sparser-LiDAR simulation, survey-specific changes) isn't supported by this.
- Context dropout targets the cue that weakens at Horseshoe (broad terrain context), so it fits the diagnosis. But it may not be enough: if Horseshoe's negatives differ from its routes only in details a 0.5 m bare-earth height grid can't show (rock quality, holds), no 2D height model will separate them well.
- Which measure still works: the steepness of the steepest part of the crop (AUROC 0.69 on Horseshoe).

---

## Appendix

### A. Medians by area (`lidar_by_area.csv`; quartiles also in the CSV)

| Area (n) | Returns per m² | Ground returns per m² | No-return share | Filled-in share | Filled-in, steep cells | Filled-in, within 2.5 m | Steep share | Mean slope (°) | 90th-pct slope (°) | Relief (m) | Terrain above |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Horseshoe (74)** | 5.6 | 2.3 | 0.24 | 0.56 | 0.75 | 0.56 | 0.37 | 39.3 | 79.0 | 20.1 | 0.86 |
| Red River Gorge (2055) | 7.8 | 1.0 | 0.17 | 0.81 | 0.87 | 0.83 | 0.47 | 48.1 | 80.1 | 28.9 | 0.82 |
| Leavenworth (154) | 38.0 | 14.1 | 0.00 | 0.15 | 0.24 | 0.16 | 0.53 | 47.3 | 68.4 | 17.1 | 0.67 |
| The Gunks (58) | 10.3 | 4.1 | 0.06 | 0.36 | 0.43 | 0.38 | 0.52 | 48.6 | 78.9 | 25.4 | 0.81 |
| Red Rocks (39) | 15.4 | 9.0 | 0.03 | 0.11 | 0.10 | 0.11 | 0.56 | 48.8 | 75.7 | 22.5 | 0.77 |
| Tahquitz (39) | 5.8 | 1.7 | 0.18 | 0.70 | 0.72 | 0.68 | 0.58 | 48.1 | 65.6 | 17.0 | 0.65 |
| Saint George (38) | 5.0 | 2.2 | 0.19 | 0.52 | 0.68 | 0.52 | 0.48 | 43.8 | 67.5 | 15.0 | 0.67 |
| 3 small areas: Zion, Rumney, Joshua Tree (35) | 5.3 | 1.4 | 0.23 | 0.69 | 0.73 | 0.71 | 0.59 | 48.5 | 70.7 | 19.0 | 0.69 |
| Lake Tahoe (30) | 49.1 | 8.9 | 0.00 | 0.27 | 0.34 | 0.20 | 0.53 | 47.8 | 70.2 | 19.9 | 0.75 |

Horseshoe vs all other samples (`lidar_hcr_vs_rest.csv`): the Kolmogorov–Smirnov distance (0 = same distribution, 1 = no overlap) is largest for ground returns (0.75) and filled-in share (0.74). Both are in the "better measured" direction. For terrain, the largest distances are mean slope (0.58) and steep share (0.41).

### B. How well each measure alone separates the classes (`lidar_label_separation.csv`, `lidar_by_label.csv`)

AUROC of each measure as a score for "climbable" (0.5 = no separation; below 0.5 = lower values for climbable points):

| Measure | Other areas (2448) | Red River Gorge (2055) | Horseshoe hand points (70) |
| --- | --- | --- | --- |
| Terrain above the point | 0.75 | 0.74 | 0.66 |
| 90th-percentile slope | 0.71 | 0.70 | 0.69 |
| Relief | 0.70 | 0.68 | 0.58 |
| Ground returns per m² | 0.59 | 0.64 | 0.63 |
| Mean slope | 0.48 | 0.47 | 0.32 |
| Share of steep cells | 0.40 | 0.39 | 0.43 |
| Share of cells with no return | 0.47 | 0.48 | 0.65 |
| Filled-in share | 0.45 | 0.41 | 0.34 |

Medians by class:

| | Horseshoe, not climbable (24) | Horseshoe, climbable (50) | Others, not climbable (1247) | Others, climbable (1201) |
| --- | --- | --- | --- | --- |
| Terrain above | 0.85 | 0.87 | 0.73 | 0.85 |
| Relief (m) | 19.1 | 21.0 | 23.9 | 30.4 |
| Mean slope (°) | 41.3 | 36.2 | 48.2 | 47.7 |
| 90th-pct slope (°) | 76.4 | 79.5 | 76.0 | 81.0 |

- **Horseshoe's not-climbable points resemble training climbable points** on terrain above, and lie between the training classes on relief.
- **At Horseshoe, climbable points have gentler crops on average** (36° vs 41° mean slope): more flat ground at the foot of the route, and a steep wall above.
- **Caveat:** with 70 points, every Horseshoe AUROC here has a 95% range of about ±0.14, so only the large shifts (terrain above, relief, mean slope) should be read as real.

### C. Files and how to reproduce

```bash
python scripts/model2d/v4_improvement/phase4/lidar_diagnostics.py   # tables (CPU, about 1 min)
python scripts/model2d/v4_improvement/phase4/lidar_figure.py        # figure
```

- **Inputs:** `data/raster/v4/images.npy` (dem, count, dem_valid per 0.5 m cell) and `index.csv` (ground return counts).
- **Steep:** a cell's slope > 45°, from the same finite differences as the model's input.
- **Outputs:** in this folder: `lidar_samples.csv` (one row per sample) and the summary CSVs.
