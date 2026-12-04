# Phase 3: backbones

Part of [the v4_improvement plan](../PLAN.md). Status: **done** (3a backbone × learning rate at 12 m, 3b the same grid at 5 m).

## Key findings

- **ResNet-18 stays best on validation at both crop sizes.** At 12 m it ties or beats every other backbone (0.774). At 5 m it leads by 0.01–0.04 (0.732), so the reference stays as it is.
- **ConvNeXt V2 nano is best on Red River Gorge at 12 m** (0.764–0.776, above the 0.744 bar in all 6 runs at 2e-4 and 5e-4). Validation doesn't pick it, so it joins the Phase 5 shortlist. The advantage is gone at 5 m.
- **ConvNeXt does clearly worse at 5 m** (validation 0.68–0.69 vs 0.71–0.73 for the ResNets). Why wasn't tested.
- **Bigger or newer backbones fit training samples better but don't generalise better.** At 12 m the gap between training and validation AUROC grows from 0.01 (ResNet-18) to 0.06 (ResNet-50) and 0.08–0.09 (nano).
- **Learning rate matters little for ResNets** (within about 0.01 on validation). ConvNeXt becomes unstable at 1e-3, especially at 5 m.

## Problem

Phases 0–2 used only ResNet-18. Does a deeper ResNet, or a modern design (ConvNeXt V2), learn more from the same data? Each backbone may want its own learning rate, so each gets a small rate grid. The grid is run at 12 m (the reference crop, 3a) and at 5 m (3b), the one crop where models clearly beat their shortcut bar.

## Method

All runs use the frozen Phase 0 reference settings (`phase0/reference.yaml`): full fine-tune with the backbone at 0.1× the head rate, input 224, 3 seeds. Only the backbone, the head learning rate and (3b) the crop change. No training from scratch: it stayed below its bar in Phase 0.

- **Backbones** (all ImageNet-pretrained; Appendix B):

  | Backbone | Parameters |
  | --- | --- |
  | ResNet-18 (reference) | 11.2 M |
  | ResNet-34 | 21.3 M |
  | ResNet-50 | 23.5 M |
  | ConvNeXt V2 atto | 3.4 M |
  | ConvNeXt V2 nano | 15.0 M |

- **Head learning rates:** 2e-4, 5e-4 and 1e-3.
- **Runs:** 39 new at 12 m and 42 new at 5 m. Earlier ResNet-18 runs with identical settings are reused: 2e-4 and 5e-4 at 12 m from Phase 0, and 5e-4 at 5 m from Phase 2.
- **ConvNeXt only:** drop-path 0.1 (Appendix B).
- **Choice:** by validation AUROC only.

## Results

AUROC, mean ± std over 3 seeds, at each backbone's best rate on validation. Horseshoe is not used. The full grid is in Appendix A.

| Backbone | 12 m: rate | 12 m: Val | 12 m: Red River Gorge | 5 m: rate | 5 m: Val | 5 m: Red River Gorge |
| --- | --- | --- | --- | --- | --- | --- |
| **ResNet-18** (reference) | 5e-4 | **0.774 ± 0.004** | 0.741 ± 0.024 | 1e-3 | **0.732 ± 0.003** | 0.716 ± 0.004 |
| ResNet-34 | 1e-3 | 0.772 ± 0.007 | 0.748 ± 0.002 | 5e-4 | 0.719 ± 0.006 | 0.707 ± 0.006 |
| ResNet-50 | 5e-4 | 0.768 ± 0.015 | 0.748 ± 0.012 | 2e-4 | 0.713 ± 0.011 | 0.704 ± 0.015 |
| ConvNeXt V2 atto | 5e-4 | 0.757 ± 0.018 | 0.745 ± 0.013 | 5e-4 | 0.687 ± 0.006 | 0.722 ± 0.009 |
| ConvNeXt V2 nano | 5e-4 | 0.762 ± 0.007 | **0.764 ± 0.010** | 2e-4 | 0.689 ± 0.009 | 0.703 ± 0.012 |
| *Bar: terrain above* | | *0.706* | *0.744* | | *0.663* | *0.676* |

- **12 m:**
  - Every backbone lands within about 0.02 of ResNet-18 on validation, and none is above it. ResNet-18 at 1e-3 (0.775) ties 5e-4, so the reference rate stays at 5e-4.
  - On Red River Gorge the ResNets sit at the bar (0.741–0.748), as in earlier phases. Nano is above it in all 6 runs at 2e-4 and 5e-4 (0.754–0.787), while being 0.012 lower on validation. Under the validation-only rule that can't pick it; Phase 5 checks it on Horseshoe.
- **5 m:**
  - The ResNet ranking is by size, smallest best: ResNet-18 0.732, ResNet-34 0.719, ResNet-50 0.713. ConvNeXt is about 0.04 lower.
  - Every stable setting beats the 5 m bar on Red River Gorge (0.70–0.72 vs 0.676), as ResNet-18 did in Phase 2. No backbone adds to that.
  - Atto, and nano at 5e-4, track "terrain above" more closely than ResNet-18 (rank correlation 0.72–0.75 vs 0.66–0.68 on validation); nano at 2e-4 doesn't (0.65). So the ConvNeXt drop isn't simply more shortcut use; the cause wasn't tested.
  - ResNet-18's best rate moves to 1e-3, but it ties 5e-4 (0.728 ± 0.013), so the rate matters little.
  - Nano at 1e-3 has the same validation mean as at 2e-4 (0.690) but jumps 0.023 per epoch and is erratic across seeds (Red River Gorge 0.66–0.73), so 2e-4 is listed.
- **Grid edges:** at 12 m, ResNet-34 peaks at the top rate (1e-3), but at 5 m it doesn't. A higher rate isn't worth testing.

**Answer:** on this data a bigger or newer backbone doesn't help. ResNet-18 at 12 m stays the reference (Phase 4 was skipped). The 12 m nano model joins the Phase 5 shortlist, next to the 5 m ResNet-18.

---

## Appendix

### A. Full grid (`backbone_summary.csv`; mean ± std over 3 seeds)

**12 m (3a):**

| Backbone | Rate | Val | Val, hard | Red River Gorge | Train AUROC | Spearman with terrain above (val / Red River Gorge) | Selected epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | 2e-4 | 0.770 ± 0.009 | 0.769 | 0.738 ± 0.022 | 0.788 | 0.72 / 0.76 | 17 |
| | 5e-4 | 0.774 ± 0.004 | 0.775 | 0.741 ± 0.024 | 0.786 | 0.73 / 0.77 | 14 |
| | 1e-3 | 0.775 ± 0.007 | 0.772 | 0.744 ± 0.028 | 0.787 | 0.74 / 0.79 | 16 |
| ResNet-34 | 2e-4 | 0.750 ± 0.007 | 0.753 | 0.741 ± 0.036 | 0.770 | 0.69 / 0.75 | 14 |
| | 5e-4 | 0.766 ± 0.001 | 0.766 | 0.755 ± 0.015 | 0.797 | 0.71 / 0.78 | 16 |
| | 1e-3 | 0.772 ± 0.007 | 0.767 | 0.748 ± 0.002 | 0.785 | 0.74 / 0.81 | 18 |
| ResNet-50 | 2e-4 | 0.759 ± 0.003 | 0.756 | 0.746 ± 0.004 | 0.783 | 0.71 / 0.75 | 25 |
| | 5e-4 | 0.768 ± 0.015 | 0.765 | 0.748 ± 0.012 | 0.831 | 0.69 / 0.71 | 28 |
| | 1e-3 | 0.763 ± 0.009 | 0.759 | 0.738 ± 0.011 | 0.822 | 0.71 / 0.77 | 20 |
| ConvNeXt V2 atto | 2e-4 | 0.749 ± 0.005 | 0.752 | 0.758 ± 0.025 | 0.802 | 0.66 / 0.73 | 17 |
| | 5e-4 | 0.757 ± 0.018 | 0.757 | 0.745 ± 0.013 | 0.821 | 0.72 / 0.76 | 16 |
| | 1e-3 | 0.722 ± 0.037 | 0.708 | 0.720 ± 0.047 | 0.791 | 0.73 / 0.77 | 23 |
| ConvNeXt V2 nano | 2e-4 | 0.751 ± 0.004 | 0.744 | 0.776 ± 0.016 | 0.841 | 0.69 / 0.74 | 12 |
| | 5e-4 | 0.762 ± 0.007 | 0.755 | 0.764 ± 0.010 | 0.838 | 0.74 / 0.77 | 10 |
| | 1e-3 | 0.758 ± 0.006 | 0.753 | 0.738 ± 0.018 | 0.844 | 0.76 / 0.76 | 19 |

**5 m (3b):**

| Backbone | Rate | Val | Val, hard | Red River Gorge | Train AUROC | Spearman with terrain above (val / Red River Gorge) | Selected epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | 2e-4 | 0.722 ± 0.009 | 0.727 | 0.723 ± 0.013 | 0.759 | 0.68 / 0.72 | 21 |
|  | 5e-4 | 0.728 ± 0.013 | 0.735 | 0.720 ± 0.003 | 0.752 | 0.66 / 0.72 | 25 |
|  | 1e-3 | 0.732 ± 0.003 | 0.736 | 0.716 ± 0.004 | 0.751 | 0.68 / 0.73 | 26 |
| ResNet-34 | 2e-4 | 0.713 ± 0.009 | 0.721 | 0.712 ± 0.008 | 0.753 | 0.65 / 0.70 | 26 |
|  | 5e-4 | 0.719 ± 0.006 | 0.724 | 0.707 ± 0.006 | 0.751 | 0.65 / 0.71 | 28 |
|  | 1e-3 | 0.712 ± 0.014 | 0.713 | 0.715 ± 0.015 | 0.751 | 0.70 / 0.75 | 28 |
| ResNet-50 | 2e-4 | 0.713 ± 0.011 | 0.712 | 0.704 ± 0.015 | 0.750 | 0.69 / 0.74 | 23 |
|  | 5e-4 | 0.706 ± 0.009 | 0.710 | 0.720 ± 0.015 | 0.760 | 0.65 / 0.69 | 26 |
|  | 1e-3 | 0.705 ± 0.006 | 0.706 | 0.712 ± 0.013 | 0.745 | 0.68 / 0.72 | 23 |
| ConvNeXt V2 atto | 2e-4 | 0.679 ± 0.009 | 0.671 | 0.711 ± 0.009 | 0.751 | 0.74 / 0.78 | 11 |
|  | 5e-4 | 0.687 ± 0.006 | 0.672 | 0.722 ± 0.009 | 0.765 | 0.75 / 0.77 | 17 |
|  | 1e-3 | 0.665 ± 0.026 | 0.642 | 0.647 ± 0.071 | 0.678 | 0.71 / 0.71 | 3 |
| ConvNeXt V2 nano | 2e-4 | 0.689 ± 0.009 | 0.690 | 0.703 ± 0.012 | 0.759 | 0.65 / 0.69 | 21 |
|  | 5e-4 | 0.687 ± 0.018 | 0.677 | 0.715 ± 0.014 | 0.757 | 0.72 / 0.76 | 14 |
|  | 1e-3 | 0.690 ± 0.022 | 0.673 | 0.680 ± 0.040 | 0.677 | 0.71 / 0.74 | 15 |

- **Train AUROC** scores training samples the same way as validation: plain centred crop, averaged weights.
- **Stability:** validation AUROC moves 0.003–0.007 per epoch for every setting except ConvNeXt at 1e-3 on the 5 m crop. There, nano jumps 0.023 per epoch and atto peaks by epoch 3 (one seed falls to 0.57 on Red River Gorge).
- **Training vs validation at 5 m:** the gap is 0.02–0.04 for ResNet-18, 0.03–0.06 for the deeper ResNets and 0.07–0.08 for stable ConvNeXt settings.
- **Shortcut tracking:** nano's score tracks "terrain above" about as closely as ResNet-18's (0.74 vs 0.73 on validation at 5e-4). Its Red River Gorge gain is not explained by relying less on the shortcut. At 5 m, ConvNeXt at 5e-4 tracks it more than ResNet-18 (0.72–0.75 vs 0.66 on validation).

Per seed at each best rate (`backbone_runs.csv`), validation / Red River Gorge:

| Backbone | Rate | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| ResNet-18 | 5e-4 | 0.775 / 0.718 | 0.770 / 0.739 | 0.778 / 0.767 |
| ResNet-34 | 1e-3 | 0.766 / 0.746 | 0.780 / 0.746 | 0.769 / 0.750 |
| ResNet-50 | 5e-4 | 0.760 / 0.737 | 0.786 / 0.744 | 0.758 / 0.761 |
| ConvNeXt V2 atto | 5e-4 | 0.763 / 0.758 | 0.772 / 0.744 | 0.737 / 0.732 |
| ConvNeXt V2 nano | 2e-4 | 0.747 / 0.783 | 0.756 / 0.758 | 0.749 / 0.787 |
| ConvNeXt V2 nano | 5e-4 | 0.768 / 0.764 | 0.755 / 0.754 | 0.764 / 0.774 |

| 5 m: backbone | Rate | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| ResNet-18 | 1e-3 | 0.730 / 0.717 | 0.732 / 0.712 | 0.735 / 0.720 |
| ResNet-34 | 5e-4 | 0.712 / 0.713 | 0.723 / 0.708 | 0.720 / 0.701 |
| ResNet-50 | 2e-4 | 0.706 / 0.687 | 0.726 / 0.710 | 0.708 / 0.714 |
| ConvNeXt V2 atto | 5e-4 | 0.683 / 0.713 | 0.686 / 0.722 | 0.693 / 0.731 |
| ConvNeXt V2 nano | 2e-4 | 0.683 / 0.696 | 0.699 / 0.697 | 0.685 / 0.717 |

### B. The backbones: what and why

**ResNet-34 and ResNet-50** (He et al. 2016), from torchvision with ImageNet weights:

- **ResNet-34:** the same building block as ResNet-18, with twice the layers. It tests whether more depth helps.
- **ResNet-50:** "bottleneck" blocks (1×1 → 3×3 → 1×1 convolutions). It is wider inside and has more channels at the end (2048 vs 512).
- **First layer:** as for ResNet-18, it's rebuilt for our 2 slope channels from the pretrained RGB filters.

**ConvNeXt V2** (Woo et al. 2023), from `timm`:

- **What it is:** a modern convolutional network. It borrows design choices from vision transformers:
  - a 4×4 "patchify" first layer, with no max-pool;
  - large 7×7 depthwise convolutions;
  - layer norm instead of batch norm;
  - GELU activations.

  V2 adds a "global response normalisation" layer and is pretrained by masked-image reconstruction (FCMAE), then fine-tuned on ImageNet labels.
- **Why:** on images it typically beats ResNets at similar size. It also tests whether the gain transfers to slope images.
- **Weights:**
  - atto: `convnextv2_atto.fcmae_ft_in1k` (ImageNet-1k);
  - nano: `convnextv2_nano.fcmae_ft_in22k_in1k` (ImageNet-22k, then 1k).
- **2-channel input:** timm adapts the first layer itself: it keeps the first two of the three RGB filter sets and scales them by 3/2.

**Drop-path 0.1** (stochastic depth, Huang et al. 2016), ConvNeXt only:

- **What:** during training each residual block is skipped at random for each sample, with a probability rising to 0.1 in the last block.
- **Why:** it's the standard regulariser ConvNeXt was trained and fine-tuned with; leaving it out changes how the pretrained blocks behave. ResNets were trained without it, so they keep 0.

**Learning-rate grid:** the head rates 2e-4, 5e-4 and 1e-3 bracket the Phase 0 reference (5e-4); the backbone always runs at 0.1×. Different designs often prefer different rates, so a single rate would be unfair to some of them.

**Cost** (RTX 3060 Laptop GPU, seconds per epoch): ResNet-18 7, atto 12, ResNet-50 16, nano 22.

### C. Files and how to reproduce (GPU venv)

- **Configs:** `cfgs/model2d/v4_improvement/phase3/3a-<backbone>-lr<rate>.yaml` (12 m) and `3b-*.yaml` (the same plus `crop_m: 5`), layered on `phase0/reference.yaml`.
- **Runs:** `runs/model2d/v4_improvement/phase3/` (logs: `sweep_3a.log`, `sweep_3b.log`).

```bash
R=cfgs/model2d/v4_improvement
for t in 3a-resnet18-lr1e-3 3a-resnet34-lr{2e-4,5e-4,1e-3} 3a-cnv2atto-lr{2e-4,5e-4,1e-3} \
         3a-cnv2nano-lr{2e-4,5e-4,1e-3} 3a-resnet50-lr{2e-4,5e-4,1e-3}; do
  python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2 \
    --cfg $R/phase0/reference.yaml --cfg $R/phase3/$t.yaml
done
for t in 3b-resnet18-lr{2e-4,1e-3} 3b-resnet34-lr{2e-4,5e-4,1e-3} 3b-cnv2atto-lr{2e-4,5e-4,1e-3}          3b-cnv2nano-lr{2e-4,5e-4,1e-3} 3b-resnet50-lr{2e-4,5e-4,1e-3}; do
  python scripts/model2d_sweep.py --data v4 --inputs gradient --strategies full_discriminative --seeds 0,1,2     --cfg $R/phase0/reference.yaml --cfg $R/phase3/$t.yaml
done
python scripts/model2d/v4_improvement/phase3/backbone_summary.py   # tables A (also scores training samples)
```

The ConvNeXt V2 weights download from Hugging Face on first use (atto about 14 MB, nano about 60 MB).
