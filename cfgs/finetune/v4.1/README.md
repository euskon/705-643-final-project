# Reproducing V4.1 Results from Configs (`cfgs/finetune/v4.1/`)

Every YAML in `cfgs/finetune/v4.1/` inherits recursively from `cfgs/finetune/default.yaml` (`EasyConfig.load(..., recursive=True)`) and defines one of the **14 setups** reported in `Final_Project___Progress_Report/results.md` and `docs/results/v4.1/`. Archived V4 configs are preserved in `cfgs/finetune/archive-v4/`.

## 1. Prerequisites (Fresh Clone)

1. Build LiDAR pretrain/finetune blocks (see `docs/pipeline.md`):
   - Fine-tuning dataset on disk: `data/finetune/v4/` (`s3_build_finetune_set.py`)
2. *(Required only for pretrained strategies: `decoder_head`, `full_discriminative`, `gradual_unfreeze`)* Run 4-class terrain pretraining:
   ```bash
   python scripts/s2_pretrain.py cfgs/pretrain/pointnext-s.yaml --run-name pointnext-s --wandb disabled
   python scripts/s2_pretrain.py cfgs/pretrain/pointnet2.yaml   --run-name pointnet2   --wandb disabled
   ```
   *(All `scratch` and ablation setups work immediately without `runs/pretrain/` via `cfgs/pretrain/*.yaml`.)*

## 2. Run the Full 42-Run V4.1 Suite + Ensembles + Corruptions + Paper Figures

```bash
# Train & evaluate all 14 setups x 3 seeds (42 runs) with 8-view O(2) TTA + Val Platt calibration:
python scripts/v4_1_full.py --postprocess --wandb disabled
```

Or run individual tracks:
```bash
python scripts/v4_1_full.py --track main --wandb disabled
python scripts/v4_1_full.py --track ablations --wandb disabled
python scripts/v4_1_summarize.py
python scripts/v4_1_robustness_and_tta.py --tag v4_1
python scripts/plot_v4_1_paper_figures.py
```

## 3. Run Any Individual Model Config & Seed

```bash
# Example: PointNeXt-S full_discriminative (seed 42)
python scripts/s4_finetune.py --strategy v4.1/pointnext-s-full_discriminative \
    --run-name v4.1-pointnext-s-full_discriminative-s42 seed=42 --wandb disabled
python scripts/s4_eval_finetune.py --run runs/finetune/v4.1-pointnext-s-full_discriminative-s42 \
    --tta-views 8 --wandb disabled

# Example: PointNet++ MSG scratch (seed 7)
python scripts/s4_finetune.py --strategy v4.1/pointnet2-msg-scratch \
    --run-name v4.1-pointnet2-msg-scratch-s7 seed=7 --wandb disabled
python scripts/s4_eval_finetune.py --run runs/finetune/v4.1-pointnet2-msg-scratch-s7 \
    --tta-views 8 --wandb disabled
```

## 4. Config Map (`14 Setups`)

| Config File | Backbone | Init | Notes |
|---|---|---|---|
| `pointnext-s-full_discriminative.yaml` | PointNeXt-S | Pretrained | Discriminative LR (`0.15x / 0.5x / 1.0x`), stem unfrozen |
| `pointnext-s-decoder_head.yaml` | PointNeXt-S | Pretrained | Encoder frozen, rebuilt stem + decoder + head train |
| `pointnext-s-gradual_unfreeze.yaml` | PointNeXt-S | Pretrained | Unfreeze decoder ep 3, encoder ep 6; stem always unfrozen |
| `pointnext-s-scratch.yaml` | PointNeXt-S | Random | Scratch baseline with V4.1 trainer & survey augs |
| `pointnet2-decoder_head.yaml` | PointNet++ | Pretrained | Encoder frozen, warm-adapted `SA0`/`FP0` + decoder + head |
| `pointnet2-full_discriminative.yaml` | PointNet++ | Pretrained | Discriminative LR (`0.15x / 0.5x / 1.0x`), `SA0`/`FP0` unfrozen |
| `pointnet2-gradual_unfreeze.yaml` | PointNet++ | Pretrained | Unfreeze decoder ep 3, encoder ep 6 |
| `pointnet2-scratch.yaml` | PointNet++ | Random | Scratch baseline with V4.1 trainer & survey augs |
| `pointnet2-msg-scratch.yaml` | PointNet++ MSG | Random | Multi-scale grouping (`[1.5, 3.0] m` stage-1 radii) |
| `abl1-trainfix.yaml` | PointNet++ | Random | Phase-0 trainer fixes only (V4 augs, local head) |
| `abl2-surveyaug.yaml` | PointNet++ | Random | `+` Survey-aware 3D augmentations (local head, no neg smooth) |
| `pointnet2-local_aug.yaml` | PointNet++ | Random | Local head (`global_feat: null`) + survey augs + neg smoothing |
| `pointnet2-msg-local_aug.yaml` | PointNet++ MSG | Random | MSG local head (`global_feat: null`) + survey augs + neg smoothing |
| `abl4-6chan.yaml` | PointNet++ | Random | 6-channel confirmation (`+ ret_pos, single`) |
