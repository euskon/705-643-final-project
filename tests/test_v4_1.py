"""Unit tests for V4.1 upgrades: surgical stem warm-start, unfrozen adapted stem,
coupled hag scaling, survey-aware 3D augmentations, TTA, Platt calibration, EMA,
class-balanced val loss, and auxiliary cylinder supervision."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from crag import finetune, models
from crag.channels import CHANNELS, write_channels_json
from crag.datasets import BlockDataset, BlockSpec, make_item
from crag.finetune_data import LABEL_MODES
from crag.paths import add_import_paths
from crag.pretrain import load_cfg
from crag.train import ModelEMA, Trainer, per_sample_loss

add_import_paths()
from openpoints.transforms import build_transforms_from_cfg  # noqa: E402
from openpoints.utils import EasyConfig  # noqa: E402


def _make_mock_root(tmp_path, n=600):
    rng = np.random.default_rng(7)
    pts = np.column_stack([rng.uniform(-10, 10, n), rng.uniform(-10, 10, n), rng.uniform(0, 25, n)]).astype(np.float32)
    labs = np.full(n, 2, dtype=np.int8)
    labs[:24] = 1     # own climbable strip
    labs[24:44] = 3   # neighbour climbable strip
    feat = rng.uniform(0.1, 0.9, size=(n, len(CHANNELS))).astype(np.float16)
    d = tmp_path / "area1" / "blocks"
    d.mkdir(parents=True)
    np.save(d / "samples.points.npy", pts)
    np.save(d / "samples.labels.npy", labs)
    np.save(d / "samples.feat.npy", feat)
    write_channels_json(tmp_path, CHANNELS)
    index = pd.DataFrame({
        "sample_id": ["s1", "s2"],
        "slug": ["area1", "area1"],
        "source": ["osm", "band"],
        "tile": ["samples", "samples"],
        "start": [0, 0],
        "stop": [n, n],
        "label": [1, 0],
        "confidence": [1.0, 0.55],
        "n_climbable": [24, 0],
        "n_not_climbable": [0, 24],
    })
    return index, pts, feat


def test_coupled_hag_scaling_and_mirror():
    pos = np.array([[1.0, 2.0, 3.0], [-2.0, 0.5, 1.0]], dtype=np.float32)
    cols = {"hag": np.array([0.5, 1.0], dtype=np.float32), "vert": np.array([0.2, 0.8], dtype=np.float32)}
    tcfg = EasyConfig()
    tcfg.update({
        "train": ["PointsToTensor", "CragPointCloudScaling", "PointCloudMirrorXY"],
        "kwargs": {"scale": [1.2, 1.2], "mirror_prob": 1.0},
    })
    tf = build_transforms_from_cfg("train", tcfg)
    it = make_item(pos.copy(), np.zeros(2, np.int64), cols, ["hag", "vert"], transform=tf)
    # x mirrored and scaled by 1.2; y, z scaled by 1.2
    assert torch.allclose(it["pos"][:, 0], torch.tensor([-1.2, 2.4]), atol=1e-5)
    assert torch.allclose(it["pos"][:, 2], torch.tensor([3.6, 1.2]), atol=1e-5)
    # hag scaled by 1.2, vert unchanged
    assert torch.allclose(it["x"][:, 0], torch.tensor([0.6, 1.2]), atol=1e-5)
    assert torch.allclose(it["x"][:, 1], torch.tensor([0.2, 0.8]), atol=1e-5)


def test_survey_augmentations_corruptions_and_aux_weights(tmp_path):
    index, _, _ = _make_mock_root(tmp_path)
    spec = BlockSpec(num_points=512, feature_keys="hag,vert,planarity,intensity_rank")
    ds_tr = BlockDataset(
        index, spec, None, train=True, root=tmp_path, class_names=("nc", "c"),
        label_map=LABEL_MODES["all_cylinders"], center_codes=(0, 1),
        thin={"prob": 1.0, "min_frac": 0.3, "max_frac": 0.4, "thin_own": True, "min_own": 8},
        voxel_aug={"prob": 1.0, "range_m": [0.35, 0.45], "min_own": 8},
        patch_drop={"prob": 1.0, "n_patches": [2, 2], "radius_m": [1.5, 2.0], "min_own": 8},
        jitter_m={"sigma": 0.04, "clip": 0.12},
        feat_aug={"jitter_sigma": 0.02, "intensity_drop_prob": 1.0},
        sample_weights_per_point=True,
        aux_cylinder_weight=0.25,
    )
    np.random.seed(42)
    it = ds_tr[0]
    assert it["pos"].shape == (512, 3) and it["x"].shape == (512, 4)
    assert int(it["center"].sum()) >= 8
    # intensity_drop_prob=1.0 -> channel 3 is all 0.5
    assert torch.allclose(it["x"][:, 3], torch.full((512,), 0.5))
    # total sample weight is 1.0, split 0.75 on center + 0.25 on neighbour cylinder (when any survive)
    assert float(it["w"].sum()) == pytest.approx(1.0, rel=1e-5)
    own_w = float(it["w"][it["center"]].sum())
    aux_w = float(it["w"][~it["center"]].sum())
    if aux_w > 0:
        assert own_w == pytest.approx(0.75, rel=1e-4) and aux_w == pytest.approx(0.25, rel=1e-4)

    # Eval dataset keeps w strictly on center even under all_cylinders, and supports corruptions
    ds_ev = BlockDataset(
        index, spec, None, train=False, root=tmp_path, class_names=("nc", "c"),
        label_map=LABEL_MODES["all_cylinders"], center_codes=(0, 1),
        sample_weights_per_point=True, aux_cylinder_weight=0.25,
        corruption={"kind": "voxel", "voxel_m": 0.5},
    )
    ev0 = ds_ev[0]
    assert float(ev0["w"][~ev0["center"]].sum()) == 0.0
    assert torch.equal(ev0["pos"], ds_ev[0]["pos"])  # deterministic corruption


def test_confidence_smoothing_and_calibration():
    logits = torch.tensor([[[0.0, 0.0], [2.0, 2.0]], [[2.0, 2.0], [0.0, 0.0]]], dtype=torch.float32)  # (B=2, C=2, N=2)
    # Wait: shape (B=2, C=2, N=2)
    logits = torch.zeros(2, 2, 4)
    logits[:, 1, :] = 3.0  # strongly predicts positive
    y = torch.zeros(2, 4, dtype=torch.long)  # both ground-truth negative
    w = torch.full((2, 4), 0.25)
    conf_hi = torch.tensor([1.0, 1.0])
    conf_lo = torch.tensor([0.4, 0.4])
    l_hi = per_sample_loss(logits, y, w, -1, label_smoothing=0.02, conf=conf_hi, neg_conf_smoothing=0.3)
    l_lo = per_sample_loss(logits, y, w, -1, label_smoothing=0.02, conf=conf_lo, neg_conf_smoothing=0.3)
    # Low-confidence negatives are penalised less harshly for predicting positive than confirmed negatives
    assert float(l_lo) < float(l_hi)

    # Calibration shifts biased scores to a balanced 0.50 boundary
    rng = np.random.default_rng(0)
    val_df = pd.DataFrame({
        "sample_id": [f"v{i}" for i in range(100)],
        "slug": "rrg",
        "source": ["osm"] * 35 + ["band"] * 65,
        "label": [1] * 35 + [0] * 65,
        "logit": np.r_[rng.normal(-0.4, 0.5, 35), rng.normal(-1.6, 0.5, 65)],
    })
    val_df["score"] = 1.0 / (1.0 + np.exp(-val_df["logit"]))
    cal = finetune.calibrate_on_val(val_df)
    m = finetune.sample_metrics(val_df, threshold=0.5, cal=cal)
    assert m["sample_f1_cal"] > m["sample_f1"] + 0.10


def test_ema_and_momentum_preserving_unfreeze(tmp_path):
    class TinySeg(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Conv1d(5, 8, 1), nn.BatchNorm1d(8), nn.ReLU())
            self.decoder = nn.Sequential(nn.Conv1d(8, 8, 1), nn.ReLU())
            self.head = nn.Conv1d(8, 2, 1)

        def forward(self, d):
            x = torch.cat([d["pos"].transpose(1, 2), d["x"]], 1)
            return self.head(self.decoder(self.encoder(x)))

    class Dummy(torch.utils.data.Dataset):
        def __len__(self):
            return 16

        def __getitem__(self, i):
            g = torch.Generator().manual_seed(i)
            p = torch.rand(32, 3, generator=g)
            lab = int(i % 2)
            y = torch.full((32,), lab, dtype=torch.long)
            w = torch.full((32,), 1.0 / 32.0)
            return {"pos": p, "x": torch.full((32, 2), float(lab)), "y": y, "w": w, "conf": torch.tensor(0.8), "sample_label": torch.tensor(lab), "index": i}

    m = TinySeg()
    models.set_frozen(m, ("encoder", "decoder"))
    c = EasyConfig()
    c.update({
        "batch_size": 4, "val_batch_size": 4, "epochs": 3, "grad_accum_steps": 1, "use_amp": False,
        "ema_decay": 0.9, "loss_weighting": "per_sample", "dataloader": {"num_workers": 0},
        "optimizer": {"lr": 0.01, "weight_decay": 1e-4}, "warmup_epochs": 0, "min_lr": 1e-4,
        "checkpoint": {"monitor": "bal_loss", "min_delta": 0.0}, "early_stop_patience": 0,
        "unfreeze_schedule": {1: ["decoder"], 2: ["encoder"]}, "resume": "none", "log_every": 100,
        "ignore_index": -1, "wandb": {"log_best_artifact": False},
    })
    t = Trainer(c, m, Dummy(), Dummy(), ["nc", "c"], tmp_path / "ema_run")
    t.fit(wandb_mode="disabled")
    head_param = next(m.head.parameters())
    assert head_param in t.optimizer.state and "exp_avg" in t.optimizer.state[head_param]
    assert (tmp_path / "ema_run" / "best.pt").exists()
    hist = pd.read_json(tmp_path / "ema_run" / "metrics.jsonl", lines=True)
    assert "val_bal_loss" in hist.columns


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="OpenPoints CUDA ops need a GPU")


@gpu
@pytest.mark.parametrize("name", ["pointnext-s", "pointnet2"])
def test_surgical_stem_warm_adapt_and_unfrozen_stem(name, tmp_path):
    from crag.pretrain import build_model_from

    pre_cfg = load_cfg(f"cfgs/pretrain/{name}.yaml", ["dataset.feature_keys=hag,planarity", "pretrained_path=null"])
    pre_model, _ = build_model_from(pre_cfg)
    # Put distinctive weights into pre_model so we can verify exact slice copying
    with torch.no_grad():
        for k, p in pre_model.named_parameters():
            if any(k.startswith(pref) for pref in models.FIRST_LAYER_PATTERNS) and p.ndim >= 2:
                p.fill_(0.42)
    bb_path = tmp_path / "backbone.pt"
    torch.save({
        "encoder": pre_model.encoder.state_dict(),
        "decoder": pre_model.decoder.state_dict(),
        "cfg": {"dataset": {"coord_scale": 0.067, "feature_keys": "hag,planarity"}},
    }, bb_path)

    ft_cfg = load_cfg("cfgs/finetune/decoder_head.yaml", [
        f"init.arch=cfgs/pretrain/{name}.yaml",
        f"init.weights={bb_path}",
        "dataset.feature_keys=hag,vert,planarity,intensity_rank",
    ])
    ft_model, rep = finetune.build_model(ft_cfg)
    assert rep["warm_adapted"], f"expected warm_adapted tensors for {name}"
    # Verify encoder is frozen EXCEPT the adapted first layer!
    enc_grad = {k: p.requires_grad for k, p in ft_model.encoder.named_parameters()}
    assert any(enc_grad.values()), "adapted stem in encoder must stay trainable under decoder_head"
    assert not all(enc_grad.values()), "deeper encoder stages must remain frozen under decoder_head"

    # Verify shared slices ('hag' at idx 0, 'planarity' at idx 2) copied exact 0.42 value
    sd = ft_model.state_dict()
    for wk in rep["warm_adapted"]:
        w = sd[wk]
        if w.shape[1] == 4:  # PointNeXt stem
            assert torch.allclose(w[:, 0], torch.full_like(w[:, 0], 0.42))
            assert torch.allclose(w[:, 2], torch.full_like(w[:, 2], 0.42))
            assert w[:, 1].abs().max() < 0.1
        elif w.shape[1] == 7:  # PointNet++ SA0: [dx, dy, dz, hag, vert, planarity, intensity_rank]
            assert torch.allclose(w[:, :3], torch.full_like(w[:, :3], 0.42))
            assert torch.allclose(w[:, 3], torch.full_like(w[:, 3], 0.42))
            assert torch.allclose(w[:, 5], torch.full_like(w[:, 5], 0.42))
            assert w[:, 4].abs().max() < 0.1


def test_v4_1_and_archive_v4_standalone_configs():
    from crag.paths import CFG_DIR

    v41_files = sorted((CFG_DIR / "finetune" / "v4.1").glob("*.yaml"))
    assert len(v41_files) == 14
    for yf in v41_files:
        cfg = load_cfg(yf, ["seed=42"])
        assert cfg.dataset.name == "v4"
        assert cfg.ema_decay == pytest.approx(0.995)
        assert cfg.checkpoint.monitor == "bal_loss"
        mcfg = finetune.architecture(cfg)
        assert int(mcfg.cls_args.num_classes) == 2

    # Fresh-clone fallback when runs/pretrain/<arch> does not exist yet
    cfg_missing = load_cfg("cfgs/finetune/v4.1/pointnext-s-scratch.yaml", ["init.arch=runs/pretrain/nonexistent_dir_check"])
    with pytest.raises(FileNotFoundError):
        finetune.architecture(cfg_missing)
    cfg_fb = load_cfg("cfgs/finetune/v4.1/pointnext-s-scratch.yaml", ["init.arch=/tmp/does_not_exist_yet/pointnet2"])
    mcfg_fb = finetune.architecture(cfg_fb)
    assert mcfg_fb.encoder_args.NAME == "PointNet2Encoder"

    # Archived V4 configs override parent V4.1 defaults back to V4
    for strat in ("scratch", "decoder_head", "full_discriminative", "gradual_unfreeze"):
        c_v4 = load_cfg(CFG_DIR / "finetune" / "archive-v4" / f"{strat}.yaml")
        assert c_v4.dataset.samples_per_epoch == 4000
        assert c_v4.ema_decay == pytest.approx(0.0)
        assert c_v4.checkpoint.monitor == "loss"
        assert c_v4.init.warm_adapt is False
