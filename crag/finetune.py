"""Fine-tuning: config -> model (pretrained backbone + fresh 2-class head), datasets, TTA & calibration."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import WeightedRandomSampler

from crag import models
from crag.datasets import BlockDataset, feature_dim
from crag.finetune_data import FT_CLASSES, LABEL_MODES, blocks_root, dataset_dir
from crag.paths import PROJECT_DIR, add_import_paths
from crag.pretrain import block_spec, load_cfg
from crag.train import cfg_get, model_forward

add_import_paths()
from openpoints.utils import EasyConfig  # noqa: E402

log = logging.getLogger(__name__)
HARD_NEGATIVE_SOURCES = ("band", "handgathered_nc")
PRED_META_COLS = (
    "sample_id", "slug", "source", "label", "confidence", "split", "score", "logit",
    "lon", "lat", "x", "y", "pair_id", "has_opposite_neighbour", "judge_result", "judge_confidence",
)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_DIR / p


def architecture(cfg) -> EasyConfig:
    """Model section from ``init.arch``: a pretraining run dir (its config.json) or a YAML."""
    src = _abs(cfg_get(cfg, "init.arch", "cfgs/pretrain/pointnext-s.yaml"))
    if src.is_dir() and (src / "config.json").is_file():
        mcfg = EasyConfig()
        mcfg.update(json.loads((src / "config.json").read_text())["model"])
    elif src.is_file():
        mcfg = load_cfg(src).model
    elif (PROJECT_DIR / "cfgs" / "pretrain" / f"{src.name}.yaml").is_file():
        fallback = PROJECT_DIR / "cfgs" / "pretrain" / f"{src.name}.yaml"
        log.info("init.arch %s not found on disk; using model config %s", src, fallback)
        mcfg = load_cfg(fallback).model
    else:
        mcfg = load_cfg(src).model
    mcfg.cls_args.num_classes = int(cfg_get(cfg, "num_classes", 2))
    # Allow fine-tuning config overrides on cls_args (e.g. global_feat="max,avg", dropout)
    extra_cls = cfg_get(cfg, "cls_args_override", None)
    if extra_cls:
        cleaned_cls = {k: (None if v in ("null", "None", "") else v) for k, v in dict(extra_cls).items()}
        mcfg.cls_args.update(cleaned_cls)
    extra_enc = cfg_get(cfg, "encoder_args_override", None)
    if extra_enc:
        cleaned_enc = {k: (None if v in ("null", "None", "") else v) for k, v in dict(extra_enc).items()}
        mcfg.encoder_args.update(cleaned_enc)
    return mcfg


def check_scale(cfg, ckpt_path: Path) -> None:
    """Stop when a backbone was trained at another ``coord_scale`` than this run uses (1% tolerance)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False) if Path(ckpt_path).suffix in (".pt", ".pth") else {}
    theirs = cfg_get(ck.get("cfg", {}) or {}, "dataset.coord_scale") if isinstance(ck, dict) else None
    ours = float(cfg_get(cfg, "dataset.coord_scale", 0.067))
    if theirs is None:
        log.warning("%s records no coord_scale (not one of our runs) - scale check skipped", ckpt_path)
        return
    if abs(float(theirs) - ours) > 0.01 * ours:
        raise ValueError(f"backbone {ckpt_path} was trained at coord_scale={theirs} but this run uses {ours}: retrain the backbone or set dataset.coord_scale")


def build_model(cfg):
    cfg.model = architecture(cfg)
    keys = str(cfg_get(cfg, "dataset.feature_keys", "hag,vert,planarity,ret_pos,single"))
    n = feature_dim(keys)
    if int(cfg.model.encoder_args.in_channels) != n:
        log.info("first layer rebuilt/adapted: backbone had %s channels, fine-tuning uses %d (%s)", cfg.model.encoder_args.in_channels, n, keys)
    cfg.model.encoder_args.in_channels = n
    model = models.build_model(cfg.model)
    report = None
    weights = cfg_get(cfg, "init.weights")
    if weights not in (None, "", "null", "None"):
        p = _abs(weights)
        if p.is_dir():
            p = p / "backbone.pt"
        if not p.is_file():
            arch_name = p.parent.name
            raise FileNotFoundError(
                f"pretrained backbone checkpoint not found at {p}. "
                f"Run pretraining first: python scripts/s2_pretrain.py cfgs/pretrain/{arch_name}.yaml --run-name {arch_name}"
            )
        check_scale(cfg, p)
        warm = bool(cfg_get(cfg, "init.warm_adapt", True))
        report = models.load_pretrained(
            model, p, tuple(cfg_get(cfg, "init.parts", ["encoder", "decoder"])),
            target_feature_keys=keys, warm_adapt=warm,
        )
        models.check_first_layer_only(report)
    models.set_frozen(model, tuple(cfg_get(cfg, "freeze", []) or []))
    return model, report


def load_index(cfg) -> pd.DataFrame:
    name = str(cfg_get(cfg, "dataset.name", "v4"))
    index = pd.read_csv(dataset_dir(name) / "index.csv")
    srcs = cfg_get(cfg, "dataset.exclude_sources", []) or []
    if srcs:
        index = index[~index["source"].isin(srcs)]
    index = index[index["confidence"] >= float(cfg_get(cfg, "dataset.min_confidence", 0.0))]
    return index.reset_index(drop=True)


def build_datasets(cfg, index: pd.DataFrame | None = None, corruption: dict | None = None) -> dict:
    index = load_index(cfg) if index is None else index
    spec = block_spec(cfg)
    mode = str(cfg_get(cfg, "dataset.label_mode", "center_only"))
    root = blocks_root(str(cfg_get(cfg, "dataset.name", "v4")))
    per_sample = str(cfg_get(cfg, "loss_weighting", "per_point")) == "per_sample"
    thin = dict(cfg_get(cfg, "dataset.thin", {}) or {}) or None
    voxel_aug = dict(cfg_get(cfg, "dataset.voxel_aug", {}) or {}) or None
    patch_drop = dict(cfg_get(cfg, "dataset.patch_drop", {}) or {}) or None
    jitter_m = dict(cfg_get(cfg, "dataset.jitter_m", {}) or {}) or None
    feat_aug = dict(cfg_get(cfg, "dataset.feat_aug", {}) or {}) or None
    aux_w = float(cfg_get(cfg, "dataset.aux_cylinder_weight", 0.3))
    out = {"index": index}
    for split in ("train", "val", "test"):
        sub = index[index["split"] == split]
        if split != "train":
            sub = sub[~sub["source"].str.startswith("aug_")]
            sub = sub.sample(frac=1.0, random_state=0)
        if len(sub) and sub["label"].nunique() < 2:
            log.warning("%s split has only label %s samples - metrics will be degenerate", split, sub["label"].iloc[0])
        out[split] = BlockDataset(
            sub, spec, cfg_get(cfg, "datatransforms"), train=split == "train", root=root, class_names=FT_CLASSES,
            label_map=LABEL_MODES[mode], center_codes=(0, 1), thin=thin, sample_weights_per_point=per_sample,
            voxel_aug=voxel_aug, patch_drop=patch_drop, jitter_m=jitter_m, feat_aug=feat_aug,
            aux_cylinder_weight=aux_w, corruption=corruption if split != "train" else None,
        )
        log.info("%s: %d samples (%d pos / %d neg) from %d areas", split, len(sub), int((sub["label"] == 1).sum()), int((sub["label"] == 0).sum()), sub["slug"].nunique())
    return out


def balanced_sampler(ds: BlockDataset, num_samples: int, seed: int) -> WeightedRandomSampler:
    """Equal total weight per class, and within a class proportional to confidence."""
    lab = ds.index["label"].to_numpy()
    conf = ds.index["confidence"].to_numpy(dtype=float)
    w = np.zeros(len(lab))
    for c in (0, 1):
        m = lab == c
        if m.any():
            w[m] = conf[m] / conf[m].sum()
    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=num_samples, replacement=True, generator=g)


def _pool_sample_logits(logits: torch.Tensor, center: torch.Tensor, pool_mode: str = "prob_mean") -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(prob, log_odds)`` of shape ``(B,)`` pooled over ``center`` points."""
    ld = (logits[:, 1] - logits[:, 0]).float()
    p_pt = torch.softmax(logits.float(), 1)[:, 1]
    c = center.to(ld.device)
    cnt = c.sum(1)
    if pool_mode == "prob_mean":
        s = (p_pt * c).sum(1) / cnt.clamp(min=1)
        lo = (ld * c).sum(1) / cnt.clamp(min=1)
    elif pool_mode == "logit_mean":
        lo = (ld * c).sum(1) / cnt.clamp(min=1)
        s = torch.sigmoid(lo)
    elif pool_mode == "logit_trimmed":
        s_list, lo_list = [], []
        for b in range(ld.shape[0]):
            vals = ld[b, c[b]]
            if len(vals) == 0:
                lo_list.append(torch.tensor(float("nan"), device=ld.device))
                s_list.append(torch.tensor(float("nan"), device=ld.device))
            elif len(vals) >= 10:
                sv = torch.sort(vals).values
                trim = max(int(len(sv) * 0.1), 1)
                m = sv[trim:-trim].mean()
                lo_list.append(m)
                s_list.append(torch.sigmoid(m))
            else:
                m = vals.mean()
                lo_list.append(m)
                s_list.append(torch.sigmoid(m))
        s, lo = torch.stack(s_list), torch.stack(lo_list)
    else:
        raise ValueError(f"unknown pool_mode {pool_mode!r}")
    s = torch.where(cnt == 0, torch.full_like(s, float("nan")), s)
    lo = torch.where(cnt == 0, torch.full_like(lo, float("nan")), lo)
    return s, lo


class SampleScoreHook:
    """Per-sample score over the sample's own cylinder points."""

    def __init__(self, ds: BlockDataset, threshold: float = 0.5, pool_mode: str = "prob_mean"):
        self.ds, self.threshold, self.pool_mode = ds, threshold, pool_mode

    def start(self):
        return {"idx": [], "score": [], "logit": []}

    def update(self, st, batch, logits):
        s, lo = _pool_sample_logits(logits, batch["center"], self.pool_mode)
        st["idx"] += batch["index"].tolist()
        st["score"] += s.cpu().tolist()
        st["logit"] += lo.cpu().tolist()

    def finish(self, st) -> dict:
        idx = np.asarray(st["idx"])
        score = np.asarray(st["score"], dtype=float)
        logit = np.asarray(st["logit"], dtype=float)
        rows = self.ds.index.iloc[idx]
        cols = [c for c in PRED_META_COLS if c in rows or c in ("score", "logit")]
        self.last_predictions = rows.assign(score=score, logit=logit)[cols]
        return sample_metrics(self.last_predictions, self.threshold)


@torch.no_grad()
def run_tta_predictions(
    model: torch.nn.Module,
    ds: BlockDataset,
    n_views: int = 8,
    scales: tuple[float, ...] = (1.0,),
    use_mirror: bool = True,
    batch_size: int = 16,
    device: torch.device | None = None,
    use_amp: bool = True,
    pool_mode: str = "logit_mean",
) -> pd.DataFrame:
    """Deterministic multi-view Test-Time Augmentation over rotations, flips, coupled scales, and point resamples."""
    device = device or next(model.parameters()).device
    model.eval()
    n = len(ds)
    view_logits = np.full((n_views, n), np.nan, dtype=np.float64)
    view_probs = np.full((n_views, n), np.nan, dtype=np.float64)

    for v in range(n_views):
        if v == 0:
            tta_spec = {"angle": 0.0, "mirror": False, "scale": 1.0}
        else:
            tta_spec = {
                "angle": float(2.0 * np.pi * v / n_views),
                "mirror": bool(use_mirror and (v % 2 == 1)),
                "scale": float(scales[v % len(scales)]),
            }
        items = []
        for i in range(n):
            rng = np.random.default_rng(i if v == 0 else (i * 1009 + v * 37 + 17))
            items.append(ds.get_view(i, rng, tta_spec=tta_spec))
            if len(items) == batch_size or i == n - 1:
                b_idx = [it["index"] for it in items]
                batch = {
                    "pos": torch.stack([it["pos"] for it in items]),
                    "x": torch.stack([it["x"] for it in items]),
                    "center": torch.stack([it["center"] for it in items]),
                }
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                    logits = model_forward(model, batch, device)
                s, lo = _pool_sample_logits(logits, batch["center"], pool_mode=pool_mode)
                view_probs[v, b_idx] = s.cpu().numpy()
                view_logits[v, b_idx] = lo.cpu().numpy()
                items.clear()

    mean_logit = np.nanmean(view_logits, axis=0)
    if pool_mode == "prob_mean":
        mean_score = np.nanmean(view_probs, axis=0)
    else:
        mean_score = 1.0 / (1.0 + np.exp(-np.clip(mean_logit, -30.0, 30.0)))
    std_score = np.nanstd(view_probs, axis=0)
    rows = ds.index.copy()
    cols = [c for c in PRED_META_COLS if c in rows or c in ("score", "logit")]
    out = rows.assign(score=mean_score, logit=mean_logit)[cols]
    out["score_single"] = view_probs[0]
    out["score_view_std"] = std_score
    return out


def _logit_of_score(pred: pd.DataFrame) -> np.ndarray:
    if "logit" in pred and pred["logit"].notna().all():
        return pred["logit"].to_numpy(dtype=float)
    p = np.clip(pred["score"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def calibrate_on_val(val_pred: pd.DataFrame) -> dict:
    """Fit prior-balanced Platt scaling and optimal thresholds on the validation split ONLY."""
    p = val_pred[val_pred["score"].notna()].copy()
    y = p["label"].to_numpy(dtype=int)
    s = p["score"].to_numpy(dtype=float)
    lo = _logit_of_score(p)
    if len(np.unique(y)) < 2:
        return {"th_bal_acc": 0.5, "th_f1_bal": 0.5, "platt_a": 1.0, "platt_b": 0.0}

    ths = np.linspace(0.02, 0.98, 193)
    th_ba = float(ths[int(np.argmax([balanced_accuracy_score(y, s >= t) for t in ths]))])

    # Class-balanced F1 on val (prevents Val's 34%-pos skew from choosing overly permissive thresholds)
    w_pos = 0.5 / max((y == 1).sum(), 1)
    w_neg = 0.5 / max((y == 0).sum(), 1)
    sw = np.where(y == 1, w_pos, w_neg)
    th_f1 = float(ths[int(np.argmax([f1_score(y, s >= t, sample_weight=sw, zero_division=0) for t in ths]))])

    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000)
    clf.fit(lo.reshape(-1, 1), y)
    a = float(clf.coef_[0, 0])
    b = float(clf.intercept_[0])
    if a <= 0:  # guard degenerate inversions
        a, b = 1.0, -float(np.log(max(th_ba, 1e-4) / max(1.0 - th_ba, 1e-4)))
    return {"th_bal_acc": round(th_ba, 4), "th_f1_bal": round(th_f1, 4), "platt_a": round(a, 6), "platt_b": round(b, 6)}


def apply_calibration(pred: pd.DataFrame, cal: dict) -> np.ndarray:
    """Map sample predictions to prior-balanced calibrated probabilities (decision boundary = 0.50)."""
    lo = _logit_of_score(pred)
    z = float(cal.get("platt_a", 1.0)) * lo + float(cal.get("platt_b", 0.0))
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def sample_metrics(pred: pd.DataFrame, threshold: float = 0.5, cal: dict | None = None) -> dict:
    p = pred[pred["score"].notna()]
    y, s = p["label"].to_numpy(), p["score"].to_numpy()
    out = {"sample_n": int(len(p)), "sample_n_pos": int((y == 1).sum()), "sample_n_neg": int((y == 0).sum())}
    if len(p) == 0:
        return out
    hat = s >= threshold
    out["sample_acc"] = float(accuracy_score(y, hat))
    if len(np.unique(y)) == 2:
        out.update(
            sample_auroc=float(roc_auc_score(y, s)),
            sample_ap=float(average_precision_score(y, s)),
            sample_bal_acc=float(balanced_accuracy_score(y, hat)),
            sample_precision=float(precision_score(y, hat, zero_division=0)),
            sample_recall=float(recall_score(y, hat, zero_division=0)),
            sample_f1=float(f1_score(y, hat, zero_division=0)),
        )
        hard = p["source"].isin(HARD_NEGATIVE_SOURCES) | (p["label"] == 1)
        if (p.loc[hard, "label"] == 0).any() and (p.loc[hard, "label"] == 1).any():
            out["sample_auroc_hard"] = float(roc_auc_score(p.loc[hard, "label"], p.loc[hard, "score"]))
        if cal is not None:
            s_cal = apply_calibration(p, cal)
            hat_cal = s_cal >= 0.5
            out.update(
                sample_acc_cal=float(accuracy_score(y, hat_cal)),
                sample_bal_acc_cal=float(balanced_accuracy_score(y, hat_cal)),
                sample_precision_cal=float(precision_score(y, hat_cal, zero_division=0)),
                sample_recall_cal=float(recall_score(y, hat_cal, zero_division=0)),
                sample_f1_cal=float(f1_score(y, hat_cal, zero_division=0)),
            )
    out.update(pair_metrics(p))
    for src, g in p.groupby("source"):
        ok = (g["score"] >= threshold) if g["label"].iloc[0] == 1 else (g["score"] < threshold)
        out[f"acc_{src}"] = float(ok.mean())
        if cal is not None:
            sc = apply_calibration(g, cal)
            ok_c = (sc >= 0.5) if g["label"].iloc[0] == 1 else (sc < 0.5)
            out[f"acc_cal_{src}"] = float(ok_c.mean())
    return out


def _boot_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    if len(vals) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = vals[rng.integers(0, len(vals), (n_boot, len(vals)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def pair_metrics(p: pd.DataFrame, reach_m: float = 5.0) -> dict:
    """Close climbable / not-climbable pairs (feet within ``reach_m``, same area)."""
    out = {}
    if not {"x", "y"} <= set(p) or p.empty:
        return out
    near = np.zeros(len(p), bool)
    wins = []
    for _, g in p.groupby("slug"):
        pos, neg = g[g["label"] == 1], g[g["label"] == 0]
        if pos.empty or neg.empty:
            continue
        from scipy.spatial import cKDTree

        tree = cKDTree(neg[["x", "y"]].to_numpy(float))
        for i, (xy, s) in enumerate(zip(pos[["x", "y"]].to_numpy(float), pos["score"].to_numpy())):
            js = tree.query_ball_point(xy, reach_m)
            if js:
                near[p.index.get_indexer([pos.index[i]])] = True
                near[p.index.get_indexer(neg.index[js])] = True
                for j in js:
                    t = neg["score"].iloc[j]
                    wins.append(1.0 if s > t else 0.5 if s == t else 0.0)
    out["pair_n"] = len(wins)
    if wins:
        w = np.asarray(wins)
        out["pair_acc"] = float(w.mean())
        out["pair_acc_lo"], out["pair_acc_hi"] = _boot_ci(w)
    y, s = p["label"].to_numpy(), p["score"].to_numpy()
    for name, m in (("auroc_isolated", ~near), ("auroc_near", near)):
        if m.sum() and len(np.unique(y[m])) == 2:
            out[name] = float(roc_auc_score(y[m], s[m]))
    return out
