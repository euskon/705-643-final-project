"""2D model: ResNet on top-down LiDAR images, trained and scored like the 3D fine-tuning.

Everything that is not the input copies the 3D pipeline (``crag/finetune.py``
and ``cfgs/finetune/*.yaml``), so a 2D vs 3D difference comes from the input:

* the same samples, labels and splits (``data/raster/<name>`` is made from
  ``data/finetune/<name>`` by ``scripts/model2d_rasterize.py``); samples whose
  3D cylinder holds no labelled point (``n_center == 0``) are dropped
  everywhere, because the 3D model neither trains on nor scores them;
* class-balanced, confidence-weighted sampling with replacement
  (``samples_per_epoch`` per epoch), AdamW, warm-up then cosine decay, early
  stopping on validation loss, the best checkpoint by validation loss;
* the same per-sample metrics (:func:`sample_metrics`, a verbatim copy of the
  3D one; ``tests/test_model2d_train.py`` checks the copy still matches).

Inputs, built on the GPU from the stored layers (``crag.model2d_raster.CHANNELS``)
after augmentation:

* ``gradient``: d(height)/d(east), d(height)/d(north) of the bare-earth
  height (Rafique et al. 2022);
* ``inbetween``: lowest return, highest return, return count.

Normalisation is the paper's "Gaussian" one (training-split mean and standard
deviation), made rotation-consistent: both gradient channels share one
standard deviation and have mean 0, since rotations and flips swap and negate
them.

Position channel (``data.position_channel``): one more input layer holding each
pixel's distance from the image centre (0 at the centre, 1 at the middle of
an edge). A sample's label describes only the spot at the centre, while
ResNet averages its features over the whole image at the end and so loses
*where* a feature was; this channel lets it tell "wall at the centre" from
"wall at the edge". The 3D model doesn't need it: it is scored on the
centre cylinder only.

Settings added for ``docs/results/model2d/v4_improvement/PLAN.md`` (their
defaults reproduce the original behaviour exactly):

* ``data.crop_m``: side of the square cut from the stored 20 m image (null =
  the whole image). Validation / test use a plain centred crop
  (:class:`InputPipeline` does it), training cuts its own crops.
* ``augment``: ``true`` = the original quarter turns + mirror flips of the
  whole image (:func:`dihedral`); or a dict ``{rotate: quarter | any | none,
  flip, shift_frac, stretch}`` for crops that are shifted (a random point in a
  disc of radius ``shift_frac`` x crop side), turned, resampled bilinearly
  (:func:`crop_grid`, :func:`sample_crops`) and stretched vertically.
* ``model.arch``: a torchvision ResNet name, or ``timm:<name>`` (e.g.
  ``timm:convnextv2_atto.fcmae_ft_in1k``).
* ``ema``: score and save an exponential moving average of the weights
  (``timm.utils.ModelEmaV3``, which also averages batch-norm statistics).
* ``selection``: ``val_loss`` (lowest validation loss) or ``val_auroc_ma``
  (highest trailing mean of validation AUROC over ``window`` epochs); early
  stopping follows the same quantity.
* ``output``: ``dir`` (run folder under ``runs/model2d/``) and ``tag`` (run
  name ``<tag>-<strategy>-s<seed>``).
"""

from __future__ import annotations

import ast
import copy
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

from crag.model2d_raster import CHANNELS, RASTER_DIR, max_shift_m
from crag.paths import PROJECT_DIR

log = logging.getLogger(__name__)

CFG_DIR = PROJECT_DIR / "cfgs" / "model2d"
RUNS_DIR = PROJECT_DIR / "runs" / "model2d"
INPUTS = {"gradient": 2, "inbetween": 3}  # data channels per input type
HCR = "horseshoe-canyon-ranch"
HAND_SOURCES = ("handgathered", "handgathered_nc")
PRED_COLS = ["sample_id", "slug", "source", "label", "confidence", "split", "score", "lon", "lat", "x", "y", "pair_id",
             "has_opposite_neighbour", "judge_result", "judge_confidence"]  # as the 3D predictions CSV (missing ones skipped)

# ---------------------------------------------------------------------------
# metrics: verbatim copy of crag.finetune (that module needs OpenPoints to import)
# ---------------------------------------------------------------------------
HARD_NEGATIVE_SOURCES = ("band", "handgathered_nc")


def sample_metrics(pred: pd.DataFrame, threshold: float = 0.5) -> dict:
    p = pred[pred["score"].notna()]
    y, s = p["label"].to_numpy(), p["score"].to_numpy()
    out = {"sample_n": int(len(p)), "sample_n_pos": int((y == 1).sum()), "sample_n_neg": int((y == 0).sum())}
    if len(np.unique(y)) == 2:
        out.update(
            sample_auroc=float(roc_auc_score(y, s)),
            sample_ap=float(average_precision_score(y, s)),
            sample_bal_acc=float(balanced_accuracy_score(y, s >= threshold)),
            sample_f1=float(f1_score(y, s >= threshold)),
        )
        hard = p["source"].isin(HARD_NEGATIVE_SOURCES) | (p["label"] == 1)
        if (p.loc[hard, "label"] == 0).any():
            out["sample_auroc_hard"] = float(roc_auc_score(p.loc[hard, "label"], p.loc[hard, "score"]))
    out.update(pair_metrics(p))
    for src, g in p.groupby("source"):
        # positives: recall; negatives: specificity (fraction correctly scored below threshold)
        ok = (g["score"] >= threshold) if g["label"].iloc[0] == 1 else (g["score"] < threshold)
        out[f"acc_{src}"] = float(ok.mean())
    return out


def _boot_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    if len(vals) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = vals[rng.integers(0, len(vals), (n_boot, len(vals)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def pair_metrics(p: pd.DataFrame, reach_m: float = 5.0) -> dict:
    """Close climbable / not-climbable pairs (feet within ``reach_m``, same area):
    ``pair_acc`` = share where the climbable sample scores higher (0.5 = guessing; ties 0.5),
    with a 95% bootstrap range; ``auroc_isolated`` / ``auroc_near`` = AUROC of samples with no /
    some opposite-label sample within ``reach_m``."""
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


def source_of(module_path: Path, name: str) -> str:
    """Source text of a top-level function or assignment in a file, without importing it."""
    text = module_path.read_text(encoding="utf-8")
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.get_source_segment(text, node)
    raise KeyError(name)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(strategy_file: str | Path, overrides: list[str] = (), files: list[str | Path] = ()) -> dict:
    """``cfgs/model2d/default.yaml`` + a strategy file + extra config ``files`` (e.g. a phase variant)
    + ``a.b=value`` overrides (values parsed as YAML). The strategy name comes from the strategy file."""
    cfg = yaml.safe_load((CFG_DIR / "default.yaml").read_text())
    p = Path(strategy_file)
    if not p.exists():
        p = CFG_DIR / f"{strategy_file}.yaml"
    cfg = _merge(cfg, yaml.safe_load(p.read_text()) or {})
    cfg["strategy"] = cfg.get("strategy") or p.stem
    for f in files:
        f = Path(f)
        cfg = _merge(cfg, yaml.safe_load((f if f.exists() else PROJECT_DIR / f).read_text()) or {})
    for o in overrides:
        key, val = o.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[last] = yaml.safe_load(val)
    if cfg["data"]["input"] not in INPUTS:
        raise ValueError(f"data.input must be one of {list(INPUTS)}")
    aug_settings(cfg)  # fail early on a bad augment block
    context_dropout_settings(cfg)
    if cfg.get("selection", {}).get("rule", "val_loss") not in SELECTION_RULES:
        raise ValueError(f"selection.rule must be one of {SELECTION_RULES}")
    return cfg


def run_name(cfg: dict) -> str:
    tag = (cfg.get("output") or {}).get("tag")
    if tag:
        return f"{tag}-{cfg['strategy']}-s{cfg['seed']}"
    pos = "" if cfg["data"]["position_channel"] else "-nopos"
    return f"{cfg['data']['input']}-{cfg['strategy']}{pos}-s{cfg['seed']}"


# augment: true = the original whole-image quarter turns + flips; false = none; or a dict of these
AUG_KEYS = {"rotate": "quarter", "flip": True, "shift_frac": 0.0, "stretch": None}
ROTATIONS = ("none", "quarter", "any")
SELECTION_RULES = ("val_loss", "val_auroc_ma")


def aug_settings(cfg: dict) -> dict | None:
    """The ``augment`` setting as ``{rotate, flip, shift_frac, stretch, legacy}``, or None for no augmentation.
    ``legacy`` = the original :func:`dihedral` path (``augment: true`` on the whole image)."""
    a = cfg.get("augment", True)
    if a is False or a is None:
        return None
    if a is True:
        return {**AUG_KEYS, "legacy": True}
    unknown = set(a) - set(AUG_KEYS)
    if unknown:
        raise ValueError(f"unknown augment keys {sorted(unknown)}; allowed {sorted(AUG_KEYS)}")
    out = {**AUG_KEYS, **a, "legacy": False}
    if out["rotate"] not in ROTATIONS:
        raise ValueError(f"augment.rotate must be one of {ROTATIONS}")
    if out["stretch"] is not None and (len(out["stretch"]) != 2 or not 0 < out["stretch"][0] <= out["stretch"][1]):
        raise ValueError("augment.stretch must be [low, high] with 0 < low <= high")
    return out


def crop_pixels(cfg: dict, n: int, res_m: float) -> int:
    """Side of the model input in pixels: ``data.crop_m`` / ``res_m``, or the stored ``n`` when not cropping."""
    c = cfg["data"].get("crop_m")
    if c is None:
        return n
    k = int(round(float(c) / res_m))
    if not 1 <= k <= n or abs(k * res_m - float(c)) > 1e-6:
        raise ValueError(f"data.crop_m={c} must be a multiple of {res_m} m and at most {n * res_m} m")
    return k


def check_crop_fits(cfg: dict, n: int, res_m: float) -> None:
    """Refuse a crop + shift + rotation that would read past the stored pixel centres (see :func:`max_shift_m`)."""
    aug = aug_settings(cfg)
    k = crop_pixels(cfg, n, res_m)
    if aug is None or aug["legacy"]:
        return
    crop_m, size_m = k * res_m, n * res_m
    shift = aug["shift_frac"] * crop_m
    room = max_shift_m(crop_m, size_m, res_m, any_angle=aug["rotate"] == "any")
    if shift > room + 1e-9:
        raise ValueError(f"crop {crop_m} m, shift {shift:.2f} m, rotate {aug['rotate']}: reads past the stored image "
                         f"(room for a shift of {max(room, 0):.2f} m)")


# runs are grouped by dataset version (data.name, e.g. v3 / v4), then by what happened before fine-tuning:
#   none        -> runs/model2d/<version>/no_pseudolabel/  (ImageNet weights, or random init for scratch)
#   pseudolabel -> runs/model2d/<version>/pseudolabel/     (+ pretraining on the 4 LiDAR terrain pseudolabel classes)
PRETRAIN_GROUPS = {"none": "no_pseudolabel", "pseudolabel": "pseudolabel"}
BASELINES = "baselines"  # runs/model2d/<version>/baselines/


def runs_root(data_name: str) -> Path:
    """``runs/model2d/<version>``: every run, baseline and comparison table of one dataset version."""
    return RUNS_DIR / data_name


def pretrain_group(cfg: dict) -> str:
    stage = cfg.get("pretrain", "none")
    if stage not in PRETRAIN_GROUPS:
        raise ValueError(f"pretrain must be one of {list(PRETRAIN_GROUPS)}, got {stage!r}")
    return PRETRAIN_GROUPS[stage]


def run_dir(cfg: dict, name: str | None = None) -> Path:
    """``runs/model2d/<output.dir>/<run name>`` when ``output.dir`` is set, else
    ``runs/model2d/<version>/<pretrain group>/<run name>``."""
    out = (cfg.get("output") or {}).get("dir")
    if out:
        pretrain_group(cfg)  # still validate the stage
        return RUNS_DIR / out / (name or run_name(cfg))
    return runs_root(cfg["data"]["name"]) / pretrain_group(cfg) / (name or run_name(cfg))


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_data(cfg: dict) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """(all stored images, the usable samples' index, the raster meta.json)."""
    d = RASTER_DIR / cfg["data"]["name"]
    meta = json.loads((d / "meta.json").read_text())
    if meta["channels"] != list(CHANNELS):
        raise ValueError(f"{d}: channels {meta['channels']} != {list(CHANNELS)}; re-run scripts/model2d_rasterize.py")
    images = np.load(d / "images.npy", mmap_mode="r")
    index = pd.read_csv(d / "index.csv")
    keep = (index["n_center"] > 0) & (index["n_points"] > 0) & (index["confidence"] >= float(cfg["data"].get("min_confidence", 0.0)))
    keep &= ~index["source"].isin(cfg["data"].get("exclude_sources") or [])
    return images, index[keep].reset_index(drop=True), meta


def make_input(stored: torch.Tensor, kind: str, res_m: float) -> torch.Tensor:
    """(B, len(CHANNELS), H, W) stored layers -> (B, C, H, W) model input, before normalisation."""
    if kind == "gradient":
        d_row, d_col = torch.gradient(stored[:, CHANNELS.index("dem")], spacing=res_m, dim=(-2, -1))
        return torch.stack([d_col, -d_row], 1)  # (east, north): rows run north -> south
    if kind == "inbetween":
        return stored[:, [CHANNELS.index("zmin"), CHANNELS.index("zmax"), CHANNELS.index("count")]]
    raise ValueError(kind)


def norm_stats(x: torch.Tensor, kind: str) -> tuple[list[float], list[float]]:
    """Per-channel (mean, std) of training inputs; gradient channels share one std and mean 0."""
    x = x.double()
    if kind == "gradient":
        s = float(x.pow(2).mean().sqrt())
        return [0.0, 0.0], [s, s]
    return x.mean((0, 2, 3)).tolist(), x.std((0, 2, 3)).clamp(min=1e-6).tolist()


def dihedral(x: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
    """Apply one of the 8 rotations / mirror flips to each image: op k = k%4 quarter turns, then a flip if k >= 4."""
    out = x.clone()
    for k in range(8):
        m = ops == k
        if m.any():
            y = torch.rot90(x[m], k % 4, dims=(-2, -1))
            out[m] = torch.flip(y, dims=(-1,)) if k >= 4 else y
    return out


HEIGHT_CHANNELS = [CHANNELS.index(c) for c in ("dem", "zmin", "zmax")]  # scaled by the vertical stretch


def crop_grid(n: int, k: int, res_m: float, angle: torch.Tensor, flip: torch.Tensor, shift_m: torch.Tensor) -> torch.Tensor:
    """``F.grid_sample`` grid (B, k, k, 2) of a k x k crop from an n x n image (both at ``res_m``).

    Each crop pixel centre, in metres from the crop centre (x = column, y = row),
    is mirrored left-right where ``flip``, turned by ``angle`` (radians), moved by
    ``shift_m`` (B, 2) and then expressed in the source image's normalised
    coordinates (``align_corners=False``: -1 / 1 are the image *edges*, and the
    stored pixel centres span +-(n-1)/n). Unturned, unshifted crops whose
    margin ``n - k`` is even land exactly on stored pixel centres.
    """
    u = (torch.arange(k, dtype=torch.float64) + 0.5 - k / 2) * res_m
    yy, xx = torch.meshgrid(u, u, indexing="ij")
    a, sh = angle.double()[:, None, None], shift_m.double()
    x = xx[None] * torch.where(flip.bool(), -1.0, 1.0).double()[:, None, None]
    y = yy[None].expand_as(x)
    xr = torch.cos(a) * x - torch.sin(a) * y + sh[:, 0, None, None]
    yr = torch.sin(a) * x + torch.cos(a) * y + sh[:, 1, None, None]
    half = n * res_m / 2
    return torch.stack([xr / half, yr / half], -1).float()


def sample_crops(x: torch.Tensor, grid: torch.Tensor, stretch: torch.Tensor | None = None) -> torch.Tensor:
    """Bilinear crops of stored layers ``x`` (B, C, n, n) at ``grid``; heights times ``stretch`` (B,) if given."""
    out = F.grid_sample(x, grid.to(x.device, x.dtype), mode="bilinear", padding_mode="border", align_corners=False)
    if stretch is not None:
        out[:, HEIGHT_CHANNELS] *= stretch.to(out.device, out.dtype)[:, None, None, None]
    return out


def centre_crop(x: torch.Tensor, k: int, res_m: float) -> torch.Tensor:
    """Plain k x k crop centred on the image: an exact slice when the margin is even, else bilinear."""
    n = x.shape[-1]
    if k == n:
        return x
    if (n - k) % 2 == 0:
        o = (n - k) // 2
        return x[..., o : o + k, o : o + k]
    z = torch.zeros(len(x))
    return sample_crops(x, crop_grid(n, k, res_m, z, z, torch.zeros(len(x), 2)))


def augment_batch(x: torch.Tensor, aug: dict | None, k: int, res_m: float, gen: torch.Generator) -> torch.Tensor:
    """Training crops (B, C, k, k) of stored layers ``x`` (B, C, n, n), with new random amounts per sample.

    ``aug["legacy"]``: the original :func:`dihedral` (same random draws as before), then a centred crop.
    Otherwise: shift by a random point in a disc of radius ``shift_frac`` x crop side, mirror half the time,
    turn (quarter turns or any angle), resample, then multiply heights by U(stretch).
    """
    b, n, dev = len(x), x.shape[-1], x.device
    if aug is None:
        return centre_crop(x, k, res_m)
    if aug["legacy"]:
        return centre_crop(dihedral(x, torch.randint(0, 8, (b,), generator=gen).to(dev)), k, res_m)
    if aug["rotate"] == "any":
        angle = torch.rand(b, generator=gen) * (2 * math.pi)
    elif aug["rotate"] == "quarter":
        angle = torch.randint(0, 4, (b,), generator=gen).double() * (math.pi / 2)
    else:
        angle = torch.zeros(b)
    flip = torch.rand(b, generator=gen) < 0.5 if aug["flip"] else torch.zeros(b, dtype=torch.bool)
    radius = aug["shift_frac"] * k * res_m * torch.rand(b, generator=gen).sqrt()  # uniform over the disc
    phi = torch.rand(b, generator=gen) * (2 * math.pi)
    shift = torch.stack([radius * torch.cos(phi), radius * torch.sin(phi)], 1)
    stretch = None
    if aug["stretch"] is not None:
        lo, hi = map(float, aug["stretch"])
        stretch = lo + (hi - lo) * torch.rand(b, generator=gen)
    return sample_crops(x, crop_grid(n, k, res_m, angle, flip, shift), stretch)


def context_dropout_settings(cfg: dict) -> dict | None:
    """The ``context_dropout`` setting as ``{p, r_min_m, r_max_m}``, or None when off (``p`` = 0, the default)."""
    c = cfg.get("context_dropout") or {}
    unknown = set(c) - {"p", "r_min_m", "r_max_m"}
    if unknown:
        raise ValueError(f"unknown context_dropout keys {sorted(unknown)}")
    out = {"p": float(c.get("p", 0.0)), "r_min_m": float(c.get("r_min_m", 2.5)), "r_max_m": float(c.get("r_max_m", 6.0))}
    if out["p"] == 0.0:
        return None
    if not 0.0 < out["p"] <= 1.0 or not 0.0 < out["r_min_m"] <= out["r_max_m"]:
        raise ValueError("context_dropout needs 0 < p <= 1 and 0 < r_min_m <= r_max_m")
    if cfg["data"]["input"] != "gradient":
        raise ValueError("context_dropout needs data.input: gradient (0 in its normalised input = flat ground)")
    return out


def context_dropout(x: torch.Tensor, cd: dict, n_data: int, res_m: float, gen: torch.Generator) -> torch.Tensor:
    """Training only: for a random share ``p`` of the samples, set the data channels of the normalised model input
    ``x`` (B, C, k, k) to 0 (= flat ground for the gradient input) beyond a random radius U(r_min_m, r_max_m) from
    the crop centre. Forces the model to use the terrain near the point instead of the broad context.
    The position channel, if any, is left alone."""
    b, k = len(x), x.shape[-1]
    drop = torch.rand(b, generator=gen) < cd["p"]
    r = cd["r_min_m"] + (cd["r_max_m"] - cd["r_min_m"]) * torch.rand(b, generator=gen)
    c = (torch.arange(k, dtype=torch.float32) + 0.5 - k / 2) * res_m
    dist = torch.hypot(*torch.meshgrid(c, c, indexing="ij"))  # (k, k) metres from the crop centre
    outside = (dist[None] > r[:, None, None]) & drop[:, None, None]  # (B, k, k)
    out = x.clone()
    out[:, :n_data] = out[:, :n_data].masked_fill(outside.to(x.device)[:, None], 0.0)
    return out


def position_map(n: int) -> torch.Tensor:
    """(1, 1, n, n) distance of each pixel centre from the image centre, in half-widths."""
    c = (torch.arange(n, dtype=torch.float32) + 0.5 - n / 2) / (n / 2)
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.sqrt(xx**2 + yy**2)[None, None]


class InputPipeline(nn.Module):
    """Stored layers -> normalised model input (+ position channel), on the GPU.

    ``n`` is the model input's side in pixels. Larger inputs (whole stored images
    at validation / test) are first cut to a centred n x n crop; training passes
    crops that already have that size (:func:`augment_batch`).
    """

    def __init__(self, kind: str, res_m: float, n: int, mean: list[float], std: list[float], position: bool):
        super().__init__()
        self.kind, self.res_m, self.position, self.n = kind, res_m, position, n
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32)[None, :, None, None])
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32)[None, :, None, None])
        self.register_buffer("pos", position_map(n))

    def forward(self, stored: torch.Tensor) -> torch.Tensor:
        stored = centre_crop(stored, self.n, self.res_m)
        x = (make_input(stored, self.kind, self.res_m) - self.mean) / self.std
        if self.position:
            x = torch.cat([x, self.pos.expand(len(x), -1, -1, -1)], 1)
        return x


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class Model2D(nn.Module):
    """torchvision ResNet (or a timm model, ``arch="timm:<name>"``) with an adapted first layer and a
    one-logit head (P(climbable) = sigmoid)."""

    def __init__(self, arch: str, n_data: int, position: bool, pretrained: bool, input_size: int, position_init_std: float = 1e-3,
                 drop_path: float = 0.0, no_maxpool: bool = False):
        super().__init__()
        if no_maxpool and arch.startswith("timm:"):
            raise ValueError("model.no_maxpool applies to torchvision ResNets only")
        self.input_size, self.is_timm = input_size, arch.startswith("timm:")
        if self.is_timm:
            import timm

            # timm adapts the pretrained first layer to in_chans itself (repeats / rescales the RGB filters)
            self.net = timm.create_model(arch[5:], pretrained=pretrained, in_chans=n_data + int(position), num_classes=1,
                                         drop_path_rate=drop_path)
            return
        import torchvision

        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, arch)(weights=weights)
        old = net.conv1
        n_in = n_data + int(position)
        conv = nn.Conv2d(n_in, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        if pretrained:
            w = old.weight.data  # (64, 3, 7, 7), ImageNet RGB
            # 3 data channels: keep the RGB filters; otherwise every channel gets the RGB mean,
            # scaled so a filter's response keeps its size
            wd = w if n_data == 3 else w.mean(1, keepdim=True).repeat(1, n_data, 1, 1) * (3.0 / n_data)
            with torch.no_grad():
                conv.weight[:, :n_data] = wd
                if position:  # new channel starts small: the pretrained filters work as before until training finds a use for it
                    conv.weight[:, n_data:].normal_(0.0, position_init_std)
        net.conv1 = conv
        net.fc = nn.Linear(net.fc.in_features, 1)
        if no_maxpool:  # keep twice the resolution after the first layer; the max-pool has no weights, so checkpoints still match
            net.maxpool = nn.Identity()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_size and x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        return self.net(x).squeeze(1)

    def parts(self) -> dict[str, list[nn.Parameter]]:
        # not stored as an attribute: a second reference would register the head twice in state_dict
        head = list((self.net.get_classifier() if self.is_timm else self.net.fc).parameters())
        ids = {id(p) for p in head}
        return {"backbone": [p for p in self.parameters() if id(p) not in ids], "head": head}


def build(cfg: dict, n: int, res_m: float, mean, std) -> tuple[InputPipeline, Model2D]:
    """``n`` = side of the stored images; the pipeline cuts them to ``data.crop_m`` when set."""
    m, d = cfg["model"], cfg["data"]
    pipe = InputPipeline(d["input"], res_m, crop_pixels(cfg, n, res_m), mean, std, d["position_channel"])
    model = Model2D(m["arch"], INPUTS[d["input"]], d["position_channel"], m["pretrained"], m["input_size"], m.get("position_init_std", 1e-3),
                    m.get("drop_path", 0.0), bool(m.get("no_maxpool", False)))
    return pipe, model


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def balanced_weights(index: pd.DataFrame) -> np.ndarray:
    """Equal total weight per class, and within a class proportional to confidence (as the 3D sampler)."""
    lab, conf = index["label"].to_numpy(), index["confidence"].to_numpy(dtype=float)
    w = np.zeros(len(lab))
    for c in (0, 1):
        m = lab == c
        if m.any():
            w[m] = conf[m] / conf[m].sum()
    return w


def lr_at(epoch: int, cfg: dict) -> float:
    base, lo, warm, total = cfg["optimizer"]["lr"], cfg["min_lr"], cfg["warmup_epochs"], cfg["epochs"]
    if epoch < warm:
        return base * (epoch + 1) / warm
    t = (epoch - warm) / max(total - warm, 1)
    return lo + 0.5 * (base - lo) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def predict(pipe: InputPipeline, model: Model2D, images: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        with torch.autocast("cuda", dtype=torch.float16, enabled=images.is_cuda):
            out.append(model(pipe(images[i : i + batch_size])).float())
    return torch.sigmoid(torch.cat(out)).cpu().numpy()


def predictions(index: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    return index.assign(score=score)[[c for c in PRED_COLS if c in index or c == "score"]]


def bce(score: np.ndarray, label: np.ndarray) -> float:
    s = np.clip(score, 1e-7, 1 - 1e-7)
    return float(-np.mean(label * np.log(s) + (1 - label) * np.log(1 - s)))


def selection_value(rows: list[dict], rule: str, window: int = 3) -> float | None:
    """The quantity checkpoints are picked by (higher = better), after the epochs in ``rows``.

    ``val_loss``: minus the latest validation loss (the original rule). ``val_auroc_ma``: mean validation
    AUROC over the last ``window`` epochs; None until ``window`` epochs exist (or any of them has no AUROC).
    """
    if rule == "val_loss":
        return -rows[-1]["val_loss"]
    if rule == "val_auroc_ma":
        last = [r.get("val_sample_auroc") for r in rows[-window:]]
        if len(last) < window or any(v is None for v in last):
            return None
        return float(np.mean(last))
    raise ValueError(rule)


def make_ema(model: nn.Module, cfg: dict):
    """``timm.utils.ModelEmaV3`` copy of ``model``, or None when ``ema.enabled`` is off.

    The decay ramps as k / (k + 1) at step k (``warmup_power=1``): the copy is the plain average of all
    steps so far, until the decay reaches ``ema.decay`` (step 1,000 for 0.999), then an exponential
    average over roughly the last 1 / (1 - decay) steps. ModelEmaV3 also averages the batch-norm
    running statistics, so they match the averaged weights. See docs/results/model2d/v4_improvement/PLAN.md.
    """
    e = cfg.get("ema") or {}
    if not e.get("enabled", False):
        return None
    from timm.utils import ModelEmaV3

    return ModelEmaV3(model, decay=float(e.get("decay", 0.999)), use_warmup=True, warmup_gamma=1.0, warmup_power=1.0)


def train(cfg: dict, run_dir: Path, device: str = "cuda") -> dict:
    """Train one run; writes ``config.yaml``, ``log.csv`` and ``best.pt`` (by ``selection.rule``) to ``run_dir``.

    With ``ema.enabled``, validation, checkpoint picking and ``best.pt`` use the averaged weights.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    images, index, meta = load_data(cfg)
    res_m, n = meta["config"]["res_m"], meta["shape"][-1]
    check_crop_fits(cfg, n, res_m)
    k = crop_pixels(cfg, n, res_m)
    aug = aug_settings(cfg)
    split = {s: index[index["split"] == s].reset_index(drop=True) for s in ("train", "val")}
    data = {s: torch.from_numpy(np.ascontiguousarray(images[split[s]["row"].to_numpy()])).to(device) for s in split}
    kind = cfg["data"]["input"]
    mean, std = norm_stats(make_input(centre_crop(data["train"], k, res_m), kind, res_m), kind)
    pipe, model = build(cfg, n, res_m, mean, std)
    pipe, model = pipe.to(device), model.to(device)

    parts = model.parts()
    frozen = set(cfg.get("freeze") or [])
    for name in frozen:
        for p in parts[name]:
            p.requires_grad_(False)
    groups = [{"params": ps, "lr_mult": float(cfg["lr_mult"].get(name, 1.0)), "name": name} for name, ps in parts.items() if name not in frozen]
    opt = torch.optim.AdamW(groups, lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["use_amp"] and device == "cuda")
    ema = make_ema(model, cfg)
    sel = cfg.get("selection") or {}
    rule, window = sel.get("rule", "val_loss"), int(sel.get("window", 3))
    min_delta = float(cfg["checkpoint"]["min_delta"])
    gen = torch.Generator().manual_seed(seed)
    weights = torch.as_tensor(balanced_weights(split["train"]), dtype=torch.double)
    y_train = torch.as_tensor(split["train"]["label"].to_numpy(), dtype=torch.float32, device=device)
    y_val = split["val"]["label"].to_numpy()
    bs = int(cfg["batch_size"])
    cd = context_dropout_settings(cfg)
    n_data = 2 if kind == "gradient" else 3
    log.info("%s: %d train / %d val samples, input %s%s, %s, frozen %s, crop %.1f m, augment %s, context dropout %s, EMA %s, selection %s",
             run_dir.name, len(split["train"]), len(split["val"]), kind, " + position" if cfg["data"]["position_channel"] else "",
             cfg["model"]["arch"], sorted(frozen) or "none", k * res_m, aug, cd or "off", "on" if ema else "off", rule)

    best, best_epoch, best_val_loss, rows, step = -math.inf, -1, math.nan, [], 0
    for epoch in range(int(cfg["epochs"])):
        t0 = time.time()
        lr = lr_at(epoch, cfg)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
        model.train()
        if "backbone" in frozen:  # frozen BatchNorm keeps its pretrained statistics
            for mod in model.net.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        order = torch.multinomial(weights, int(cfg["data"]["samples_per_epoch"]), replacement=True, generator=gen).to(device)
        losses = []
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            x = pipe(augment_batch(data["train"][idx], aug, k, res_m, gen))
            if cd is not None:  # no random draws when off, so older runs reproduce exactly
                x = context_dropout(x, cd, n_data, res_m, gen)
            with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                loss = F.binary_cross_entropy_with_logits(model(x).float(), y_train[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], cfg["grad_norm_clip"])
            scaler.step(opt)
            scaler.update()
            step += 1
            if ema is not None:
                ema.update(model, step=step)
            losses.append(loss.item())
        scored = ema.module if ema is not None else model
        score = predict(pipe, scored, data["val"])
        val_loss = bce(score, y_val)
        m = sample_metrics(predictions(split["val"], score))
        row = {"epoch": epoch, "lr": lr, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
               **{f"val_{key}": m.get(key) for key in ("sample_auroc", "sample_ap", "sample_bal_acc", "sample_auroc_hard")}, "seconds": time.time() - t0}
        value = selection_value([*rows, row], rule, window)
        improved = value is not None and value > best + min_delta
        if improved:
            best, best_epoch, best_val_loss = value, epoch, val_loss
            torch.save({"model": scored.state_dict(), "pipe": pipe.state_dict(), "cfg": cfg, "epoch": epoch, "val_loss": val_loss,
                        "selection": {"rule": rule, "value": value}, "ema": ema is not None,
                        "norm": {"mean": mean, "std": std}, "res_m": res_m, "n": n}, run_dir / "best.pt")
        extra = {} if rule == "val_loss" else {"selection_value": value}
        rows.append({**row, **extra, "best": improved})
        pd.DataFrame(rows).to_csv(run_dir / "log.csv", index=False)
        log.info("epoch %2d  lr %.1e  train %.4f  val %.4f  val AUROC %.3f  hard %.3f  %4.1fs%s", epoch, lr, row["train_loss"], val_loss,
                 row["val_sample_auroc"] or float("nan"), row["val_sample_auroc_hard"] or float("nan"), row["seconds"], "  *" if improved else "")
        # early stopping counts from the first selectable epoch (epoch window - 1 for val_auroc_ma)
        start = window - 1 if rule == "val_auroc_ma" else 0
        if epoch - max(best_epoch, start) >= int(cfg["early_stop_patience"]):
            log.info("early stop: no %s improvement for %d epochs", rule, cfg["early_stop_patience"])
            break
    return {"best_epoch": best_epoch, "best_val_loss": best_val_loss, "best_selection": best, "epochs_run": len(rows)}


def load_run(run_dir: Path, device: str = "cuda") -> tuple[dict, InputPipeline, Model2D]:
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    pipe, model = build({**cfg, "model": {**cfg["model"], "pretrained": False}}, ck["n"], ck["res_m"], ck["norm"]["mean"], ck["norm"]["std"])
    pipe.load_state_dict(ck["pipe"])
    model.load_state_dict(ck["model"])
    return {**cfg, "best_epoch": ck["epoch"]}, pipe.to(device), model.to(device)


# ---------------------------------------------------------------------------
# evaluation (shared by trained runs and the no-training baselines)
# ---------------------------------------------------------------------------
def best_cutoff(pred: pd.DataFrame) -> float:
    """Cutoff on P(climbable) with the highest balanced accuracy (chosen on validation predictions)."""
    p = pred[pred["score"].notna()]
    y, s = p["label"].to_numpy(), p["score"].to_numpy()
    cands = np.unique(s)
    accs = [balanced_accuracy_score(y, s >= c) for c in cands]
    return float(cands[int(np.argmax(accs))])


def bootstrap_auroc(y: np.ndarray, s: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUROC and its 95% range over ``n`` resamples of the samples."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return float(roc_auc_score(y, s)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(pred: pd.DataFrame) -> dict:
    """Metrics per split and area, and the Horseshoe Canyon table (as docs/results/v3/horseshoe_confidence_and_cutoffs.txt)."""
    out = {"splits": {}, "per_area": {}}
    for s, g in pred.groupby("split"):
        out["splits"][s] = sample_metrics(g)
        out["per_area"][s] = {a: sample_metrics(ga) for a, ga in g.groupby("slug")}
    val = pred[pred["split"] == "val"]
    cut = best_cutoff(val) if val["label"].nunique() == 2 else 0.5
    test = pred[pred["split"] == "test"]
    out["val_cutoff"] = cut
    out["test_bal_acc_valcut"] = float(balanced_accuracy_score(test["label"], test["score"] >= cut)) if test["label"].nunique() == 2 else None
    h = test[test["slug"] == HCR]
    if h["label"].nunique() == 2:
        hand = h[h["source"].isin(HAND_SOURCES)]
        a, lo, hi = bootstrap_auroc(h["label"].to_numpy(), h["score"].to_numpy())
        ha, hlo, hhi = bootstrap_auroc(hand["label"].to_numpy(), hand["score"].to_numpy())
        out["horseshoe"] = {
            "n": int(len(h)), "auroc": a, "auroc_lo": lo, "auroc_hi": hi,
            "hand_auroc": ha, "hand_auroc_lo": hlo, "hand_auroc_hi": hhi,
            "bal_acc_cut05": float(balanced_accuracy_score(h["label"], h["score"] >= 0.5)),
            "bal_acc_valcut": float(balanced_accuracy_score(h["label"], h["score"] >= cut)),
            "climb_found": float((hand.loc[hand["label"] == 1, "score"] >= cut).mean()),
            "nc_rejected": float((hand.loc[hand["label"] == 0, "score"] < cut).mean()),
        }
        if "judge_confidence" in hand:  # V4: leave out the hand points the judges were unsure about (as 3D hcr_hm)
            hm = hand[hand["judge_confidence"].astype(str) != "low"]
            if hm["label"].nunique() == 2:
                out["horseshoe"]["hand_auroc_high_medium"] = float(roc_auc_score(hm["label"], hm["score"]))
    return out


def write_eval(run_dir: Path, pred: pd.DataFrame, extra: dict | None = None) -> dict:
    pred.to_csv(run_dir / "predictions_best.csv", index=False)
    res = {**(extra or {}), **evaluate(pred)}
    (run_dir / "eval_best.json").write_text(json.dumps(res, indent=1, default=float))
    return res
