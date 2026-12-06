"""OpenPoints models with a swappable head: build, load pretrained weights, freeze, save.

Every model is an OpenPoints ``BaseSeg`` = ``encoder`` (the convolutional
backbone: set-abstraction / InvResMLP stages) + ``decoder`` (feature
propagation back to every point) + ``head`` (per-point classifier). The
pretraining head predicts the 4 pseudolabel classes; fine-tuning throws it
away and attaches a fresh head with its own class count. Checkpoints store
the three parts separately (``encoder``/``decoder``/``head``) as well as the
full state, so a backbone can be reused without the head.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from crag.paths import PROJECT_DIR, add_import_paths

add_import_paths()
from openpoints.models import build_model_from_cfg  # noqa: E402
from openpoints.transforms import DataTransforms  # noqa: E402

log = logging.getLogger(__name__)

PARTS = ("encoder", "decoder", "head")


def _contiguous_grouping() -> None:
    """OpenPoints' grouping op asserts contiguous inputs; with a single input channel the
    stem convolution can return a non-contiguous tensor. Make them contiguous first."""
    import openpoints.models.layers.group as G

    if getattr(G.grouping_operation, "_crag_wrapped", False):
        return
    orig = G.grouping_operation

    def grouping_operation(features, idx):
        return orig(features.contiguous(), idx.contiguous())

    grouping_operation._crag_wrapped = True
    G.grouping_operation = grouping_operation


_contiguous_grouping()


# Python >= 3.10 removed collections.Iterable, which OpenPoints' PointCloudRotation
# uses; this is the z-only rotation airborne LiDAR needs anyway (gravity stays down).
@DataTransforms.register_module()
class PointCloudRotationZ:
    def __init__(self, **kwargs):
        pass

    def __call__(self, data):
        pos = data["pos"]
        theta = float(data["_tta_angle"]) if "_tta_angle" in data else torch.rand(1).item() * 2 * torch.pi
        c, s = torch.cos(torch.tensor(theta, dtype=pos.dtype)), torch.sin(torch.tensor(theta, dtype=pos.dtype))
        rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=pos.dtype, device=pos.device)
        data["pos"] = pos @ rot.T
        return data


@DataTransforms.register_module()
class PointCloudMirrorXY:
    """Horizontal reflection (x -> -x) preserving gravity/slopes; generates full O(2) with Z-rotation."""

    def __init__(self, mirror_prob: float = 0.5, **kwargs):
        self.prob = float(mirror_prob)

    def __call__(self, data):
        flip = bool(data["_tta_mirror"]) if "_tta_mirror" in data else (torch.rand(1).item() < self.prob)
        if flip:
            pos = data["pos"].clone()
            pos[:, 0] = -pos[:, 0]
            data["pos"] = pos
        return data


@DataTransforms.register_module()
class CragPointCloudScaling:
    """Isotropic 3D scaling that also records ``_scale_factor`` so metric channels (e.g. ``hag``)
    scale consistently with ``pos`` in ``crag.datasets.make_item``."""

    def __init__(self, scale=(0.9, 1.1), **kwargs):
        self.scale_min, self.scale_max = float(scale[0]), float(scale[1])

    def __call__(self, data):
        pos = data["pos"]
        if "_tta_scale" in data:
            s = float(data["_tta_scale"])
        else:
            s = float(torch.rand(1).item() * (self.scale_max - self.scale_min) + self.scale_min)
        data["pos"] = pos * s
        data["_scale_factor"] = s
        return data


def build_model(model_cfg) -> nn.Module:
    model = build_model_from_cfg(model_cfg)
    missing = [p for p in PARTS if not hasattr(model, p)]
    if missing:
        raise ValueError(f"expected an OpenPoints BaseSeg with {PARTS}; missing {missing}")
    return model


def _expand_feature_keys(feature_keys: str | None) -> list[str] | None:
    if not feature_keys:
        return None
    out = []
    for raw in str(feature_keys).split(","):
        k = raw.strip()
        if not k:
            continue
        if k == "pos":
            out.extend(["pos_x", "pos_y", "pos_z"])
        else:
            out.append(k)
    return out or None


def _warm_adapt_conv(w_src: torch.Tensor, w_dst: torch.Tensor, src_ch: list[str], dst_ch: list[str], init_std: float = 0.01) -> torch.Tensor | None:
    """Surgically copy matching feature-channel (and 3D offset / decoder skip) slices from ``w_src``
    into a newly-sized ``w_dst`` tensor; small-init newly added channels so downstream norms stay aligned."""
    if w_src.ndim != w_dst.ndim or w_src.shape[0] != w_dst.shape[0] or w_src.shape[2:] != w_dst.shape[2:]:
        return None
    in_s, in_d = w_src.shape[1], w_dst.shape[1]
    cs, cd = len(src_ch), len(dst_ch)
    g = torch.Generator().manual_seed(0)
    out = torch.randn(w_dst.shape, generator=g, dtype=torch.float32) * init_std
    out = out.to(dtype=w_dst.dtype, device=w_dst.device)
    src = w_src.to(dtype=w_dst.dtype, device=w_dst.device)

    if in_s == cs and in_d == cd:  # PointNeXt stem: [C]
        off_s = off_d = 0
    elif in_s == 3 + cs and in_d == 3 + cd:  # PointNet++ SA0: [dx, dy, dz, C]
        out[:, :3] = src[:, :3]
        off_s = off_d = 3
    elif (in_s - cs) == (in_d - cd) and (in_s - cs) > 0:  # PointNet++ FP0: [C, skip_interpolated...]
        out[:, cd:] = src[:, cs:]
        off_s = off_d = 0
    else:
        return None

    for jd, ch in enumerate(dst_ch):
        if ch in src_ch:
            js = src_ch.index(ch)
            out[:, off_d + jd] = src[:, off_s + js]
    return out


def _conv_block_prefix(param_key: str) -> str:
    """``a.b.convs.0.0.weight`` -> ``a.b.convs.0.`` (covers both Conv ``.0`` and BatchNorm ``.1``)."""
    toks = param_key.split(".")
    if len(toks) >= 3 and toks[-1] in ("weight", "bias") and toks[-2].isdigit():
        return ".".join(toks[:-2]) + "."
    return ".".join(toks[:-1]) + "."


def _load_ckpt_and_meta(path: Path) -> tuple[dict, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt.get("cfg", {}) if isinstance(ckpt, dict) and isinstance(ckpt.get("cfg"), dict) else {}
    if isinstance(ckpt, dict) and ("model" in ckpt or "state_dict" in ckpt):
        sd = ckpt.get("model", ckpt.get("state_dict"))
    elif isinstance(ckpt, dict) and any(isinstance(ckpt.get(p), dict) for p in PARTS):
        sd = {f"{p}.{k}": v for p in PARTS if isinstance(ckpt.get(p), dict) for k, v in ckpt[p].items()}
    else:
        sd = ckpt
    return {k.removeprefix("module."): v for k, v in sd.items() if torch.is_tensor(v)}, meta


def load_pretrained(
    model: nn.Module,
    path: str | Path,
    parts: tuple[str, ...] = ("encoder", "decoder"),
    strict_shapes: bool = False,
    target_feature_keys: str | None = None,
    warm_adapt: bool = True,
) -> dict:
    """Copy matching tensors of ``parts`` from a checkpoint (OpenPoints or ours).

    When ``in_channels`` changes:
    * if ``warm_adapt`` and both source and target ``feature_keys`` are known, shared feature
      slices (plus 3D relative-offset and FP skip weights) are copied into the first layer;
    * otherwise, sibling bias/BatchNorm stats of a shape-mismatched conv block are also skipped
      so random conv weights never pair with stale BatchNorm statistics;
    * adapted/rebuilt first-layer blocks are recorded on ``model._adapted_prefixes`` so
      ``set_frozen`` and ``param_groups`` keep them trainable at head LR even when ``encoder`` is frozen.
    """
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_DIR / path
    sd, meta = _load_ckpt_and_meta(path)
    src_ch = _expand_feature_keys((meta.get("dataset") or {}).get("feature_keys")) if meta else None
    dst_ch = _expand_feature_keys(target_feature_keys)

    own = model.state_dict()
    wanted = {k: v for k, v in sd.items() if k.split(".")[0] in parts}
    mismatched = sorted(k for k in wanted if k in own and own[k].shape != wanted[k].shape)
    if strict_shapes and mismatched:
        raise ValueError(f"shape mismatch loading {path}: {mismatched[:5]}")

    loaded = {k: v for k, v in wanted.items() if k in own and own[k].shape == v.shape}
    warm_adapted, skipped_siblings, adapted_prefixes = [], [], set()

    for k in mismatched:
        if k.startswith("head."):
            continue
        pref = _conv_block_prefix(k)
        adapted_prefixes.add(pref)
        adapted = _warm_adapt_conv(wanted[k], own[k], src_ch, dst_ch) if (warm_adapt and src_ch and dst_ch) else None
        if adapted is not None:
            loaded[k] = adapted
            warm_adapted.append(k)
        else:
            # Drop stale bias / BatchNorm stats from the same conv block when conv weights start random
            for sib in list(loaded):
                if sib.startswith(pref):
                    loaded.pop(sib)
                    skipped_siblings.append(sib)

    model.load_state_dict(loaded, strict=False)
    model._adapted_prefixes = tuple(sorted(adapted_prefixes))
    report = {
        "path": str(path),
        "parts": list(parts),
        "loaded": len(loaded),
        "mismatched": mismatched,
        "warm_adapted": warm_adapted,
        "skipped_siblings": sorted(skipped_siblings),
        "adapted_prefixes": list(model._adapted_prefixes),
        "not_in_checkpoint": sorted(k for k in own if k.split(".")[0] in parts and k not in sd),
    }
    log.info(
        "pretrained %s: loaded %d tensors (%d shape-mismatched [%d warm-adapted, %d stale-norm skipped], %d missing)",
        path.name, len(loaded), len(mismatched), len(warm_adapted), len(skipped_siblings), len(report["not_in_checkpoint"]),
    )
    return report


# tensors whose input size depends on the number of feature channels
FIRST_LAYER_PREFIXES = ("encoder.encoder.0.",)  # PointNeXt-S stem; PointNet++ first SA conv (+ MSG branches)
# PointNeXt-S: the stem; PointNet++ (incl. MSG): the first set-abstraction convolution and the
# last decoder step, which concatenates the raw input features back in
FIRST_LAYER_PATTERNS = (
    "encoder.encoder.0.",
    "encoder.SA_modules.0.local_aggregations.0.SA_CONFIG_operator.convs.0.",
    "encoder.SA_modules.0.local_aggregations.1.SA_CONFIG_operator.convs.0.",
    "decoder.FP_modules.0.convs.0.",
)


def check_first_layer_only(report: dict | None) -> None:
    """After a channel change only the first layer may fail to load; anything else is an architecture mismatch."""
    if not report:
        return
    bad = [k for k in report["mismatched"] if not k.startswith("head.") and not any(k.startswith(p) for p in FIRST_LAYER_PATTERNS)]
    if bad:
        raise ValueError(f"shape mismatch outside the first layer (architecture mismatch?): {bad[:5]}")
    first = [k for k in report["mismatched"] if not k.startswith("head.")]
    if first:
        log.info("first layer rebuilt/adapted (channel count changed): %s (warm_adapted=%s)", first, report.get("warm_adapted", []))


def _is_adapted_param(full_name: str, model: nn.Module) -> bool:
    prefs = getattr(model, "_adapted_prefixes", ())
    return any(full_name.startswith(p) for p in prefs)


def set_frozen(model: nn.Module, frozen_parts: tuple[str, ...]) -> None:
    """Freeze whole parts (no grads, BatchNorm stats fixed), while keeping any rebuilt/channel-adapted
    first-layer conv+norm blocks trainable so frozen encoders never read random projections."""
    model._frozen_parts = tuple(frozen_parts)
    for p in PARTS:
        for name, prm in getattr(model, p).named_parameters():
            full = f"{p}.{name}"
            prm.requires_grad = (p not in frozen_parts) or _is_adapted_param(full, model)
    apply_bn_freeze(model)


def apply_bn_freeze(model: nn.Module) -> None:
    """Put frozen parts in eval mode (call after every ``model.train()``), keeping adapted stem blocks in train mode."""
    prefs = getattr(model, "_adapted_prefixes", ())
    for p in getattr(model, "_frozen_parts", ()):
        part_mod = getattr(model, p)
        part_mod.eval()
        if prefs:
            for sub_name, sub_mod in part_mod.named_modules():
                full = f"{p}.{sub_name}." if sub_name else f"{p}."
                if any(full.startswith(pr) for pr in prefs):
                    sub_mod.train()


def param_groups(model: nn.Module, lr: float, weight_decay: float, lr_mult: dict | None = None) -> list[dict]:
    """AdamW groups per part, with per-part LR multipliers; no decay on biases / norms.
    Channel-adapted first-layer blocks receive the ``head`` LR multiplier so new channels adapt quickly."""
    lr_mult = lr_mult or {}
    head_m = float(lr_mult.get("head", 1.0))
    groups = []
    adapted_decay, adapted_no_decay = [], []
    for part in PARTS:
        decay, no_decay = [], []
        for name, prm in getattr(model, part).named_parameters():
            if not prm.requires_grad:
                continue
            no_wd = prm.ndim <= 1 or name.endswith(".bias")
            if _is_adapted_param(f"{part}.{name}", model):
                (adapted_no_decay if no_wd else adapted_decay).append(prm)
            else:
                (no_decay if no_wd else decay).append(prm)
        m = float(lr_mult.get(part, 1.0))
        for params, wd in ((decay, weight_decay), (no_decay, 0.0)):
            if params:
                groups.append({"params": params, "lr": lr * m, "base_lr": lr * m, "weight_decay": wd, "part": part})
    for params, wd in ((adapted_decay, weight_decay), (adapted_no_decay, 0.0)):
        if params:
            groups.append({"params": params, "lr": lr * head_m, "base_lr": lr * head_m, "weight_decay": wd, "part": "adapted_stem"})
    return groups


def split_state(model: nn.Module) -> dict:
    return {p: getattr(model, p).state_dict() for p in PARTS}


def count_parameters(model: nn.Module) -> dict:
    return {
        p: (sum(x.numel() for x in getattr(model, p).parameters() if x.requires_grad), sum(x.numel() for x in getattr(model, p).parameters()))
        for p in PARTS
    }
