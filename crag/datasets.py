"""Torch datasets over the pseudolabelled blocks (pretraining) - OpenPoints-style dicts.

Every item is ``{"pos": (N, 3) float32, "x": (N, C) float32, "y": (N,) int64}``
with exactly ``num_points`` points, which is what OpenPoints ``BaseSeg``
expects (the trainer transposes ``x`` to (B, C, N)).

V4.1 survey-aware augmentations (all applied *before* ``resample_keep`` so
channels stay 1-to-1 aligned and padding duplicates never split into synthetic
micro-clusters):
* ``jitter_m``: pre-resample 3D coordinate jitter in metres;
* ``voxel_aug``: random coarser voxel thinning (simulates sparser LiDAR surveys);
* ``thin``: random point dropout (``thin_own: True`` thins the labelled strip
  homogeneously with the wall, keeping >= ``min_own`` points);
* ``patch_drop``: 3D spherical occlusion cutouts (tree canopy / overhang shadows);
* ``feat_aug``: mild surface-channel Gaussian noise + ``intensity_rank`` dropout;
* ``CragPointCloudScaling``: scales ``hag`` (and ``wall_dist``) consistently with ``pos``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from crag import registry
from crag.channels import read_channels_json
from crag.paths import AREAS_JSON, HELDOUT_REGIONS_JSON, PRETRAIN_DIR, add_import_paths
from crag.pseudolabels import CLASSES, IGNORE

add_import_paths()
from openpoints.transforms import build_transforms_from_cfg  # noqa: E402

import crag.models  # noqa: E402,F401  (registers PointCloudRotationZ, PointCloudMirrorXY, CragPointCloudScaling)

log = logging.getLogger(__name__)

FEATURE_DIMS = {"pos": 3, "heights": 1, "intensity": 1, "hag": 1, "vert": 1, "planarity": 1, "ret_pos": 1, "single": 1, "wall_dist": 1, "intensity_rank": 1}
DERIVED_KEYS = {"pos", "heights", "intensity_rank"}


def feature_dim(feature_keys: str) -> int:
    return sum(FEATURE_DIMS[k.strip()] for k in feature_keys.split(","))


@dataclass
class BlockSpec:
    num_points: int = 4096
    voxel_m: float = 0.25
    coord_scale: float = 0.067
    feature_keys: str = "hag,vert,planarity,ret_pos,single"


def load_heldout_regions(path: Path = HELDOUT_REGIONS_JSON) -> list[dict]:
    if not Path(path).exists():
        return []
    return json.loads(Path(path).read_text()).get("regions", [])


def drop_heldout(index: pd.DataFrame, regions: list[dict]) -> pd.DataFrame:
    """Remove blocks whose centre falls in a held-out lon/lat bbox (fine-tune test crags)."""
    if not regions or index.empty:
        return index
    keep = np.ones(len(index), bool)
    for r in regions:
        x0, y0, x1, y1 = r["bbox"]
        keep &= ~(index["lon"].between(x0, x1) & index["lat"].between(y0, y1))
    if (~keep).any():
        log.info("dropped %d blocks inside %d held-out regions", (~keep).sum(), len(regions))
    return index[keep].reset_index(drop=True)


def load_block_index(
    splits: dict[str, list[str]] | None = None,
    registry_path: Path = AREAS_JSON,
    split_mode: str = "area",
    val_tile_frac: float = 0.1,
    test_tile_frac: float = 0.1,
    areas: list[str] | None = None,
    include_holdout: bool = False,
) -> pd.DataFrame:
    """All blocks of processed areas, with a ``split`` column."""
    reg = registry.load(registry_path)
    frames = []
    for a in registry.areas(reg, areas):
        if a.get("split") == "holdout" and not include_holdout:
            continue
        p = PRETRAIN_DIR / a["slug"] / "index.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue
        if split_mode == "area":
            df["split"] = a.get("split", "train")
        elif split_mode == "tile":
            u = df["tile"].map(lambda t, s=a["slug"]: registry.stable_fraction(f"{s}/{t}"))
            df["split"] = np.where(u < test_tile_frac, "test", np.where(u < test_tile_frac + val_tile_frac, "val", "train"))
        else:
            raise ValueError(split_mode)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no processed areas under {PRETRAIN_DIR} - run scripts/s1_pseudolabel.py")
    index = pd.concat(frames, ignore_index=True)
    index = drop_heldout(index, load_heldout_regions())
    if splits:
        for split, slugs in splits.items():
            index.loc[index["slug"].isin(slugs), "split"] = split
    return index


class _Memmaps:
    """Lazily opened, per-worker memory maps of block arrays."""

    def __init__(self, root: Path):
        self.root = root
        self._open: dict[tuple[str, str], tuple] = {}

    def get(self, slug: str, tile: str):
        key = (slug, tile)
        if key not in self._open:
            d = self.root / slug / "blocks"
            self._open[key] = tuple(np.load(d / f"{tile}.{k}.npy", mmap_mode="r") for k in ("points", "labels", "feat"))
            if len(self._open) > 512:
                self._open.pop(next(iter(self._open)))
        return self._open[key]


def _ensure_min_own(keep: np.ndarray, own: np.ndarray, min_own: int, rng: np.random.Generator) -> np.ndarray:
    """Guarantee at least ``min_own`` labelled points survive a spatial subsampling mask."""
    if not own.any() or min_own <= 0:
        return keep
    kept_own = int((keep & own).sum())
    target = min(int(own.sum()), int(min_own))
    if kept_own < target:
        dropped_own = np.flatnonzero(own & ~keep)
        restore = rng.choice(dropped_own, size=target - kept_own, replace=False)
        keep = keep.copy()
        keep[restore] = True
    return keep


def _coarse_voxel_mask(local: np.ndarray, voxel_m: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask keeping one random representative per ``voxel_m`` cube."""
    n = len(local)
    if n == 0 or voxel_m <= 0:
        return np.ones(n, bool)
    perm = rng.permutation(n)
    origin = local.min(axis=0)
    keys = np.floor((local[perm] - origin) / voxel_m).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    keep = np.zeros(n, bool)
    keep[perm[first]] = True
    return keep


def _patch_cutout_mask(local: np.ndarray, n_patches: int, radius_m: float | tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Boolean mask dropping points inside ``n_patches`` random 3D spheres."""
    n = len(local)
    if n == 0 or n_patches <= 0:
        return np.ones(n, bool)
    keep = np.ones(n, bool)
    r_lo, r_hi = (float(radius_m[0]), float(radius_m[1])) if isinstance(radius_m, (list, tuple)) else (float(radius_m), float(radius_m))
    centres = local[rng.choice(n, size=min(n_patches, n), replace=False)]
    for c in centres:
        rad = rng.uniform(r_lo, r_hi)
        d2 = ((local - c) ** 2).sum(axis=1)
        keep &= d2 > rad * rad
    return keep


class BlockDataset(Dataset):
    """Blocks of one split, from a block index (pretraining or fine-tuning layout)."""

    def __init__(
        self,
        index: pd.DataFrame,
        spec: BlockSpec,
        transforms_cfg=None,
        train: bool = True,
        root: Path = PRETRAIN_DIR,
        class_names=CLASSES,
        oversample: dict | None = None,
        label_map: dict | None = None,
        center_codes: tuple[int, ...] | None = None,
        window: dict | None = None,
        thin: dict | None = None,
        sample_weights_per_point: bool = False,
        voxel_aug: dict | None = None,
        patch_drop: dict | None = None,
        jitter_m: dict | None = None,
        feat_aug: dict | None = None,
        aux_cylinder_weight: float = 0.3,
        corruption: dict | None = None,
    ):
        self.index = index.reset_index(drop=True)
        self.spec = spec
        self.train = train
        self.transforms_cfg = transforms_cfg
        self.transform = build_transforms_from_cfg("train" if train else "val", transforms_cfg) if transforms_cfg else None
        self.maps = _Memmaps(Path(root))
        self.keys = [k.strip() for k in spec.feature_keys.split(",")]
        self.class_names = list(class_names)
        self.oversample = dict(oversample or {})
        self.lut = None
        if label_map:
            self.lut = np.arange(-128, 128, dtype=np.int64)
            for k, v in label_map.items():
                self.lut[int(k) + 128] = int(v)
        self.center_codes = center_codes
        self.thin = dict(thin) if (thin and train and float(thin.get("prob", 0)) > 0) else None
        self.voxel_aug = dict(voxel_aug) if (voxel_aug and train and float(voxel_aug.get("prob", 0)) > 0) else None
        self.patch_drop = dict(patch_drop) if (patch_drop and train and float(patch_drop.get("prob", 0)) > 0) else None
        self.jitter_m = dict(jitter_m) if (jitter_m and train and float(jitter_m.get("sigma", 0)) > 0) else None
        self.feat_aug = dict(feat_aug) if (feat_aug and train) else None
        self.aux_cylinder_weight = float(aux_cylinder_weight)
        self.corruption = dict(corruption) if corruption else None
        self.point_weights = sample_weights_per_point
        stored = read_channels_json(Path(root))
        self.stored = stored if stored is not None else ("intensity",)
        missing = [k for k in self.keys if k not in DERIVED_KEYS and k not in self.stored]
        if "intensity_rank" in self.keys and "intensity" not in self.stored:
            missing.append("intensity")
        if missing:
            raise ValueError(f"feature keys {missing} are not stored under {root} (stored: {self.stored}) - rebuild the blocks with channels")
        self.window = dict(window) if (window and train) else None
        if self.window:
            bs = float(self.window.get("block_size_m", 20.0))
            self.window["block_size_m"] = bs
            gx = np.floor(self.index["cx"].to_numpy() / bs).astype(np.int64)
            gy = np.floor(self.index["cy"].to_numpy() / bs).astype(np.int64)
            self._grid = {(sl, a, b): k for k, (sl, a, b) in enumerate(zip(self.index["slug"], gx, gy))}
            self._gxy = np.stack([gx, gy], 1)

    def __len__(self) -> int:
        return len(self.index)

    def sample_weights(self) -> np.ndarray:
        """Per-block sampling weight: 1 + sum of weights of the rare classes it contains."""
        w = np.ones(len(self.index))
        for c, extra in self.oversample.items():
            w += float(extra) * (self.index[f"n_{c}"].to_numpy() > 0)
        return w

    def class_counts(self) -> np.ndarray:
        return self.index[[f"n_{c}" for c in self.class_names]].sum().to_numpy(dtype=np.float64)

    def get_view(self, i: int, rng: np.random.Generator, tta_spec: dict | None = None) -> dict:
        """Build item ``i`` using an explicit RNG and optional TTA geometric view spec."""
        local, raw, feat = self._window(i, rng) if self.window else self._block(i)
        if feat.ndim == 1:
            feat = feat[:, None]
        own = np.isin(raw, self.center_codes) if self.center_codes is not None else np.zeros(len(raw), bool)

        # --- Training spatial augmentations (before resample_keep) ---
        if self.voxel_aug is not None and rng.random() < float(self.voxel_aug.get("prob", 0.5)):
            v_lo, v_hi = self.voxel_aug.get("range_m", [0.28, 0.55])
            keep = _coarse_voxel_mask(local, float(rng.uniform(float(v_lo), float(v_hi))), rng)
            keep = _ensure_min_own(keep, own, int(self.voxel_aug.get("min_own", 8)), rng)
            if keep.sum() >= 64:
                local, raw, feat, own = local[keep], raw[keep], feat[keep], own[keep]

        if self.thin is not None and rng.random() < float(self.thin.get("prob", 0.5)):
            frac = rng.uniform(float(self.thin.get("min_frac", 0.0)), float(self.thin.get("max_frac", 0.4)))
            keep = rng.random(len(raw)) >= frac
            if bool(self.thin.get("thin_own", False)):
                keep = _ensure_min_own(keep, own, int(self.thin.get("min_own", 8)), rng)
            else:
                keep |= own  # legacy V4 behaviour: labelled points never dropped
            if keep.sum() >= 64:
                local, raw, feat, own = local[keep], raw[keep], feat[keep], own[keep]

        if self.patch_drop is not None and rng.random() < float(self.patch_drop.get("prob", 0.5)):
            n_lo, n_hi = self.patch_drop.get("n_patches", [1, 3])
            np_k = int(rng.integers(int(n_lo), int(n_hi) + 1))
            keep = _patch_cutout_mask(local, np_k, self.patch_drop.get("radius_m", [1.0, 2.5]), rng)
            keep = _ensure_min_own(keep, own, int(self.patch_drop.get("min_own", 8)), rng)
            if keep.sum() >= 64:
                local, raw, feat, own = local[keep], raw[keep], feat[keep], own[keep]

        if self.jitter_m is not None:
            sig = float(self.jitter_m.get("sigma", 0.04))
            clp = float(self.jitter_m.get("clip", 0.15))
            local = local + np.clip(rng.normal(0.0, sig, size=local.shape), -clp, clp).astype(np.float32)

        # --- Deterministic test-time corruption benchmark support (Experiment 3) ---
        extra_scale = 1.0
        extra_rot = None
        if self.corruption is not None:
            crng = np.random.default_rng(i + 100_003)
            kind = self.corruption["kind"]
            if kind == "drop_global":
                keep = crng.random(len(raw)) >= float(self.corruption["frac"])
                keep = _ensure_min_own(keep, own, 4, crng)
                if keep.sum() >= 32:
                    local, raw, feat, own = local[keep], raw[keep], feat[keep], own[keep]
            elif kind == "voxel":
                keep = _coarse_voxel_mask(local, float(self.corruption["voxel_m"]), crng)
                keep = _ensure_min_own(keep, own, 4, crng)
                if keep.sum() >= 32:
                    local, raw, feat, own = local[keep], raw[keep], feat[keep], own[keep]
            elif kind == "patch_drop":
                keep = _patch_cutout_mask(local, int(self.corruption["n_patches"]), float(self.corruption.get("radius_m", 2.0)), crng)
                keep = _ensure_min_own(keep, own, 4, crng)
                if keep.sum() >= 32:
                    local, raw, feat, own = local[keep], raw[keep], feat[keep], own[keep]
            elif kind == "jitter":
                sig = float(self.corruption["sigma_m"])
                local = local + np.clip(crng.normal(0.0, sig, size=local.shape), -3.0 * sig, 3.0 * sig).astype(np.float32)
            elif kind == "scale":
                extra_scale = float(self.corruption["scale"])
            elif kind == "rotate":
                extra_rot = float(np.radians(float(self.corruption["deg"])))
            else:
                raise ValueError(f"unknown corruption kind {kind!r}")

        sel = resample_keep(own, self.spec.num_points, rng)
        pos = local[sel] * self.spec.coord_scale
        raw = raw[sel]
        y = self.lut[raw + 128] if self.lut is not None else raw
        cols = {k: feat[sel, j] for j, k in enumerate(self.stored)}
        item = make_item(
            pos, y, cols, self.keys, self.transform,
            feat_aug=self.feat_aug, rng=rng, tta_spec=tta_spec,
            extra_scale=extra_scale, extra_rot=extra_rot,
        )
        if self.center_codes is not None:
            c = own[sel]
            item["center"] = torch.from_numpy(c)
            if self.point_weights:
                own_lab = c & (y != IGNORE)
                aux_lab = (~c) & (y != IGNORE)
                if self.train and self.aux_cylinder_weight > 0.0 and aux_lab.any() and own_lab.any():
                    wa = self.aux_cylinder_weight
                    w_arr = np.where(
                        own_lab, (1.0 - wa) / max(int(own_lab.sum()), 1),
                        np.where(aux_lab, wa / max(int(aux_lab.sum()), 1), 0.0),
                    )
                else:
                    w_arr = np.where(own_lab, 1.0 / max(int(own_lab.sum()), 1), 0.0)
                item["w"] = torch.from_numpy(w_arr.astype(np.float32))
        row = self.index.iloc[i]
        if "confidence" in row:
            item["conf"] = torch.tensor(float(row["confidence"]), dtype=torch.float32)
        if "label" in row:
            item["sample_label"] = torch.tensor(int(row["label"]), dtype=torch.long)
        item["index"] = i
        return item

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng(np.random.randint(0, 2**31)) if self.train else np.random.default_rng(i)
        return self.get_view(i, rng)

    def _block(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = self.index.iloc[i]
        pts, labs, feat = self.maps.get(r["slug"], r["tile"])
        a, b = int(r["start"]), int(r["stop"])
        return np.asarray(pts[a:b], np.float32), np.asarray(labs[a:b], np.int64), np.asarray(feat[a:b], np.float32)

    def _window(self, i: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bs = self.window["block_size_m"]
        half = bs / 2
        pts0, lab0, feat0 = self._block(i)
        rock = np.flatnonzero(lab0 == int(self.window.get("rock_class", 3)))
        if len(rock) and rng.random() < float(self.window.get("rock_center_prob", 0.5)):
            ux, uy = pts0[rock[rng.integers(len(rock))], :2]
        else:
            ux, uy = rng.uniform(-half, half, 2)
        r0 = self.index.iloc[i]
        cx0, cy0, z0 = float(r0["cx"]), float(r0["cy"]), float(r0["zmin"])
        gx, gy = self._gxy[i]
        parts = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = i if dx == dy == 0 else self._grid.get((r0["slug"], gx + dx, gy + dy))
                if k is None:
                    continue
                r = self.index.iloc[k]
                ox, oy = float(r["cx"]) - cx0 - ux, float(r["cy"]) - cy0 - uy
                if abs(ox) >= bs or abs(oy) >= bs:
                    continue
                p, lab, f = (pts0, lab0, feat0) if k == i else self._block(k)
                p = p + np.array([ox, oy, float(r["zmin"]) - z0], np.float32)
                m = (np.abs(p[:, 0]) <= half) & (np.abs(p[:, 1]) <= half)
                parts.append((p[m], lab[m], f[m]))
        p = np.concatenate([q[0] for q in parts])
        if len(p) < 64:
            return pts0, lab0, feat0
        p[:, 2] -= p[:, 2].min()
        return p, np.concatenate([q[1] for q in parts]), np.concatenate([q[2] for q in parts])


def resample_keep(keep: np.ndarray, n_out: int, rng: np.random.Generator) -> np.ndarray:
    """``n_out`` indices in random order: every ``keep`` point exactly once (up to ``n_out``),
    the rest filled at random from the other points (with repeats only when there are too few)."""
    n = len(keep)
    must = np.flatnonzero(keep)
    if len(must) >= n_out:
        sel = rng.choice(must, n_out, replace=False)
    else:
        rest = np.flatnonzero(~keep)
        k = n_out - len(must)
        if len(rest) >= k:
            fill = rng.choice(rest, k, replace=False)
        else:
            pool = rest if len(rest) else np.arange(n)
            fill = np.r_[rest, rng.choice(pool, k - len(rest), replace=True)]
        sel = np.r_[must, fill]
    return rng.permutation(sel)


def _tie_averaged_rank01(v: np.ndarray) -> np.ndarray:
    """Tie-averaged rank in [0, 1] without scipy overhead."""
    n = len(v)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = diff[-1] = True
    diff[1:-1] = sv[1:] != sv[:-1]
    starts = np.flatnonzero(diff)
    ranks = np.empty(n, dtype=np.float32)
    # Vectorized segment mean rank
    avg_ranks = 0.5 * (starts[:-1] + starts[1:] - 1).astype(np.float32) / float(n - 1)
    counts = np.diff(starts)
    ranks[order] = np.repeat(avg_ranks, counts)
    return ranks


def make_item(
    pos: np.ndarray,
    y: np.ndarray,
    cols,
    keys: list[str],
    transform=None,
    feat_aug: dict | None = None,
    rng: np.random.Generator | None = None,
    tta_spec: dict | None = None,
    extra_scale: float = 1.0,
    extra_rot: float | None = None,
) -> dict:
    """Augment ``pos`` with OpenPoints transforms, then assemble the feature tensor in ``keys`` order."""
    if not isinstance(cols, dict):
        cols = {"intensity": np.asarray(cols).reshape(-1)}
    data = {"pos": pos, "y": y}
    if transform is not None:
        data = transform(data)
    else:
        data = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in data.items()}
    p = data["pos"].float()
    scale_factor = float(data.get("_scale_factor", 1.0))

    # Deterministic TTA or corruption transforms applied cleanly after XYZAlign
    if tta_spec is not None:
        if tta_spec.get("mirror", False):
            p = p.clone()
            p[:, 0] = -p[:, 0]
        sc = float(tta_spec.get("scale", 1.0))
        if sc != 1.0:
            p = p * sc
            scale_factor *= sc
        ang = float(tta_spec.get("angle", 0.0))
        if ang != 0.0:
            c, s = float(np.cos(ang)), float(np.sin(ang))
            rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=p.dtype, device=p.device)
            p = p @ rot.T
    if extra_scale != 1.0:
        p = p * extra_scale
        # Note: corruption 'scale' intentionally tests uncoupled or coupled? In Exp 3 scale corruption tests geometry shift;
        # keep hag unscaled on pure corruption unless coupled
    if extra_rot is not None and extra_rot != 0.0:
        c, s = float(np.cos(extra_rot)), float(np.sin(extra_rot))
        rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=p.dtype, device=p.device)
        p = p @ rot.T

    sig_f = float(feat_aug.get("jitter_sigma", 0.0)) if feat_aug else 0.0
    int_drop_p = float(feat_aug.get("intensity_drop_prob", 0.0)) if feat_aug else 0.0
    drop_int = bool(int_drop_p > 0.0 and rng is not None and rng.random() < int_drop_p)

    feats = []
    for k in keys:
        if k == "pos":
            feats.append(p)
        elif k == "heights":
            feats.append(p[:, 2:3] - p[:, 2:3].min())
        elif k == "intensity_rank":
            if drop_int:
                r = np.full(len(p), 0.5, dtype=np.float32)
            else:
                v = np.asarray(cols["intensity"], np.float32)
                r = _tie_averaged_rank01(v)
                if sig_f > 0.0 and rng is not None:
                    r = np.clip(r + rng.normal(0.0, sig_f, size=r.shape).astype(np.float32), 0.0, 1.0)
            feats.append(torch.from_numpy(r).reshape(-1, 1))
        elif k in FEATURE_DIMS and k in cols:
            arr = np.asarray(cols[k], np.float32).copy()
            if k == "hag" and scale_factor != 1.0:
                arr = np.clip(arr * scale_factor, -0.1, 3.0)
            elif k == "wall_dist" and scale_factor != 1.0:
                arr = np.clip(arr * scale_factor, 0.0, 2.0)
            if sig_f > 0.0 and rng is not None and k in ("hag", "vert", "planarity", "wall_dist"):
                arr = arr + rng.normal(0.0, sig_f, size=arr.shape).astype(np.float32)
                lo, hi = (-0.1, 3.0) if k == "hag" else ((0.0, 2.0) if k == "wall_dist" else (0.0, 1.0))
                arr = np.clip(arr, lo, hi)
            feats.append(torch.from_numpy(arr).reshape(-1, 1))
        else:
            raise KeyError(f"unknown or unavailable feature key {k!r}")
    return {"pos": p.contiguous(), "x": torch.cat(feats, 1).contiguous(), "y": data["y"].long()}


def weighted_sampler(ds: BlockDataset, num_samples: int, seed: int) -> WeightedRandomSampler:
    g = torch.Generator()
    g.manual_seed(seed)
    w = torch.as_tensor(ds.sample_weights(), dtype=torch.double)
    return WeightedRandomSampler(w, num_samples=num_samples, replacement=True, generator=g)


def ignore_index() -> int:
    return IGNORE
