"""Saliency maps for the 2D models: which parts of the input image drive the score.

All methods explain the model's *logit* (the number before the sigmoid) for a
normalised input ``x`` of shape (B, C, k, k), i.e. the output of
:class:`crag.model2d_train.InputPipeline` (gradient channels, already cut to
the crop). Zero in that input is flat ground (zero gradient), so "flat" is the
natural reference for occlusion and integrated gradients.

* :func:`occlusion`: flatten a square patch, see how much the logit drops.
* :func:`integrated_gradients`: walk from flat ground to the real image and
  add up the gradient along the way (Sundararajan et al. 2017).
* :func:`smoothgrad`: gradient of the logit, averaged over noisy copies of the
  input (Smilkov et al. 2017).

Summaries (:func:`radial_share`, :func:`uphill_share`) turn a map into a few
numbers that can be averaged over many samples, and :func:`randomized_copy`
gives the weight-randomisation sanity check (Adebayo et al. 2018).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy import ndimage, stats
from torch import nn

Logit = nn.Module  # maps (B, C, k, k) -> (B,) logits


# ---------------------------------------------------------------------------
# attribution methods
# ---------------------------------------------------------------------------
@torch.no_grad()
def occlusion(f: Logit, x: torch.Tensor, patch: int, stride: int, batch: int = 512) -> torch.Tensor:
    """(B, k, k) per-pixel mean logit drop when a ``patch`` x ``patch`` square covering it is set to 0 (flat).

    Patches slide by ``stride`` pixels; the last position is moved in so the
    right / bottom edge is always covered. Positive = flattening that area lowers
    the score, i.e. the area's slopes push the score up.
    """
    b, c, k, _ = x.shape
    starts = list(range(0, k - patch + 1, stride))
    if starts[-1] != k - patch:
        starts.append(k - patch)
    pos = [(i, j) for i in starts for j in starts]
    base = f(x).float()
    total = torch.zeros(b, k, k, device=x.device)
    count = torch.zeros(k, k, device=x.device)
    for s in range(0, len(pos), max(1, batch // b)):
        chunk = pos[s : s + max(1, batch // b)]
        xs = x.unsqueeze(0).repeat(len(chunk), 1, 1, 1, 1)  # (P, B, C, k, k)
        for p, (i, j) in enumerate(chunk):
            xs[p, :, :, i : i + patch, j : j + patch] = 0
        drop = base.unsqueeze(0) - f(xs.flatten(0, 1)).float().view(len(chunk), b)  # (P, B)
        for p, (i, j) in enumerate(chunk):
            total[:, i : i + patch, j : j + patch] += drop[p][:, None, None]
            count[i : i + patch, j : j + patch] += 1
    return total / count


def _grad(f: Logit, x: torch.Tensor) -> torch.Tensor:
    x = x.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(f(x).float().sum(), x)
    return g


def integrated_gradients(f: Logit, x: torch.Tensor, steps: int = 32, baseline: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(attribution (B, C, k, k), completeness error (B,)), from ``baseline`` (default: zeros = flat ground).

    Midpoint rule with ``steps`` points. The attributions should add up to
    f(x) - f(baseline); the second output is the difference, a check on ``steps``.
    """
    base = torch.zeros_like(x) if baseline is None else baseline
    total = torch.zeros_like(x)
    for a in (torch.arange(steps, dtype=x.dtype) + 0.5) / steps:
        total += _grad(f, base + a * (x - base))
    attr = (x - base) * total / steps
    with torch.no_grad():
        err = attr.flatten(1).sum(1) - (f(x).float() - f(base).float())
    return attr, err


def smoothgrad(f: Logit, x: torch.Tensor, n: int = 32, sigma_frac: float = 0.15, gen: torch.Generator | None = None) -> torch.Tensor:
    """(B, C, k, k) gradient of the logit averaged over ``n`` copies of ``x`` plus Gaussian noise.

    Noise standard deviation = ``sigma_frac`` x (max - min) of each sample's input.
    """
    span = (x.flatten(1).max(1).values - x.flatten(1).min(1).values).view(-1, 1, 1, 1)
    total = torch.zeros_like(x)
    for _ in range(n):
        noise = torch.randn(x.shape, generator=gen, dtype=x.dtype).to(x.device)
        total += _grad(f, x + sigma_frac * span * noise)
    return total / n


def magnitude(a: torch.Tensor | np.ndarray) -> np.ndarray:
    """Per-pixel size of an attribution: |a| for (B, k, k), sum of |a| over channels for (B, C, k, k)."""
    a = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
    a = np.abs(a)
    return a.sum(1) if a.ndim == 4 else a


# ---------------------------------------------------------------------------
# geometry of a crop
# ---------------------------------------------------------------------------
def pixel_offsets(k: int, res_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(east, north) offsets in metres of each pixel centre from the crop centre, each (k, k); row 0 = north."""
    c = (np.arange(k) + 0.5 - k / 2) * res_m
    east, south = np.meshgrid(c, c)
    return east, -south


def radial_share(m: np.ndarray, res_m: float, radii: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """(share of each map's total within each radius (B, R), share of the area within it (R,))."""
    e, n = pixel_offsets(m.shape[-1], res_m)
    d = np.hypot(e, n)
    tot = m.sum((1, 2))
    tot = np.where(tot > 0, tot, 1.0)
    share = np.stack([m[:, d <= r].sum(1) / tot for r in radii], 1)
    return share, np.array([(d <= r).mean() for r in radii])


def uphill_direction(dem: np.ndarray, res_m: float, sigma_m: float = 2.0, radius_m: float = 2.5) -> np.ndarray:
    """(B, 2) unit (east, north) direction of steepest rise around the centre of north-up height images (B, n, n).

    Heights are smoothed with a Gaussian of standard deviation ``sigma_m``, then
    the gradient is averaged over the pixels within ``radius_m`` of the centre.
    Use the whole stored image, so the smoothing has real heights at the crop edge.
    Flat ground gives (0, 0).
    """
    sm = ndimage.gaussian_filter(dem.astype(np.float64), sigma=(0, sigma_m / res_m, sigma_m / res_m), mode="nearest")
    d_row, d_col = np.gradient(sm, res_m, axis=(-2, -1))
    e, n = pixel_offsets(dem.shape[-1], res_m)
    near = np.hypot(e, n) <= radius_m
    u = np.stack([d_col[:, near].mean(1), -d_row[:, near].mean(1)], 1)
    norm = np.linalg.norm(u, axis=1, keepdims=True)
    return np.where(norm > 0, u / np.where(norm > 0, norm, 1.0), 0.0)


def uphill_mask(u: np.ndarray, k: int, res_m: float) -> np.ndarray:
    """(B, k, k) True for pixels on the uphill side of the line through the centre at right angles to ``u``."""
    e, n = pixel_offsets(k, res_m)
    return (e[None] * u[:, 0, None, None] + n[None] * u[:, 1, None, None]) > 0


def uphill_share(m: np.ndarray, u: np.ndarray, res_m: float) -> np.ndarray:
    """(B,) share of each map's total on the uphill half (0.5 = no preference)."""
    up = uphill_mask(u, m.shape[-1], res_m)
    tot = m.sum((1, 2))
    return (m * up).sum((1, 2)) / np.where(tot > 0, tot, 1.0)


def to_uphill_frame(m: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(B, k, k) maps turned so each sample's uphill direction points to the top of the image (north).

    Bilinear resampling about the crop centre; pixels from outside the crop are 0.
    """
    t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[:, None]
    ang = torch.from_numpy(np.arctan2(u[:, 0], u[:, 1]).astype(np.float32))  # uphill angle clockwise from north
    c, s = torch.cos(ang), torch.sin(ang)
    # output pixel (x right, y down, normalised) -> input: rotate the "up" axis onto the uphill direction
    theta = torch.stack([torch.stack([c, -s, torch.zeros_like(c)], 1), torch.stack([s, c, torch.zeros_like(c)], 1)], 1)
    grid = torch.nn.functional.affine_grid(theta, t.shape, align_corners=False)
    return torch.nn.functional.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0].numpy()


def rank_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(B,) Spearman correlation between two sets of maps, sample by sample."""
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        x, y = a[i].ravel(), b[i].ravel()
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            out[i] = stats.spearmanr(x, y).statistic
    return out


# ---------------------------------------------------------------------------
# sanity check
# ---------------------------------------------------------------------------
def randomized_copy(model: nn.Module, seed: int = 0) -> nn.Module:
    """A copy of ``model`` with every layer re-initialised (fresh random weights, batch-norm statistics reset)."""
    m = copy.deepcopy(model)
    torch.manual_seed(seed)
    for mod in m.modules():
        if hasattr(mod, "reset_parameters") and mod is not m:
            mod.reset_parameters()
        if hasattr(mod, "reset_running_stats"):
            mod.reset_running_stats()
    return m


def angle_deg(u: np.ndarray) -> np.ndarray:
    """Compass bearing (degrees clockwise from north) of (east, north) vectors."""
    return np.degrees(np.arctan2(u[:, 0], u[:, 1])) % 360


__all__ = ["occlusion", "integrated_gradients", "smoothgrad", "magnitude", "pixel_offsets", "radial_share", "uphill_direction",
           "uphill_mask", "uphill_share", "to_uphill_frame", "rank_corr", "randomized_copy", "angle_deg"]
