"""Saliency methods on toy models whose right answer is known (crag.model2d_saliency)."""

import numpy as np
import torch
from torch import nn

from crag import model2d_saliency as sal

K, RES = 24, 0.5


class Linear(nn.Module):
    """logit = sum(w * x): every method has an exact answer."""

    def __init__(self, w):
        super().__init__()
        self.w = nn.Parameter(w)

    def forward(self, x):
        return (x * self.w).flatten(1).sum(1)


def test_integrated_gradients_linear_exact_and_complete():
    torch.manual_seed(0)
    w, x = torch.randn(2, K, K), torch.randn(3, 2, K, K)
    attr, err = sal.integrated_gradients(Linear(w), x, steps=4)
    assert torch.allclose(attr, x * w, atol=1e-5)
    assert err.abs().max() < 1e-3


def test_integrated_gradients_complete_on_nonlinear():
    torch.manual_seed(0)
    f = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.Tanh(), nn.Flatten(), nn.Linear(4 * K * K, 1), nn.Flatten(0))
    x = torch.randn(2, 2, K, K)
    _, err = sal.integrated_gradients(f, x, steps=64)
    assert err.abs().max() < 0.05 * f(x).abs().max()


def test_occlusion_linear_patch_sum():
    # zeroing a patch drops the logit by the patch's sum of w*x; a pixel's value is the mean over the patches covering it
    w = torch.zeros(2, K, K)
    w[:, 10, 10] = 1.0
    x = torch.ones(1, 2, K, K)
    occ = sal.occlusion(Linear(w), x, patch=4, stride=2)[0]
    assert occ[10, 10] == 2.0  # every patch covering (10, 10) removes both channels' contribution
    assert occ[0, 0] == 0.0 and occ[23, 23] == 0.0
    assert (occ > 0).sum() == 36  # pixels sharing a patch with (10, 10): rows / cols 8..13 at stride 2


def test_occlusion_covers_edges_with_odd_stride():
    occ = sal.occlusion(Linear(torch.ones(2, 15, 15)), torch.ones(1, 2, 15, 15), patch=4, stride=2)[0]
    assert (occ > 0).all()


def test_smoothgrad_linear_is_weight():
    torch.manual_seed(0)
    w = torch.randn(2, K, K)
    g = sal.smoothgrad(Linear(w), torch.randn(2, 2, K, K), n=3, gen=torch.Generator().manual_seed(0))
    assert torch.allclose(g, w.expand_as(g), atol=1e-5)


def test_magnitude_channels_and_signs():
    a = torch.tensor([[[[1.0, -2.0]], [[-3.0, 0.5]]]])  # (1, 2, 1, 2)
    np.testing.assert_allclose(sal.magnitude(a), [[[4.0, 2.5]]])
    np.testing.assert_allclose(sal.magnitude(np.array([[[-1.0, 2.0]]])), [[[1.0, 2.0]]])


def test_radial_share_uniform_matches_area():
    m = np.ones((1, K, K))
    share, area = sal.radial_share(m, RES, [1.0, 3.0, 6.0, 9.0])
    np.testing.assert_allclose(share[0], area)
    assert area[-1] == 1.0  # 9 m reaches the corners (8.5 m)


def test_uphill_direction_of_tilted_planes():
    e, n = sal.pixel_offsets(40, RES)
    for bearing in (0, 45, 90, 200):
        b = np.radians(bearing)
        dem = (np.sin(b) * e + np.cos(b) * n)[None] * 0.7 + 3.0  # rises towards ``bearing``
        u = sal.uphill_direction(dem, RES)
        assert abs(sal.angle_deg(u)[0] - bearing) < 1e-6 or abs(sal.angle_deg(u)[0] - bearing) > 360 - 1e-6
    assert (sal.uphill_direction(np.zeros((1, 40, 40)), RES) == 0).all()


def test_uphill_share_half_planes():
    up_north = np.array([[0.0, 1.0]])
    m = np.zeros((1, K, K))
    m[0, : K // 2] = 1.0  # northern half (row 0 = north)
    assert sal.uphill_share(m, up_north, RES)[0] == 1.0
    assert sal.uphill_share(m, -up_north, RES)[0] == 0.0
    np.testing.assert_allclose(sal.uphill_share(np.ones((1, K, K)), up_north, RES), [0.5])


def test_to_uphill_frame_moves_uphill_blob_to_top():
    e, n = sal.pixel_offsets(K, RES)
    for bearing in (0, 90, 135, 270):
        b = np.radians(bearing)
        u = np.array([[np.sin(b), np.cos(b)]])
        blob = np.exp(-((e - 4 * u[0, 0]) ** 2 + (n - 4 * u[0, 1]) ** 2))[None]  # 4 m uphill of the centre
        out = sal.to_uphill_frame(blob, u)[0]
        r, c = np.unravel_index(out.argmax(), out.shape)
        assert abs(n[r, c] - 4) <= RES and abs(e[r, c]) <= RES, (bearing, n[r, c], e[r, c])


def test_rank_corr_and_randomized_copy():
    a = np.random.default_rng(0).random((2, K, K))
    np.testing.assert_allclose(sal.rank_corr(a, a), [1.0, 1.0])
    np.testing.assert_allclose(sal.rank_corr(a, -a), [-1.0, -1.0])
    net = nn.Sequential(nn.Conv2d(2, 4, 3), nn.BatchNorm2d(4))
    net[1].running_mean.fill_(5.0)
    r = sal.randomized_copy(net)
    assert not torch.equal(r[0].weight, net[0].weight)
    assert (r[1].running_mean == 0).all() and (net[1].running_mean == 5).all()
