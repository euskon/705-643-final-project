"""v4_improvement settings in crag/model2d_train.py: crops, augmentation, EMA, selection, backbones, output folders.
CPU only, no data needed. See docs/results/model2d/v4_improvement/PLAN.md."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from crag import model2d_train as m2  # noqa: E402
from crag.model2d_raster import CHANNELS, max_shift_m  # noqa: E402

RES, N = 0.5, 40  # stored images: 20 m at 0.5 m


def _stored(dem: np.ndarray) -> torch.Tensor:
    x = np.zeros((1, len(CHANNELS), *dem.shape), np.float32)
    x[0, CHANNELS.index("dem")] = dem
    return torch.from_numpy(x)


def _ramp_north(n: int = N) -> np.ndarray:
    """Height rising 1 m per m going north (row 0 = north = highest)."""
    return (np.arange(n)[::-1, None].repeat(n, 1) * RES).astype(np.float32)


# ---------------------------------------------------------------------------
# defaults reproduce the original behaviour
# ---------------------------------------------------------------------------
def test_defaults_are_the_original_setup():
    cfg = m2.load_cfg("full_discriminative", ["data.name=v4", "seed=0"])
    assert cfg["data"]["crop_m"] is None and cfg["model"]["arch"] == "resnet18"
    assert m2.aug_settings(cfg)["legacy"] and cfg["selection"]["rule"] == "val_loss" and not cfg["ema"]["enabled"]
    assert m2.run_name(cfg) == "gradient-full_discriminative-nopos-s0"
    assert m2.run_dir(cfg) == m2.RUNS_DIR / "v4" / "no_pseudolabel" / "gradient-full_discriminative-nopos-s0"
    assert m2.crop_pixels(cfg, N, RES) == N


def test_legacy_augmentation_draws_the_same_operations():
    """augment: true must consume the generator exactly like the original dihedral() call."""
    x = torch.rand(16, len(CHANNELS), N, N)
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    old = m2.dihedral(x, torch.randint(0, 8, (16,), generator=g1))
    new = m2.augment_batch(x, m2.aug_settings({"augment": True}), N, RES, g2)
    assert torch.equal(old, new)
    assert torch.equal(torch.rand(1, generator=g1), torch.rand(1, generator=g2))  # same position in the random stream
    assert torch.equal(m2.augment_batch(x, None, N, RES, g1), x)  # augment: false leaves the image alone


def test_default_pipeline_is_unchanged():
    dem = np.random.default_rng(0).normal(size=(N, N)).astype(np.float32)
    pipe = m2.InputPipeline("gradient", RES, N, [0.0, 0.0], [2.0, 2.0], position=False)
    assert torch.allclose(pipe(_stored(dem)), m2.make_input(_stored(dem), "gradient", RES) / 2.0)


def test_selection_rules():
    rows = [{"val_loss": v, "val_sample_auroc": a} for v, a in [(0.7, 0.60), (0.6, 0.70), (0.8, 0.80), (0.5, 0.65)]]
    assert m2.selection_value(rows[:2], "val_loss") == -0.6
    assert m2.selection_value(rows[:2], "val_auroc_ma", 3) is None
    assert m2.selection_value(rows[:3], "val_auroc_ma", 3) == pytest.approx(0.70)
    assert m2.selection_value(rows, "val_auroc_ma", 3) == pytest.approx((0.70 + 0.80 + 0.65) / 3)
    assert m2.selection_value([*rows[:2], {"val_loss": 1.0, "val_sample_auroc": None}], "val_auroc_ma", 3) is None
    with pytest.raises(ValueError):
        m2.load_cfg("scratch", ["selection.rule=val_acc"])


# ---------------------------------------------------------------------------
# config plumbing
# ---------------------------------------------------------------------------
def test_phase_file_output_dir_and_tag(tmp_path):
    f = tmp_path / "0b-C.yaml"
    f.write_text("data: {crop_m: 12}\naugment: {rotate: any, shift_frac: 0.125, stretch: [0.7, 1.3]}\n"
                 "output: {dir: v4_improvement/phase0, tag: 0b-C}\nema: {enabled: true}\n")
    cfg = m2.load_cfg("scratch", ["seed=2", "data.name=v4"], [f])
    assert cfg["strategy"] == "scratch" and cfg["data"]["crop_m"] == 12 and cfg["ema"]["enabled"]
    assert m2.run_name(cfg) == "0b-C-scratch-s2"
    assert m2.run_dir(cfg) == m2.RUNS_DIR / "v4_improvement" / "phase0" / "0b-C-scratch-s2"
    a = m2.aug_settings(cfg)
    assert a == {"rotate": "any", "flip": True, "shift_frac": 0.125, "stretch": [0.7, 1.3], "legacy": False}
    assert m2.crop_pixels(cfg, N, RES) == 24
    for bad in ("augment.rotate=diagonal", "augment.stretch=[1.3,0.7]", "augment.noise=0.1"):
        with pytest.raises(ValueError):
            m2.load_cfg("scratch", [f"augment={{rotate: any}}", bad])
    with pytest.raises(ValueError):
        m2.crop_pixels({"data": {"crop_m": 7.3}}, N, RES)  # not a whole number of pixels


# ---------------------------------------------------------------------------
# crop geometry: never read past the stored pixel centres
# ---------------------------------------------------------------------------
def test_max_shift_rule():
    assert max_shift_m(12, 20, RES, any_angle=True) == pytest.approx(9.75 - 11.5 / math.sqrt(2))  # 1.62 m
    assert max_shift_m(14, 20, RES, any_angle=True) == pytest.approx(0.204, abs=1e-3)
    assert max_shift_m(14, 20, RES, any_angle=False) == pytest.approx(3.0)
    assert max_shift_m(20, 20, RES, any_angle=False) == pytest.approx(0.0)


def _cfg(crop, rotate, frac):
    return {"data": {"crop_m": crop}, "augment": {"rotate": rotate, "shift_frac": frac}}


@pytest.mark.parametrize("crop", [5, 7.5, 10, 12])
def test_turned_max_shifted_crops_stay_inside_stored_pixels(crop):
    m2.check_crop_fits(_cfg(crop, "any", 0.125), N, RES)  # accepted
    k = int(crop / RES)
    b = 4000
    gen = torch.Generator().manual_seed(0)
    angle = torch.rand(b, generator=gen) * 2 * math.pi
    phi = torch.rand(b, generator=gen) * 2 * math.pi
    r = 0.125 * crop  # every shift at the full radius: the worst case
    shift = torch.stack([r * torch.cos(phi), r * torch.sin(phi)], 1)
    grid = m2.crop_grid(N, k, RES, angle, torch.rand(b, generator=gen) < 0.5, shift)
    assert grid.abs().max() <= (N - 1) / N + 1e-6  # stored pixel centres span +-(n-1)/n


def test_too_large_crop_is_refused_and_would_read_outside():
    with pytest.raises(ValueError, match="reads past"):
        m2.check_crop_fits(_cfg(14, "any", 0.125), N, RES)
    with pytest.raises(ValueError):
        m2.check_crop_fits({"data": {"crop_m": None}, "augment": {"rotate": "any"}}, N, RES)  # whole image can't turn freely
    m2.check_crop_fits(_cfg(14, "quarter", 0.125), N, RES)  # 1.75 m shift fits without free rotation
    m2.check_crop_fits({"data": {"crop_m": 12}, "augment": True}, N, RES)  # legacy: centred, no shift
    # the refused setting really does sample outside: 14 m turned 45 deg reaches past the centres
    grid = m2.crop_grid(N, 28, RES, torch.tensor([math.pi / 4]), torch.tensor([False]), torch.tensor([[1.75, 0.0]]))
    assert grid.abs().max() > (N - 1) / N


def test_centre_crop_exact_and_resampled():
    x = torch.rand(2, len(CHANNELS), N, N)
    assert torch.equal(m2.centre_crop(x, 24, RES), x[..., 8:32, 8:32])
    z = torch.zeros(2)
    grid = m2.crop_grid(N, 24, RES, z, z, torch.zeros(2, 2))
    assert torch.allclose(m2.sample_crops(x, grid), x[..., 8:32, 8:32], atol=1e-6)  # unturned grid lands on pixel centres
    # odd margin (7.5 m = 15 px): the crop's centre pixel is the mean of the 4 stored centre pixels
    c = m2.centre_crop(x, 15, RES)
    assert c.shape[-1] == 15
    assert torch.allclose(c[..., 7, 7], x[..., 19:21, 19:21].mean((-2, -1)), atol=1e-6)


def test_quarter_turn_by_grid_matches_rot90_and_flip():
    x = torch.rand(1, len(CHANNELS), N, N)
    crop = x[..., 8:32, 8:32]
    for q in range(4):
        g = m2.crop_grid(N, 24, RES, torch.tensor([q * math.pi / 2]), torch.tensor([False]), torch.zeros(1, 2))
        got = m2.sample_crops(x, g)
        assert any(torch.allclose(got, torch.rot90(crop, j, dims=(-2, -1)), atol=1e-5) for j in range(4))
    g = m2.crop_grid(N, 24, RES, torch.tensor([0.0]), torch.tensor([True]), torch.zeros(1, 2))
    assert torch.allclose(m2.sample_crops(x, g), torch.flip(crop, dims=(-1,)), atol=1e-6)


def test_any_angle_turn_keeps_slope_and_stretch_scales_it():
    """A 45 deg plane turned by any angle stays a 45 deg plane; the stretch multiplies the gradient."""
    x = _stored(_ramp_north())
    for deg in (0, 30, 90, 137):
        g = m2.crop_grid(N, 24, RES, torch.tensor([math.radians(deg)]), torch.tensor([False]), torch.tensor([[0.7, -0.4]]))
        grad = m2.make_input(m2.sample_crops(x, g), "gradient", RES)[0]
        mag = grad.pow(2).sum(0).sqrt()
        assert torch.allclose(mag, torch.ones_like(mag), atol=1e-4), deg
    g = m2.crop_grid(N, 24, RES, torch.tensor([0.3]), torch.tensor([False]), torch.zeros(1, 2))
    grad = m2.make_input(m2.sample_crops(x, g, torch.tensor([1.3])), "gradient", RES)[0]
    assert torch.allclose(grad.pow(2).sum(0).sqrt(), torch.full((24, 24), 1.3), atol=1e-4)


def test_augment_batch_shapes_and_randomness():
    x = _stored(_ramp_north()).repeat(8, 1, 1, 1)
    aug = m2.aug_settings({"augment": {"rotate": "any", "shift_frac": 0.125, "stretch": [0.7, 1.3]}})
    out = m2.augment_batch(x, aug, 24, RES, torch.Generator().manual_seed(0))
    assert out.shape == (8, len(CHANNELS), 24, 24)
    steep = m2.make_input(out, "gradient", RES).pow(2).sum(1).sqrt().mean((1, 2))
    assert 0.7 - 1e-4 <= float(steep.min()) and float(steep.max()) <= 1.3 + 1e-4 and float(steep.std()) > 0.01
    assert not torch.equal(out[0], out[1])


def test_pipeline_crops_whole_images():
    pipe = m2.InputPipeline("gradient", RES, 24, [0.0, 0.0], [1.0, 1.0], position=True)
    assert pipe(_stored(_ramp_north())).shape == (1, 3, 24, 24)  # whole 40 px image in, 24 px crop + position out
    cfg = m2.load_cfg("scratch", ["data.crop_m=12"])
    p, _ = m2.build(cfg, N, RES, [0.0, 0.0], [1.0, 1.0])
    assert p.n == 24


# ---------------------------------------------------------------------------
# EMA and backbones
# ---------------------------------------------------------------------------
def test_ema_is_a_running_average_of_weights_and_batchnorm_stats():
    pytest.importorskip("timm")
    net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    assert m2.make_ema(net, {"ema": {"enabled": False}}) is None
    ema = m2.make_ema(net, {"ema": {"enabled": True, "decay": 0.999}})
    vals = [1.0, 2.0, 6.0]
    for step, v in enumerate(vals, 1):
        with torch.no_grad():
            net[0].weight.fill_(v)
            net[1].running_mean.fill_(10 * v)
        ema.update(net, step=step)
    assert torch.allclose(ema.module[0].weight, torch.full((2, 2), np.mean(vals)))  # warm-up: plain mean so far
    assert torch.allclose(ema.module[1].running_mean, torch.full((2,), 10 * np.mean(vals)))  # BN statistics averaged too
    assert ema.get_decay(1001) == pytest.approx(0.999) and ema.get_decay(5000) == pytest.approx(0.999)  # capped from step 1,000


def test_timm_backbone_shapes_and_parts():
    pytest.importorskip("timm")
    m = m2.Model2D("timm:convnextv2_atto", 2, False, pretrained=False, input_size=64, drop_path=0.1)
    assert m(torch.zeros(3, 2, 24, 24)).shape == (3,)
    parts = m.parts()
    assert len(parts["head"]) == 2 and len(parts["backbone"]) + 2 == len(list(m.parameters()))


def test_resnet_state_dict_keys_unchanged():
    """Old best.pt files must still load: no extra modules registered on Model2D."""
    m = m2.Model2D("resnet18", 2, False, pretrained=False, input_size=64)
    assert all(k.startswith("net.") for k in m.state_dict())


def test_terrain_above_baseline():
    from scripts.model2d_baseline import terrain_above

    ramp = _ramp_north(24)[None].astype(np.float64)
    assert terrain_above(ramp)[0] == pytest.approx(0.5, abs=0.03)  # point halfway up the slope
    step = np.zeros((1, 24, 24))
    step[:, :8] = 10.0  # wall in the north third, point on the flat floor
    assert terrain_above(step)[0] == 1.0
    assert terrain_above(np.zeros((1, 15, 15)))[0] == 0.5  # flat: undefined, scored neutral


def test_no_maxpool_option():
    import torch
    from torch import nn
    from crag import model2d_train as m2

    base = m2.Model2D("resnet18", 2, False, False, 112)
    nomp = m2.Model2D("resnet18", 2, False, False, 112, no_maxpool=True)
    assert not isinstance(base.net.maxpool, nn.Identity) and isinstance(nomp.net.maxpool, nn.Identity)
    assert list(base.state_dict()) == list(nomp.state_dict())  # same weights, checkpoints interchangeable
    x = torch.randn(2, 2, 10, 10)
    assert nomp(x).shape == (2,)
    stem = lambda n: n.net.maxpool(n.net.relu(n.net.bn1(n.net.conv1(nn.functional.interpolate(x, size=112)))))
    assert stem(base).shape[-1] == 28 and stem(nomp).shape[-1] == 56
    cfg = m2.load_cfg("full_discriminative", ["model.no_maxpool=true", "model.input_size=64"])
    _, model = m2.build(cfg, 40, 0.5, [0.0, 0.0], [1.0, 1.0])
    assert isinstance(model.net.maxpool, nn.Identity) and model.input_size == 64
    _, model = m2.build(m2.load_cfg("full_discriminative"), 40, 0.5, [0.0, 0.0], [1.0, 1.0])
    assert not isinstance(model.net.maxpool, nn.Identity) and model.input_size == 224


def test_context_dropout():
    cd = m2.context_dropout_settings({"data": {"input": "gradient"}, "context_dropout": {"p": 1.0, "r_min_m": 3.0, "r_max_m": 3.0}})
    x = torch.ones(4, 3, 24, 24)  # 2 slope channels + a position channel, 12 m at 0.5 m
    out = m2.context_dropout(x, cd, 2, 0.5, torch.Generator().manual_seed(0))
    c = (torch.arange(24) + 0.5 - 12) * 0.5
    dist = torch.hypot(*torch.meshgrid(c, c, indexing="ij"))
    assert (out[:, :2, dist <= 3.0] == 1).all() and (out[:, :2, dist > 3.0] == 0).all()  # kept near the point, flat beyond
    assert (out[:, 2] == 1).all() and (x == 1).all()  # position channel and the input itself untouched
    half = dict(cd, p=0.5)
    out = m2.context_dropout(torch.ones(400, 2, 24, 24), half, 2, 0.5, torch.Generator().manual_seed(0))
    assert 150 < (out[:, :, 0, 0] == 0).all(1).sum() < 250  # about half the samples dropped (corners always beyond r)
    # off by default, and refused for an input where 0 isn't flat ground
    assert m2.context_dropout_settings(m2.load_cfg("full_discriminative")) is None
    with pytest.raises(ValueError):
        m2.context_dropout_settings({"data": {"input": "inbetween"}, "context_dropout": {"p": 0.5}})
    with pytest.raises(ValueError):
        m2.context_dropout_settings({"data": {"input": "gradient"}, "context_dropout": {"p": 0.5, "r_min_m": 4, "r_max_m": 3}})
