"""Unit tests for everything the reported numbers depend on. Run:  pytest -q"""
from pathlib import Path

import numpy as np
import pytest
import torch

from srlib.imresize import imresize
from srlib.metrics import psnr, ssim
from srlib.models import build_model, count_params
from srlib.utils import rgb2y, rgb2ycbcr, ycbcr2rgb

FIX = Path(__file__).parent / "fixtures"


# ----------------------------------------------------------------------- imresize
def test_imresize_matches_matlab_reference_downscale():
    """Reference produced by BasicSR's MATLAB port (itself checked against MATLAB)."""
    ref = np.load(FIX / "imresize_basicsr.npz")
    assert np.array_equal(imresize(ref["img"], 1 / 4), ref["down4"])
    assert np.array_equal(imresize(ref["img"], 1 / 3), ref["down3"])


def test_imresize_matches_matlab_reference_upscale():
    ref = np.load(FIX / "imresize_basicsr.npz")
    up = imresize(ref["down4"].astype(np.float64), 4)
    assert up.shape == ref["up4"].shape
    assert np.abs(up - ref["up4"]).max() < 1e-3   # reference was float32


def test_imresize_constant_image_stays_constant():
    img = np.full((40, 52, 3), 137, np.uint8)
    assert np.all(imresize(img, 1 / 4) == 137)
    assert np.all(imresize(imresize(img, 1 / 4), 4) == 137)


def test_imresize_output_shape():
    img = np.zeros((101, 63), np.uint8)
    assert imresize(img, 1 / 4).shape == (26, 16)            # ceil like MATLAB
    assert imresize(img, output_shape=(50, 30)).shape == (50, 30)


# ---------------------------------------------------------------------- colour
def test_ycbcr_roundtrip():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    back = ycbcr2rgb(rgb2ycbcr(img))
    assert np.abs(back.astype(int) - img.astype(int)).max() <= 1


def test_y_range_matlab_convention():
    assert rgb2y(np.zeros((1, 1, 3), np.uint8))[0, 0] == pytest.approx(16.0)
    assert rgb2y(np.full((1, 1, 3), 255, np.uint8))[0, 0] == pytest.approx(235.0)


# ---------------------------------------------------------------------- metrics
def test_metrics_match_pinned_basicsr():
    """Reference values from BasicSR's calculate_psnr/calculate_ssim (test_y_channel=True)
    at the commit stored in the fixture, on a real Set5 crop vs its bicubic float SR."""
    ref = np.load(FIX / "metrics_basicsr.npz")
    c = int(ref["crop"])
    y_sr, y_hr = rgb2y(ref["sr"].astype(np.float64)), rgb2y(ref["hr"])
    assert psnr(y_sr, y_hr, c) == pytest.approx(float(ref["psnr"]), abs=1e-3)
    assert ssim(y_sr, y_hr, c) == pytest.approx(float(ref["ssim"]), abs=1e-5)


def test_psnr_identical_and_known_value():
    a = np.full((20, 20), 100.0)
    assert psnr(a, a) == float("inf")
    assert psnr(a, a + 1.0) == pytest.approx(48.1308, abs=1e-3)    # MSE = 1


def test_psnr_crop_border():
    a = np.zeros((20, 20))
    b = a.copy()
    b[:4, :] = 255
    assert psnr(a, b, crop_border=4) == float("inf")


def test_ssim_identical_is_one():
    rng = np.random.default_rng(1)
    a = np.tile(np.linspace(30, 220, 32), (32, 1))
    assert ssim(a, a) == pytest.approx(1.0)
    assert ssim(a, a + rng.normal(0, 20, a.shape)) < 0.5


# ----------------------------------------------------------------------- models
@pytest.mark.parametrize("name,scale,color,params", [
    ("fsrcnn", 4, "rgb", 24_683),       # RGB adaptation, (56, 12, 4) -- M1 Sec. 3.3
    ("fsrcnn", 2, "rgb", 24_683),
    ("fsrcnn", 4, "y", 12_809),         # original single-channel FSRCNN
    ("espcn", 4, "rgb", 37_200),
])
def test_model_shapes_and_size(name, scale, color, params):
    model = build_model(name, scale, color)
    ch = 3 if color == "rgb" else 1
    x = torch.rand(2, ch, 24, 20)
    assert model(x).shape == (2, ch, 24 * scale, 20 * scale)
    assert count_params(model) == params
    assert count_params(model) <= 100_000                         # M1 Sec. 4.4 cap


# ------------------------------------------------------------------ data + loss
def test_train_patches_rgb_alignment(tmp_path):
    from srlib.data import TrainPatches
    rng = np.random.default_rng(0)
    hr = rng.integers(0, 256, (130, 150, 3), dtype=np.uint8)      # not divisible by 4
    lr = imresize(hr[:128, :148], 1 / 4)
    (tmp_path / "hr").mkdir()
    (tmp_path / "lr_x4").mkdir()
    np.save(tmp_path / "hr" / "0001.npy", hr)
    np.save(tmp_path / "lr_x4" / "0001.npy", lr)
    ds = TrainPatches(tmp_path, 4, lr_patch=16, augment=False)
    lr_t, hr_t = ds[0]
    assert lr_t.shape == (3, 16, 16) and hr_t.shape == (3, 64, 64)
    # aligned: bicubic-downscaling the HR patch gives (nearly) the LR patch
    down = imresize(hr_t.numpy().transpose(1, 2, 0) * 255, 1 / 4)
    inner = np.abs(down - lr_t.numpy().transpose(1, 2, 0) * 255)[3:-3, 3:-3]
    assert inner.mean() < 1.0
    ds_y = TrainPatches(tmp_path, 4, lr_patch=16, color="y")
    assert ds_y[0][0].shape == (1, 16, 16)


def test_gradient_loss_zero_for_identical_and_positive_otherwise():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train", Path(__file__).parents[1] / "tools" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    gl = train.GradientLoss(3)
    x = torch.rand(2, 3, 16, 16)
    assert gl(x, x).item() == 0.0
    assert gl(x, x.flip(-1)).item() > 0.0
    # a constant shift changes gradients only at the zero-padded border (same handling for
    # prediction and target, M1 eq. 8), so it costs far less than a real structural change
    assert gl(x, x + 0.3).item() < 0.2 * gl(x, x.flip(-1)).item()


def test_pair_check_rejects_wrong_scale(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("prep", Path(__file__).parents[1] / "tools" / "prepare_data.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    hr = np.zeros((64, 64, 3), np.uint8)
    bad = tmp_path / "bad.png"
    from srlib.utils import write_rgb
    write_rgb(bad, np.zeros((20, 16, 3), np.uint8))               # not 64/4 = 16 rows
    with pytest.raises(RuntimeError):
        prep.get_lr(hr, 4, bad)
    hr2, lr2, src = prep.get_lr(hr, 4, None)
    assert lr2.shape == (16, 16, 3) and src == "generated"


# --------------------------------------------- end-to-end regression (needs data)
SET5 = Path("data/prepared/test_x4/Set5")


@pytest.mark.skipif(not SET5.exists(), reason="run tools/prepare_data.py first")
def test_bicubic_set5_x4_matches_literature():
    """Published bicubic x4 on Set5: 28.43 dB / 0.8113 (ECBSR, Table 1)."""
    from srlib.data import TestSet
    from srlib.infer import predict
    vals = [psnr(predict(None, lr, 4)[1], rgb2y(hr), 4) for _, lr, hr in TestSet(SET5)]
    assert np.mean(vals) == pytest.approx(28.43, abs=0.03)
