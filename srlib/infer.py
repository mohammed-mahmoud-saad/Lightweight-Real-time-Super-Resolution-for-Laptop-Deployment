"""Run bicubic or a trained model on one RGB image (M1 Sec. 5.4 evaluation path).

Metric path (M1): network output clamped to [0,1], scaled to [0,255] as float, converted to
the MATLAB-style Y channel -- *no* 8-bit save/reload quantisation. ``quantize=True``
rounds the output to 8 bit first; use it only to compare with papers that evaluate saved
PNGs (e.g. ECBSR's Table 1) and label such numbers as quantised.
"""
from __future__ import annotations

import numpy as np
import torch

from .imresize import imresize
from .utils import rgb2y, rgb2ycbcr, ycbcr2rgb


@torch.no_grad()
def predict(model: torch.nn.Module | None, lr_rgb: np.ndarray, scale: int,
            color: str = "rgb", quantize: bool = False):
    """Super-resolve one uint8 RGB image.

    Args:
        model: trained network, or ``None`` for MATLAB-compatible bicubic.
        color: "rgb" -> 3-channel network (main track); "y" -> 1-channel network on the
            luminance, chroma upsampled with bicubic (optional reference track).
    Returns:
        (sr_rgb, sr_y): float64 arrays in [0,255]; sr_y is what PSNR/SSIM use.
    """
    if model is None:
        sr = np.clip(imresize(lr_rgb.astype(np.float64), scale), 0, 255)
        if quantize:
            sr = np.round(sr)
        return sr, rgb2y(sr)

    dev = next(model.parameters()).device          # CPU or GPU, whichever holds the model
    if color == "rgb":
        x = torch.from_numpy(lr_rgb.transpose(2, 0, 1) / 255.0).float()[None].to(dev)
        sr = model(x).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0).astype(np.float64) * 255.0
        if quantize:
            sr = np.round(sr)
        return sr, rgb2y(sr)

    if color == "y":
        y_lr = rgb2y(lr_rgb) / 255.0
        x = torch.from_numpy(y_lr).float()[None, None].to(dev)
        y = model(x).clamp(0, 1)[0, 0].cpu().numpy().astype(np.float64) * 255.0
        if quantize:
            y = np.round(y)
        ycc = imresize(rgb2ycbcr(lr_rgb), scale)       # bicubic chroma
        ycc[..., 0] = y
        return ycbcr2rgb(ycc, as_float=True), y
    raise ValueError(f"unknown color mode '{color}'")


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Float [0,255] image -> uint8 for saving figures."""
    return np.clip(np.round(img), 0, 255).astype(np.uint8)
