"""PSNR / SSIM exactly as used in SR papers.

Protocol (same as ECBSR, RFDN, BasicSR, NTIRE):
  * computed on the Y channel of YCbCr (MATLAB BT.601 convention, values in [0, 255]);
  * ``crop_border = scale`` pixels removed from every side before measuring;
  * SR output quantised to 8-bit first (i.e. what you would save as a PNG);
  * SSIM: 11x11 Gaussian window, sigma 1.5, K1=0.01, K2=0.03, L=255, 'valid' region
    (the MATLAB reference implementation by Wang et al.).
"""
from __future__ import annotations

import cv2
import numpy as np


def _crop(img: np.ndarray, border: int) -> np.ndarray:
    return img[border:-border, border:-border] if border > 0 else img


def psnr(img1: np.ndarray, img2: np.ndarray, crop_border: int = 0) -> float:
    """PSNR in dB for two images/channels with values in [0, 255]."""
    a = _crop(img1.astype(np.float64), crop_border)
    b = _crop(img2.astype(np.float64), crop_border)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def _ssim_single(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(a, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(b, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = cv2.filter2D(a ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(b ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(a * b, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(ssim_map.mean())


def ssim(img1: np.ndarray, img2: np.ndarray, crop_border: int = 0) -> float:
    """SSIM for two single-channel images with values in [0, 255]."""
    a = _crop(img1.astype(np.float64), crop_border)
    b = _crop(img2.astype(np.float64), crop_border)
    if a.ndim == 3:
        return float(np.mean([_ssim_single(a[..., i], b[..., i]) for i in range(a.shape[2])]))
    return _ssim_single(a, b)
