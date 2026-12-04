"""MATLAB-compatible bicubic ``imresize`` in NumPy.

Why this file exists
--------------------
Every published super-resolution result (ECBSR, FSRCNN, RFDN, NTIRE, ...) creates the
low-resolution (LR) images with MATLAB's ``imresize(img, 1/scale, 'bicubic')``. MATLAB's
bicubic is *antialiased* when downscaling, so OpenCV's ``cv2.resize`` and PIL give
different LR images and PSNR numbers that cannot be compared with the literature.

This is a re-implementation of MATLAB's algorithm (cubic kernel with a = -0.5,
kernel widened by 1/scale when shrinking, symmetric border padding, the dimension with
the smaller scale factor processed first). ``tests/test_imresize.py`` checks it against
LR images that were produced by MATLAB itself.
"""
from __future__ import annotations

import numpy as np

__all__ = ["imresize"]


def _cubic(x: np.ndarray) -> np.ndarray:
    """Keys cubic convolution kernel with a = -0.5 (same as MATLAB)."""
    absx = np.abs(x)
    absx2 = absx ** 2
    absx3 = absx ** 3
    return ((1.5 * absx3 - 2.5 * absx2 + 1) * (absx <= 1)
            + (-0.5 * absx3 + 2.5 * absx2 - 4 * absx + 2) * ((absx > 1) & (absx <= 2)))


def _contributions(in_len: int, out_len: int, scale: float,
                   kernel_width: float = 4.0, antialiasing: bool = True):
    """Weights and (0-based) source indices for a 1-D resize, as in MATLAB."""
    if scale < 1 and antialiasing:
        kernel_width = kernel_width / scale

    x = np.arange(1, out_len + 1, dtype=np.float64)          # output pixel (1-based)
    u = x / scale + 0.5 * (1 - 1 / scale)                    # position in input space
    left = np.floor(u - kernel_width / 2)
    p = int(np.ceil(kernel_width)) + 2                        # taps per output pixel
    indices = left[:, None] + np.arange(p, dtype=np.float64)[None, :]   # 1-based
    distance = u[:, None] - indices

    if scale < 1 and antialiasing:
        weights = scale * _cubic(distance * scale)
    else:
        weights = _cubic(distance)
    weights = weights / weights.sum(axis=1, keepdims=True)

    # Drop columns whose weights are zero for every output pixel (MATLAB does this).
    keep = np.any(weights != 0, axis=0)
    weights = weights[:, keep]
    indices = indices[:, keep]

    # Symmetric ("mirror") padding: index sequence 1..N, N..1, 1..N, ...
    aux = np.concatenate([np.arange(in_len), np.arange(in_len)[::-1]])
    indices = aux[np.mod(indices - 1, 2 * in_len).astype(np.int64)]
    return weights, indices


def _resize_along(img: np.ndarray, axis: int, out_len: int, scale: float,
                  antialiasing: bool) -> np.ndarray:
    weights, indices = _contributions(img.shape[axis], out_len, scale,
                                      antialiasing=antialiasing)
    img = np.moveaxis(img, axis, 0)                  # (L, ...)
    gathered = img[indices]                          # (out_len, taps, ...)
    w = weights.reshape(weights.shape + (1,) * (img.ndim - 1))
    out = (gathered * w).sum(axis=1)
    return np.moveaxis(out, 0, axis)


def imresize(img: np.ndarray, scale: float | None = None,
             output_shape: tuple[int, int] | None = None,
             antialiasing: bool = True) -> np.ndarray:
    """Resize an image exactly like MATLAB ``imresize(img, scale, 'bicubic')``.

    Args:
        img: H x W or H x W x C array. ``uint8`` input returns ``uint8`` (rounded and
            clipped, like MATLAB); float input returns float64 without clipping.
        scale: resize factor, e.g. 1/4 to downscale x4 or 4 to upscale x4.
        output_shape: (H, W) instead of ``scale``.
        antialiasing: MATLAB default is True.
    """
    if (scale is None) == (output_shape is None):
        raise ValueError("give exactly one of scale / output_shape")
    in_dtype = img.dtype
    x = img.astype(np.float64)
    h, w = x.shape[:2]
    if output_shape is None:
        out_h, out_w = int(np.ceil(h * scale)), int(np.ceil(w * scale))
        scale_h = scale_w = float(scale)
    else:
        out_h, out_w = output_shape
        scale_h, scale_w = out_h / h, out_w / w

    # MATLAB processes the dimension with the smaller scale first (rows on a tie).
    order = [0, 1] if scale_h <= scale_w else [1, 0]
    for dim in order:
        if dim == 0:
            x = _resize_along(x, 0, out_h, scale_h, antialiasing)
        else:
            x = _resize_along(x, 1, out_w, scale_w, antialiasing)

    if in_dtype == np.uint8:
        return np.clip(np.round(x), 0, 255).astype(np.uint8)
    return x
