"""Small helpers shared by all scripts: image I/O, colour conversion, seeding, logging."""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

IMG_EXTS = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")


# --------------------------------------------------------------------------- I/O
def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB (H, W, 3). Grey images are expanded to 3 channels."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    return np.ascontiguousarray(img[:, :, ::-1])


def write_rgb(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if img.ndim == 2:
        cv2.imwrite(str(path), img)
    else:
        cv2.imwrite(str(path), np.ascontiguousarray(img[:, :, ::-1]))


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def modcrop(img: np.ndarray, scale: int) -> np.ndarray:
    """Crop H and W down to multiples of ``scale`` (standard SR protocol)."""
    h, w = img.shape[:2]
    return img[: h - h % scale, : w - w % scale]


# ------------------------------------------------------------------------- colour
# ITU-R BT.601 conversion exactly as MATLAB's rgb2ycbcr / BasicSR (range [16, 235] for Y).
def rgb2y(img: np.ndarray) -> np.ndarray:
    """uint8 or [0,255] float RGB -> float64 Y channel in [16, 235] (MATLAB convention)."""
    x = img.astype(np.float64) / 255.0
    return 16.0 + 65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2]


def rgb2ycbcr(img: np.ndarray) -> np.ndarray:
    """uint8 RGB -> float64 YCbCr (MATLAB convention, all channels in [0,255] scale)."""
    x = img.astype(np.float64) / 255.0
    y = 16.0 + 65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2]
    cb = 128.0 - 37.797 * x[..., 0] - 74.203 * x[..., 1] + 112.0 * x[..., 2]
    cr = 128.0 + 112.0 * x[..., 0] - 93.786 * x[..., 1] - 18.214 * x[..., 2]
    return np.stack([y, cb, cr], axis=-1)


def ycbcr2rgb(img: np.ndarray, as_float: bool = False) -> np.ndarray:
    """float YCbCr ([0,255] scale, MATLAB convention) -> RGB.

    Returns uint8 by default, or float64 in [0,255] (clipped, not rounded) if ``as_float``.
    """
    y, cb, cr = img[..., 0] - 16.0, img[..., 1] - 128.0, img[..., 2] - 128.0
    r = 0.00456621 * y + 0.00625893 * cr
    g = 0.00456621 * y - 0.00153632 * cb - 0.00318811 * cr
    b = 0.00456621 * y + 0.00791071 * cb
    rgb = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255)
    if as_float:
        return rgb
    return np.round(rgb).astype(np.uint8)


def y_to_tensor(y: np.ndarray) -> torch.Tensor:
    """Y channel in [0,255] -> (1, 1, H, W) float tensor in [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(y / 255.0)).float()[None, None]


def tensor_to_y(t: torch.Tensor) -> np.ndarray:
    """(1,1,H,W) tensor in [0,1] -> Y in [0,255], quantised to 8-bit like a saved image."""
    y = t.detach().squeeze().clamp(0, 1).cpu().numpy().astype(np.float64) * 255.0
    return np.round(y)


# ----------------------------------------------------------------- reproducibility
def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # older torch
            pass


def environment_info() -> dict:
    """Everything a reader needs to reproduce a run; saved next to every result."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        commit = "unknown"
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "platform": platform.platform(),
        "cpu": cpu,
        "torch_threads": torch.get_num_threads(),
        "git_commit": commit,
    }


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
