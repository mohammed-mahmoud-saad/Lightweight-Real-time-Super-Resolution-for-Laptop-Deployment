"""Datasets.

Prepared layout (created by ``tools/prepare_data.py``)::

    data/prepared/
      train_div2k/hr/0001.npy ...        # RGB uint8 HR, mod-cropped to the largest scale
      train_div2k/lr_x2/0001.npy ...     # RGB uint8 LR (official DIV2K bicubic, or generated)
      train_div2k/lr_x4/0001.npy ...
      test_x4/DIV2K_val/{hr,lr}/*.png    # validation (checkpoint selection) -- 0801-0900
      test_x4/Set5/{hr,lr}/*.png         # test sets, RGB, HR mod-cropped, LR MATLAB-bicubic
      manifests/*.csv                    # one row per image: shapes, LR source, SHA-256

Training patches are cut from memory-mapped .npy files, so only the sampled pixels are
read from disk. ``color="rgb"`` (main track, M1 Sec. 3.3) returns 3-channel patches,
``color="y"`` returns the BT.601 luminance only (optional Y-only reference).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import list_images, read_rgb

_Y_WEIGHTS = np.array([65.481, 128.553, 24.966], dtype=np.float32) / 255.0


def _to_y(rgb: np.ndarray) -> np.ndarray:
    """uint8/float RGB in [0,255] -> Y in [16,235] (float32), MATLAB convention."""
    return 16.0 + rgb.astype(np.float32) @ _Y_WEIGHTS


class TrainPatches(Dataset):
    """Random aligned LR/HR patches with identical flips and 90-degree rotations.

    One "epoch" visits every image ``repeat`` times (one random patch per visit).
    """

    def __init__(self, root: str | Path, scale: int, lr_patch: int = 48, repeat: int = 20,
                 augment: bool = True, color: str = "rgb", subset: list[str] | None = None):
        root = Path(root)
        self.hr_files = sorted((root / "hr").glob("*.npy"))
        if subset is not None:
            keep = set(subset)
            self.hr_files = [p for p in self.hr_files if p.stem in keep]
        if not self.hr_files:
            raise FileNotFoundError(f"no .npy files under {root/'hr'} -- run prepare_data.py")
        self.lr_files = [root / f"lr_x{scale}" / p.name for p in self.hr_files]
        missing = [p for p in self.lr_files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} LR files missing, e.g. {missing[0]} -- "
                                    f"run prepare_data.py --scales {scale}")
        if color not in ("rgb", "y"):
            raise ValueError("color must be 'rgb' or 'y'")
        self.scale, self.lr_patch, self.repeat = scale, lr_patch, repeat
        self.augment, self.color = augment, color

    def __len__(self) -> int:
        return len(self.hr_files) * self.repeat

    def _load(self, idx: int):
        # Open the memmaps per sample (about 0.1 ms) instead of caching them: every
        # memmap keeps a file descriptor open, and caching 1600 per worker exceeds the
        # default limit of 1024 open files on Ubuntu ("OSError: Too many open files").
        return (np.load(self.lr_files[idx], mmap_mode="r"),
                np.load(self.hr_files[idx], mmap_mode="r"))

    def __getitem__(self, i: int):
        idx = i % len(self.hr_files)
        lr, hr = self._load(idx)
        p, s = self.lr_patch, self.scale
        h, w = lr.shape[:2]
        y = np.random.randint(0, h - p + 1)
        x = np.random.randint(0, w - p + 1)
        lr_p = np.asarray(lr[y:y + p, x:x + p], dtype=np.float32)
        hr_p = np.asarray(hr[y * s:(y + p) * s, x * s:(x + p) * s], dtype=np.float32)
        if self.augment:
            if np.random.rand() < 0.5:
                lr_p, hr_p = lr_p[:, ::-1], hr_p[:, ::-1]
            if np.random.rand() < 0.5:
                lr_p, hr_p = lr_p[::-1, :], hr_p[::-1, :]
            k = np.random.randint(4)
            lr_p, hr_p = np.rot90(lr_p, k), np.rot90(hr_p, k)
        if self.color == "y":
            lr_t = torch.from_numpy(_to_y(lr_p) / 255.0)[None]
            hr_t = torch.from_numpy(_to_y(hr_p) / 255.0)[None]
        else:  # HWC -> CHW
            lr_t = torch.from_numpy(np.ascontiguousarray(lr_p.transpose(2, 0, 1)) / 255.0)
            hr_t = torch.from_numpy(np.ascontiguousarray(hr_p.transpose(2, 0, 1)) / 255.0)
        return lr_t.float(), hr_t.float()


class TestSet:
    """Paired RGB LR/HR images of one benchmark (iterate to get (name, lr, hr))."""

    def __init__(self, root: str | Path, limit: int | None = None):
        root = Path(root)
        self.name = root.name
        self.hr_files = list_images(root / "hr")
        if limit:
            self.hr_files = self.hr_files[:limit]
        self.lr_files = [root / "lr" / p.name for p in self.hr_files]
        if not self.hr_files:
            raise FileNotFoundError(f"no images in {root/'hr'} -- run prepare_data.py")

    def __len__(self):
        return len(self.hr_files)

    def __iter__(self):
        for hr_p, lr_p in zip(self.hr_files, self.lr_files):
            yield hr_p.stem, read_rgb(lr_p), read_rgb(hr_p)


def worker_init_fn(worker_id: int) -> None:
    """Different but reproducible NumPy RNG stream per DataLoader worker."""
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed + worker_id)
