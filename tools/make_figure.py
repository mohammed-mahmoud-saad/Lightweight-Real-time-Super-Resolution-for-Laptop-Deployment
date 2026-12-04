"""Qualitative comparison figure: zoomed crop from HR and every method, PSNR under each.

    python tools/make_figure.py --scale 4 --set Urban100 --image img_092 \
        --methods bicubic fsrcnn_x4 espcn_x4 --box 300 200 120

    --box X Y SIZE   crop position/size in HR pixels (pick a region with fine structure:
                     windows, text, stripes). Omit it to auto-pick the crop where bicubic
                     has the largest error.
Writes results/x{scale}/figures/<set>_<image>.png (300 dpi) and .pdf for LaTeX.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srlib.infer import predict, to_uint8  # noqa: E402
from srlib.metrics import psnr, ssim  # noqa: E402
from srlib.utils import read_rgb, rgb2y  # noqa: E402
from tools.test import load_method  # noqa: E402


def auto_box(err: np.ndarray, size: int) -> tuple[int, int]:
    """Top-left corner of the size x size window with the largest mean error."""
    from scipy.ndimage import uniform_filter
    m = uniform_filter(err, size=size, mode="constant")
    h, w = err.shape
    half = size // 2
    m[:half], m[h - half:], m[:, :half], m[:, w - half:] = 0, 0, 0, 0
    cy, cx = np.unravel_index(np.argmax(m), m.shape)
    return int(cx - half), int(cy - half)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--set", default="Urban100")
    ap.add_argument("--image", required=True, help="file name without extension")
    ap.add_argument("--methods", nargs="+", default=["bicubic"])
    ap.add_argument("--box", type=int, nargs=3, metavar=("X", "Y", "SIZE"))
    ap.add_argument("--data-root", default="data/prepared")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    s = args.scale
    root = Path(args.data_root) / f"test_x{s}" / args.set
    hr = read_rgb(root / "hr" / f"{args.image}.png")
    lr = read_rgb(root / "lr" / f"{args.image}.png")
    y_hr = rgb2y(hr)

    panels = []
    for name in args.methods:
        disp, model, _, color = load_method(name, s)
        rgb, ys = predict(model, lr, s, color)
        panels.append((disp, to_uint8(rgb), psnr(ys, y_hr, s), ssim(ys, y_hr, s)))

    if args.box:
        x0, y0, size = args.box
    else:
        size = min(hr.shape[:2]) // 4
        err = np.abs(rgb2y(panels[0][1]) - y_hr)
        x0, y0 = auto_box(err, size)
    crop = lambda im: im[y0:y0 + size, x0:x0 + size]  # noqa: E731

    n = len(panels) + 1
    fig = plt.figure(figsize=(2.2 * n + 3.2, 3.0), dpi=150)
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1.45] + [1] * n, wspace=0.04)
    ax = fig.add_subplot(gs[0])
    ax.imshow(hr)
    ax.add_patch(patches.Rectangle((x0, y0), size, size, fill=False, ec="red", lw=1.5))
    ax.set_title(f"{args.set}: {args.image}", fontsize=9)
    ax.axis("off")
    items = [("HR (ground truth)", hr, None, None)] + panels
    for i, (title, img, p, q) in enumerate(items, start=1):
        a = fig.add_subplot(gs[i])
        a.imshow(crop(img), interpolation="nearest")
        a.set_title(title, fontsize=9)
        a.set_xticks([]), a.set_yticks([])
        if p is not None:
            a.set_xlabel(f"{p:.2f} dB / {q:.4f}", fontsize=8)
        else:
            a.set_xlabel("PSNR / SSIM", fontsize=8)
    out = Path(args.out) / f"x{s}" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{args.set}_{args.image}"
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    print(f"wrote {stem}.png and .pdf  (crop x={x0} y={y0} size={size})")


if __name__ == "__main__":
    main()
