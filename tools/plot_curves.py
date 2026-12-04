"""Training curves: validation PSNR (DIV2K-val) vs. step, with the bicubic level as reference.

    python tools/plot_curves.py --scale 4 --runs fsrcnn_x4 fsrcnn_y_x4
Writes results/x{s}/figures/training_curves.png and .pdf
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srlib.data import TestSet  # noqa: E402
from srlib.infer import predict  # noqa: E402
from srlib.metrics import psnr  # noqa: E402
from srlib.utils import rgb2y  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data-root", default="data/prepared")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    s = args.scale

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=150)
    n_val = None
    for run in args.runs:
        steps, vals = [], []
        with open(Path("experiments") / run / "metrics.csv") as f:
            for r in csv.DictReader(f):
                if r["val_psnr"]:
                    steps.append(int(r["iter"]))
                    vals.append(float(r["val_psnr"]))
        if not steps:
            print(f"{run}: no validation points yet")
            continue
        line, = ax.plot(steps, vals, marker="o", ms=3, lw=1.5, label=run)
        k = int(np.argmax(vals))
        ax.scatter([steps[k]], [vals[k]], s=50, facecolors="none", edgecolors=line.get_color(), zorder=3)

    val_dir = Path(args.data_root) / f"test_x{s}" / "DIV2K_val"
    if val_dir.exists():
        vs = TestSet(val_dir)
        n_val = len(vs)
        bic = np.mean([psnr(predict(None, lr, s)[1], rgb2y(hr), s) for _, lr, hr in vs])
        ax.axhline(bic, color="grey", ls="--", lw=1, label=f"bicubic ({bic:.2f} dB)")
    ax.set_xlabel("training step")
    ax.set_ylabel(f"DIV2K-val PSNR (dB), x{s}")
    ax.set_title(f"Validation PSNR on {n_val or '?'} DIV2K-val images (circle = selected checkpoint)",
                 fontsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    out = Path(args.out) / f"x{s}" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=300)
    fig.savefig(out / "training_curves.pdf")
    print(f"wrote {out}/training_curves.png and .pdf")


if __name__ == "__main__":
    main()
