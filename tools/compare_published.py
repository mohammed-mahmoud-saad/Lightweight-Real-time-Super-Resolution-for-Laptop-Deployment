"""Baseline-reproduction table: our measured numbers next to published ones.

    python tools/compare_published.py --scale 4      # after tools/test.py

Published values: ECBSR (Zhang et al., ACM MM 2021), Table 1, PSNR (dB) / SSIM on Y.
Bicubic must match (it validates data + metric pipeline). The published FSRCNN is the
original single-channel (Y) model, so it is compared with our optional "FSRCNN (Y)" run;
our main "FSRCNN (RGB)" adaptation has no published counterpart (M1 Sec. 3.3).
Writes results/x{s}/reproduction.md and reproduction.tex
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

PUBLISHED = {  # ECBSR Table 1
    2: {"Bicubic": {"Set5": (33.68, 0.9307), "Set14": (30.24, 0.8693), "B100": (29.56, 0.8439),
                    "Urban100": (26.88, 0.8408)},
        "FSRCNN (Y)": {"Set5": (36.98, 0.9556), "Set14": (32.62, 0.9087), "B100": (31.50, 0.8904),
                       "Urban100": (29.85, 0.9009)}},
    4: {"Bicubic": {"Set5": (28.43, 0.8113), "Set14": (26.00, 0.7025), "B100": (25.96, 0.6682),
                    "Urban100": (23.14, 0.6577)},
        "FSRCNN (Y)": {"Set5": (30.70, 0.8657), "Set14": (27.59, 0.7535), "B100": (26.96, 0.7128),
                       "Urban100": (24.60, 0.7258)}},
}
SETS = ["Set5", "Set14", "B100", "Urban100"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    s = args.scale
    out = Path(args.results) / f"x{s}"
    ours = {}
    with open(out / "summary.csv") as f:
        for r in csv.DictReader(f):
            ours[(r["method"], r["set"])] = (float(r["psnr"]), float(r["ssim"]))

    md = ["| Method | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    tex = [r"\begin{tabular}{@{}ll" + "c" * len(SETS) + "@{}}", r"\toprule",
           r"\textbf{Method} & & " + " & ".join(rf"\textbf{{{x}}}" for x in SETS) + r" \\", r"\midrule"]
    for method, pub in PUBLISHED[s].items():
        if not any((method, st) in ours for st in SETS):
            continue
        rows = {"ours": [], "published": [], "$\\Delta$ PSNR": []}
        for st in SETS:
            o, p = ours.get((method, st)), pub.get(st)
            rows["ours"].append(f"{o[0]:.2f} / {o[1]:.4f}" if o else "--")
            rows["published"].append(f"{p[0]:.2f} / {p[1]:.4f}" if p else "--")
            rows["$\\Delta$ PSNR"].append(f"{o[0] - p[0]:+.2f}" if o and p else "--")
        for i, (k, v) in enumerate(rows.items()):
            md.append(f"| {method if i == 0 else ''} {k} | " + " | ".join(v) + " |")
            tex.append(f"{method if i == 0 else ''} & {k} & " + " & ".join(v) + r" \\")
        tex.append(r"\addlinespace")
    if tex[-1] == r"\addlinespace":
        tex.pop()
    tex += [r"\bottomrule", r"\end{tabular}"]
    note = f"x{s}; published = ECBSR (Zhang et al., 2021), Table 1; ours = float metric path"
    (out / "reproduction.md").write_text("\n".join(md).replace("$\\Delta$", "Δ") + f"\n\n{note}\n")
    (out / "reproduction.tex").write_text("\n".join(tex) + f"\n% {note}\n")
    print("\n".join(md).replace("$\\Delta$", "Δ"))
    print(f"\nwrote {out}/reproduction.md and reproduction.tex")


if __name__ == "__main__":
    main()
