"""Student C: matched-protocol quality/runtime comparison (M1 Table 4, M2 row).

Run after tools/test.py and tools/benchmark.py have evaluated *all* methods with the same
script, the same MATLAB-compatible bicubic, the same float metric path and the same machine:

    python tools/assemble_comparison.py --scale 2
    python tools/assemble_comparison.py --scale 4 --quality-set DIV2K_val

Writes results/x{s}/matched.md, matched.tex and figures/quality_latency.png/.pdf:
one row per method with parameters, GFLOPs (LR 256x256), PSNR/SSIM on every evaluated set,
and median/p95 latency at the 720p target with 1 and 4 threads; the plot shows PSNR vs.
single-thread 720p latency with the 33.3 ms real-time line (RQ3).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGET_MS = 1000.0 / 30.0
SET_ORDER = ["DIV2K_val", "Set5", "Set14", "B100", "Urban100", "Manga109"]


def read_csv(path: Path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--results", default="results")
    ap.add_argument("--quality-set", default="DIV2K_val",
                    help="set used on the y-axis of the quality-latency plot")
    args = ap.parse_args()
    s = args.scale
    out = Path(args.results) / f"x{s}"

    quality = read_csv(out / "summary.csv")
    eff_path = out / "efficiency.csv"
    eff = read_csv(eff_path) if eff_path.exists() else []
    methods = list(dict.fromkeys(r["method"] for r in quality))
    sets = [x for x in SET_ORDER if any(r["set"] == x for r in quality)]
    q = {(r["method"], r["set"]): r for r in quality}
    e = {(r["method"], r["input"], r["threads"]): r for r in eff}
    threads = sorted({r["threads"] for r in eff}, key=int)

    def lat(m, th):
        r = e.get((m, "720p output", th))
        return (float(r["median_ms"]), float(r["p95_ms"])) if r else None

    def gfl(m):
        rs = [r for r in eff if r["method"] == m]
        return float(rs[0]["gflops_256"]) if rs else None

    params = {r["method"]: int(r["params"]) for r in quality}

    # ---------------------------------------------------------------- tables
    hdr = ["Method", "Params", "GFLOPs"] + sets + [f"720p {t} thr (ms)" for t in threads]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    best = {st: max(float(q[m, st]["psnr"]) for m in methods if (m, st) in q) for st in sets}
    tex = [r"\begin{tabular}{@{}lrr" + "c" * (len(sets) + len(threads)) + "@{}}", r"\toprule",
           r"\textbf{Method} & \textbf{Params} & \textbf{GFLOPs} & "
           + " & ".join(rf"\textbf{{{x.replace('_', chr(92) + '_')}}}" for x in sets)
           + "".join(rf" & \textbf{{720p, {t} thr}}" for t in threads) + r" \\", r"\midrule"]
    for m in methods:
        p = "-" if not params.get(m) else f"{params[m] / 1e3:.1f}K"
        g = gfl(m)
        gs = "-" if not g else f"{g:.2f}"
        qs_md, qs_tex = [], []
        for st in sets:
            if (m, st) not in q:
                qs_md.append("-"); qs_tex.append("--")
                continue
            ps, ss = float(q[m, st]["psnr"]), float(q[m, st]["ssim"])
            qs_md.append(f"{ps:.2f} / {ss:.4f}")
            pt = rf"\textbf{{{ps:.2f}}}" if abs(ps - best[st]) < 5e-3 else f"{ps:.2f}"
            qs_tex.append(f"{pt} / {ss:.4f}")
        ls_md, ls_tex = [], []
        for t in threads:
            v = lat(m, t)
            ls_md.append("-" if not v else f"{v[0]:.1f} / {v[1]:.1f}")
            ls_tex.append("--" if not v else f"{v[0]:.1f} / {v[1]:.1f}")
        md.append(f"| {m} | {p} | {gs} | " + " | ".join(qs_md + ls_md) + " |")
        tex.append(f"{m.replace('_', chr(92) + '_')} & {p.replace('-', '--')} & {gs.replace('-', '--')} & "
                   + " & ".join(qs_tex + ls_tex) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    note = (f"x{s}; PSNR (dB) / SSIM on Y, border {s} shaved, float path; latency = model only, "
            "median / p95 ms, batch 1, FP32, 720p output; GFLOPs at LR 256x256")
    (out / "matched.md").write_text("\n".join(md) + f"\n\n{note}\n")
    (out / "matched.tex").write_text("\n".join(tex) + f"\n% {note}\n")
    print("\n".join(md))

    # ------------------------------------------------------ quality vs latency
    if eff and threads:
        t1 = threads[0]
        fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
        for m in methods:
            v = lat(m, t1)
            if v and (m, args.quality_set) in q:
                y = float(q[m, args.quality_set]["psnr"])
                ax.scatter(v[0], y, s=36, zorder=3)
                ax.annotate(m, (v[0], y), textcoords="offset points", xytext=(5, 4), fontsize=7)
        ax.axvline(TARGET_MS, color="red", ls="--", lw=1, label="33.3 ms (30 FPS)")
        ax.set_xscale("log")
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
        xs = [lat(m, t1)[0] for m in methods if lat(m, t1)]
        lo, hi = min(xs + [TARGET_MS]) / 1.5, max(xs) * 1.5
        ticks = [t for t in (5, 10, 20, 33.3, 50, 100, 200, 500, 1000, 2000, 5000) if lo <= t <= hi]
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"median latency, 720p output, {t1} thread (ms, log scale)")
        ax.set_ylabel(f"PSNR-Y on {args.quality_set} (dB), x{s}")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
        fig.tight_layout()
        (out / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "figures" / "quality_latency.png", dpi=300)
        fig.savefig(out / "figures" / "quality_latency.pdf")
    print(f"\nwrote {out}/matched.md, matched.tex, figures/quality_latency.png")


if __name__ == "__main__":
    main()
