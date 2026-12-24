"""Ablation tables for the final report (RQ1, RQ2, RQ3).

    python tools/ablation_tables.py

Reads (whatever exists):
  results/m2/summary.csv            Student B's 20k-step screening runs (val DIV2K 0801-0810)
  results/x{2,4}/summary.csv        final 100k-step models on the test sets (tools/test.py)
  experiments/edgesr_p{0,1}_x{2,4}/selection.json   their best DIV2K-val PSNR (100 images)
  experiments/rq3_*/selection.json  RQ3 width x depth grid (20k steps, x4, plain)
  results/rq3/x4/efficiency.csv     RQ3 grid latency (tools/benchmark.py --out results/rq3)
Writes results/ablation/{rq1,rq2,rq3}.{md,tex} and results/ablation/rq3_budget.{png,pdf}.
"""
import csv
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(".")
OUT = ROOT / "results" / "ablation"
SETS = ["Set5", "Set14", "B100", "Urban100"]


def read_csv(p):
    return list(csv.DictReader(open(p))) if Path(p).exists() else []


def val_psnr(run):
    p = ROOT / "experiments" / run / "selection.json"
    return json.load(open(p))["selected_val_psnr"] if p.exists() else None


def write(name, md, tex):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md) + "\n")


def mean_sd(xs):
    return (st.mean(xs), st.stdev(xs)) if len(xs) > 1 else (xs[0], None)


def fmt(m, sd=None):
    return f"{m:.2f}" if sd is None else f"{m:.2f} $\\pm$ {sd:.2f}"


def rq1():
    scr = read_csv(ROOT / "results/m2/summary.csv")
    md = ["| Setting | Scale | P0 plain | P1 re-param. | Δ (P1−P0) |", "|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{llccc}", r"\toprule",
           r"Setting & Scale & P0 (plain) & P1 (re-param., folded) & $\Delta$ (P1$-$P0) \\", r"\midrule"]
    for s in ("2", "4"):
        p0 = [float(r["best_val_psnr_y"]) for r in scr if r["exp"] == "P0" and r["scale"] == s]
        p1 = [float(r["best_val_psnr_y"]) for r in scr if r["exp"] == "P1" and r["scale"] == s]
        if p0 and p1:
            (m0, s0), (m1, s1) = mean_sd(p0), mean_sd(p1)
            n = f"{len(p0)} seed{'s' if len(p0) > 1 else ''}"
            md.append(f"| 20k screening, DIV2K 0801–0810, {n} | ×{s} | {m0:.2f}{'' if s0 is None else f' ± {s0:.2f}'} "
                      f"| {m1:.2f}{'' if s1 is None else f' ± {s1:.2f}'} | {m1 - m0:+.2f} |")
            tex.append(f"20k steps, val 0801--0810 ({n}) & $\\times{s}$ & {fmt(m0, s0)} & {fmt(m1, s1)} & ${m1 - m0:+.2f}$ \\\\")
    tex.append(r"\midrule")
    for s in ("2", "4"):
        v0, v1 = val_psnr(f"edgesr_p0_x{s}"), val_psnr(f"edgesr_p1_x{s}")
        if v0 and v1:
            md.append(f"| 100k final, DIV2K-val (100) | ×{s} | {v0:.2f} | {v1:.2f} | {v1 - v0:+.2f} |")
            tex.append(f"100k steps, DIV2K-val (100 images) & $\\times{s}$ & {v0:.2f} & {v1:.2f} & ${v1 - v0:+.2f}$ \\\\")
        q = {(r["method"], r["set"]): float(r["psnr"]) for r in read_csv(ROOT / f"results/x{s}/summary.csv")}
        for t in ("Set5", "Urban100"):
            if ("EdgeSR-P0", t) in q and ("EdgeSR-P1", t) in q:
                a, b = q["EdgeSR-P0", t], q["EdgeSR-P1", t]
                md.append(f"| 100k final, {t} | ×{s} | {a:.2f} | {b:.2f} | {b - a:+.2f} |")
                tex.append(f"100k steps, {t} & $\\times{s}$ & {a:.2f} & {b:.2f} & ${b - a:+.2f}$ \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write("rq1", md, tex)


def rq2():
    scr = read_csv(ROOT / "results/m2/summary.csv")
    p1 = [r for r in scr if r["exp"] == "P1" and r["scale"] == "2" and r["seed"] == "0"]
    p2 = sorted([r for r in scr if r["exp"] == "P2" and r["scale"] == "2"], key=lambda r: float(r["lam"]))
    if not (p1 and p2):
        return
    base = float(p1[0]["best_val_psnr_y"])
    md = ["| Variant | λ_g | PSNR-Y (dB) | Δ vs P1 |", "|---|---|---|---|", f"| P1 | 0 | {base:.2f} | — |"]
    tex = [r"\begin{tabular}{lccc}", r"\toprule", r"Variant & $\lambda_g$ & PSNR-Y (dB) & $\Delta$ vs.\ P1 \\",
           r"\midrule", f"P1 & 0 & {base:.2f} & -- \\\\"]
    for r in p2:
        v = float(r["best_val_psnr_y"])
        md.append(f"| P2 | {float(r['lam']):g} | {v:.2f} | {v - base:+.2f} |")
        tex.append(f"P2 & {float(r['lam']):g} & {v:.2f} & ${v - base:+.2f}$ \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write("rq2", md, tex)


def rq3():
    runs = sorted(p.name for p in (ROOT / "experiments").glob("rq3_c*_b*") if (p / "selection.json").exists())
    eff = read_csv(ROOT / "results/rq3/x4/efficiency.csv")
    if not runs:
        return
    rows = []
    for r in runs:
        c, b = map(int, re.match(r"rq3_c(\d+)_b(\d+)", r).groups())
        lab = f"C{c}B{b}"
        e = {(x["input"], int(x["threads"])): x for x in eff if x["method"] == lab}
        g = lambda k: float(e[k]["median_ms"]) if k in e else None
        p = next((int(x["params"]) for x in eff if x["method"] == lab), None)
        fl = next((float(x["gflops_256"]) for x in eff if x["method"] == lab), None)
        rows.append(dict(c=c, b=b, val=val_psnr(r), params=p, gflops=fl,
                         t1=g(("720p output", 1)), t4=g(("720p output", 4))))
    rows.sort(key=lambda d: (d["gflops"] or 0))
    md = ["| C | B | Params | GFLOPs | DIV2K-val PSNR (dB) | 720p 1 thr (ms) | 720p 4 thr (ms) |", "|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{cccccc}", r"\toprule",
           r"$C$ & $B$ & Params & GFLOPs & PSNR (dB) & 720p latency, 1 / 4 thr (ms) \\", r"\midrule"]
    for d in rows:
        pk = f"{d['params'] / 1000:.1f}K" if d["params"] else "-"
        gf = f"{d['gflops']:.2f}" if d["gflops"] is not None else "-"
        t1 = f"{d['t1']:.1f}" if d["t1"] else "-"
        t4 = f"{d['t4']:.1f}" if d["t4"] else "-"
        md.append(f"| {d['c']} | {d['b']} | {pk} | {gf} | {d['val']:.2f} | {t1} | {t4} |")
        tex.append(f"{d['c']} & {d['b']} & {pk} & {gf} & {d['val']:.2f} & {t1} / {t4} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write("rq3", md, tex)

    pts = [d for d in rows if d["t4"]]
    if pts:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for thr, key, mk in ((1, "t1", "o"), (4, "t4", "s")):
            ax.plot([d[key] for d in pts], [d["val"] for d in pts], mk, label=f"{thr} thread{'s' if thr > 1 else ''}")
            srt = sorted(pts, key=lambda d: d[key])
            for k, d in enumerate(srt):
                # a point with a close neighbour to its right gets its label on the left
                crowded = any(abs(e[key] - d[key]) < 6 and abs(e["val"] - d["val"]) < 0.03 for e in srt[k + 1:])
                ax.annotate(f"C{d['c']}B{d['b']}", (d[key], d["val"]), textcoords="offset points",
                            xytext=(-6, -4) if crowded else (6, -4), ha="right" if crowded else "left",
                            fontsize=7)
        ax.axvline(33.3, ls="--", c="grey", lw=1)
        ax.text(33.3, ax.get_ylim()[1], " 30 FPS (33.3 ms)", fontsize=7, va="top", color="grey")
        ax.set_xlabel("latency per 720p frame (ms, median)")
        ax.set_ylabel("DIV2K-val PSNR-Y (dB), x4")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"rq3_budget.{ext}", dpi=200)
        print(f"wrote {OUT}/rq3_budget.png/.pdf")


if __name__ == "__main__":
    rq1()
    rq2()
    rq3()
