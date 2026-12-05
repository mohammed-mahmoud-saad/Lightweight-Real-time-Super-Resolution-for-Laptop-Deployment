"""Efficiency benchmark following the M1 protocol (Sec. 4.4 and 5.4).

    python tools/benchmark.py --scale 4 --methods bicubic fsrcnn_x4
    python tools/benchmark.py --scale 4 --methods bicubic fsrcnn_x4 --threads 1 --sessions 1  # quick

Protocol
  * batch 1, FP32, model.eval() + torch.inference_mode(), model-only latency (no disk I/O);
  * thread counts: 1 (primary) and 4 (secondary), set with torch.set_num_threads;
  * 50 warm-up forwards, then 200 timed forwards (time.perf_counter), repeated in
    ``--sessions`` sessions (default 3); we report the median and p95 over all timed runs
    and the spread of the per-session medians;
  * input sizes: LR 256x256 (micro-benchmark, also used for FLOPs as in NTIRE) and the
    deployment target 1280x720 output (x2: LR 640x360, x4: LR 320x180);
  * FLOPs from torch.utils.flop_counter for a 256x256 LR input; 1 MAC = 2 FLOPs;
  * bicubic = our MATLAB-compatible NumPy implementation on the RGB image (single-threaded
    NumPy); its timing uses fewer runs because it is much slower than the models.
Outputs: results/x{s}/efficiency.csv / .md / .tex and efficiency_env.json
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srlib.imresize import imresize  # noqa: E402
from srlib.utils import environment_info, save_json  # noqa: E402
from tools.test import load_method  # noqa: E402

TARGET_LR = {2: (360, 640), 3: (240, 427), 4: (180, 320)}   # -> 1280x720 output


def timed_runs(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def p95(xs):
    return float(np.percentile(xs, 95))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--methods", nargs="+", default=["bicubic"])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--bicubic-runs", type=int, default=20)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    s = args.scale
    sizes = {"LR 256x256": (256, 256), "720p output": TARGET_LR[s]}
    rows = []
    for name in args.methods:
        disp, model, n_params, color = load_method(name, s)
        ch = 3 if color == "rgb" else 1
        gmacs = 0.0
        if model is not None:
            # no_grad (not inference_mode): in PyTorch 2.5 FlopCounterMode sees no ops
            # inside inference_mode and would report 0 FLOPs
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                model(torch.rand(1, ch, 256, 256))
            gmacs = fc.get_total_flops() / 2e9
        for size_name, (h, w) in sizes.items():
            for th in args.threads:
                torch.set_num_threads(th)
                all_ms, sess_medians = [], []
                for _ in range(args.sessions):
                    if model is None:
                        img = np.random.default_rng(0).uniform(0, 255, (h, w, 3))
                        ms = timed_runs(lambda: imresize(img, s), 2, args.bicubic_runs)
                    else:
                        x = torch.rand(1, ch, h, w)
                        with torch.inference_mode():
                            ms = timed_runs(lambda: model(x), args.warmup, args.runs)
                    all_ms += ms
                    sess_medians.append(statistics.median(ms))
                med = statistics.median(all_ms)
                row = dict(method=disp, input=size_name, lr_h=h, lr_w=w, threads=th,
                           params=n_params, gmacs_256=round(gmacs, 4),
                           gflops_256=round(2 * gmacs, 4), median_ms=round(med, 3),
                           p95_ms=round(p95(all_ms), 3),
                           session_median_min=round(min(sess_medians), 3),
                           session_median_max=round(max(sess_medians), 3),
                           fps_median=round(1000.0 / med, 2), runs=len(all_ms))
                rows.append(row)
                print(f"{disp:>12s} | {size_name:11s} | {th} thr | median {med:8.2f} ms | "
                      f"p95 {row['p95_ms']:8.2f} ms | {row['fps_median']:6.1f} FPS | "
                      f"sessions {row['session_median_min']:.2f}-{row['session_median_max']:.2f}")

    out = Path(args.out) / f"x{s}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "efficiency.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # compact tables: one row per method, columns = (size, threads) median / p95
    keys = [(sz, th) for sz in sizes for th in args.threads]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    get = {(r["method"], r["input"], r["threads"]): r for r in rows}
    hdr = " | ".join(f"{sz}, {th} thr" for sz, th in keys)
    md = [f"| Method | Params | GFLOPs (LR 256²) | {hdr} |", "|---|---|---|" + "---|" * len(keys)]
    TIMES = r"$\times$"  # kept outside the f-string (Python < 3.12)
    tex = [r"\begin{tabular}{@{}lrr" + "c" * len(keys) + "@{}}", r"\toprule",
           r"& & & " + " & ".join(rf"\multicolumn{{{len(args.threads)}}}{{c}}{{{sz.replace('x', TIMES)}}}"
                                  for sz in sizes) + r" \\",
           r"\textbf{Method} & \textbf{Params} & \textbf{GFLOPs} & "
           + " & ".join(f"{th} thr" for _, th in keys) + r" \\", r"\midrule"]
    for m in methods:
        r0 = get[m, keys[0][0], keys[0][1]]
        p = "-" if not r0["params"] else f"{r0['params'] / 1e3:.1f}K"
        g = "-" if not r0["gflops_256"] else f"{r0['gflops_256']:.2f}"
        cells = [get[m, sz, th] for sz, th in keys]
        md.append(f"| {m} | {p} | {g} | " + " | ".join(
            f"{c['median_ms']:.1f} / {c['p95_ms']:.1f}" for c in cells) + " |")
        tex.append(f"{m.replace('_', chr(92) + '_')} & {p.replace('-', '--')} & {g.replace('-', '--')} & "
                   + " & ".join(f"{c['median_ms']:.1f} / {c['p95_ms']:.1f}" for c in cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    env = environment_info()
    note = (f"x{s}; latency in ms as median / p95 over {args.sessions} sessions x {args.runs} runs "
            f"(bicubic: {args.bicubic_runs} runs); batch 1, FP32; CPU: {env['cpu']}")
    (out / "efficiency.md").write_text("\n".join(md) + f"\n\n{note}\n")
    (out / "efficiency.tex").write_text("\n".join(tex) + f"\n% {note}\n")
    save_json({**env, "protocol": note, "threads": args.threads, "sizes": sizes},
              out / "efficiency_env.json")
    print(f"\n{note}\nwrote {out}/efficiency.csv, efficiency.md, efficiency.tex")


if __name__ == "__main__":
    main()
