"""Stretch goal (M1 Sec. 5.6): the same models on ONNX Runtime, timed against eager PyTorch.

    python tools/onnx_benchmark.py --scale 4 --methods "EdgeSR-P0=experiments/edgesr_p0_x4/model_folded.pt" ...

Each model is exported to ONNX (opset 17, fixed 720p-output input size); Budgeted EdgeSR in its
deployment form (srlib/models/edgesr_model.py: the bicubic skip as an exact fixed convolution,
since ONNX Runtime's bicubic Resize is slow). The ONNX Runtime output is checked against the
original PyTorch model on the same input (max |diff|), and both are timed in the SAME
session with the protocol of tools/benchmark.py: batch 1, FP32, 50 warm-up + 200 timed runs x 3
sessions, median and p95, 1 and 4 threads. Run with the laptop idle.
Writes results/onnx/x{s}/onnx.{csv,md,tex} and the .onnx files in results/onnx/x{s}/models/.
Needs:  pip install onnx onnxruntime
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.test import load_method  # noqa: E402
from srlib.models.edgesr_model import deploy_form  # noqa: E402


def timed(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, required=True)
    ap.add_argument("--methods", nargs="+", required=True, help="trained models, as in tools/test.py")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--out", default="results/onnx")
    args = ap.parse_args()

    import onnxruntime as ort
    s = args.scale
    h, w = 720 // s, 1280 // s                       # input for a 1280x720 output
    out = Path(args.out) / f"x{s}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.methods:
        name, model, n_params, color = load_method(spec, s)
        if model is None:
            sys.exit("bicubic has no network to export")
        model.eval()
        ch = 3 if color == "rgb" else 1
        torch.manual_seed(0)
        x = torch.rand(1, ch, h, w)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        path = out / "models" / f"{safe}_x{s}_{w}x{h}.onnx"
        dep = deploy_form(model)          # EdgeSR: bicubic skip as a conv (no slow Resize op)
        with torch.no_grad():
            ref = model(x).clamp(0, 1).numpy()
            kw = {"dynamo": False} if "dynamo" in torch.onnx.export.__code__.co_varnames else {}
            torch.onnx.export(dep, (x,), str(path), input_names=["lr"], output_names=["sr"],
                              opset_version=17, do_constant_folding=True, **kw)
        xn = x.numpy()
        for th in args.threads:
            torch.set_num_threads(th)
            so = ort.SessionOptions()
            so.intra_op_num_threads = th
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            y = sess.run(None, {"lr": xn})[0]
            diff = float(np.abs(np.clip(y, 0, 1) - ref).max())
            eager, edep, onnx_ = [], [], []
            for _ in range(args.sessions):                 # interleaved, so drift hits all three
                with torch.inference_mode():
                    eager += timed(lambda: model(x), args.warmup, args.runs)
                    if dep is not model:
                        edep += timed(lambda: dep(x), args.warmup, args.runs)
                onnx_ += timed(lambda: sess.run(None, {"lr": xn}), args.warmup, args.runs)
            r = dict(method=name, params=n_params, threads=th,
                     eager_median_ms=float(np.median(eager)), eager_p95_ms=float(np.percentile(eager, 95)),
                     deploy_median_ms=float(np.median(edep)) if edep else float("nan"),
                     onnx_median_ms=float(np.median(onnx_)), onnx_p95_ms=float(np.percentile(onnx_, 95)),
                     max_abs_diff=diff)
            r["speedup"] = r["eager_median_ms"] / r["onnx_median_ms"]
            rows.append(r)
            print(f"{name:>12} | {th} thr | eager {r['eager_median_ms']:7.1f} ms | deploy form "
                  f"{r['deploy_median_ms']:7.1f} ms | ONNX Runtime "
                  f"{r['onnx_median_ms']:7.1f} ms (p95 {r['onnx_p95_ms']:6.1f}) | x{r['speedup']:.2f} | "
                  f"{1000 / r['onnx_median_ms']:5.1f} FPS | max|diff| {diff:.1e}")

    with open(out / "onnx.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    note = (f"x{s}, 720p output (input {w}x{h}); median / p95 ms over {args.sessions} sessions x {args.runs} runs, "
            f"batch 1, FP32; PyTorch {torch.__version__} eager (as trained; and EdgeSR's deployment form, median) vs "
            f"ONNX Runtime {ort.__version__} (CPU, opset 17, deployment form); speed-up = eager / ONNX Runtime")
    md = ["| Method | Threads | PyTorch eager (ms) | PyTorch, deploy form (ms) | ONNX Runtime (ms) | Speed-up | FPS (ORT) | max abs diff |",
          "|---|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lccccccc}", r"\toprule",
           r"Method & Thr. & PyTorch & PyTorch, deploy & ONNX Runtime & Speed-up & FPS & max $|\Delta|$ \\", r"\midrule"]
    for r in rows:
        dm = "–" if r["deploy_median_ms"] != r["deploy_median_ms"] else f"{r['deploy_median_ms']:.1f}"
        md.append(f"| {r['method']} | {r['threads']} | {r['eager_median_ms']:.1f} / {r['eager_p95_ms']:.1f} | {dm} | "
                  f"{r['onnx_median_ms']:.1f} / {r['onnx_p95_ms']:.1f} | ×{r['speedup']:.2f} | "
                  f"{1000 / r['onnx_median_ms']:.1f} | {r['max_abs_diff']:.1e} |")
        tex.append(f"{r['method']} & {r['threads']} & {r['eager_median_ms']:.1f} / {r['eager_p95_ms']:.1f} & {dm} & "
                   f"{r['onnx_median_ms']:.1f} / {r['onnx_p95_ms']:.1f} & $\\times${r['speedup']:.2f} & "
                   f"{1000 / r['onnx_median_ms']:.1f} & {r['max_abs_diff']:.0e} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "onnx.md").write_text("\n".join(md) + "\n\n" + note + "\n")
    (out / "onnx.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md) + "\n\n" + note + f"\nwrote {out}/onnx.csv, onnx.md, onnx.tex")


if __name__ == "__main__":
    main()
