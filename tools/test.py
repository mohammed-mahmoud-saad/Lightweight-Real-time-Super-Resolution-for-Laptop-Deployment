"""Evaluate bicubic and trained models on the test sets (PSNR/SSIM, Y channel).

    python tools/test.py --scale 4 --methods bicubic fsrcnn_x4 espcn_x4
    python tools/test.py --scale 4 --methods bicubic fsrcnn_x4 --save-images

A method is either ``bicubic`` or the name of a folder in experiments/ (its model.pth is
loaded) or a path to a .pth file. Results go to results/x{scale}/:
    summary.csv        one row per (method, set): mean PSNR / SSIM
    per_image.csv      every image, for error analysis and significance checks
    summary.md         Markdown table (paste into README / slides)
    table.tex          booktabs LaTeX table, best value per column in bold (for the report)
    env.json           software/hardware used for the numbers
    images/<method>/<set>/*.png   (with --save-images) colour SR outputs for figures
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srlib.data import TestSet  # noqa: E402
from srlib.infer import predict, to_uint8  # noqa: E402
from srlib.metrics import psnr, ssim  # noqa: E402
from srlib.models import build_model, count_params  # noqa: E402
from srlib.utils import environment_info, rgb2y, save_json, write_rgb  # noqa: E402

DEFAULT_SETS = ["Set5", "Set14", "B100", "Urban100", "Manga109"]   # M1: the five test sets
PRETTY = {"bicubic": "Bicubic"}
PRETTY_MODELS = {"fsrcnn": "FSRCNN", "espcn": "ESPCN", "ecbsr": "ECBSR"}


def _load_edgesr(path: Path, ck: dict, scale: int, label: str | None):
    """Student B's checkpoint contract (M1): {state_dict, config}, loaded with
    edgesr.load_checkpoint from B's code in <repo>/src/edgesr.py."""
    src = Path(__file__).resolve().parents[1] / "src"
    if not (src / "edgesr.py").exists():
        sys.exit(f"{path} is a Budgeted EdgeSR checkpoint, but {src/'edgesr.py'} is missing -- "
                 "merge Student B's src/ folder into this repository")
    sys.path.insert(0, str(src))
    import edgesr  # noqa: E402  (Student B's module)
    out = edgesr.load_checkpoint(str(path))
    model = out[0] if isinstance(out, (tuple, list)) else out
    cfg = ck.get("config", {}) or {}
    ck_scale = cfg.get("scale", scale)
    if int(ck_scale) != scale:
        sys.exit(f"{path} is a x{ck_scale} checkpoint, not x{scale}")
    model.eval()
    display = label or cfg.get("name") or path.stem
    return display, model, count_params(model), "rgb"


def load_method(name: str, scale: int):
    """Return (display_name, model or None, n_params, color).

    ``name`` is ``bicubic``, an experiment folder under experiments/, a checkpoint path
    (.pth/.pt), or ``LABEL=path`` to set the name shown in tables (e.g. ``P1=ckpt/p1_x2.pt``).
    Both checkpoint formats are accepted: this repository's {model, cfg} and Student B's
    {state_dict, config}.
    """
    if name == "bicubic":
        return "Bicubic", None, 0, "rgb"
    label = None
    if "=" in name:
        label, name = name.split("=", 1)
    path = Path(name)
    if path.suffix not in (".pth", ".pt"):
        path = Path("experiments") / name / "model.pth"
    if not path.exists():
        sys.exit(f"cannot find {path} -- finish training or pass the right name")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "state_dict" in ck and "config" in ck:
        return _load_edgesr(path, ck, scale, label)
    cfg = ck["cfg"]
    if cfg["scale"] != scale:
        sys.exit(f"{path} was trained for x{cfg['scale']}, not x{scale}")
    color = cfg.get("color", "y")
    model = build_model(cfg["model"], scale, color, **cfg.get("model_args", {}))
    model.load_state_dict(ck["model"])
    model.eval()
    run_name = cfg.get("name", path.parent.name)
    # "fsrcnn_x4" -> "FSRCNN"; any other run name (e.g. an ablation) is shown as is
    base = PRETTY_MODELS.get(cfg["model"], cfg["model"])
    if label:
        display = label
    elif run_name == f"{cfg['model']}_x{scale}":         # e.g. fsrcnn_x4   -> FSRCNN (RGB)
        display = f"{base} (RGB)" if color == "rgb" else f"{base} (Y)"
    elif run_name == f"{cfg['model']}_y_x{scale}":       # e.g. fsrcnn_y_x4 -> FSRCNN (Y)
        display = f"{base} (Y)"
    else:                                                # ablations keep their run name
        display = run_name
    return display, model, count_params(model), color


def latex_table(rows, sets, scale) -> str:
    """booktabs table: methods x sets, 'PSNR / SSIM', best per column in bold."""
    methods = list(dict.fromkeys(r["method"] for r in rows))
    get = {(r["method"], r["set"]): r for r in rows}
    best = {}
    for st in sets:
        vals = [(get[m, st]["psnr"], get[m, st]["ssim"]) for m in methods if (m, st) in get]
        if vals:
            best[st] = (max(v[0] for v in vals), max(v[1] for v in vals))
    lines = [r"\begin{tabular}{@{}lr" + "c" * len(sets) + "@{}}", r"\toprule",
             r"\textbf{Method} & \textbf{Params} & " +
             " & ".join(rf"\textbf{{{s.replace('_', chr(92) + '_')}}}" for s in sets) + r" \\",
             r"\midrule"]
    for m in methods:
        params = get[m, sets[0]]["params"] if (m, sets[0]) in get else 0
        cells = []
        for st in sets:
            if (m, st) not in get:
                cells.append("--")
                continue
            p, q = get[m, st]["psnr"], get[m, st]["ssim"]
            ps = rf"\textbf{{{p:.2f}}}" if abs(p - best[st][0]) < 5e-3 else f"{p:.2f}"
            qs = rf"\textbf{{{q:.4f}}}" if abs(q - best[st][1]) < 5e-5 else f"{q:.4f}"
            cells.append(f"{ps} / {qs}")
        pstr = "--" if not params else f"{params / 1000:.1f}K"
        lines.append(f"{PRETTY.get(m, m).replace('_', chr(92) + '_')} & {pstr} & "
                     + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + f"\n% x{scale}, PSNR (dB) / SSIM on Y, border {scale} px cropped\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--methods", nargs="+", default=["bicubic"])
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    ap.add_argument("--data-root", default="data/prepared")
    ap.add_argument("--out", default="results")
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quantize", action="store_true",
                    help="round SR to 8 bit before metrics (only to compare with papers that "
                         "evaluate saved PNGs; the M1 protocol uses the float path)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    s = args.scale
    out = Path(args.out) / (f"x{s}_8bit" if args.quantize else f"x{s}")
    out.mkdir(parents=True, exist_ok=True)
    sets = [st for st in args.sets if (Path(args.data_root) / f"test_x{s}" / st).exists()]
    missing = set(args.sets) - set(sets)
    if missing:
        print(f"note: skipping sets not prepared: {sorted(missing)}")

    summary, per_image = [], []
    for name in args.methods:
        disp, model, n_params, color = load_method(name, s)
        if args.quantize:
            disp += " (8-bit)"
        for st in sets:
            ps, ss = [], []
            for img_name, lr, hr in TestSet(Path(args.data_root) / f"test_x{s}" / st):
                sr_rgb, y_sr = predict(model, lr, s, color, quantize=args.quantize)
                y_hr = rgb2y(hr)
                p, q = psnr(y_sr, y_hr, s), ssim(y_sr, y_hr, s)
                ps.append(p), ss.append(q)
                per_image.append(dict(method=disp, set=st, image=img_name,
                                      psnr=round(p, 4), ssim=round(q, 5)))
                if args.save_images:
                    write_rgb(out / "images" / disp / st / f"{img_name}.png", to_uint8(sr_rgb))
            summary.append(dict(method=disp, set=st, n=len(ps), params=n_params,
                                psnr=float(np.mean(ps)), ssim=float(np.mean(ss))))
            print(f"{disp:>14s} | {st:10s} | {np.mean(ps):6.2f} dB | {np.mean(ss):.4f} | {len(ps)} imgs")

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "set", "n", "params", "psnr", "ssim"])
        w.writeheader()
        for r in summary:
            w.writerow({**r, "psnr": f"{r['psnr']:.4f}", "ssim": f"{r['ssim']:.5f}"})
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "set", "image", "psnr", "ssim"])
        w.writeheader()
        w.writerows(per_image)

    methods = list(dict.fromkeys(r["method"] for r in summary))
    md = ["| Method | Params | " + " | ".join(sets) + " |",
          "|---|---|" + "---|" * len(sets)]
    for m in methods:
        row = {r["set"]: r for r in summary if r["method"] == m}
        prm = row[sets[0]]["params"] if sets and sets[0] in row else 0
        md.append(f"| {m} | {'-' if not prm else f'{prm/1000:.1f}K'} | " + " | ".join(
            f"{row[st]['psnr']:.2f} / {row[st]['ssim']:.4f}" if st in row else "-" for st in sets) + " |")
    path_note = "8-bit quantised outputs" if args.quantize else "float path, no 8-bit quantisation"
    (out / "summary.md").write_text("\n".join(md) + f"\n\nx{s}, PSNR (dB) / SSIM on Y channel, "
                                    f"{s}-pixel border cropped, {path_note}.\n")
    (out / "table.tex").write_text(latex_table(summary, sets, s))
    save_json({**environment_info(), "methods": args.methods, "sets": sets,
               "quantize": args.quantize}, out / "env.json")
    print(f"\nwrote {out}/summary.csv, per_image.csv, summary.md, table.tex")


if __name__ == "__main__":
    main()
