"""Create every LR/HR pair the project uses, with pair checks and manifests (M1 Sec. 3.2).

    python tools/prepare_data.py --scales 2 4

DIV2K (train 0001-0800, validation 0801-0900)
    * LR = the official DIV2K bicubic images when they are present (preferred, M1 3.2.1),
      otherwise generated with our pinned MATLAB-compatible imresize (recorded per image).
    * Pair check: mod-crop(HR, s) must be exactly s x LR in both dimensions, else abort.
    * Train images -> RGB uint8 .npy (memory-mapped during training).
Test sets (Set5, Set14, B100, Urban100, Manga109; HR only)
    * HR mod-cropped from the bottom/right, LR = MATLAB-compatible bicubic (antialiased).
Outputs
    data/prepared/train_div2k/{hr,lr_x2,lr_x4}/NNNN.npy
    data/prepared/test_x{s}/{DIV2K_val,Set5,...}/{hr,lr}/*.png
    data/prepared/manifests/<set>_x{s}.csv   id, shapes, LR source, SHA-256 of the HR file
    data/prepared/manifests/summary.json     counts, checks, environment
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srlib.imresize import imresize  # noqa: E402
from srlib.utils import environment_info, list_images, modcrop, read_rgb, save_json, write_rgb  # noqa: E402

TEST_SETS = ["Set5", "Set14", "B100", "Urban100", "Manga109"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_lr(hr_full: np.ndarray, scale: int, official: Path | None):
    """Return (HR mod-cropped, LR, source string); abort on any shape mismatch."""
    hr = modcrop(hr_full, scale)
    if official is not None and official.exists():
        lr, src = read_rgb(official), "official"
    else:
        lr, src = imresize(hr, 1 / scale), "generated"
    if hr.shape[0] != scale * lr.shape[0] or hr.shape[1] != scale * lr.shape[1]:
        raise RuntimeError(f"pair check failed: HR {hr.shape} vs x{scale} LR {lr.shape} ({official})")
    return hr, lr, src


def _train_item(job):
    hr_path, root, scales, off_dirs = job
    hr_full = read_rgb(hr_path)
    rows = []
    hr_npy = root / "hr" / f"{hr_path.stem}.npy"
    if not hr_npy.exists():
        np.save(hr_npy, hr_full)        # full image: every scale's mod-crop is a sub-region
    digest = sha256(hr_path)
    for s in scales:
        off = off_dirs.get(s)
        hr, lr, src = get_lr(hr_full, s, off / f"{hr_path.stem}x{s}.png" if off else None)
        np.save(root / f"lr_x{s}" / f"{hr_path.stem}.npy", lr)
        rows.append((s, dict(id=hr_path.stem, hr_h=hr.shape[0], hr_w=hr.shape[1],
                             lr_h=lr.shape[0], lr_w=lr.shape[1], lr_source=src, hr_sha256=digest)))
    return rows


def _test_item(job):
    hr_path, out_dir, scale, official = job
    hr, lr, src = get_lr(read_rgb(hr_path), scale, official)
    write_rgb(out_dir / "hr" / f"{hr_path.stem}.png", hr)
    write_rgb(out_dir / "lr" / f"{hr_path.stem}.png", lr)
    return dict(id=hr_path.stem, hr_h=hr.shape[0], hr_w=hr.shape[1], lr_h=lr.shape[0],
                lr_w=lr.shape[1], lr_source=src, hr_sha256=sha256(hr_path))


def write_manifest(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["id"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--scales", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-train", action="store_true", help="only (re)build val/test sets")
    args = ap.parse_args()

    root = Path(args.data)
    out = root / "prepared"
    d2k = root / "DIV2K"
    summary = {"scales": args.scales, "sets": {}, "checks": {}}
    t0 = time.time()

    # ------------------------------------------------------------ DIV2K training set
    train_hr = d2k / "DIV2K_train_HR"
    if train_hr.exists() and not args.skip_train:
        files = list_images(train_hr)
        tr = out / "train_div2k"
        (tr / "hr").mkdir(parents=True, exist_ok=True)
        off_dirs = {}
        for s in args.scales:
            (tr / f"lr_x{s}").mkdir(parents=True, exist_ok=True)
            od = d2k / "DIV2K_train_LR_bicubic" / f"X{s}"
            off_dirs[s] = od if od.exists() else None
        print(f"DIV2K train: {len(files)} images, LR source: "
              + ", ".join(f"x{s}={'official' if off_dirs[s] else 'generated'}" for s in args.scales))
        jobs = [(f, tr, args.scales, off_dirs) for f in files]
        per_scale = {s: [] for s in args.scales}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, rows in enumerate(ex.map(_train_item, jobs, chunksize=2), 1):
                for s, r in rows:
                    per_scale[s].append(r)
                if k % 100 == 0:
                    print(f"  {k}/{len(files)}")
        for s, rows in per_scale.items():
            write_manifest(rows, out / "manifests" / f"DIV2K_train_x{s}.csv")
            summary["sets"][f"DIV2K_train_x{s}"] = len(rows)
    elif not args.skip_train:
        print(f"skipping training set: {train_hr} not found")

    # ------------------------------------------------- validation + test sets
    for s in args.scales:
        sources = {"DIV2K_val": (d2k / "DIV2K_valid_HR", d2k / "DIV2K_valid_LR_bicubic" / f"X{s}")}
        for name in TEST_SETS:
            sources[name] = (root / "benchmark" / name / "HR", None)
        for name, (src, off) in sources.items():
            if not src.exists():
                print(f"[x{s}] {name:10s} not found ({src}) -- skipped")
                continue
            dst = out / f"test_x{s}" / name
            files = list_images(src)
            jobs = [(f, dst, s, (off / f"{f.stem}x{s}.png") if off and off.exists() else None)
                    for f in files]
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                rows = list(ex.map(_test_item, jobs, chunksize=2))
            write_manifest(rows, out / "manifests" / f"{name}_x{s}.csv")
            summary["sets"][f"{name}_x{s}"] = len(rows)
            srcs = sorted({r["lr_source"] for r in rows})
            print(f"[x{s}] {name:10s} {len(rows):4d} images, LR {'/'.join(srcs)}, "
                  f"first HR {rows[0]['hr_h']}x{rows[0]['hr_w']}")

        # check our MATLAB-compatible resize against the official DIV2K LR (10 images)
        off = d2k / "DIV2K_valid_LR_bicubic" / f"X{s}"
        if off.exists():
            diffs = []
            for f in list_images(d2k / "DIV2K_valid_HR")[:10]:
                ours = imresize(modcrop(read_rgb(f), s), 1 / s).astype(int)
                theirs = read_rgb(off / f"{f.stem}x{s}.png").astype(int)
                diffs.append((int(np.abs(ours - theirs).max()), float((ours != theirs).mean())))
            summary["checks"][f"official_vs_generated_x{s}"] = {
                "images": 10, "max_abs_diff": max(d[0] for d in diffs),
                "fraction_values_different": float(np.mean([d[1] for d in diffs]))}
            print(f"[x{s}] our imresize vs official DIV2K LR (10 val images): max |diff| = "
                  f"{max(d[0] for d in diffs)} grey levels, "
                  f"{100 * np.mean([d[1] for d in diffs]):.3f}% of values differ")

    note = root / "benchmark" / "SOURCE.txt"
    if note.exists():
        summary["benchmark_source"] = note.read_text().strip()
    summary["environment"] = environment_info()
    summary["seconds"] = round(time.time() - t0, 1)
    save_json(summary, out / "manifests" / "summary.json")
    print(f"done in {time.time() - t0:.0f}s -> {out}  (manifests in {out/'manifests'})")


if __name__ == "__main__":
    main()
