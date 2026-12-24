"""Inference demo (M3): split-screen bicubic | model video with live latency, on the CPU.

Each output frame is 720p (1280x720). The LR input is made exactly as in evaluation (our
MATLAB-compatible bicubic downscale by s), the model upscales it, and the frame shows bicubic on
the left of a moving divider and the model on the right, with the model's measured latency.

Input, one of:
  default        a camera pan across a DIV2K validation image (no extra data needed)
  --image PATH   a camera pan across your own large image
  --video PATH   frames of a video file, resized to 1280x720 as the HR reference
  --camera N     live webcam N (0 = built-in), resized to 1280x720 as the HR reference

--live shows every frame in a window as soon as it is computed (q or Esc quits). It needs the
GUI build of OpenCV:  pip uninstall -y opencv-python-headless && pip install opencv-python

Examples:
  python tools/demo.py --scale 4 --model "FSRCNN=experiments/fsrcnn_x4_100k/model.pth"
  python tools/demo.py --scale 2 --model "P1=experiments/p1_x2/p1_x2.pt" --threads 1
Output: results/demo/demo_x{s}_<label>.mp4 and a .json with latency/PSNR statistics.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# The demo's own image work (NumPy resize, OpenCV drawing) runs between model calls. Keep it on
# one thread, so idle BLAS/OpenCV worker threads do not compete with PyTorch's threads and
# inflate the latency shown on screen.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srlib.imresize import imresize  # noqa: E402
from srlib.metrics import psnr  # noqa: E402
from srlib.utils import read_rgb, rgb2y, save_json  # noqa: E402
from tools.test import load_method  # noqa: E402

W, H = 1280, 720            # SR output frame (720p)
CW, CH = 1920, 1080         # demo canvas: main view + zoom column + info panel
ZW, ZH = 640, 270           # each of the 4 zoom panels (input, bicubic, model, target)


def pan_frames(img: np.ndarray, n: int):
    """n HR frames of 1280x720 moving smoothly across a larger image (there and back)."""
    h, w = img.shape[:2]
    if h < H or w < W:
        f = max(H / h, W / w)
        img = cv2.resize(img, (int(np.ceil(w * f)), int(np.ceil(h * f))), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    for i in range(n):
        t = 0.5 - 0.5 * np.cos(2 * np.pi * i / max(n - 1, 1))          # 0 -> 1 -> 0
        x = int(round(t * (w - W)))
        y = int(round((0.5 - 0.5 * np.cos(np.pi * i / max(n - 1, 1))) * (h - H)))
        yield img[y:y + H, x:x + W]


def pick_detailed(folder: Path, k: int):
    """The k most detailed images of a folder (mean |Laplacian| at quarter size), so the demo
    shows textures where SR differs visibly from bicubic."""
    files = sorted(folder.glob("*.png"))
    if not files:
        sys.exit(f"no images in {folder} -- run tools/prepare_data.py first")
    score = []
    for f in files:
        g = cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        score.append(float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean()))
    best = np.argsort(score)[::-1][:k]
    return [str(files[i]) for i in sorted(best)]


def multi_pan(paths, n: int, segment: int):
    """n frames: one slow pan of `segment` frames per image, cycling through the images."""
    done, j = 0, 0
    while done < n:
        m = min(segment, n - done)
        yield from pan_frames(read_rgb(paths[j % len(paths)]), m)
        done += m
        j += 1


def most_detailed(hr: np.ndarray, zw: int, zh: int):
    """Centre (x, y) of the zw x zh window with the most fine detail (|Laplacian| at 1/4 size)."""
    g = cv2.cvtColor(cv2.resize(hr, (W // 4, H // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    e = cv2.boxFilter(np.abs(cv2.Laplacian(g, cv2.CV_32F)), -1, (max(zw // 4, 1), max(zh // 4, 1)))
    m = max(zw // 8, 1), max(zh // 8, 1)                     # keep the whole window inside the frame
    e[:m[1]], e[-m[1]:], e[:, :m[0]], e[:, -m[0]:] = 0, 0, 0, 0
    y, x = np.unravel_index(int(np.argmax(e)), e.shape)
    return 4 * x + 2, 4 * y + 2


def video_frames(path, n: int):
    """Frames of a video file or camera (path is an int); n <= 0 means until the source ends."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"cannot open {'camera' if isinstance(path, int) else 'video'} {path}")
    if isinstance(path, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    k = 0
    while n <= 0 or k < n:
        ok, bgr = cap.read()
        if not ok:
            break
        yield cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
        k += 1
    cap.release()


def label(img: np.ndarray, text: str, org, scale=0.8):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="as in tools/test.py, e.g. 'FSRCNN=experiments/fsrcnn_x4_100k/model.pth'")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1, help="1 = our primary latency setting")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--image", help="large image to pan across")
    src.add_argument("--video", help="video file")
    src.add_argument("--camera", type=int, help="webcam index (0 = built-in camera)")
    ap.add_argument("--live", action="store_true", help="show frames in a window while computing")
    ap.add_argument("--small-window", action="store_true", help="live window at 2/3 size (small screens)")
    ap.add_argument("--frames", type=int, default=1800,
                    help="number of frames (1800 = 60 s at 30 FPS); 0 = until q (camera/video)")
    ap.add_argument("--segment", type=int, default=450,
                    help="frames per image in the default pan (450 = 15 s)")
    ap.add_argument("--zoom", type=int, default=4, help="magnification of the zoom panels")
    ap.add_argument("--fps", type=int, default=30, help="playback rate of the written video")
    ap.add_argument("--data-root", default="data/prepared")
    ap.add_argument("--out", default="results/demo")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    s = args.scale
    name, model, n_params, color = load_method(args.model, s)
    if model is None:
        sys.exit("--model must be a trained model (bicubic is always shown on the left)")
    if color != "rgb":
        sys.exit("the demo expects an RGB model")

    if args.camera is not None:
        frames, source = video_frames(args.camera, args.frames), f"camera {args.camera}"
    elif args.video:
        frames, source = video_frames(args.video, args.frames), args.video
    else:
        n = args.frames or 1800
        if args.image:
            paths = [args.image]
        else:
            k = max(1, int(np.ceil(n / args.segment)))
            paths = pick_detailed(Path(args.data_root) / f"test_x{s}" / "DIV2K_val" / "hr", k)
        frames = multi_pan(paths, n, args.segment)
        source = ", ".join(Path(p).name for p in paths)
        print(f"source images: {source}")

    if args.live:
        try:
            cv2.namedWindow("Budgeted EdgeSR demo (q to quit)", cv2.WINDOW_AUTOSIZE)
        except cv2.error:
            sys.exit("--live needs the GUI build of OpenCV:\n"
                     "  pip uninstall -y opencv-python-headless && pip install opencv-python")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    out_mp4 = out_dir / f"demo_x{s}_{safe}.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (CW, CH))
    # region shown in the zoom panels, a multiple of s so the LR input crop lines up exactly
    zw = ZW // args.zoom // s * s
    zh = ZH // args.zoom // s * s
    cx, cy = W / 2, H / 2                                      # smoothed centre of the red box

    # warm-up so the first frames are not slower than the rest
    with torch.inference_mode():
        x0 = torch.zeros(1, 3, H // s, W // s)
        for _ in range(5):
            model(x0)

    fast = args.live or args.camera is not None
    lat, gains = [], []
    for i, hr in enumerate(frames):
        if fast:   # live mode: OpenCV resizing (~2 ms) so the window keeps up with the model
            lr = cv2.resize(hr, (W // s, H // s), interpolation=cv2.INTER_AREA)
            bic = cv2.resize(lr, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float64)
        else:      # recorded mode: exactly the evaluation degradation (MATLAB-compatible bicubic)
            lr = np.clip(np.round(imresize(hr.astype(np.float64), 1 / s)), 0, 255).astype(np.uint8)
            bic = np.clip(imresize(lr.astype(np.float64), s), 0, 255)
        x = torch.from_numpy(lr.transpose(2, 0, 1) / 255.0).float()[None]
        with torch.inference_mode():
            t0 = time.perf_counter()
            y = model(x)
            dt = (time.perf_counter() - t0) * 1000
        sr = (y.clamp(0, 1)[0].numpy().transpose(1, 2, 0) * 255.0).astype(np.float64)
        lat.append(dt)
        gains.append(psnr(rgb2y(sr), rgb2y(hr), s) - psnr(rgb2y(bic), rgb2y(hr), s))

        sr8 = np.clip(np.round(sr), 0, 255).astype(np.uint8)
        bic8 = np.clip(np.round(bic), 0, 255).astype(np.uint8)
        canvas = np.full((CH, CW, 3), 24, np.uint8)

        # main view: split screen with a divider that sweeps slowly left and right
        cut = int(W * (0.5 + 0.3 * np.sin(2 * np.pi * i / 150)))
        main = np.ascontiguousarray(np.concatenate([bic8[:, :cut], sr8[:, cut:]], axis=1))
        cv2.line(main, (cut, 0), (cut, H), (255, 255, 0), 2)
        # the red box follows the most detailed area of the frame, smoothly
        tx, ty = most_detailed(hr, zw, zh)
        a = 0.2 if i else 1.0
        cx, cy = (1 - a) * cx + a * tx, (1 - a) * cy + a * ty
        zx = int(np.clip(round((cx - zw / 2) / s) * s, 0, W - zw))
        zy = int(np.clip(round((cy - zh / 2) / s) * s, 0, H - zh))
        cv2.rectangle(main, (zx - 2, zy - 2), (zx + zw + 1, zy + zh + 1), (255, 80, 80), 2)
        label(main, "Bicubic", (20, 40))
        label(main, name, (W - 20 - 15 * len(name), 40))
        canvas[:H, :W] = main

        # zoom column: the red box, magnified with nearest neighbour (real pixels), top to bottom
        # 1 the low-res input the model receives, 2 bicubic, 3 our model, 4 the real HR target
        lr_crop = lr[zy // s:(zy + zh) // s, zx // s:(zx + zw) // s]
        panels = [(lr_crop, f"1  Input: low-res image (x{s} smaller)"),
                  (bic8[zy:zy + zh, zx:zx + zw], "2  Bicubic: classic enlargement"),
                  (sr8[zy:zy + zh, zx:zx + zw], f"3  Our model: {name}"),
                  (hr[zy:zy + zh, zx:zx + zw], "4  Target: real high-res image")]
        for k, (crop, title) in enumerate(panels):
            z = np.ascontiguousarray(cv2.resize(np.ascontiguousarray(crop), (ZW, ZH),
                                                interpolation=cv2.INTER_NEAREST))
            label(z, title, (14, 32), 0.75)
            canvas[k * ZH:(k + 1) * ZH, W:W + ZW] = z
            cv2.line(canvas, (W, k * ZH), (CW, k * ZH), (90, 90, 90), 2)
        cv2.line(canvas, (W, 0), (W, CH), (90, 90, 90), 2)

        # info panel
        med = float(np.median(lat))
        th = f"{args.threads} thread{'s' if args.threads > 1 else ''}"
        rows = [(f"Super-resolution x{s} on a laptop CPU  |  {name} ({n_params:,} parameters)", 1.0),
                (f"input {W // s}x{H // s}  ->  output {W}x{H}   |   {th}, FP32, PyTorch", 0.8),
                (f"this frame: {dt:6.1f} ms      median: {med:6.1f} ms  =  {1000 / med:5.1f} FPS"
                 f"      (real-time target: 33.3 ms = 30 FPS)", 0.8),
                (f"PSNR-Y gain over bicubic:  this frame {gains[-1]:+.2f} dB,"
                 f"  average {np.mean(gains):+.2f} dB", 0.8)]
        for r, (t, sc) in enumerate(rows):
            label(canvas, t, (30, H + 60 + r * 62), sc)
        # FPS bar against the 30 FPS target
        bx, by, bw = 30, H + 60 + 4 * 62 - 20, W - 60
        fps = 1000 / med
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + 18), (70, 70, 70), -1)
        cv2.rectangle(canvas, (bx, by), (bx + int(bw * min(fps / 60, 1)), by + 18),
                      (80, 200, 80) if fps >= 30 else (255, 140, 60), -1)
        tx = bx + bw // 2
        cv2.line(canvas, (tx, by - 6), (tx, by + 24), (255, 255, 255), 2)
        label(canvas, "30 FPS", (tx + 8, by - 8), 0.55)
        frame = canvas
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
        if args.live:
            cv2.imshow("Budgeted EdgeSR demo (q to quit)",
                       cv2.resize(bgr, (CW * 2 // 3, CH * 2 // 3), interpolation=cv2.INTER_AREA)
                       if args.small_window else bgr)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        if (i + 1) % 30 == 0:
            print(f"  frame {i + 1}: {dt:.1f} ms (median so far {med:.1f} ms)")
    writer.release()
    if args.live:
        cv2.destroyAllWindows()

    stats = {"model": name, "params": n_params, "scale": s, "threads": args.threads,
             "frames": len(lat), "source": source, "output": f"{W}x{H}",
             "latency_ms_median": round(float(np.median(lat)), 2),
             "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
             "fps_median": round(1000 / float(np.median(lat)), 2),
             "psnr_gain_db_mean": round(float(np.mean(gains)), 3)}
    save_json(stats, out_mp4.with_suffix(".json"))
    print(f"{name} x{s}: median {stats['latency_ms_median']} ms ({stats['fps_median']} FPS), "
          f"p95 {stats['latency_ms_p95']} ms, mean gain {stats['psnr_gain_db_mean']:+.2f} dB "
          f"over {len(lat)} frames -> {out_mp4}")


if __name__ == "__main__":
    main()
