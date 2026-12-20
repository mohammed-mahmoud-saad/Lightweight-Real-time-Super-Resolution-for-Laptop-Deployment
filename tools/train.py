"""Train any registered model on DIV2K -- CPU friendly, resumable (M1 Sec. 5.1).

    python tools/train.py --config configs/fsrcnn_x4.yaml --iters 2000 --name pilot_x4   # pilot
    python tools/train.py --config configs/fsrcnn_x4.yaml                                # full run
    python tools/train.py --config configs/fsrcnn_x4.yaml --resume                       # after Ctrl-C

Checkpoint selection (M1 Sec. 3.1): every ``val_every`` steps the model is evaluated on the
DIV2K validation images (0801-0900, PSNR on Y, float path); the checkpoint with the highest
validation PSNR becomes ``model.pth``. The five test sets are never used during training.

Everything is written to experiments/<name>/:
    config.yaml  settings used          env.json      software/hardware info
    train.log    readable log           metrics.csv   step, loss, lr, val PSNR, elapsed time
    last.pth     full state (--resume)  model.pth     best-validation weights (used by test.py)
    final.pth    weights at the last step               selection.json  which step was chosen
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

# Workers pass batches through shared memory files, not file descriptors, so the
# default "ulimit -n 1024" on Ubuntu is never reached.
torch.multiprocessing.set_sharing_strategy("file_system")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srlib.data import TestSet, TrainPatches, worker_init_fn  # noqa: E402
from srlib.infer import predict  # noqa: E402
from srlib.metrics import psnr  # noqa: E402
from srlib.models import build_model, count_params  # noqa: E402
from srlib.utils import environment_info, get_logger, rgb2y, save_json, set_seed  # noqa: E402

DEFAULTS = dict(
    name=None, model="fsrcnn", model_args={}, scale=4, color="rgb", data_root="data/prepared",
    lr_patch=48, batch_size=16, iters=100_000, lr=2e-4, betas=[0.9, 0.999], lr_min=1e-6,
    weight_decay=0.0, warmup_iters=0, lambda_g=0.0, repeat=20, workers=2, threads=0, seed=0,
    val_every=5_000, val_limit=None, save_every=1_000, log_every=100, train_limit=None,
)


def load_config(args) -> dict:
    cfg = dict(DEFAULTS)
    with open(args.config) as f:
        cfg.update(yaml.safe_load(f) or {})
    for key in ("iters", "threads", "batch_size", "workers", "seed", "name", "train_limit",
                "val_every", "val_limit", "lambda_g"):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if not cfg["name"]:
        cfg["name"] = Path(args.config).stem
    return cfg


def lr_at(it: int, cfg: dict) -> float:
    """Optional linear warm-up, then cosine decay from lr to lr_min over ``iters`` steps."""
    if cfg["warmup_iters"] and it < cfg["warmup_iters"]:
        return cfg["lr"] * (it + 1) / cfg["warmup_iters"]
    t = min(1.0, it / max(1, cfg["iters"]))
    return cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * t))


class GradientLoss(torch.nn.Module):
    """M1 eq. (8): 1/2 sum_{d in x,y} mean|S_d * y_pred - S_d * y|, Sobel normalised by 8,
    applied per channel on valid pixels only (no padding), identically for prediction and
    target -- the same boundary handling as Student B's training code."""

    def __init__(self, channels: int):
        super().__init__()
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        k = torch.stack([sx, sx.t()])[:, None]                 # (2,1,3,3)
        self.register_buffer("k", k.repeat(channels, 1, 1, 1))  # (2C,1,3,3)
        self.c = channels

    def forward(self, pred, target):
        gp = F.conv2d(pred, self.k, groups=self.c)        # valid region, no padding
        gt = F.conv2d(target, self.k, groups=self.c)
        return (gp - gt).abs().mean()          # mean over x and y maps = 1/2 * sum of means


def cpu_state(model):
    """State dict on the CPU, so checkpoints trained on a GPU load on any machine."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


@torch.no_grad()
def validate(model, val_set, scale, color) -> float:
    model.eval()
    vals = [psnr(predict(model, lr, scale, color)[1], rgb2y(hr), scale) for _, lr, hr in val_set]
    model.train()
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if available), cpu or cuda; results do not depend on it")
    ap.add_argument("--name")
    ap.add_argument("--iters", type=int)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--batch-size", dest="batch_size", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--val-every", dest="val_every", type=int)
    ap.add_argument("--val-limit", dest="val_limit", type=int,
                    help="validate on the first N DIV2K-val images only (quick checks)")
    ap.add_argument("--lambda-g", dest="lambda_g", type=float, help="gradient-loss weight (M1 RQ2)")
    ap.add_argument("--train-limit", dest="train_limit", type=int,
                    help="train on the first N DIV2K images only (state it in the report)")
    args = ap.parse_args()
    cfg = load_config(args)

    exp = Path("experiments") / cfg["name"]
    if exp.exists() and not args.resume and (exp / "last.pth").exists():
        sys.exit(f"{exp} already has a run. Use --resume to continue or --name to start a new one.")
    exp.mkdir(parents=True, exist_ok=True)
    log = get_logger("train", exp / "train.log")

    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    set_seed(cfg["seed"])
    s, color = cfg["scale"], cfg["color"]

    # ---------------------------------------------------------------- data
    subset = [f"{i:04d}" for i in range(1, cfg["train_limit"] + 1)] if cfg["train_limit"] else None
    train_set = TrainPatches(Path(cfg["data_root"]) / "train_div2k", s, cfg["lr_patch"],
                             cfg["repeat"], color=color, subset=subset)
    gen = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                        num_workers=cfg["workers"], worker_init_fn=worker_init_fn,
                        generator=gen, persistent_workers=cfg["workers"] > 0)
    val_set = list(TestSet(Path(cfg["data_root"]) / f"test_x{s}" / "DIV2K_val",
                           limit=cfg["val_limit"]))

    # --------------------------------------------------------------- model
    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                       else ("cpu" if args.device == "auto" else args.device))
    model = build_model(cfg["model"], s, color, **cfg["model_args"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                           weight_decay=cfg["weight_decay"])
    pix_loss = torch.nn.L1Loss()
    grad_loss = GradientLoss(3 if color == "rgb" else 1).to(dev) if cfg["lambda_g"] > 0 else None
    start_it, elapsed, best = 0, 0.0, {"psnr": -1.0, "iter": 0}

    if args.resume and (exp / "last.pth").exists():
        ck = torch.load(exp / "last.pth", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_it, elapsed = ck["iter"], ck.get("elapsed", 0.0)
        best = ck.get("best", best)
        torch.set_rng_state(ck["torch_rng"].cpu())
        np.random.set_state(ck["np_rng"])
        log.info(f"resumed from step {start_it} (best val so far {best['psnr']:.3f} dB at {best['iter']})")
    else:
        with open(exp / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        save_json(environment_info(), exp / "env.json")
        with open(exp / "metrics.csv", "w", newline="") as f:
            csv.writer(f).writerow(["iter", "loss", "lr", "val_psnr", "elapsed_s"])

    log.info(f"model={cfg['model']} ({color}) x{s} params={count_params(model):,} "
             f"train_images={len(train_set.hr_files)} val_images={len(val_set)} "
             f"batch={cfg['batch_size']} patch={cfg['lr_patch']} iters={cfg['iters']} "
             f"lr={cfg['lr']} lambda_g={cfg['lambda_g']} threads={torch.get_num_threads()} device={dev}")

    def save_state(it):
        state = dict(model=model.state_dict(), opt=opt.state_dict(), iter=it, elapsed=elapsed,
                     best=best, torch_rng=torch.get_rng_state(), np_rng=np.random.get_state(),
                     cfg=cfg)
        torch.save(state, exp / "last.pth.tmp")
        shutil.move(exp / "last.pth.tmp", exp / "last.pth")      # atomic: never a half file

    # ---------------------------------------------------------------- loop
    model.train()
    it, run_loss, n_loss = start_it, 0.0, 0
    t_last = session_t0 = time.time()
    data_iter = iter(loader)
    try:
        while it < cfg["iters"]:
            try:
                lr_b, hr_b = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                lr_b, hr_b = next(data_iter)
            for g in opt.param_groups:
                g["lr"] = lr_at(it, cfg)
            lr_b, hr_b = lr_b.to(dev, non_blocking=True), hr_b.to(dev, non_blocking=True)
            pred = model(lr_b)                                     # unclipped (M1 Sec. 4.3)
            loss = pix_loss(pred, hr_b)
            if grad_loss is not None:
                loss = loss + cfg["lambda_g"] * grad_loss(pred, hr_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            it += 1
            run_loss += loss.item()
            n_loss += 1
            now = time.time()
            elapsed += now - t_last
            t_last = now

            val = ""
            if it % cfg["val_every"] == 0 or it == cfg["iters"]:
                v = validate(model, val_set, s, color)
                val = f"{v:.4f}"
                if v > best["psnr"]:
                    best = {"psnr": v, "iter": it}
                    torch.save({"model": cpu_state(model), "cfg": cfg, "iter": it,
                                "val_psnr": v}, exp / "model.pth")
                t_last = time.time()        # validation time is not training time
            if it % cfg["log_every"] == 0 or val:
                avg = run_loss / max(n_loss, 1)
                run_loss, n_loss = 0.0, 0
                sec_per_it = (time.time() - session_t0) / max(it - start_it, 1)
                eta = (cfg["iters"] - it) * sec_per_it
                log.info(f"step {it:>7}/{cfg['iters']}  loss {avg:.5f}  lr {lr_at(it, cfg):.2e}"
                         + (f"  val {val} dB (best {best['psnr']:.4f} @ {best['iter']})" if val else "")
                         + f"  [{sec_per_it:.3f} s/step, ETA {eta / 3600:.1f} h]")
                with open(exp / "metrics.csv", "a", newline="") as f:
                    csv.writer(f).writerow([it, f"{avg:.6f}", f"{lr_at(it, cfg):.3e}", val,
                                            f"{elapsed:.1f}"])
            if it % cfg["save_every"] == 0:
                save_state(it)
    except KeyboardInterrupt:
        save_state(it)
        log.info(f"interrupted at step {it}; state saved -> rerun with --resume")
        return

    save_state(it)
    torch.save({"model": cpu_state(model), "cfg": cfg, "iter": it}, exp / "final.pth")
    save_json({"selected_iter": best["iter"], "selected_val_psnr": best["psnr"],
               "final_iter": it, "val_images": len(val_set),
               "training_hours": round(elapsed / 3600, 3)}, exp / "selection.json")
    log.info(f"finished: best val {best['psnr']:.4f} dB at step {best['iter']} -> {exp/'model.pth'}; "
             f"training time {elapsed / 3600:.2f} h")


if __name__ == "__main__":
    main()
