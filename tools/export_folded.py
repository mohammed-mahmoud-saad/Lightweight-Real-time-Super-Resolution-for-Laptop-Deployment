"""Fold a trained Budgeted EdgeSR run into its deployment form (Student B's checkpoint contract).

    python tools/export_folded.py experiments/edgesr_p1_x2

Reads <run>/model.pth (best validation checkpoint written by tools/train.py), folds every
RepBlock (W = W3 + pad(W1) + I, b = b3 + b1), checks that the folded network gives the same
output, and writes <run>/model_folded.pt = {"state_dict", "config": {scale, c, b, rep, folded}}.
Evaluate and time the folded file:  tools/test.py --methods "P1=<run>/model_folded.pt"
"""
import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srlib.models import build_model, count_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--checkpoint", default="model.pth")
    args = ap.parse_args()

    ck = torch.load(args.run / args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    if cfg["model"] != "edgesr":
        sys.exit(f"{args.run} is a {cfg['model']} run, not Budgeted EdgeSR")
    ma = {"c": 24, "b": 4, "rep": True, **cfg.get("model_args", {})}
    model = build_model("edgesr", cfg["scale"], "rgb", **ma)
    model.load_state_dict(ck["model"])
    model.eval()
    folded = copy.deepcopy(model).fold().eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        diff = (model(x) - folded(x)).abs().max().item()
    if diff > 1e-4:
        sys.exit(f"folding check FAILED: max |diff| = {diff:.2e}")
    out = args.run / "model_folded.pt"
    torch.save({"state_dict": folded.state_dict(),
                "config": {"scale": cfg["scale"], "c": ma["c"], "b": ma["b"], "rep": ma["rep"],
                           "folded": bool(ma["rep"])}}, out)
    print(f"{args.run.name}: {count_params(model):,} training params -> {count_params(folded):,} "
          f"deployed, folding max |diff| = {diff:.1e} -> {out}")


if __name__ == "__main__":
    main()
