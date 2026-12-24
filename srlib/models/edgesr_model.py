"""Student B's Budgeted EdgeSR (src/edgesr.py), registered so the shared scripts can use it.

The model code is imported unchanged from src/edgesr.py; this wrapper only adapts the
constructor to the registry's signature (scale, in_ch, **model_args). Train with
tools/train.py like every other model, then fold with tools/export_folded.py for deployment.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from edgesr import EdgeSR as _EdgeSR  # noqa: E402  (Student B's model, unchanged)


class EdgeSR(_EdgeSR):
    def __init__(self, scale, in_ch=3, c=24, b=4, rep=True):
        if in_ch != 3:
            raise ValueError("Budgeted EdgeSR is an RGB model (color: rgb)")
        super().__init__(scale, c=c, b=b, rep=rep)


# ---------------------------------------------------------------------------------------------
# Deployment form for runtimes such as ONNX Runtime (stretch goal, tools/onnx_benchmark.py).
# An integer-scale bicubic upsample (PyTorch, a=-0.75, align_corners=False, clamped borders) is
# exactly a replicate pad + one fixed 5x5 depthwise conv to 3*s*s channels + pixel shuffle. The
# network's head also ends in 3*s*s channels before its pixel shuffle, so skip and residual are
# added BEFORE one shared shuffle. Same output as EdgeSR.forward to ~1e-6; no Resize operator.
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def _bicubic_taps(s, a=-0.75):
    def k(t):
        t = abs(t)
        if t <= 1:
            return (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1
        return a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a if t < 2 else 0.0
    taps = []
    for r in range(s):
        src = (r + 0.5) / s - 0.5
        f = int(src // 1)
        t = src - f
        taps.append({f - 1 + j: k(t + 1 - j) for j in range(4)})
    return taps


class BicubicAsConv(nn.Module):
    """Bicubic x s as replicate pad + fixed depthwise conv (3 -> 3*s*s); pixel shuffle not applied."""

    def __init__(self, s, ch=3):
        super().__init__()
        taps = _bicubic_taps(s)
        lo = min(min(t) for t in taps)
        hi = max(max(t) for t in taps)
        w = torch.zeros(ch * s * s, 1, hi - lo + 1, hi - lo + 1)
        for c in range(ch):
            for ry in range(s):
                for rx in range(s):
                    for dy, wy in taps[ry].items():
                        for dx, wx in taps[rx].items():
                            w[c * s * s + ry * s + rx, 0, dy - lo, dx - lo] = wy * wx
        self.register_buffer("weight", w)
        self.pad, self.ch = (-lo, hi, -lo, hi), ch

    def forward(self, x):
        return F.conv2d(F.pad(x, self.pad, mode="replicate"), self.weight, groups=self.ch)


class EdgeSRDeploy(nn.Module):
    """A (folded) EdgeSR with its bicubic skip as a convolution, for export."""

    def __init__(self, m):
        super().__init__()
        self.stem, self.act0, self.blocks, self.head = m.stem, m.act0, m.blocks, m.head
        self.skip = BicubicAsConv(m.scale)
        self.scale = m.scale

    def forward(self, x):
        y = self.head(self.blocks(self.act0(self.stem(x)))) + self.skip(x)
        return F.pixel_shuffle(y, self.scale).clamp(0, 1)


def deploy_form(model):
    """EdgeSRDeploy for an EdgeSR model (any wrapper of src/edgesr.EdgeSR); other models unchanged."""
    if all(hasattr(model, a) for a in ("stem", "act0", "blocks", "head", "shuffle", "scale")):
        return EdgeSRDeploy(model).eval()
    return model
