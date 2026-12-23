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
