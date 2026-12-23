"""Model registry.

Every model maps an LR tensor in [0,1] (N, C, H, W) to the SR tensor (N, C, sH, sW), with
C = 3 for the RGB main track (M1 Sec. 3.3) or C = 1 for the optional Y-only reference.
Models must accept ``scale`` and ``in_ch`` keyword arguments.

To add a model (e.g. Student B's Budgeted EdgeSR): write it in this folder and add one line
to ``MODELS``; train.py, test.py, benchmark.py and make_figure.py then work unchanged.
"""
from .espcn import ESPCN
from .fsrcnn import FSRCNN
from .edgesr_model import EdgeSR

MODELS = {
    "fsrcnn": FSRCNN,
    "espcn": ESPCN,
    "edgesr": EdgeSR,     # Student B, src/edgesr.py
}

CHANNELS = {"rgb": 3, "y": 1}


def build_model(name: str, scale: int, color: str = "rgb", **kwargs):
    name = name.lower()
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}', choose from {sorted(MODELS)}")
    return MODELS[name](scale=scale, in_ch=CHANNELS[color], **kwargs)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
