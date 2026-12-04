"""ESPCN -- Shi et al., "Real-Time Single Image and Video Super-Resolution Using an
Efficient Sub-Pixel Convolutional Neural Network", CVPR 2016 (arXiv:1609.05158).

Three convolutions at LR resolution followed by a sub-pixel (pixel-shuffle) layer.
(f1, f2, f3) = (5, 3, 3), (n1, n2) = (64, 32), tanh activations as in the paper.
~25K parameters at x4. Input/output: 1-channel Y in [0, 1].
"""
import torch
from torch import nn


class ESPCN(nn.Module):
    def __init__(self, scale: int = 4, in_ch: int = 1, n1: int = 64, n2: int = 32):
        super().__init__()
        self.scale = scale
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, n1, 5, padding=2), nn.Tanh(),
            nn.Conv2d(n1, n2, 3, padding=1), nn.Tanh(),
            nn.Conv2d(n2, in_ch * scale * scale, 3, padding=1),
        )
        self.upsample = nn.PixelShuffle(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(self.body(x))
