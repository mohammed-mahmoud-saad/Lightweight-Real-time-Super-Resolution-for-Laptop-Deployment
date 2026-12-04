"""FSRCNN -- Dong, Loy & Tang, "Accelerating the Super-Resolution Convolutional Neural
Network", ECCV 2016 (arXiv:1608.00367).

Hour-glass network working entirely at LR resolution; a 9x9 transposed convolution
("deconvolution") upsamples at the end. Default (d, s, m) = (56, 12, 4) is the paper's
main model (~12K parameters at x4). Input/output: 1-channel Y in [0, 1].
"""
import math

import torch
from torch import nn


class FSRCNN(nn.Module):
    def __init__(self, scale: int = 4, in_ch: int = 1, d: int = 56, s: int = 12, m: int = 4):
        super().__init__()
        self.scale = scale
        self.feature = nn.Sequential(nn.Conv2d(in_ch, d, 5, padding=2), nn.PReLU(d))
        self.shrink = nn.Sequential(nn.Conv2d(d, s, 1), nn.PReLU(s))
        mapping = []
        for _ in range(m):
            mapping += [nn.Conv2d(s, s, 3, padding=1), nn.PReLU(s)]
        self.mapping = nn.Sequential(*mapping)
        self.expand = nn.Sequential(nn.Conv2d(s, d, 1), nn.PReLU(d))
        self.deconv = nn.ConvTranspose2d(d, in_ch, 9, stride=scale, padding=4,
                                         output_padding=scale - 1)
        self._init_weights()

    def _init_weights(self):
        # Paper: Gaussian init with std sqrt(2 / fan_out) for convs, 0.001 for deconv.
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                fan = mod.out_channels * mod.weight[0][0].numel()
                nn.init.normal_(mod.weight, 0.0, math.sqrt(2.0 / fan))
                nn.init.zeros_(mod.bias)
        nn.init.normal_(self.deconv.weight, 0.0, 0.001)
        nn.init.zeros_(self.deconv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature(x)
        x = self.shrink(x)
        x = self.mapping(x)
        x = self.expand(x)
        return self.deconv(x)
