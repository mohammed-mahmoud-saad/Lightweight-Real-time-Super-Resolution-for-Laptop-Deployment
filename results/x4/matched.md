| Method | Params | GFLOPs | Set5 | Set14 | B100 | Urban100 | 720p 1 thr (ms) | 720p 4 thr (ms) |
|---|---|---|---|---|---|---|---|---|
| Bicubic | - | - | 28.43 / 0.8114 | 26.09 / 0.7051 | 25.96 / 0.6681 | 23.14 / 0.6583 | 157.5 / 178.0 | 153.4 / 168.7 |
| FSRCNN (RGB) | 24.7K | 3.19 | 28.79 / 0.8177 | 26.38 / 0.7211 | 26.28 / 0.6882 | 23.50 / 0.6757 | 136.7 / 168.4 | 84.7 / 121.5 |

x4; PSNR (dB) / SSIM on Y, border 4 shaved, float path; latency = model only, median / p95 ms, batch 1, FP32, 720p output; GFLOPs at LR 256x256
