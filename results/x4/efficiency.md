| Method | Params | GFLOPs (LR 256²) | LR 256x256, 1 thr | LR 256x256, 4 thr | 720p output, 1 thr | 720p output, 4 thr |
|---|---|---|---|---|---|---|
| Bicubic | - | - | 180.0 / 198.1 | 179.9 / 202.1 | 157.5 / 178.0 | 153.4 / 168.7 |
| FSRCNN (RGB) | 24.7K | 3.19 | 168.1 / 189.3 | 80.0 / 103.6 | 136.7 / 168.4 | 84.7 / 121.5 |

x4; latency in ms as median / p95 over 3 sessions x 200 runs (bicubic: 20 runs); batch 1, FP32; CPU: Intel(R) Core(TM) i7-4910MQ CPU @ 2.90GHz
