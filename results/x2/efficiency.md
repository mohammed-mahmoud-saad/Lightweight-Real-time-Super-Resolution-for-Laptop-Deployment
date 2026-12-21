| Method | Params | GFLOPs (LR 256²) | LR 256x256, 1 thr | LR 256x256, 4 thr | 720p output, 1 thr | 720p output, 4 thr |
|---|---|---|---|---|---|---|
| Bicubic | - | - | 31.1 / 35.4 | 30.6 / 37.7 | 101.4 / 107.6 | 97.9 / 103.8 |
| FSRCNN | 24.7K | 3.19 | 149.6 / 164.7 | 57.6 / 73.5 | 565.3 / 601.4 | 225.0 / 268.6 |

x2; latency in ms as median / p95 over 3 sessions x 200 runs (bicubic: 20 runs); batch 1, FP32; CPU: Intel(R) Core(TM) i7-4910MQ CPU @ 2.90GHz
