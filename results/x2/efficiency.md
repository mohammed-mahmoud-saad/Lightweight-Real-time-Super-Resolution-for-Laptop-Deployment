| Method | Params | GFLOPs (LR 256²) | LR 256x256, 1 thr | LR 256x256, 4 thr | 720p output, 1 thr | 720p output, 4 thr |
|---|---|---|---|---|---|---|
| Bicubic | - | - | 29.5 / 30.5 | 29.9 / 30.3 | 94.0 / 95.3 | 94.0 / 95.1 |
| FSRCNN | 24.7K | 3.19 | 162.1 / 166.6 | 57.0 / 64.4 | 557.6 / 593.4 | 222.6 / 323.9 |
| EdgeSR-P0 | 24.2K | 3.14 | 67.6 / 69.1 | 29.7 / 36.2 | 268.4 / 279.5 | 115.7 / 127.5 |
| EdgeSR-P1 | 24.2K | 3.14 | 66.6 / 67.4 | 29.5 / 33.5 | 267.0 / 280.7 | 114.8 / 154.4 |

x2; latency in ms as median / p95 over 3 sessions x 200 runs (bicubic: 20 runs); batch 1, FP32; CPU: Intel(R) Core(TM) i7-4910MQ CPU @ 2.90GHz
