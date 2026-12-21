| Method | Params | GFLOPs (LR 256²) | LR 256x256, 1 thr | LR 256x256, 4 thr | 720p output, 1 thr | 720p output, 4 thr |
|---|---|---|---|---|---|---|
| Bicubic | - | - | 99.0 / 112.0 | 98.0 / 109.1 | 85.3 / 92.0 | 81.4 / 89.0 |
| FSRCNN | 24.7K | 3.19 | 153.2 / 166.0 | 61.4 / 78.2 | 114.7 / 123.4 | 49.1 / 60.1 |
| FSRCNN-B2 | 31.9K | 4.13 | 194.5 / 209.4 | 77.8 / 116.0 | 148.1 / 158.4 | 65.3 / 86.3 |

x4; latency in ms as median / p95 over 3 sessions x 200 runs (bicubic: 20 runs); batch 1, FP32; CPU: Intel(R) Core(TM) i7-4910MQ CPU @ 2.90GHz
