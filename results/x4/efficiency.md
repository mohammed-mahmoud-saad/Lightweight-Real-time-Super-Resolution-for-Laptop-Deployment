| Method | Params | GFLOPs (LR 256²) | LR 256x256, 1 thr | LR 256x256, 4 thr | 720p output, 1 thr | 720p output, 4 thr |
|---|---|---|---|---|---|---|
| Bicubic | - | - | 95.7 / 99.7 | 94.5 / 99.8 | 82.6 / 83.8 | 78.6 / 84.6 |
| FSRCNN | 24.7K | 3.19 | 158.8 / 172.2 | 60.0 / 65.9 | 112.4 / 117.4 | 48.3 / 53.5 |
| FSRCNN-B2 | 31.9K | 4.13 | 195.8 / 202.5 | 72.2 / 81.5 | 144.7 / 151.3 | 60.9 / 68.1 |
| EdgeSR-P0 | 32.0K | 4.16 | 126.1 / 130.8 | 50.5 / 55.5 | 94.5 / 98.0 | 39.6 / 43.6 |
| EdgeSR-P1 | 32.0K | 4.16 | 108.9 / 129.1 | 44.9 / 56.1 | 93.8 / 95.1 | 39.9 / 44.6 |

x4; latency in ms as median / p95 over 3 sessions x 200 runs (bicubic: 20 runs); batch 1, FP32; CPU: Intel(R) Core(TM) i7-4910MQ CPU @ 2.90GHz
