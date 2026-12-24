| Method | Threads | PyTorch eager (ms) | PyTorch, deploy form (ms) | ONNX Runtime (ms) | Speed-up | FPS (ORT) | max abs diff |
|---|---|---|---|---|---|---|---|
| FSRCNN | 1 | 147.8 / 176.8 | – | 85.3 / 115.2 | ×1.73 | 11.7 | 1.2e-06 |
| FSRCNN | 4 | 86.5 / 107.0 | – | 61.6 / 81.1 | ×1.40 | 16.2 | 1.2e-06 |
| FSRCNN-B2 | 1 | 171.5 / 212.1 | – | 95.7 / 122.3 | ×1.79 | 10.4 | 1.4e-06 |
| FSRCNN-B2 | 4 | 72.1 / 102.8 | – | 60.2 / 82.7 | ×1.20 | 16.6 | 1.4e-06 |
| EdgeSR-P0 | 1 | 103.9 / 123.7 | 79.9 | 75.7 / 95.2 | ×1.37 | 13.2 | 9.5e-07 |
| EdgeSR-P0 | 4 | 55.6 / 74.3 | 46.7 | 45.5 / 61.4 | ×1.22 | 22.0 | 9.5e-07 |
| C24B2 | 1 | 102.1 / 121.7 | 71.8 | 54.9 / 70.4 | ×1.86 | 18.2 | 5.4e-07 |
| C24B2 | 4 | 40.3 / 56.2 | 32.2 | 31.8 / 43.7 | ×1.27 | 31.4 | 5.4e-07 |

x4, 720p output (input 320x180); median / p95 ms over 3 sessions x 100 runs, batch 1, FP32; PyTorch 2.5.1+cpu eager (as trained; and EdgeSR's deployment form, median) vs ONNX Runtime 1.20.1 (CPU, opset 17, deployment form); speed-up = eager / ONNX Runtime
