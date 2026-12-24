| Method | Threads | PyTorch eager (ms) | PyTorch, deploy form (ms) | ONNX Runtime (ms) | Speed-up | FPS (ORT) | max abs diff |
|---|---|---|---|---|---|---|---|
| EdgeSR-P0 | 1 | 312.7 / 371.0 | 280.2 | 246.4 / 295.2 | ×1.27 | 4.1 | 1.0e-06 |
| EdgeSR-P0 | 4 | 158.5 / 232.3 | 161.6 | 142.7 / 181.8 | ×1.11 | 7.0 | 1.0e-06 |

x2, 720p output (input 640x360); median / p95 ms over 3 sessions x 100 runs, batch 1, FP32; PyTorch 2.5.1+cpu eager (as trained; and EdgeSR's deployment form, median) vs ONNX Runtime 1.20.1 (CPU, opset 17, deployment form); speed-up = eager / ONNX Runtime
