<h1 align="center">Budgeted EdgeSR</h1>
<p align="center"><b>Lightweight real-time super-resolution (×2 / ×4) on a laptop CPU</b><br>
CSE681 Digital Image Processing · Team Project 16 · Final (Milestone 3)</p>

<p align="center">
<img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB">
<img alt="PyTorch 2.5.1" src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C">
<img alt="ONNX Runtime 1.20" src="https://img.shields.io/badge/ONNX%20Runtime-1.20-005CED">
<img alt="CPU only" src="https://img.shields.io/badge/hardware-CPU%20only-2A9D8F">
<img alt="tests" src="https://img.shields.io/badge/tests-pytest-0A9EDC">
</p>

<p align="center">
<img src="assets/demo_frame_x4.jpg" width="900" alt="Demo frame: 720p split screen of bicubic and EdgeSR with four zoom panels (low-res input, bicubic, EdgeSR, real HR) and live latency">
<br><sub>Demo (<code>tools/demo.py</code>): EdgeSR ×4 on the CPU, 38 ms per 720p frame on 4 threads. Zoom panels, top to bottom:
low-res input, bicubic, our model, real high-resolution image.</sub>
</p>

**Team.** Student A: Mohamed Mahmoud Mohamed Saad (data & baselines) · Student B: Mohamed Mostafa
Mahmoud (model) · Student C: Bavly Ehab William (evaluation). Instructors: Hazem Abbas, Mahmoud Khalil.

Single-image super-resolution at ×2 and ×4 under a fixed budget (≤ 100K parameters,
≤ 15 GFLOPs at LR 256×256), with the goal of 33.3 ms (30 FPS) per 720p output frame on a
laptop CPU. **Budgeted EdgeSR** (Student B, `src/edgesr.py`) is a 24K–32K-parameter network of
3×3 convolutions with a bicubic skip and pixel shuffle; its blocks can be trained with extra
1×1 and identity branches and folded back into one 3×3 convolution. It is compared with
bicubic (B0), FSRCNN (B1), a FLOP-matched FSRCNN (B2) and the original single-channel FSRCNN,
all trained with one recipe, evaluated with one script and timed on one machine.

Final report: [`report/m3_final.tex`](report/m3_final.tex) (PDF submitted separately).

## Highlights

| | |
|---|---|
| **+1.27 dB** | over the same-size FSRCNN on Set5 ×4 (+0.95 dB on Urban100), and **1.5× faster** |
| **+1.95 dB** | over FSRCNN on Set5 ×2 at almost the same cost, at **half its latency** |
| **25–31 FPS** | 720p ×4 on a 2014 laptop CPU (4 threads): C24B4 at 40 ms, the C24B2 variant at 31 ms |
| **≤ 0.01 dB** | our bicubic reproduces the published values (Set14 gap traced to one grayscale image) |
| **1.2–1.9×** | ONNX Runtime speed-up, with the bicubic skip rewritten as an exact convolution |

## Gallery

<table>
<tr>
<td width="50%"><img src="assets/reparam_folding.png" alt="RepBlock: training form with 3x3, 1x1 and identity branches, folded into one 3x3 convolution for deployment"><br>
<sub><b>Model.</b> Each block trains with 3×3 + 1×1 + identity branches and is folded into one 3×3 conv (identical output to 10⁻⁶).</sub></td>
<td width="50%"><img src="results/x4/figures/quality_latency.png" alt="Quality vs single-thread latency at x4: EdgeSR is above and to the left of FSRCNN and FSRCNN-B2"><br>
<sub><b>Quality vs. speed, ×4.</b> EdgeSR is better <i>and</i> faster than both FSRCNN baselines (dashed line: 30 FPS).</sub></td>
</tr>
</table>

<p align="center">
<img src="results/x4/figures/Urban100_img043.png" width="900" alt="Urban100 img043 at x4: HR, bicubic (22.10 dB), FSRCNN-B2 (23.67 dB) and EdgeSR-P1 (27.10 dB) crops of a facade grid">
<br><sub><b>Final models, Urban100 <i>img043</i>, ×4</b>: bicubic 22.10 dB, FSRCNN-B2 23.67 dB, EdgeSR 27.10 dB. Picked automatically as the largest gain;
the smallest-gain case is in <code>results/x4/figures/Urban100_img070.png</code> and in the report.</sub>
</p>

<p align="center">
<img src="assets/compare_benchmark.png" width="760" alt="Bicubic vs EdgeSR vs original crops: Set5 butterfly x2, Urban100 img_044 x4, Set14 zebra x4">
<br><sub>Bicubic vs. EdgeSR vs. original on Set5 <i>butterfly</i> (×2), Urban100 <i>img_044</i> and Set14 <i>zebra</i> (×4),
made by Student B with his 20k-step screening models.</sub>
</p>

<table>
<tr>
<td width="50%"><img src="results/x2/figures/training_curves.png" alt="Validation PSNR during training at x2: EdgeSR rises smoothly above FSRCNN"><br>
<sub><b>Training, ×2.</b> Validation PSNR on all 100 DIV2K-val images: EdgeSR rises smoothly, FSRCNN fluctuates.</sub></td>
<td width="50%"><img src="results/ablation/rq3_budget.png" alt="RQ3: PSNR vs 720p latency for five width x depth variants on 1 and 4 threads"><br>
<sub><b>RQ3, width × depth.</b> C24B2 and C16B4 reach 30 FPS on 4 threads for −0.2 dB.</sub></td>
</tr>
</table>

<p align="center">
<img src="assets/gui_monarch_x2.png" width="760" alt="Desktop app: bicubic left and EdgeSR right of a draggable divider, Set14 monarch x2, with CPU time">
<br><sub>Student B’s desktop app (<code>app/edgesr_gui.py</code>): drag the divider to compare bicubic and EdgeSR; it shows the CPU time.</sub>
</p>

## Results

Copied from the generated files `results/x2/matched.md` and `results/x4/matched.md`
(`scripts/m3_eval.sh`). PSNR (dB) / SSIM on Y, border = scale shaved, float path. Latency:
model only, median / p95 in ms over 3 sessions × 200 runs, batch 1, FP32, 720p output,
Intel Core i7-4910MQ (4 cores), Ubuntu 18.04, PyTorch 2.5.1. GFLOPs at LR 256×256.
All learned models: 100,000 training steps.

**×2**

| Method | Params | GFLOPs | Set5 | Set14 | B100 | Urban100 | 720p 1 thr (ms) | 720p 4 thr (ms) |
|---|---|---|---|---|---|---|---|---|
| Bicubic | - | - | 33.69 / 0.9307 | 30.33 / 0.8702 | 29.56 / 0.8437 | 26.88 / 0.8408 | 94.0 / 95.3 | 94.0 / 95.1 |
| FSRCNN | 24.7K | 3.19 | 35.15 / 0.9446 | 31.49 / 0.8970 | 30.61 / 0.8786 | 27.97 / 0.8698 | 557.6 / 593.4 | 222.6 / 323.9 |
| EdgeSR-P0 | 24.2K | 3.14 | 37.10 / 0.9573 | 32.74 / 0.9101 | 31.56 / 0.8919 | 30.02 / 0.9044 | 268.4 / 279.5 | 115.7 / 127.5 |
| EdgeSR-P1 | 24.2K | 3.14 | 37.03 / 0.9569 | 32.70 / 0.9096 | 31.51 / 0.8911 | 29.87 / 0.9022 | 267.0 / 280.7 | 114.8 / 154.4 |

**×4**

| Method | Params | GFLOPs | Set5 | Set14 | B100 | Urban100 | 720p 1 thr (ms) | 720p 4 thr (ms) |
|---|---|---|---|---|---|---|---|---|
| Bicubic | - | - | 28.43 / 0.8114 | 26.09 / 0.7051 | 25.96 / 0.6681 | 23.14 / 0.6583 | 82.6 / 83.8 | 78.6 / 84.6 |
| FSRCNN | 24.7K | 3.19 | 29.35 / 0.8324 | 26.70 / 0.7321 | 26.44 / 0.6967 | 23.67 / 0.6857 | 112.4 / 117.4 | 48.3 / 53.5 |
| FSRCNN-B2 | 31.9K | 4.13 | 29.55 / 0.8389 | 26.84 / 0.7358 | 26.52 / 0.6992 | 23.76 / 0.6907 | 144.7 / 151.3 | 60.9 / 68.1 |
| FSRCNN (Y) | 12.8K | - | 29.72 / 0.8441 | 26.95 / 0.7385 | 26.56 / 0.7007 | 23.83 / 0.6936 | - | - |
| EdgeSR-P0 | 32.0K | 4.16 | 30.82 / 0.8730 | 27.77 / 0.7615 | 27.03 / 0.7175 | 24.71 / 0.7350 | 94.5 / 98.0 | 39.6 / 43.6 |
| EdgeSR-P1 | 32.0K | 4.16 | 30.77 / 0.8718 | 27.73 / 0.7601 | 27.00 / 0.7165 | 24.63 / 0.7315 | 93.8 / 95.1 | 39.9 / 44.6 |

Bicubic reproduces ECBSR Table 1 within 0.01 dB on Set5, B100 and Urban100. Set14 is +0.09 dB
because *bridge* is stored as a single-channel PNG: the RGB→Y conversion raises its PSNR by
exactly 20·log₁₀(255/219) = 1.32 dB, i.e. +0.094 dB on the set mean (report, Sec. 4.2).

**Ablations** (`results/ablation/`, `tools/ablation_tables.py`):
RQ1, plain P0 ≥ re-parameterized P1 on every set and scale (by 0.03–0.15 dB at 100k steps);
RQ2, Sobel gradient loss changes PSNR by ≤ 0.01 dB; RQ3, width × depth at ×4 (20k steps):

| C | B | Params | GFLOPs | DIV2K-val PSNR (dB) | 720p 1 thr (ms) | 720p 4 thr (ms) |
|---|---|---|---|---|---|---|
| 16 | 4 | 16.8K | 2.17 | 29.19 | 75.7 | 31.8 |
| 24 | 2 | 21.6K | 2.80 | 29.16 | 75.0 | 30.6 |
| 24 | 4 | 32.0K | 4.16 | 29.36 | 93.9 | 39.5 |
| 24 | 6 | 42.5K | 5.52 | 29.46 | 112.6 | 49.2 |
| 32 | 4 | 51.9K | 6.76 | 29.47 | 118.5 | 50.8 |

**Stretch goal, ONNX Runtime** (`results/onnx/`, `tools/onnx_benchmark.py`): EdgeSR is exported
in a deployment form whose bicubic skip is an exact fixed 5×5 depthwise convolution added before
one shared pixel shuffle (max |Δ| ≤ 1e-6; ONNX Runtime's cubic Resize is ~3× slower). ×4, 720p,
one session, median ms, PyTorch eager → ONNX Runtime 1.20.1:

| Model | 1 thread | 4 threads |
|---|---|---|
| FSRCNN | 147.8 → 85.3 | 86.5 → 61.6 |
| FSRCNN-B2 | 171.5 → 95.7 | 72.1 → 60.2 |
| EdgeSR-P0 | 103.9 → 75.7 | 55.6 → 45.5 |
| EdgeSR C24B2 | 102.1 → 54.9 | 40.3 → 31.8 (31 FPS) |

## 1. Setup (Ubuntu, CPU only; tested on Ubuntu 18.04)

PyTorch is pinned to 2.5.1 because newer wheels need glibc ≥ 2.28. Python 3.11 comes from `uv`
on older Ubuntu releases.

```bash
sudo apt install -y git wget unzip ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh && uv python install 3.11
git clone https://github.com/mohammed-mahmoud-saad/Lightweight-Real-time-Super-Resolution-for-Laptop-Deployment lightsr
cd lightsr
uv venv --python 3.11 --seed .venv && source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt            # exact versions used: requirements-lock.txt
pip install onnx onnxruntime==1.20.1      # only for the ONNX Runtime stretch goal
pytest -q                                  # unit tests (some skip until the data is prepared)
```

## 2. Data

```bash
bash scripts/download_data.sh              # DIV2K HR + official LR x2/x4 (~5 GB) + Set5/Set14/B100/Urban100
python tools/prepare_data.py --scales 2 4  # pair checks, SHA-256 manifests, ~10 GB in data/prepared
ln -s ../data/DIV2K dataset/DIV2K          # only for Student B's own scripts (src/)
pytest -q                                  # all tests run now
```

Sources, access dates and terms: [`DATA_SOURCES.md`](DATA_SOURCES.md); per-image manifests in
`manifests/`. No dataset image is stored in this repository. Manga109 (access-restricted) was
not available and is not reported.

## 3. Train (one recipe for every learned model)

Adam 2×10⁻⁴, β = (0.9, 0.999), batch 16, random 48×48 LR patches with flips/rotations, L1,
cosine decay to 10⁻⁶, seed 0, 100,000 steps; every 5,000 steps all 100 DIV2K-val images are
evaluated and the best checkpoint is kept (`experiments/<run>/model.pth`, `selection.json`).
About 3–4 h per run on a 4-core laptop CPU (`--threads 4`); add `--resume` after an interruption.

```bash
for c in fsrcnn_x2 fsrcnn_x4 fsrcnn_b2_x4 fsrcnn_y_x4 edgesr_p1_x2 edgesr_p1_x4 edgesr_p0_x2 edgesr_p0_x4; do
  python tools/train.py --config configs/$c.yaml --threads 4
done
```

The trained models, configs and logs of every run in the report are committed in
`experiments/` (FSRCNN runs end in `_100k`), so step 3 can be skipped. Budgeted EdgeSR is
trained through the shared `tools/train.py` (registered in `srlib/models/edgesr_model.py`,
model code unchanged from `src/edgesr.py`) and folded for deployment with
`python tools/export_folded.py experiments/<run>` → `model_folded.pt`.

RQ3 grid (×4, 20k steps, plain): `configs/rq3_*.yaml` (C16B4, C24B2, C24B4, C24B6, C32B4),
timed with `tools/benchmark.py --scale 4 --threads 1 4 --out results/rq3 --methods …`.

## 4. Evaluate, time and make every table and figure

```bash
bash scripts/m3_eval.sh 2>&1 | tee m3_eval.log    # ~60-75 min; laptop idle, on the charger
python tools/ablation_tables.py                   # RQ1-RQ3 tables and plot
python tools/onnx_benchmark.py --scale 4 --runs 100 --methods \
  "FSRCNN=experiments/fsrcnn_x4_100k/model.pth" "FSRCNN-B2=experiments/fsrcnn_b2_x4_100k/model.pth" \
  "EdgeSR-P0=experiments/edgesr_p0_x4/model_folded.pt" "C24B2=experiments/rq3_c24_b2/model_folded.pt"
```

`m3_eval.sh` folds the EdgeSR runs, evaluates every model on all test sets, times them in one
session, and writes `results/x{2,4}/` (`summary`, `per_image`, `matched`, `reproduction`,
`efficiency`, `figures/`) plus the demo videos in `results/demo/`.

**Protocol.** PSNR/SSIM on MATLAB-style Y (BT.601), outputs clamped to [0,1], float path,
border = scale shaved, mean per test set; equal to BasicSR `calculate_psnr/ssim` at commit
`8d56e3a` (unit test). Test-set LR images are made with a MATLAB-compatible antialiased
bicubic, bit-identical to BasicSR. Latency: model only, batch 1, FP32, 1 and 4 threads,
50 warm-up + 200 timed runs × 3 sessions, median and p95, LR 256×256 and 720p output.

## 5. Demo

```bash
# 60-s 1080p video: split screen bicubic | EdgeSR, 4 zoom panels (input, bicubic, model, target),
# live ms/FPS and PSNR gain; --live shows it in a window, --camera 0 uses the webcam
python tools/demo.py --scale 4 --model "EdgeSR-P1=experiments/edgesr_p1_x4/model_folded.pt" --threads 4
python app/edgesr_gui.py [image]                  # Student B's desktop app (Tkinter)
```

`--live` needs the GUI build of OpenCV: `pip uninstall -y opencv-python-headless && pip install opencv-python`.

## Layout

```
src/            Student B: edgesr.py (model, folding, checkpoint contract), train.py, data.py
srlib/          imresize · metrics · data · infer · utils · models/ (fsrcnn, espcn, edgesr_model)
tools/          prepare_data · train · export_folded · test · compare_published · benchmark ·
                assemble_comparison · plot_curves · make_figure · ablation_tables · onnx_benchmark · demo
configs/        one YAML per run            scripts/  download_data.sh, m3_eval.sh
experiments/    trained models, configs, logs, selection.json (committed; large last.pth excluded)
results/        generated tables and figures (committed); m2/ = Student B's 20k screening runs
tests/          pytest suite with BasicSR reference fixtures     app/  desktop demo (Student B)
report/         m2_progress.tex, m3_final.tex, references.bib    notebooks/  EdgeSR walkthrough
DATA_SOURCES.md dataset provenance and terms                     manifests/  data manifests
```

## Contributions

**A** (Mohamed Mahmoud Mohamed Saad): data pipeline and provenance, bicubic reproduction,
FSRCNN baselines (B1, B2, Y), shared training/evaluation pipeline, timing machine, repository.
**B** (Mohamed Mostafa Mahmoud): Budgeted EdgeSR, re-parameterization and its verification,
screening runs, desktop app. **C** (Bavly Ehab William): evaluation protocol, matched
comparison, ablation tables, demo, report assembly.

## AI-use disclosure

Code scaffolding, debugging and report drafting were AI-assisted (Claude). All experiments were
run, checked and reported by the team.
