# Student C — matched-protocol comparison (M2) run sheet

M1 Table 4, M2 row for Student C: *"Preliminary matched-protocol quality/runtime comparison;
progress report."* Run everything on **one** declared machine, after Student A's FSRCNN
runs and with Student B's folded checkpoints and `src/` code in the repository.

## 0. Prerequisites
- `data/prepared/` exists (Student A ran `prepare_data.py --scales 2 4`).
- Student A's runs: `experiments/fsrcnn_x2/model.pth`, `experiments/fsrcnn_x4/model.pth`.
- Student B's code merged: `src/edgesr.py` (with `load_checkpoint`) and folded checkpoints,
  e.g. `ckpt/p0_x2_folded.pt`, `ckpt/p1_x2_folded.pt`, `ckpt/p1_x4_folded.pt`
  (format `{state_dict, config}`, `config["scale"]` set).

## 1. Quality: every model with the same evaluator
```bash
python tools/test.py --scale 2 --sets DIV2K_val Set5 Set14 B100 Urban100 Manga109 --save-images \
  --methods bicubic fsrcnn_x2 "P0=ckpt/p0_x2_folded.pt" "P1=ckpt/p1_x2_folded.pt"
python tools/test.py --scale 4 --sets DIV2K_val Set5 Set14 B100 Urban100 Manga109 --save-images \
  --methods bicubic fsrcnn_x4 "P1=ckpt/p1_x4_folded.pt"
```
(Sets that are not prepared, e.g. Manga109, are skipped with a note.)

For the "why one evaluator matters" sentence (PyTorch bicubic vs. B0): evaluate a
zero-residual EdgeSR checkpoint (skip path only) if Student B can export one, or quote B0 vs.
B's skip-path value on DIV2K-val.

## 2. Runtime: one machine, 1 and 4 threads, 3 sessions
Close other programs, plug in the charger, then:
```bash
python tools/benchmark.py --scale 2 --methods bicubic fsrcnn_x2 "P0=ckpt/p0_x2_folded.pt" "P1=ckpt/p1_x2_folded.pt"
python tools/benchmark.py --scale 4 --methods bicubic fsrcnn_x4 "P1=ckpt/p1_x4_folded.pt"
```

## 3. Assemble table + plot
```bash
python tools/assemble_comparison.py --scale 2
python tools/assemble_comparison.py --scale 4
cat results/x2/matched.md results/x4/matched.md
```
Outputs: `results/x{2,4}/matched.tex` (report Table "Matched-protocol comparison") and
`results/x{2,4}/figures/quality_latency.pdf` (report Figure "Quality vs. latency").

## 4. Commit
```bash
git add results && git commit -m "M2: matched-protocol quality/runtime comparison (Student C)" && git push
```

## What to write (report red TODOs owned by C)
- §2.3: the timing machine (CPU, cores, RAM, OS, PyTorch); the PyTorch-vs-MATLAB bicubic numbers.
- §3: 2–3 sentences reading `matched.md`: ranking per scale, distance to 33.3 ms, agreement with B's pilot table.
- Confirm the FLOP count on B's real checkpoint equals 3.14 / 4.16 GFLOPs (×2 / ×4).
