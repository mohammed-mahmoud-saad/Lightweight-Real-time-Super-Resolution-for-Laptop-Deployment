# Student A — Milestone 2 guide (48-hour plan)

Role (instructions §5 and our M1 §7): **Data & Baseline Lead.** Our M1 promised for M2 (Table 4):
*"FSRCNN trained; checkpoints and first full five-set evaluation at agreed scale, both scales in
progress"*, plus `DATA_SOURCES.md`, pair checks and measured bicubic results (M1 §3.1, §5.2).

| M2 rubric item | Pts | Evidence you produce | Where |
|---|---|---|---|
| Baseline reproduction correctness | 20 | bicubic = published (±0.01 dB); FSRCNN trained | `results/x*/reproduction.tex`, `table.tex` |
| Experimental rigor | 15 | seed 0, clean split (val = selection only), lock file, tests, manifests | repo |
| Preliminary quantitative results | 20 | tables, latency, curves, figure | `results/` |
| Progress vs. M1 plan | 10 | honest deviations (no GPU, Manga109 pending, mirror) | report §4 |
| Report quality | 10 | `report/m2_progress.tex` (course template 6.2) | report |
| Core method | 25 | Student B's model | B |

Course rule (§9.1): every reported number must come from **your own runs**. Tables are
`\input` from generated files, so nothing is typed by hand.

---

## Day 1 (today)

Tested setup: **Ubuntu 18.04** laptop, CPU only. 18.04 has old system packages, so a few
steps differ from newer Ubuntu: Python 3.11 comes from `uv`, PyTorch is pinned to 2.5.1
(PyTorch 2.9 needs a newer glibc than 18.04 has), `gh` comes from GitHub's own apt
repository, and git 2.17 has no `git init -b`.

### 1. Tools (~20 min)
```bash
sudo apt install -y git wget unzip curl
# LaTeX for the report (~1 GB; skip if you use Overleaf)
sudo apt install -y texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra
lscpu | grep "Model name"; nproc; free -h; df -h ~     # note CPU/cores/RAM for the report
```
Free disk needed: **~20 GB** (5 GB downloads + 5 GB extracted + ~10 GB prepared arrays). You
can delete `data/_downloads/` after extraction to free 5 GB.

If `sudo apt update` prints errors about a CD-ROM entry or old PPAs (KiCad, CodeBlocks,
expired keys), they don't affect this project. To hide the CD-ROM one:
`sudo sed -i '/^deb cdrom:/s/^/# /' /etc/apt/sources.list`

**GitHub CLI (`gh`)** from GitHub's official repository (Ubuntu 18.04 doesn't include it):
```bash
sudo mkdir -p -m 755 /etc/apt/keyrings \
 && out=$(mktemp) && wget -nv -O"$out" https://cli.github.com/packages/githubcli-archive-keyring.gpg \
 && cat "$out" | sudo tee /etc/apt/keyrings/githubcli-archive-keyring.gpg > /dev/null \
 && sudo chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
    | sudo tee /etc/apt/sources.list.d/github-cli.list > /dev/null
sudo apt update          # errors from other, broken sources can be ignored
sudo apt install -y gh
gh --version
```

**Log in to GitHub.** This is stored for github.com only, so an existing GitLab login keeps working:
```bash
gh auth login            # GitHub.com -> HTTPS -> Yes (authenticate Git) -> Login with a web browser
gh auth setup-git
gh auth status           # must show "Logged in to github.com"
```
Check your existing git setup if needed: `git config --global --show-origin --list`.
Don't change the global name/email; the project repo gets its own local identity in step 3.

**Python 3.11 via uv.** It installs into your home folder and doesn't touch the system Python:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version             # if "command not found": open a new terminal or run  export PATH=$HOME/.local/bin:$PATH
uv python install 3.11
uv python find 3.11      # e.g. ~/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11
```

### 2. Manga109 request (5 min, do it now)
Open https://manga109.github.io/manga109-project-website/en/ → *Request access* (Hugging Face
form `hal-utokyo/Manga109`). Your Hugging Face account's **primary e-mail must be your
university address**, otherwise the request is rejected. Processing takes 2–7 days, so it is
for M3. Write the request date into `DATA_SOURCES.md` and the report.

### 3. Repository (~10 min)
```bash
git --version                                   # 2.17 on Ubuntu 18.04 -> no "git init -b"
mkdir -p ~/projects && cd ~/projects
unzip ~/Downloads/lightsr.zip                   # adjust the path to where the zip is
cd lightsr

git init
git checkout -b main
git config user.name  "Mohamed Mahmoud Mohamed Saad"                # local to this repo only
git config user.email "<an e-mail that is added to your GitHub account>"
git add .
git commit -m "Pipeline: data, baselines, evaluation, M2 report draft"

gh repo create cse681-budgeted-edgesr --private --source=. --remote=origin --push \
  --description "Budgeted EdgeSR: lightweight real-time super-resolution (x2/x4) on a laptop CPU. Re-parameterizable CNN vs. bicubic and FSRCNN. CSE681 course project."
```
Then on github.com: repository → **Settings → Collaborators → Add people** → invite Students B
and C. Add the topics `super-resolution image-processing pytorch deep-learning edge-ai
real-time div2k fsrcnn structural-reparameterization computer-vision` in the **About** box.
Each member works on a branch (`student-a/...`) and merges through pull requests.

### 4. Environment and tests (~10 min)
```bash
cd ~/projects/lightsr
uv venv --python 3.11 --seed .venv              # --seed adds pip to the environment
source .venv/bin/activate
python --version                                # 3.11.x
pip install --upgrade pip
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip freeze > requirements-lock.txt
pytest -q                                       # 17 passed, 1 skipped
git add requirements-lock.txt && git commit -m "Pin exact package versions" && git push
```
In every new terminal: `cd ~/projects/lightsr && source .venv/bin/activate`.

### 5. Data (~1–2 h, mostly download; start it right after step 4 and do step 2 meanwhile)
```bash
bash scripts/download_data.sh
python tools/prepare_data.py --scales 2 4
pytest -q                                                    # now 18 passed
mkdir -p manifests && cp data/prepared/manifests/* manifests/
```
Check the printout: DIV2K train **800**, DIV2K_val **100**, Set5 5, Set14 14, B100 100, Urban100
100, LR source *official* for DIV2K, the line *"our imresize vs official DIV2K LR … max |diff|"*
(for the report), and `cat data/benchmark/SOURCE.txt`. Fill in the access dates and the
mirror in `DATA_SOURCES.md`.

### 6. Bicubic B0 (~5 min) → first commit of results
```bash
for s in 2 4; do
  python tools/test.py --scale $s --methods bicubic
  python tools/compare_published.py --scale $s
done
cat results/x4/reproduction.md
git add manifests results DATA_SOURCES.md requirements-lock.txt
git commit -m "B0: bicubic x2/x4 reproduced vs ECBSR Table 1; data manifests" && git push
```
Expected: Δ PSNR ≈ ±0.01 dB on Set5, B100, Urban100 at both scales. Set14 is +0.09 dB if the
SelfExSR mirror was used, which is a known copy difference; say so in the report. Send the
table to Student C: M1 says C verifies your bicubic numbers.

### 7. Pilot, then choose the step budget (~5 min)
```bash
python tools/train.py --config configs/fsrcnn_x4.yaml --iters 2000 --name pilot_x4 --val-every 2000
grep "s/step" experiments/pilot_x4/train.log | tail -1
```
With `t` = seconds per step, set **N = min(100000, 4 × 3600 / t)** rounded to a multiple of
5,000 (≈ 4 h per run). Example: t = 0.05 s → N = 100000 (capped). Use the **same N for
every model**. Keep `pilot_x4` (M1 promised a 2,000-step pilot: it goes into the report).

### 8. Training (afternoon → night, one run at a time)
```bash
# keeps the laptop awake while it runs; plug in the charger
systemd-inhibit --what=sleep:idle sh -c "
  python tools/train.py --config configs/fsrcnn_x4.yaml   --iters N &&
  python tools/train.py --config configs/fsrcnn_x2.yaml   --iters N &&
  python tools/train.py --config configs/fsrcnn_y_x4.yaml --iters N" > train_all.out 2>&1 &
tail -f experiments/fsrcnn_x4/train.log        # Ctrl-C stops watching, not training
```
Replace `N` with your number. The third run (Y-only FSRCNN) is optional but valuable: it is
the only FSRCNN that can be compared directly with the published 30.70 dB. If anything is
interrupted, re-run the same line for that config with `--resume`.

What to watch: validation PSNR (every 5,000 steps, all 100 DIV2K-val images) should pass the
bicubic level and keep rising; `model.pth` is always the best validation checkpoint.

---

## Day 2

### 9. Results (~45 min)
```bash
python tools/test.py --scale 4 --methods bicubic fsrcnn_x4 fsrcnn_y_x4 --save-images
python tools/compare_published.py --scale 4
python tools/test.py --scale 2 --methods bicubic fsrcnn_x2
python tools/compare_published.py --scale 2
python tools/benchmark.py --scale 4 --methods bicubic fsrcnn_x4          # close other apps first
python tools/benchmark.py --scale 2 --methods bicubic fsrcnn_x2
python tools/plot_curves.py --scale 4 --runs fsrcnn_x4 fsrcnn_y_x4
python tools/plot_curves.py --scale 2 --runs fsrcnn_x2
```
**Figure:** in `results/x4/per_image.csv` pick an Urban100 image where FSRCNN gains most over
bicubic, then:
```bash
python tools/make_figure.py --scale 4 --set Urban100 --image img_0XX --methods bicubic fsrcnn_x4
cp results/x4/figures/Urban100_img_0XX.pdf results/x4/figures/fig_m2.pdf
```
**Sanity targets (×4, Set5):** bicubic 28.43; FSRCNN (Y) near 30.70 (a few tenths lower is
normal with a CPU budget); FSRCNN (RGB) clearly above bicubic. If a model is **below
bicubic**, stop and check `train.log` before reporting.

Commit everything except data and `last.pth` (ignored automatically):
```bash
git add results experiments configs && git commit -m "B1: FSRCNN RGB x2/x4 trained and evaluated" && git push
```

### 10. Report (~2–3 h with the team)
```bash
cd report && pdflatex m2_progress && bibtex m2_progress && pdflatex m2_progress && pdflatex m2_progress
```
Overleaf: upload `report/*` and the whole `results/` folder, change `\resdir` to `results`.

Your red TODOs: date; GitHub URL; Python/PyTorch versions; CPU, cores and RAM; pilot s/step,
N and hours; pairs checked; max |diff| vs. official LR; Set14 mirror sentence; Y-only result
vs. 30.70 dB; figure captions; deviations that apply; MVP sentence; GMACs of FSRCNN from
`results/x4/efficiency.md`. B fills §2.2 and their table cells; C checks §2 (protocol) and the
latency table. All three review the abstract. Search the PDF for "TODO" before submitting:
none may remain.

### Submission checklist
- [ ] PDF without any red TODO, compiled from the course template
- [ ] repo pushed: code, configs, `requirements-lock.txt`, `manifests/`, `results/`, `DATA_SOURCES.md`
- [ ] `pytest -q` passes on a clean clone
- [ ] Manga109 request date recorded

---

## Examiner questions you should be able to answer
- **Why official DIV2K LR, and our own bicubic for the test sets?** Official pairs are the
  reference. The test sets are HR-only, so we generate LR with a MATLAB-compatible,
  antialiased bicubic. It is bit-identical to BasicSR's, and its difference from the
  official DIV2K LR is measured and reported.
- **Why not OpenCV `resize`?** It doesn't antialias when shrinking, so the LR images and
  the PSNR would differ from the literature.
- **Why RGB FSRCNN?** So both learned models see the same information (M1 §3.3). The
  original FSRCNN is Y-only, which is why we also train a Y reference.
- **Why the Y channel for metrics?** It's the standard protocol; the eye is most sensitive
  to luminance.
- **Why shave `s` border pixels?** Border pixels lack neighbours, and every paper excludes them.
- **Why the float path (no rounding)?** It is our M1 protocol and removes save/reload as a
  variable. `--quantize` reproduces the saved-PNG convention when needed.
- **How do you know the evaluation is correct?** Bicubic reproduces ECBSR Table 1 within
  0.01 dB, and our PSNR/SSIM equal BasicSR's at a pinned commit.
- **Is checkpoint selection on DIV2K-val leakage?** No. Validation is only used to choose
  the checkpoint (M1 §3.1); the test sets are never seen during training.
- **PSNR formula?** 10·log10(255² / MSE) on Y. +0.1 dB ≈ 2.3 % lower MSE.
- **What is mod-crop?** Cropping HR so H and W are divisible by the scale, so HR = s × LR exactly.
- **Why is FSRCNN slow on CPU for its FLOPs?** Its 9×9 transposed convolution maps poorly to
  CPU kernels. Latency depends on operator type and memory traffic, not only FLOPs (the
  Rep-Bicubic++ lesson, M1 A.7).

## Troubleshooting
| Problem | Fix |
|---|---|
| `wget` hangs on cv.snu.ac.kr | the script falls back to GitHub after the timeout |
| `No apt package "gh"` / `Unable to locate package gh` | add GitHub's apt repository (step 1), then `sudo apt install -y gh` |
| `apt update` errors about cdrom, KiCad/CodeBlocks PPAs, NO_PUBKEY | unrelated old sources; ignore, or disable the cdrom line (step 1) |
| `Unable to locate package python3.11` | use `uv python install 3.11` (step 1) |
| `pip: command not found` inside `.venv` | the venv was created without `--seed`: `rm -rf .venv` and redo step 4 |
| `error: unknown switch 'b'` on `git init -b main` | git 2.17: use `git init` then `git checkout -b main` |
| PyTorch install fails with "no matching distribution" | make sure the venv is active (`python --version` = 3.11) and use `torch==2.5.1` |
| `GLIBC_2.28 not found` when importing torch | a newer torch was installed: `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu` |
| `pair check failed` | a corrupted download: delete that folder in `data/DIV2K` and re-run the download |
| `already has a run. Use --resume` | add `--resume`, or a new `--name` |
| very slow training | close the browser, charger on, try `--threads <physical cores>` |
| out of memory | `--batch-size 8` (say so in the report) |
| LaTeX table placeholder | run the script named in the red text, or fix `\resdir` |
