# DATA_SOURCES.md — datasets, provenance and usage terms

Maintained by Student A (M1 Sec. 3.1). One entry per dataset: where it came from, when, under
which terms, and how we use it. Image permissions are recorded separately from the licence of
any repository that hosts preparation code. **No image is committed to this repository**
(`data/` is git-ignored); the repository contains only scripts and manifests.

Per-image manifests (ID, HR/LR size, LR source official/generated, SHA-256 of the HR file) are
written by `tools/prepare_data.py` to `data/prepared/manifests/` and copied to
`manifests/` in this repository for each milestone.

| Dataset | Role | Images | Source used | Accessed | Terms |
|---|---|---|---|---|---|
| DIV2K train | training | 800 (0001–0800) | https://data.vision.ee.ethz.ch/cvl/DIV2K/ — `DIV2K_train_HR.zip`, `DIV2K_train_LR_bicubic_X2.zip`, `..._X4.zip` | *YYYY-MM-DD* | Academic research only; copyright remains with the original image owners |
| DIV2K valid | checkpoint selection | 100 (0801–0900) | same page — `DIV2K_valid_HR.zip`, `DIV2K_valid_LR_bicubic_X2/X4.zip` | *YYYY-MM-DD* | as above |
| Set5 | test | 5 | *fill from `data/benchmark/SOURCE.txt`* | *YYYY-MM-DD* | Benchmark images from Bevilacqua et al. (BMVC 2012); no licence stated by the mirror — upstream terms to be confirmed with the supervisor |
| Set14 | test | 14 | as above | *YYYY-MM-DD* | Zeyde et al. (2010); as above |
| B100 (BSD100) | test | 100 | as above | *YYYY-MM-DD* | Standard SR subset of the Berkeley Segmentation Dataset (Martin et al., ICCV 2001); BSDS terms: research use |
| Urban100 | test | 100 | as above | *YYYY-MM-DD* | Huang et al. (CVPR 2015); as above |
| Manga109 (SR subset) | test | 109 | **pending** — access requested via the official form (see below) | *request date* | Academic use only, no redistribution, credit "courtesy of [author]" when shown |

## Notes per source

**DIV2K.** Official HR and official bicubic LR pairs (×2, ×4) are used, as preferred in M1
Sec. 3.2. `prepare_data.py` checks every pair: mod-crop(HR, s) must be exactly s × LR in both
dimensions, otherwise it stops. As an extra check it compares our MATLAB-compatible `imresize`
with the official LR on 10 validation images; the result is stored in
`manifests/summary.json` (`official_vs_generated_x2/x4`).

**Set5, Set14, B100, Urban100.** These four sets are distributed as HR images only through
mirrors. `scripts/download_data.sh` tries, in order:
1. EDSR's `benchmark.tar` (https://cv.snu.ac.kr/research/EDSR/benchmark.tar), the copy used by
   ECBSR;
2. the SelfExSR repository (https://github.com/jbhuang0604/SelfExSR, Huang et al. CVPR 2015).
   In that copy, `image_SRF_2` holds half-size Urban100 images, so our script takes Urban100
   from `image_SRF_4` (full 1024-px images). Its Set14 copy is slightly different (bicubic ×4
   26.09 dB instead of the usual 26.00 dB).

The BasicSR documentation (M1 ref. 12) links the same sets on Google Drive; any of these copies
may be used if the source is recorded here. The mirror used is written to
`data/benchmark/SOURCE.txt` by the script. LR test images are generated from mod-cropped HR
(bottom/right) with our MATLAB-compatible bicubic, which is bit-identical to BasicSR's
`imresize` after 8-bit rounding (`tests/test_core.py`).

**Manga109.** Official access: https://manga109.github.io/manga109-project-website/en/
→ "Request access" (Hugging Face form `hal-utokyo/Manga109`). The request is approved only
when the Hugging Face account's primary e-mail is a university address, and processing takes
2–3 days to a week. The SR benchmark uses the standard 109-image subset (one image per volume),
not all 21,142 pages. Until access is granted, Manga109 results are reported as missing
(M1 risk table: "explicitly report any missing benchmark").

## Pinned implementations

| What | Pinned to |
|---|---|
| Bicubic resize (MATLAB-compatible) | `srlib/imresize.py`, verified against BasicSR `basicsr/utils/matlab_functions.py` |
| PSNR / SSIM (Y channel) | `srlib/metrics.py`, verified against BasicSR `basicsr/metrics/psnr_ssim.py` |
| BasicSR reference commit | `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a` (stored in `tests/fixtures/metrics_basicsr.npz`) |

## Citations

DIV2K — Agustsson & Timofte, CVPRW 2017 · Set5 — Bevilacqua et al., BMVC 2012 ·
Set14 — Zeyde et al., Curves and Surfaces 2010 · BSD — Martin et al., ICCV 2001 ·
Urban100 — Huang et al., CVPR 2015 · Manga109 — Matsui et al., MTAP 2017; Aizawa et al., IEEE MultiMedia 2020.
