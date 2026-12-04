#!/usr/bin/env bash
# Download DIV2K (train + valid HR) and the standard SR test sets into ./data
#
#   bash scripts/download_data.sh            # everything (~5 GB download)
#   bash scripts/download_data.sh --no-div2k # only the small test sets
#
# Sources
#   DIV2K      : official ETH Zurich page, HR + official bicubic LR (x2, x4). Academic
#                research use only -- do NOT commit the images to GitHub.
#   Test sets  : 1) EDSR "benchmark.tar" (Set5, Set14, B100, Urban100) -- the copy ECBSR
#                   itself evaluated on, so our numbers line up with their Table 1.
#                2) fallback: SelfExSR GitHub repo (Huang et al., CVPR 2015). Same images
#                   except a slightly different Set14 copy (bicubic x4 = 26.09 instead
#                   of 26.00) -- state which copy you used in the report.
#   Manga109   : academic-use terms, no redistribution (M1 Sec. 3.1). Obtain the standard
#                109-image SR test set as described in docs/DATA_SOURCES.md and put the
#                HR PNGs into data/benchmark/Manga109/HR yourself.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/DIV2K data/benchmark data/_downloads

GET_DIV2K=1
[[ "${1:-}" == "--no-div2k" ]] && GET_DIV2K=0

fetch() {  # url  output
  if [[ -s "$2" ]]; then echo "  already have $2"; return 0; fi
  echo "  downloading $1"
  wget -c -q --show-progress --timeout=30 --tries=2 -O "$2.part" "$1" && mv "$2.part" "$2"
}

# -------------------------------------------- DIV2K: HR + official bicubic LR x2/x4
# M1 Sec. 3.2: prefer the official DIV2K bicubic LR pairs (~5 GB in total).
if [[ $GET_DIV2K == 1 ]]; then
  echo "[1/2] DIV2K (HR + official bicubic LR x2, x4)"
  BASE=https://data.vision.ee.ethz.ch/cvl/DIV2K
  for f in DIV2K_train_HR DIV2K_valid_HR; do
    if [[ -d data/DIV2K/$f ]]; then echo "  $f already extracted"; continue; fi
    fetch "$BASE/$f.zip" "data/_downloads/$f.zip"
    unzip -q "data/_downloads/$f.zip" -d data/DIV2K
  done
  for split in train valid; do
    for s in ${SCALES:-2 4}; do
      d=data/DIV2K/DIV2K_${split}_LR_bicubic/X$s
      if [[ -d $d ]]; then echo "  $d already extracted"; continue; fi
      fetch "$BASE/DIV2K_${split}_LR_bicubic_X$s.zip" "data/_downloads/DIV2K_${split}_LR_bicubic_X$s.zip"
      unzip -q "data/_downloads/DIV2K_${split}_LR_bicubic_X$s.zip" -d data/DIV2K
    done
  done
fi

# ------------------------------------------------------------------ test sets (HR)
echo "[2/2] Test sets"
if [[ -d data/benchmark/Set5/HR ]]; then
  echo "  test sets already present"
else
  if fetch https://cv.snu.ac.kr/research/EDSR/benchmark.tar data/_downloads/benchmark.tar 2>/dev/null; then
    tar -xf data/_downloads/benchmark.tar -C data/_downloads
    for s in Set5 Set14 B100 Urban100; do
      mkdir -p data/benchmark/$s/HR
      cp data/_downloads/benchmark/$s/HR/* data/benchmark/$s/HR/
    done
    echo "EDSR benchmark.tar" > data/benchmark/SOURCE.txt
  else
    echo "  EDSR mirror unreachable -> using the SelfExSR GitHub copy"
    rm -f data/_downloads/benchmark.tar.part
    tmp=data/_downloads/SelfExSR
    rm -rf "$tmp"
    git clone -q --depth 1 --filter=blob:none --sparse \
        https://github.com/jbhuang0604/SelfExSR.git "$tmp"
    git -C "$tmp" sparse-checkout set data/Set5 data/Set14 data/BSD100 data/Urban100
    for pair in Set5:Set5 Set14:Set14 BSD100:B100 Urban100:Urban100; do
      src=${pair%%:*}; dst=${pair##*:}
      mkdir -p data/benchmark/$dst/HR
      # Which folder holds the full-size HR images differs per set: for Urban100 the
      # image_SRF_2 folder contains HALF-size images (512 px wide), the standard 1024-px
      # images are in image_SRF_4. For the other sets image_SRF_2 is the original image
      # mod-cropped to a multiple of 2. Final mod-cropping is done in prepare_data.py.
      k=2; [[ $src == Urban100 ]] && k=4
      for f in "$tmp"/data/$src/image_SRF_$k/*_HR.png; do
        n=$(basename "$f" | sed "s/_SRF_${k}_HR//")
        cp "$f" "data/benchmark/$dst/HR/$n"
      done
    done
    echo "SelfExSR GitHub (jbhuang0604/SelfExSR)" > data/benchmark/SOURCE.txt
  fi
fi

echo
echo "Done. Images per folder:"
for d in data/DIV2K/DIV2K_train_HR data/DIV2K/DIV2K_valid_HR data/benchmark/*/HR; do
  [[ -d $d ]] && printf "  %-34s %s\n" "$d" "$(ls "$d" | wc -l)"
done
echo "Test-set source: $(cat data/benchmark/SOURCE.txt)"
