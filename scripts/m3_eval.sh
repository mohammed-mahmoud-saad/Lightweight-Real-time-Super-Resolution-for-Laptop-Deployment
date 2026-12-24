#!/usr/bin/env bash
# M3 final evaluation: fold EdgeSR, evaluate every model on all test sets, time everything in
# ONE session on this laptop, make the comparison tables, curves, figures and demo videos.
# Run from the repo root with the environment active, laptop idle and on the charger:
#     bash scripts/m3_eval.sh 2>&1 | tee m3_eval.log
# About 60-75 min, most of it the timing benchmark.
set -euo pipefail

E=experiments
FS2="FSRCNN=$E/fsrcnn_x2_100k/model.pth"
FS4="FSRCNN=$E/fsrcnn_x4_100k/model.pth"
B24="FSRCNN-B2=$E/fsrcnn_b2_x4_100k/model.pth"
FY4="FSRCNN (Y)=$E/fsrcnn_y_x4_100k/model.pth"
P02="EdgeSR-P0=$E/edgesr_p0_x2/model_folded.pt"
P12="EdgeSR-P1=$E/edgesr_p1_x2/model_folded.pt"
P04="EdgeSR-P0=$E/edgesr_p0_x4/model_folded.pt"
P14="EdgeSR-P1=$E/edgesr_p1_x4/model_folded.pt"

echo "== 1/7 fold Budgeted EdgeSR (deployment form) =="
for r in edgesr_p1_x2 edgesr_p1_x4 edgesr_p0_x2 edgesr_p0_x4; do
  python tools/export_folded.py $E/$r
done

echo "== 2/7 quality on all test sets =="
python tools/test.py --scale 2 --methods bicubic "$FS2" "$P02" "$P12" --save-images
python tools/test.py --scale 4 --methods bicubic "$FS4" "$B24" "$FY4" "$P04" "$P14" --save-images
python tools/compare_published.py --scale 2
python tools/compare_published.py --scale 4

echo "== 3/7 latency (one session, nothing else running) =="
python tools/benchmark.py --scale 4 --methods bicubic "$FS4" "$B24" "$P04" "$P14"
python tools/benchmark.py --scale 2 --methods bicubic "$FS2" "$P02" "$P12"

echo "== 4/7 matched comparison tables and quality-latency plots =="
python tools/assemble_comparison.py --scale 2 --quality-set Set5
python tools/assemble_comparison.py --scale 4 --quality-set Set5

echo "== 5/7 training curves =="
python tools/plot_curves.py --scale 2 --runs fsrcnn_x2_100k edgesr_p0_x2 edgesr_p1_x2
python tools/plot_curves.py --scale 4 --runs fsrcnn_x4_100k fsrcnn_b2_x4_100k edgesr_p0_x4 edgesr_p1_x4

echo "== 6/7 qualitative figures (Urban100: largest and smallest EdgeSR gain over bicubic) =="
for s in 2 4; do
  read -r BEST WORST < <(python - "$s" <<'EOF'
import csv, sys
s = sys.argv[1]
rows = list(csv.DictReader(open(f"results/x{s}/per_image.csv")))
get = lambda m: {r["image"]: float(r["psnr"]) for r in rows if r["set"] == "Urban100" and r["method"] == m}
bic, p1 = get("Bicubic"), get("EdgeSR-P1")
gain = sorted(p1, key=lambda k: p1[k] - bic[k])
print(gain[-1], gain[0])
EOF
)
  echo "x$s: best gain $BEST, smallest gain $WORST"
  M=( bicubic "$([ $s = 2 ] && echo "$FS2" || echo "$B24")" "$([ $s = 2 ] && echo "$P12" || echo "$P14")" )
  python tools/make_figure.py --scale $s --set Urban100 --image "$BEST"  --methods "${M[@]}"
  python tools/make_figure.py --scale $s --set Urban100 --image "$WORST" --methods "${M[@]}"
done

echo "== 7/7 demo videos (EdgeSR-P1, 4 threads, 60 s each) =="
python tools/demo.py --scale 4 --model "$P14" --threads 4
python tools/demo.py --scale 2 --model "$P12" --threads 4 --frames 900
if command -v ffmpeg >/dev/null; then
  for f in results/demo/demo_x4_EdgeSR-P1 results/demo/demo_x2_EdgeSR-P1; do
    ffmpeg -loglevel error -y -i $f.mp4 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p ${f}_h264.mp4
  done
fi

echo "== done =="
cat results/x2/matched.md results/x4/matched.md
