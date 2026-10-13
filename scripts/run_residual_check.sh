#!/usr/bin/env bash
# prereg/predict_residual_check.md: rung A of five CLIP baselines with the last block's residual KEPT
# (model.ignore_residual=False), LoveDA + Potsdam, against SegEarth-OV's published Table 1. ~1 GPU hour.
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate coninfer
#   nohup bash scripts/run_residual_check.sh > ~/logs/residual_check.log 2>&1 &
#   sed -n '/==== SUMMARY/,$p' ~/logs/residual_check.log
set -u
cd "$(dirname "$0")/.."
REPO=$(pwd); OUT=~/outputs/residual_check; mkdir -p "$OUT"
SEG3=~/SegEarth-OV-3; SEGOV=${SEGOV:-~/SegEarth-OV}
[ "${CONDA_DEFAULT_ENV:-}" = "coninfer" ] || { echo "!! activate coninfer first"; echo ALL_DONE; exit 1; }
paths() { (cd "$SEG3" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
r = d.get('data_root', '') or ''
print(os.path.abspath(os.path.join(r, d.data_prefix['img_path'])), os.path.abspath(os.path.join(r, d.data_prefix['seg_map_path'])))
PY
); }
ROWS="$OUT/rows.txt"; : > "$ROWS"
for ds in loveda potsdam; do
  read IMG ANN < <(paths cfg_$ds.py)
  for m in vanilla MaskCLIP SCLIP GEM ClearCLIP; do
    d="$OUT/${ds}_$m"; echo "== $ds $m  $(date +%H:%M)"
    (cd "$SEGOV" && python "$REPO/scripts/coninfer_cache.py" --config configs/cfg_$ds.py --cache-stride 8 \
       --out "$d/cache" --work-dir "$d/work" --cfg-options test_dataloader.dataset.data_root= \
       test_dataloader.dataset.data_prefix.img_path="$IMG" test_dataloader.dataset.data_prefix.seg_map_path="$ANN" \
       model.model_type=$m model.feature_up=False model.cls_token_lambda=0 model.ignore_residual=False) > "$d.log" 2>&1
    v=$(grep -aoE "mIoU: [0-9.]+" "$d.log" | tail -n 1 | awk '{print $2}')
    [ -n "$v" ] && echo "$ds $m $v" >> "$ROWS" || { echo "   !! failed:"; tail -n 6 "$d.log"; }
    rm -rf "${d:?}/cache" "${d:?}/work"
  done
done
echo; echo "==== SUMMARY  (rung A, all tiles, residual KEPT; phase-1 values had it removed)"
python - "$ROWS" <<'PY'
import json, sys
pub = json.load(open('configs/fair/published.json'))
p1 = {('loveda', 'vanilla'): 25.79, ('loveda', 'MaskCLIP'): 28.34, ('loveda', 'SCLIP'): 31.69, ('loveda', 'GEM'): 32.17,
      ('loveda', 'ClearCLIP'): 31.51, ('potsdam', 'vanilla'): 32.78, ('potsdam', 'MaskCLIP'): 34.89,
      ('potsdam', 'SCLIP'): 42.08, ('potsdam', 'GEM'): 40.88, ('potsdam', 'ClearCLIP'): 40.88}
print('| dataset | method | residual kept | published | Δ | residual removed (phase 1) |')
print('|---|---|---|---|---|---|')
q1 = q3 = n = 0
for line in open(sys.argv[1]):
    ds, m, v = line.split(); v = float(v); p = pub[ds][m]
    print(f'| {ds} | {m} | {v:.2f} | {p:.2f} | {v - p:+.2f} | {p1[(ds, m)]:.2f} |')
    if m != 'ClearCLIP':
        n += 1; q1 += abs(v - p) <= 1.0; q3 += v < p1[(ds, m)]
print(f'\nQ1: {q1} of {n} baseline cells within ±1.0 of published (bar ≥ 6 of 8)')
print(f'Q3: {q3} of {n} cells below their phase-1 rung A (bar 8 of 8)')
PY
echo ALL_DONE
