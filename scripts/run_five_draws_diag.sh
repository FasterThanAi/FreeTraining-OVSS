#!/usr/bin/env bash
# Cause of the G-rep stop on learned words (prereg/predict_five_draws.md, amendment A1). GPU, about 1 h.
set -u -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=$(cd "$(dirname "$0")/.." && pwd); O=$HOME/fable_outputs/five_draws/diag; PY=$HOME/miniforge3/envs/segov3/bin/python
die() { echo "!! $*"; echo "DIAG_STOPPED $(date)"; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 1000')" ] || die "another GPU job is running"
cd ~/SegEarth-OV-3 || die "no SegEarth-OV-3"
IMG=$("$PY" -c "
import os
from mmengine.config import Config
d = Config.fromfile('configs/cfg_potsdam.py').test_dataloader.dataset
print(os.path.abspath(os.path.join(d.get('data_root', '') or '', d.data_prefix['img_path'])))" 2>/dev/null)
[ -d "$IMG" ] || die "images: $IMG"
echo "probe $(date)"; "$PY" "$REPO/scripts/five_draws_words_diag.py" probe "$IMG" > "$O/probe.txt" 2>&1 || { tail -n 15 "$O/probe.txt"; die probe; }
for i in 1 2 3; do
  echo "original code, rerun $i  $(date)"; mkdir -p "$O/orig$i"
  for t in n25 n50 n100 n200 U; do touch "$O/orig$i/L_potsdam_d0_$t.npz"; done      # the original code skips units whose file exists
  "$PY" "$O/orig_code/scripts/prompt_stageb.py" train --dataset potsdam --config configs/cfg_potsdam.py --img-ev "$IMG" --img-cal "$IMG" --draws 0 --out "$O/orig$i" > "$O/orig$i.txt" 2>&1 || { tail -n 15 "$O/orig$i.txt"; die "orig $i"; }
  echo "wrapper, rerun $i  $(date)"
  "$PY" "$REPO/scripts/five_draws.py" train --arm LW --dataset potsdam --config configs/cfg_potsdam.py --img-ev "$IMG" --img-cal "$IMG" --draws 0 --out "$O/wrap$i" > "$O/wrap$i.txt" 2>&1 || { tail -n 15 "$O/wrap$i.txt"; die "wrap $i"; }
done
"$PY" "$REPO/scripts/five_draws_words_diag.py" report | tee "$O/report.txt"
echo "DIAG_DONE $(date)"
