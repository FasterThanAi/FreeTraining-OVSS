#!/usr/bin/env bash
# Break-even budget: SUP students at N = 25, 50, 100 labelled tiles, scene-disjoint, 3 datasets.
# GPU, ~6-8 h — run overnight. Paste everything after "==== SUMMARY". Resumable.
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_student_distill.py
#   nohup bash scripts/run_student_curve.sh > ~/logs/student_curve.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student_curve.log; do sleep 300; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student_curve.log
set -u
cd "$(dirname "$0")/.."
OUT=~/outputs/student; mkdir -p "$OUT"
SEG=~/SegEarth-OV-3
imgdir() { (cd "$SEG" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.data_root, d.data_prefix['img_path'])))
PY
); }
first() { for d in "$@"; do [ -d "$d" ] && ls "$d"/*.npz >/dev/null 2>&1 && { echo "$d"; return; }; done; }
P_CACHE=$(first ~/outputs/potsdam_full/cache); L_CACHE=$(first ~/outputs/loveda_full_all/cache)
read V_VAL V_TRN < <(python - <<'PY'
import glob, numpy as np, os, re
val = trn = ''
for d in sorted(glob.glob(os.path.expanduser('~/outputs/*vaihingen*/cache'))):
    if re.search(r'proc|word|head|ctx|feat|sep|proto', d): continue
    f = sorted(glob.glob(d + '/*.npz'))
    if not f or 'logits' not in np.load(f[0]).files: continue
    if len(f) == 398 and not val: val = d
    if len(f) == 344 and not trn: trn = d
print(val or '-', trn or '-')
PY
)
P_IMG=$(imgdir cfg_potsdam.py); L_IMG=$(imgdir cfg_loveda.py); V_IMG=$(imgdir cfg_vaihingen.py)
V_IMG_TR=${V_IMG/\/val/\/train}

run() { local tag=$1; shift; echo; echo "######## $tag  $(date)"
        python scripts/student_distill.py --name "$tag" --out "$OUT/$tag" --skip-pl "$@" \
          --md "$OUT/$tag.md" --json "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
        local rc=$?; grep -E "group-disjoint|chose|seed [0-9]: land|SUMMARY" "$OUT/$tag.log" | tail -n 8
        [ $rc -eq 0 ] || { echo "!! $tag FAILED (exit $rc) — last lines:"; tail -n 15 "$OUT/$tag.log"; }; }

for N in 25 50 100; do
  [ -n "$P_CACHE" ] && run potsdam_grp_n$N --cache "$P_CACHE" --img-dirs "$P_IMG" --tau 0.1 --calib $N --group-re '^(\d+_\d+)_'
  [ "$V_VAL" != "-" ] && run vaihingen_n$N --cache "$V_VAL" --cal-cache "$V_TRN" --img-dirs "$V_IMG" "$V_IMG_TR" --tau 0.1 --calib $N
  [ -n "$L_CACHE" ] && run loveda_grp_n$N --cache "$L_CACHE" --img-dirs "$L_IMG" --tau 0.5 --calib $N --group-block 100
done

echo; echo "==== SUMMARY  (land cover; Δ vs C at the SAME budget; 200 = the recorded scene-disjoint runs)"
python - "$OUT" <<'PY'
import json, sys, os
for ds, base in (('potsdam', 'potsdam_grp'), ('vaihingen', 'vaihingen'), ('loveda', 'loveda_grp')):
    print(ds)
    for N in (25, 50, 100, 200):
        f = os.path.join(sys.argv[1], (base if N == 200 else f'{base}_n{N}') + '.json')
        if not os.path.exists(f): print(f'  N={N:3d}  (missing)'); continue
        j = json.load(open(f)); s = j['summary']; n = len(j['seeds'])
        print(f"  N={N:3d}  A {s['A']['real']:.2f}  C {s['C']['real']:.2f}  | SS {s['SS']['d_real']:+.2f} ({s['SS']['pos']}/{n})"
              f"  FS {s['FS']['d_real']:+.2f} ({s['FS']['pos']}/{n})  FS-SS {s['FS']['real'] - s['SS']['real']:+.2f}"
              f"  | full: SS {s['SS']['d_full']:+.2f} FS {s['FS']['d_full']:+.2f}  | α {[r['alpha_SUP'] for r in j['seeds']]}")
PY
echo ALL_DONE
