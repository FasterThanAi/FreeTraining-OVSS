#!/usr/bin/env bash
# Idea 3, three datasets, one command. GPU, ~6 h — run overnight. Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_student_distill.py
#   nohup bash scripts/run_student.sh > ~/logs/student.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student.log; do sleep 300; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student.log
# Resumable: re-running skips pseudo-labels and checkpoints that already exist.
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

P_CACHE=$(first ~/outputs/potsdam_full/cache)
L_CACHE=$(first ~/outputs/loveda_full_all/cache)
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
P_IMG=$(imgdir cfg_potsdam.py); V_IMG=$(imgdir cfg_vaihingen.py); L_IMG=$(imgdir cfg_loveda.py)
V_IMG_TR=${V_IMG/\/val/\/train}
echo "Potsdam: $P_CACHE | $P_IMG"
echo "Vaihingen: val $V_VAL train $V_TRN | $V_IMG + $V_IMG_TR"
echo "LoveDA: $L_CACHE | $L_IMG"

run() { local tag=$1; shift; echo; echo "######## $tag  $(date)"
        python scripts/student_distill.py --name "$tag" --out "$OUT/$tag" "$@" \
          --md "$OUT/$tag.md" --json "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
        local rc=$?; grep -E "^==|teacher levers|pseudo-labels:|chose|seed [0-9]: land|SUMMARY|Error|error" "$OUT/$tag.log" | tail -n 30
        [ $rc -eq 0 ] || { echo "!! $tag FAILED (exit $rc) — last lines:"; tail -n 15 "$OUT/$tag.log"; }; }

[ -n "$P_CACHE" ] && run potsdam --cache "$P_CACHE" --img-dirs "$P_IMG" --tau 0.1 || echo "!! skip Potsdam"
if [ "$V_VAL" != "-" ] && [ "$V_TRN" != "-" ]; then
  run vaihingen --cache "$V_VAL" --cal-cache "$V_TRN" --img-dirs "$V_IMG" "$V_IMG_TR" --tau 0.1
else echo "!! skip Vaihingen: no 398-tile val / 344-tile train cache with logits found"; fi
[ -n "$L_CACHE" ] && run loveda --cache "$L_CACHE" --img-dirs "$L_IMG" --tau 0.5 || echo "!! skip LoveDA"

echo; echo "==== SUMMARY  (land cover; Δ vs C = teacher + both levers; FP/FS = fused PL/SUP student, SP/SS = student alone)"
python - "$OUT" <<'PY'
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
    j = json.load(open(f)); s = j['summary']
    print(f"{j['name']:10s} PL cov {j['pl_cov']:.1%} acc {j['pl_acc']:.1%} | C {s['C']['real']:.2f} (A {s['A']['d_real']:+.2f}) | "
          + ' | '.join(f"{k} {s[k]['d_real']:+.2f} ({s[k]['pos']}/{len(j['seeds'])})" for k in ['FP','FS','SP','SS'])
          + f" | α PL {[r['alpha_PL'] for r in j['seeds']]} SUP {[r['alpha_SUP'] for r in j['seeds']]}")
    real = [c for c in range(len(j['classes'])) if c != j['bg']]
    for k in ('FP', 'FS'):
        d = [sum(r[k]['pc'][c] - r['C']['pc'][c] for r in j['seeds']) / len(j['seeds']) for c in range(len(j['classes']))]
        print(f"   {k} per-class Δ IoU: " + ', '.join(f"{j['classes'][c]} {d[c]:+.2f}" for c in range(len(d))))
PY
echo ALL_DONE
