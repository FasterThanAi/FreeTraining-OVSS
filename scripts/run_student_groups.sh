#!/usr/bin/env bash
# Idea 3 leak check: Potsdam and LoveDA with SCENE-DISJOINT calibration. GPU, ~4 h. Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_student_distill.py
#   nohup bash scripts/run_student_groups.sh > ~/logs/student_groups.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student_groups.log; do sleep 300; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student_groups.log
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
P_IMG=$(imgdir cfg_potsdam.py); L_IMG=$(imgdir cfg_loveda.py)
echo "Potsdam: $P_CACHE | $P_IMG"; echo "LoveDA: $L_CACHE | $L_IMG"

run() { local tag=$1; shift; echo; echo "######## $tag  $(date)"
        python scripts/student_distill.py --name "$tag" --out "$OUT/$tag" "$@" \
          --md "$OUT/$tag.md" --json "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1
        local rc=$?; grep -E "^==|group-disjoint|teacher levers|pseudo-labels:|chose|seed [0-9]: land|SUMMARY|Error|error" "$OUT/$tag.log" | tail -n 30
        [ $rc -eq 0 ] || { echo "!! $tag FAILED (exit $rc) — last lines:"; tail -n 15 "$OUT/$tag.log"; }; }

[ -n "$P_CACHE" ] && run potsdam_grp --cache "$P_CACHE" --img-dirs "$P_IMG" --tau 0.1 --group-re '^(\d+_\d+)_' || echo "!! skip Potsdam"
[ -n "$L_CACHE" ] && run loveda_grp --cache "$L_CACHE" --img-dirs "$L_IMG" --tau 0.5 --group-block 100 || echo "!! skip LoveDA"

echo; echo "==== SUMMARY  (land cover; Δ vs C; random-split rows beside the scene-disjoint ones)"
python - "$OUT" <<'PY'
import json, sys, os
for tag in ('potsdam', 'potsdam_grp', 'loveda', 'loveda_grp', 'vaihingen'):
    f = os.path.join(sys.argv[1], tag + '.json')
    if not os.path.exists(f): continue
    j = json.load(open(f)); s = j['summary']
    print(f"{tag:12s} eval {j['eval']:4d} | C {s['C']['real']:.2f} (A {s['A']['d_real']:+.2f}) | "
          + ' | '.join(f"{k} {s[k]['d_real']:+.2f} ({s[k]['pos']}/{len(j['seeds'])})" for k in ['FP','FS','SP','SS'])
          + f" | α PL {[r['alpha_PL'] for r in j['seeds']]} SUP {[r['alpha_SUP'] for r in j['seeds']]}")
    for k in ('FP', 'FS'):
        d = [sum(r[k]['pc'][c] - r['C']['pc'][c] for r in j['seeds']) / len(j['seeds']) for c in range(len(j['classes']))]
        print(f"   {k}: " + ', '.join(f"{j['classes'][c]} {d[c]:+.2f}" for c in range(len(d))))
PY
echo ALL_DONE
