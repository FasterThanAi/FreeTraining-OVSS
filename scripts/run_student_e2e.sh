#!/usr/bin/env bash
# End-to-end eval.py check of the fused SegFormer student (prereg/predict_student_e2e.md).
# Needs the checkpoints from run_student_segformer.sh. GPU, ~3 h. Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_student_fuse.py
#   nohup bash scripts/run_student_e2e.sh > ~/logs/student_e2e.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student_e2e.log; do sleep 600; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student_e2e.log
set -u
cd "$(dirname "$0")/.."
REPO=$PWD
OUT=~/outputs/student_segformer
SEG=~/SegEarth-OV-3
ARCH=${ARCH:-segformer-b2}
ONLY=${ONLY:-potsdam,vaihingen,loveda}
want() { [[ ",$ONLY," == *",$1,"* ]]; }
imgdir() { (cd "$SEG" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.data_root, d.data_prefix['img_path'])))
PY
); }
first() { for d in "$@"; do [ -d "$d" ] && ls "$d"/*.npz >/dev/null 2>&1 && { echo "$d"; return; }; done; }
P_CACHE=$(first ~/outputs/potsdam_full/cache); L_CACHE=$(first ~/outputs/loveda_full_all/cache)
# the SAME selector as run_student.sh (the recorded rows)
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
echo "Potsdam: $P_CACHE"; echo "Vaihingen: val $V_VAL train $V_TRN"; echo "LoveDA: $L_CACHE"

# ---- install the patched segmentor (backup first; the A rung is the behavioural gate)
if ! grep -q "STUDENT FUSION" "$SEG/segearthov3_segmentor.py"; then
  cp "$SEG/segearthov3_segmentor.py" "$SEG/segearthov3_segmentor.py.bak_pre_student"
  echo "backed up $SEG/segearthov3_segmentor.py -> .bak_pre_student"
fi
cp "$REPO/reference/segearthov3_segmentor.py" "$SEG/segearthov3_segmentor.py"

deploy() { local tag=$1 base=$2; shift 2; echo; echo "######## deploy $tag  $(date)"
  [ -d "$OUT/$tag/models" ] || { echo "!! $OUT/$tag has no checkpoints -- run run_student_segformer.sh first"; return 1; }
  python scripts/student_distill.py --name "$tag" --arch "$ARCH" --skip-pl --seeds 0 \
     --out "$OUT/$tag" --deploy-cfg-dir "$SEG/configs" --base-cfg "$base" "$@" \
     > "$OUT/$tag.e2e_deploy.log" 2>&1 || { echo "!! deploy $tag FAILED"; tail -n 15 "$OUT/$tag.e2e_deploy.log"; return 1; }
  grep -E "loaded|chose|seed 0: land|e2e:" "$OUT/$tag.e2e_deploy.log"
  for k in A C FS; do
    echo "-- eval.py $tag $k  $(date)"
    (cd "$SEG" && python eval.py "./configs/cfg_${tag}_e2e_${k}.py") > "$OUT/$tag.e2e_eval_$k.log" 2>&1 \
      || { echo "!! eval $tag $k FAILED"; tail -n 20 "$OUT/$tag.e2e_eval_$k.log"; }
  done; }

want potsdam && [ -n "$P_CACHE" ] && deploy potsdam_grp cfg_potsdam.py --cache "$P_CACHE" --img-dirs "$P_IMG" --tau 0.1 --group-re '^(\d+_\d+)_'
want vaihingen && [ "$V_VAL" != "-" ] && deploy vaihingen cfg_vaihingen.py --cache "$V_VAL" --cal-cache "$V_TRN" --img-dirs "$V_IMG" "$V_IMG_TR" --tau 0.1
want loveda && [ -n "$L_CACHE" ] && deploy loveda_grp cfg_loveda.py --cache "$L_CACHE" --img-dirs "$L_IMG" --tau 0.5 --group-block 100

echo; echo "==== SUMMARY  (eval.py vs the cache prediction, seed 0; published = SegEarth-OV3's own table, all tiles)"
python - "$OUT" <<'PY'
import json, os, re, sys
PUB = {'potsdam_grp': 57.8, 'vaihingen': 60.8, 'loveda_grp': 47.4}
BARS = {'A': (0.10, 0.30), 'C': (0.15, 0.30), 'FS': (0.25, 0.50)}
cell = re.compile(r'\|\s*([^|]+?)\s*\|\s*([0-9.]+|nan)\s*\|')
def per_class(log, nc):
    """mmseg's IoUMetric PrettyTable: a header row whose first cell is 'Class', then one row per
    class (IoU first). The LAST such table in the log is the one reported."""
    tables, cur = [], None
    for ln in open(log):
        if re.search(r'\|\s*Class\s*\|', ln):
            cur = []; tables.append(cur); continue
        m = cell.search(ln)
        if cur is not None and m and len(cur) < nc and not re.fullmatch(r'[0-9.]+', m.group(1)):
            cur.append(float('nan') if m.group(2) == 'nan' else float(m.group(2)))
    full = [t for t in tables if len(t) == nc]
    return full[-1] if full else None
for tag in ('potsdam_grp', 'vaihingen', 'loveda_grp'):
    pf = os.path.join(sys.argv[1], tag, 'e2e_pred_s0.json')
    if not os.path.exists(pf): print(f'{tag}: not run'); continue
    p = json.load(open(pf)); nc, bg = len(p['classes']), p['bg']
    print(f"\n{tag}  ({p['n_eval']} held-out tiles; published SegEarth-OV3, all tiles: {PUB[tag]})")
    meas = {}
    for k in ('A', 'C', 'FS'):
        log = os.path.join(sys.argv[1], f'{tag}.e2e_eval_{k}.log')
        v = per_class(log, nc) if os.path.exists(log) else None
        if v is None: print(f'  {k}: no eval.py table found in {log}'); continue
        full = sum(v) / nc; real = sum(x for c, x in enumerate(v) if c != bg) / (nc - 1)
        pd = p[k]['pc']; dfull = full - p[k]['full']; dpc = max(abs(a - b) for a, b in zip(v, pd))
        ok = abs(dfull) <= BARS[k][0] and dpc <= BARS[k][1]
        meas[k] = (full, real, v)
        print(f"  {k:2s} eval.py full {full:6.2f} (pred {p[k]['full']:6.2f}, Δ {dfull:+.2f}) | land cover "
              f"{real:6.2f} (pred {p[k]['real']:6.2f}) | worst class Δ {dpc:.2f} | {'✅' if ok else '⛔'} E-bar {BARS[k]}")
    if all(k in meas for k in ('A', 'C', 'FS')):
        print(f"  measured: published-τ → both levers → + student: full {meas['A'][0]:.2f} → {meas['C'][0]:.2f} → "
              f"{meas['FS'][0]:.2f} | land cover {meas['A'][1]:.2f} → {meas['C'][1]:.2f} → {meas['FS'][1]:.2f}")
        print('  per class FS − C: ' + ', '.join(f"{p['classes'][c]} {meas['FS'][2][c] - meas['C'][2][c]:+.2f}" for c in range(nc)))
PY
echo ALL_DONE
