#!/usr/bin/env bash
# Draw-to-draw uncertainty of the student result (prereg/predict_student_analysis.md, M1-M3):
# calibration draws 1 and 2 (draw 0 is the recorded run), SegFormer-B2, seeds 0 1, four datasets,
# with --analysis. TRAINS students: ~8-10 GPU hours, resumable. Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   nohup bash scripts/run_student_draws.sh > ~/logs/student_draws.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student_draws.log; do sleep 900; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student_draws.log
set -u
cd "$(dirname "$0")/.."
OUT=~/outputs/student_draws; mkdir -p "$OUT"
SEG=~/SegEarth-OV-3
DRAWS=${DRAWS:-1 2}
imgdir() { (cd "$SEG" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.data_root, d.data_prefix['img_path'])))
PY
); }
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
D_IMG=$(imgdir cfg_dlrsd.py); V_IMG_TR=${V_IMG/\/val/\/train}
W=$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))") \
  || { echo "!! could not fetch the MiT-B2 weights"; echo ALL_DONE; exit 1; }

run() { local tag=$1; shift; echo; echo "######## $tag  $(date)"
        local common=(--name "$tag" --out "$OUT/$tag" --arch segformer-b2 --student-weights "$W" --skip-pl
                      --analysis --md "$OUT/$tag.md" --json "$OUT/$tag.json")
        python scripts/student_distill.py "${common[@]}" "$@" > "$OUT/$tag.log" 2>&1
        local rc=$?
        if [ $rc -ne 0 ] && grep -qi "out of memory" "$OUT/$tag.log"; then
          echo "   out of memory at batch 8 -> batch 4 x 2 accumulation (same effective batch)"
          python scripts/student_distill.py "${common[@]}" "$@" --batch 4 --accum 2 > "$OUT/$tag.log" 2>&1
          rc=$?
        fi
        grep -E "split:|SUMMARY|ANALYSIS|DISCARD" "$OUT/$tag.log" | grep -v "seed [0-9] ANALYSIS" | tail -n 6
        [ $rc -eq 0 ] || { echo "!! $tag FAILED (exit $rc)"; tail -n 15 "$OUT/$tag.log"; }; }

for k in $DRAWS; do
  run potsdam_d$k --cache ~/outputs/potsdam_full/cache --img-dirs "$P_IMG" --tau 0.1 --group-re '^(\d+_\d+)_' --split-seed $k
  [ "$V_VAL" != "-" ] && run vaihingen_d$k --cache "$V_VAL" --cal-cache "$V_TRN" --img-dirs "$V_IMG" "$V_IMG_TR" --tau 0.1 --split-seed $k
  run loveda_d$k --cache ~/outputs/loveda_full_all/cache --img-dirs "$L_IMG" --tau 0.5 --group-block 100 --split-seed $k
  run dlrsd_d$k --cache ~/outputs/dlrsd_full/cache --img-dirs "$D_IMG" --tau 0.1 --stratify-re '^([a-z]+)' --calib 200 --split-seed $k
done

echo; echo "==== SUMMARY  (land cover, Δ vs C; draw 0 = the recorded SegFormer run; 2 seeds per draw)"
python - "$OUT" <<'PY'
import json, os, sys
import numpy as np
out = sys.argv[1]
d0 = {'potsdam': '~/outputs/student_segformer/potsdam_grp', 'vaihingen': '~/outputs/student_segformer/vaihingen',
      'loveda': '~/outputs/student_segformer/loveda_grp', 'dlrsd': '~/outputs/student_dlrsd/dlrsd_n200_segformer'}
for ds, p0 in d0.items():
    runs = []
    for k, f in [(0, os.path.expanduser(p0 + '.analysis.json')), (0, os.path.expanduser(p0 + '.json'))] + \
                [(k, os.path.join(out, f'{ds}_d{k}.json')) for k in (1, 2, 3, 4)]:
        if not os.path.exists(f) or any(r[0] == k for r in runs): continue
        for sd in json.load(open(f))['seeds']:
            runs.append((k, sd['seed'], sd['C']['real'], sd['FS']['real'] - sd['C']['real'], sd['SS']['real'] - sd['C']['real'],
                         sd['FS']['discard'], sd.get('analysis', {}).get('tile_oracle')))
    if not runs: print(f'{ds}: (missing)'); continue
    fs = np.array([r[3] for r in runs]); ss = np.array([r[4] for r in runs])
    print(f"{ds}: {len(runs)} runs from draws {sorted({r[0] for r in runs})} | FS − C {fs.mean():+.2f} ± {fs.std(ddof=1) if len(fs) > 1 else 0:.2f}"
          f" ({(fs > 0).sum()}/{len(fs)} > 0) | SS − C {ss.mean():+.2f} ± {ss.std(ddof=1) if len(ss) > 1 else 0:.2f} ({(ss > 0).sum()}/{len(ss)} > 0)")
    for r in runs:
        print(f"     draw {r[0]} seed {r[1]}: C {r[2]:.2f} | FS {r[3]:+.2f} | SS {r[4]:+.2f} | FS discard {r[5]:.2f}%"
              + (f" | tile oracle {r[6]:.2f}" if r[6] is not None else ''))
PY
echo ALL_DONE
