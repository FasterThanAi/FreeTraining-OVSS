#!/usr/bin/env bash
# Recovery precision + adaptive-fusion ceiling from the SAVED student checkpoints
# (prereg/predict_student_analysis.md). Inference only, ~3 GB GPU: safe beside a training run.
# ~3-4 h. Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_student_analysis.py
#   nohup bash scripts/run_student_analysis.sh > ~/logs/student_analysis.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student_analysis.log; do sleep 600; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student_analysis.log
set -u
cd "$(dirname "$0")/.."
SEG=~/SegEarth-OV-3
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
P=(--cache ~/outputs/potsdam_full/cache --img-dirs "$P_IMG" --tau 0.1 --group-re '^(\d+_\d+)_')
V=(--cache "$V_VAL" --cal-cache "$V_TRN" --img-dirs "$V_IMG" "$V_IMG_TR" --tau 0.1)
L=(--cache ~/outputs/loveda_full_all/cache --img-dirs "$L_IMG" --tau 0.5 --group-block 100)
D=(--cache ~/outputs/dlrsd_full/cache --img-dirs "$D_IMG" --tau 0.1 --stratify-re '^([a-z]+)')
SF=(--skip-pl --arch segformer-b2)

ana() { local tag=$1 dir=$2; shift 2; echo; echo "######## $dir/$tag (analysis)  $(date)"
        [ -d "$dir/$tag/models" ] || { echo "!! $dir/$tag has no checkpoints; skipped"; return; }
        python scripts/student_distill.py --name "$tag" --out "$dir/$tag" --analysis "$@" \
          --md "$dir/$tag.analysis.md" --json "$dir/$tag.analysis.json" > "$dir/$tag.analysis.log" 2>&1 \
          || { echo "!! FAILED"; tail -n 15 "$dir/$tag.analysis.log"; return; }
        grep -E "SUMMARY|ANALYSIS|DISCARD" "$dir/$tag.analysis.log" | grep -v "seed"; }

S=~/outputs/student_segformer; DL=~/outputs/student_dlrsd
ana loveda_grp $S "${L[@]}" "${SF[@]}"
ana loveda_grp ~/outputs/student "${L[@]}"
ana potsdam_grp $S "${P[@]}" "${SF[@]}"
[ "$V_VAL" != "-" ] && ana vaihingen $S "${V[@]}" "${SF[@]}"
ana dlrsd_n200_segformer $DL "${D[@]}" --calib 200 "${SF[@]}"
ana dlrsd_n100 $DL "${D[@]}" --calib 100 --skip-pl

echo; echo "==== SUMMARY  (land cover; oracles PEEK at the labels; recorded FS in brackets)"
python - <<'PY'
import json, os
rows = [('LoveDA SegFormer', '~/outputs/student_segformer/loveda_grp', 61.67),
        ('LoveDA ResNet', '~/outputs/student/loveda_grp', 60.97),
        ('Potsdam SegFormer', '~/outputs/student_segformer/potsdam_grp', 81.12),
        ('Vaihingen SegFormer', '~/outputs/student_segformer/vaihingen', 81.53),
        ('DLRSD SegFormer n200', '~/outputs/student_dlrsd/dlrsd_n200_segformer', 67.24),
        ('DLRSD ResNet n100', '~/outputs/student_dlrsd/dlrsd_n100', 54.37)]
for name, d, rec in rows:
    f = os.path.expanduser(d + '.analysis.json')
    if not os.path.exists(f): print(f'{name}: (missing)'); continue
    j = json.load(open(f)); s = j['summary']; a = j['analysis']
    fs, ss = s['FS']['real'], s['SS']['real']
    best = max(fs, ss, a['best_fixed'])
    print(f"{name}: C {s['C']['real']:.2f} | FS {fs:.2f} (recorded ~{rec:.2f}) | SS {ss:.2f} | best fixed α {a['best_fixed']:.2f}"
          f" | tile oracle {a['tile_oracle']:.2f} ({a['tile_oracle'] - best:+.2f} over the best rule)"
          f" | pixel oracle {a['pixel_oracle']:.2f}")
    for x, v in a['recovery'].items():
        print(f"     {x}: discard {v['discard_A']:.2f}% → {v['discard_X']:.2f}% | recovers {v['recovered']:.2f}% of real px,"
              f" {v['correct']:.1f}% correct ({v['wrong_per_right']:.2f} wrong/right) | newly discards {v['newly']:.2f}%")
    for sd in j['seeds']:
        print(f"     seed {sd['seed']}: deployed α {sd['analysis']['deployed_alpha']} | fixed "
              + ', '.join(f"{k} {v:.2f}" for k, v in sd['analysis']['fixed'].items())
              + f" | tile choices {sd['analysis']['choice']}")
PY
echo ALL_DONE
