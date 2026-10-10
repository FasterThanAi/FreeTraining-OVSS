#!/usr/bin/env bash
# The pre-registered adaptive rule AG and its baselines FS+ / CW (prereg/predict_adaptive_fusion.md,
# part 1), on the SAVED SegFormer students of all three draws. Inference only (~3 GB GPU).
# Two halves can run side by side:  ONLY=potsdam,vaihingen  and  ONLY=loveda,dlrsd.
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_adaptive_fusion.py
#   ONLY=potsdam,vaihingen nohup bash scripts/run_student_adaptive.sh > ~/logs/adaptive_a.log 2>&1 &
#   ONLY=loveda,dlrsd      nohup bash scripts/run_student_adaptive.sh > ~/logs/adaptive_b.log 2>&1 &
#   # when both print ALL_DONE, the combined table:
#   bash scripts/run_student_adaptive.sh --summary
set -u
cd "$(dirname "$0")/.."
SEG=~/SegEarth-OV-3
ONLY=${ONLY:-potsdam,vaihingen,loveda,dlrsd}
want() { [[ ",$ONLY," == *",$1,"* ]]; }
summary() { python - <<'PY'
import json, os
import numpy as np
E = os.path.expanduser
runs = {'potsdam': ['~/outputs/student_segformer/potsdam_grp'] + [f'~/outputs/student_draws/potsdam_d{k}' for k in (1, 2)],
        'vaihingen': ['~/outputs/student_segformer/vaihingen'] + [f'~/outputs/student_draws/vaihingen_d{k}' for k in (1, 2)],
        'loveda': ['~/outputs/student_segformer/loveda_grp'] + [f'~/outputs/student_draws/loveda_d{k}' for k in (1, 2)],
        'dlrsd': ['~/outputs/student_dlrsd/dlrsd_n200_segformer'] + [f'~/outputs/student_draws/dlrsd_d{k}' for k in (1, 2)]}
print('==== SUMMARY  (land cover; 6 runs = 3 draws x 2 seeds; ceiling = tile oracle − max(FS, SS, best fixed α))')
for ds, paths in runs.items():
    rows = []
    for p in paths:
        f = E(p + '.adaptive.json')
        if not os.path.exists(f): continue
        for sd in json.load(open(f))['seeds']:
            a = sd['analysis']; ad = a['adaptive']
            ceil = a['tile_oracle'] - max(ad['FS'], ad['SS'], max(a['fixed'].values()))
            rows.append((os.path.basename(p), sd['seed'], ad['FS'], ad['FSplus'], ad['CW'], ad['AG'], ad['SS'],
                         ceil, ad['table']['pick'], ad['fsplus'], ad['cw_alpha']))
    if not rows: print(f'{ds}: (missing)'); continue
    m = lambda i: float(np.mean([r[i] for r in rows]))              # noqa: E731
    base = max(m(2), m(3), m(4))
    ceil = m(7)
    print(f"{ds}: {len(rows)} runs | FS {m(2):.2f} | FS+ {m(3):.2f} | CW {m(4):.2f} | AG {m(5):.2f} | SS {m(6):.2f}"
          f" | ceiling {ceil:+.2f} | AG − max(FS,FS+,CW) {m(5) - base:+.2f}"
          + (f" = {100 * (m(5) - base) / ceil:.0f}% of the ceiling" if ceil > 0 else '')
          + f" | AG > FS in {sum(r[5] > r[2] for r in rows)}/{len(rows)}")
    for r in rows:
        print(f"     {r[0]} seed {r[1]}: FS {r[2]:.2f} FS+ {r[3]:.2f} ({r[9]}) CW {r[4]:.2f} (α {r[10]}) AG {r[5]:.2f}"
              f" SS {r[6]:.2f} | ceiling {r[7]:+.2f} | AG table {r[8]}")
PY
}
if [ "${1:-}" = "--summary" ]; then summary; exit 0; fi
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
D=(--cache ~/outputs/dlrsd_full/cache --img-dirs "$D_IMG" --tau 0.1 --stratify-re '^([a-z]+)' --calib 200)

ad() { local out=$1; shift; local tag; tag=$(basename "$out"); echo; echo "######## $out (adaptive)  $(date)"
       [ -d "$out/models" ] || { echo "!! $out has no checkpoints; skipped"; return; }
       python scripts/student_distill.py --name "$tag" --out "$out" --skip-pl --arch segformer-b2 \
         --analysis --adaptive "$@" --md "$out.adaptive.md" --json "$out.adaptive.json" > "$out.adaptive.log" 2>&1 \
         || { echo "!! FAILED"; tail -n 15 "$out.adaptive.log"; return; }
       grep -E "^SUMMARY|^ADAPTIVE" "$out.adaptive.log"; }
S=~/outputs/student_segformer; DR=~/outputs/student_draws
if want potsdam; then ad $S/potsdam_grp "${P[@]}"; for k in 1 2; do ad $DR/potsdam_d$k "${P[@]}" --split-seed $k; done; fi
if want vaihingen && [ "$V_VAL" != "-" ]; then ad $S/vaihingen "${V[@]}"; for k in 1 2; do ad $DR/vaihingen_d$k "${V[@]}" --split-seed $k; done; fi
if want loveda; then ad $S/loveda_grp "${L[@]}"; for k in 1 2; do ad $DR/loveda_d$k "${L[@]}" --split-seed $k; done; fi
if want dlrsd; then ad ~/outputs/student_dlrsd/dlrsd_n200_segformer "${D[@]}"; for k in 1 2; do ad $DR/dlrsd_d$k "${D[@]}" --split-seed $k; done; fi
echo; summary
echo ALL_DONE
