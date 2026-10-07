#!/usr/bin/env bash
# Idea 3, stronger student: SegFormer-B2 at 200 scene-disjoint tiles, three datasets, SUP only.
# Pre-registered in prereg/predict_student_segformer.md. GPU, long -- run overnight.
# Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_segformer_lite.py && python scripts/test_student_distill.py
#   nohup bash scripts/run_student_segformer.sh > ~/logs/student_segformer.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student_segformer.log; do sleep 600; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student_segformer.log
#
# The MiT-B2 encoder is downloaded once from the Hugging Face hub (nvidia/mit-b2) with the
# huggingface_hub that segov3 already has for SAM 3. Nothing is installed. If the hub is
# unreachable, download the file elsewhere and set  MIT_WEIGHTS=/path/to/pytorch_model.bin
set -u
cd "$(dirname "$0")/.."
OUT=~/outputs/student_segformer; mkdir -p "$OUT"
SEG=~/SegEarth-OV-3
ARCH=${ARCH:-segformer-b2}
imgdir() { (cd "$SEG" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.data_root, d.data_prefix['img_path'])))
PY
); }
first() { for d in "$@"; do [ -d "$d" ] && ls "$d"/*.npz >/dev/null 2>&1 && { echo "$d"; return; }; done; }
P_CACHE=$(first ~/outputs/potsdam_full/cache); L_CACHE=$(first ~/outputs/loveda_full_all/cache)
# ⛔ The SAME selector as run_student.sh (the recorded ResNet-18 rows). A simpler glob picked
# ~/outputs/vaihingen_ctx_full (context-padding windows, 1024² with labels outside the tile
# ignored) on the first run of this script and voided its Vaihingen row.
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
echo "arch $ARCH"; echo "Potsdam: $P_CACHE"; echo "Vaihingen: val $V_VAL train $V_TRN"; echo "LoveDA: $L_CACHE"

WARGS=()
if [ -n "${MIT_WEIGHTS:-}" ]; then
  WARGS=(--student-weights "$MIT_WEIGHTS")
else   # fetch once up front, so a hub failure stops the run before any GPU time is spent
  W=$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('${ARCH#segformer-}'))") \
    || { echo "!! could not fetch the MiT weights; set MIT_WEIGHTS"; echo ALL_DONE; exit 1; }
  echo "MiT weights: $W"; WARGS=(--student-weights "$W")
fi

run() { local tag=$1; shift; echo; echo "######## $tag  $(date)"
        if [ -d "$OUT/$tag" ] && [ ! -f "$OUT/$tag/inputs.json" ]; then   # made before the input stamp existed
          echo "   moving unstamped $OUT/$tag aside -> ${tag}_unstamped (its checkpoints may come from other caches)"
          rm -rf "$OUT/${tag}_unstamped"; mv "$OUT/$tag" "$OUT/${tag}_unstamped"; fi
        local common=(--name "$tag" --arch "$ARCH" --skip-pl "${WARGS[@]}" --out "$OUT/$tag"
                      --md "$OUT/$tag.md" --json "$OUT/$tag.json")
        python scripts/student_distill.py "${common[@]}" "$@" > "$OUT/$tag.log" 2>&1
        local rc=$?
        if [ $rc -ne 0 ] && grep -qi "out of memory" "$OUT/$tag.log"; then
          echo "   out of memory at batch 8 -> batch 4 x 2 accumulation (same effective batch)"
          python scripts/student_distill.py "${common[@]}" --batch 4 --accum 2 "$@" > "$OUT/$tag.log" 2>&1
          rc=$?
        fi
        grep -E "^==|group-disjoint|teacher levers|chose|iter 2000/|seed [0-9]: land|SUMMARY|Error|error" "$OUT/$tag.log" | tail -n 30
        [ $rc -eq 0 ] || { echo "!! $tag FAILED (exit $rc) — last lines:"; tail -n 15 "$OUT/$tag.log"; }; }

ONLY=${ONLY:-potsdam,vaihingen,loveda}     # e.g. ONLY=vaihingen to re-run one dataset
want() { [[ ",$ONLY," == *",$1,"* ]]; }
want potsdam && { [ -n "$P_CACHE" ] && run potsdam_grp --cache "$P_CACHE" --img-dirs "$P_IMG" --tau 0.1 --group-re '^(\d+_\d+)_' || echo "!! skip Potsdam"; }
if ! want vaihingen; then :
elif [ "$V_VAL" != "-" ] && [ "$V_TRN" != "-" ]; then
  run vaihingen --cache "$V_VAL" --cal-cache "$V_TRN" --img-dirs "$V_IMG" "$V_IMG_TR" --tau 0.1
else echo "!! skip Vaihingen"; fi
want loveda && { [ -n "$L_CACHE" ] && run loveda_grp --cache "$L_CACHE" --img-dirs "$L_IMG" --tau 0.5 --group-block 100 || echo "!! skip LoveDA"; }

echo; echo "==== SUMMARY  ($ARCH vs the recorded ResNet-18 rows; land cover, Δ vs C; full mIoU in brackets)"
python - "$OUT" <<'PY'
import json, sys, os
REF = {'potsdam_grp': (71.94, 6.09, 8.84), 'vaihingen': (73.73, 4.26, 7.00), 'loveda_grp': (50.08, 9.17, 10.89)}
for tag, (c_ref, ss_ref, fs_ref) in REF.items():
    f = os.path.join(sys.argv[1], tag + '.json')
    if not os.path.exists(f): print(f'{tag}: no result'); continue
    j = json.load(open(f)); s = j['summary']
    c = s['C']['real']
    gate = 'C reproduces ✅' if abs(c - c_ref) < 0.01 else f'⛔ C {c:.2f} != recorded {c_ref} -- SPLIT DIFFERS, comparison void'
    ss, fs = s['SS']['d_real'], s['FS']['d_real']
    print(f"{tag:12s} C {c:.2f} ({gate}) | SS {ss:+.2f} [{s['SS']['d_full']:+.2f}] ({s['SS']['pos']}/{len(j['seeds'])}) vs ResNet {ss_ref:+.2f}"
          f" | FS {fs:+.2f} [{s['FS']['d_full']:+.2f}] ({s['FS']['pos']}/{len(j['seeds'])}) vs ResNet {fs_ref:+.2f}"
          f" | FS-SS {fs - ss:+.2f} vs ResNet {fs_ref - ss_ref:+.2f} | α {[r['alpha_SUP'] for r in j['seeds']]}")
    for k in ('SS', 'FS'):
        key = 'C'
        d = [sum(r[k]['pc'][ci] - r[key]['pc'][ci] for r in j['seeds']) / len(j['seeds']) for ci in range(len(j['classes']))]
        print(f"   {k}: " + ', '.join(f"{j['classes'][ci]} {d[ci]:+.2f}" for ci in range(len(d))))
PY
echo ALL_DONE
