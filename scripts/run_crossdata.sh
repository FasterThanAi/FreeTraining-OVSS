#!/usr/bin/env bash
# Cross-dataset student (prereg/predict_crossdata_student.md): ONE SegFormer-B2 trained on DLRSD,
# UAVid, Potsdam and Vaihingen with labels mapped to LoveDA's classes, tested on all 1669 LoveDA
# tiles with ZERO LoveDA labels, alone and fused with frozen SAM 3.
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   nohup bash scripts/run_crossdata.sh > ~/logs/crossdata.log 2>&1 &
#   tail -f ~/logs/crossdata.log                      # progress
#   sed -n '/==== SUMMARY/,$p' ~/logs/crossdata.log   # when it prints ALL_DONE, paste this
#
# Steps, each one stops the run if it fails:
#   0. the synthetic self-test (CPU, ~2 min)
#   1. the class-presence report: which LoveDA classes exist in each source, how often (CPU, minutes)
#   2. arm A on LoveDA must reproduce 47.37 before any training (the gate)
#   3. two students per scale (seeds 0, 1), scale gsd then native; ~4 h of GPU in total
# Resumable: finished students are reloaded. ONLY=gsd or ONLY=native runs one scale.
set -u
cd "$(dirname "$0")/.."
OUT=~/outputs/crossdata; mkdir -p "$OUT"
RES=results/crossdata; mkdir -p "$RES"
SEG=~/SegEarth-OV-3
MAP=configs/crossdata_loveda.json
imgdir() { (cd "$SEG" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.data_root, d.data_prefix['img_path'])))
PY
); }
die() { echo "!! $*"; echo ALL_DONE; exit 1; }

echo "######## 0. self-test  $(date)"
python scripts/test_crossdata.py > "$OUT/selftest.log" 2>&1 || { tail -n 30 "$OUT/selftest.log"; die "self-test failed"; }
tail -n 1 "$OUT/selftest.log"

# ---- the caches (the same selectors as the recorded student runs)
read P_CACHE V_VAL V_TRN D_CACHE U_TRN U_VAL L_CACHE < <(python - <<'PY'
import glob, json, numpy as np, os, re
E = os.path.expanduser
def npz(d): return sorted(glob.glob(d + '/*.npz'))
def ok(d, n=None):
    f = npz(d)
    return bool(f) and (n is None or len(f) == n) and 'gt' in np.load(f[0]).files
P = E('~/outputs/potsdam_full/cache'); P = P if ok(P) else '-'
vv = vt = '-'
for d in sorted(glob.glob(E('~/outputs/*vaihingen*/cache'))):
    if re.search(r'proc|word|head|ctx|feat|sep|proto', d): continue
    if ok(d, 398) and vv == '-': vv = d
    if ok(d, 344) and vt == '-': vt = d
D = '-'
for d in sorted(glob.glob(E('~/outputs/*dlrsd*/cache')), key=lambda d: 'dlrsd_full' not in d):
    if re.search(r'v2|vocab|word|head|ctx|feat|proto|student', d): continue
    m = os.path.join(d, '_meta.json')
    if ok(d, 2100) and os.path.exists(m) and json.load(open(m)).get('bg_idx') == 17: D = d; break
ut = uv = '-'
for t, v in ((E('~/outputs/uavid_train_lowveg/cache'), E('~/outputs/uavid_val_lowveg/cache')),
             (E('~/outputs/uavid_train_full/cache'), E('~/outputs/uavid_val_full/cache'))):
    if ok(t) and ok(v): ut, uv = t, v; break
L = E('~/outputs/loveda_full_all/cache'); L = L if ok(L, 1669) else '-'
print(P, vv, vt, D, ut, uv, L)
PY
)
echo "Potsdam:   $P_CACHE"; echo "Vaihingen: $V_VAL + $V_TRN"; echo "DLRSD:     $D_CACHE"
echo "UAVid:     $U_TRN + $U_VAL"; echo "LoveDA:    $L_CACHE"
for v in "$P_CACHE" "$V_VAL" "$V_TRN" "$D_CACHE" "$U_TRN" "$U_VAL" "$L_CACHE"; do
  [ "$v" != "-" ] || die "a cache was not found (see the list above)"; done

P_IMG=$(imgdir cfg_potsdam.py); V_IMG=$(imgdir cfg_vaihingen.py); V_IMG_TR=${V_IMG/\/val/\/train}
D_IMG=$(imgdir cfg_dlrsd.py); L_IMG=$(imgdir cfg_loveda.py)
U_IMG=$(python scripts/find_img_dirs.py --cache "$U_TRN" "$U_VAL" --exclude-re '_(flipped|shifted)' \
        --root "$SEG/data" ~/data) || die "UAVid images not found: $U_IMG"
echo "images: Potsdam $P_IMG | Vaihingen $V_IMG $V_IMG_TR | DLRSD $D_IMG | UAVid $U_IMG | LoveDA $L_IMG"
SRC=(--map "$MAP" --source potsdam="$P_CACHE" --source vaihingen="$V_VAL" --source vaihingen="$V_TRN"
     --source dlrsd="$D_CACHE" --source uavid="$U_TRN" --source uavid="$U_VAL")
IMG=(--img potsdam="$P_IMG" --img vaihingen="$V_IMG" --img vaihingen="$V_IMG_TR" --img dlrsd="$D_IMG")
for d in $U_IMG; do IMG+=(--img uavid="$d"); done

echo; echo "######## 1. class presence  $(date)"
python scripts/class_presence.py "${SRC[@]}" "${IMG[@]}" --target-cache "$L_CACHE" \
  --md "$RES/presence.md" --json "$RES/presence.json" --csv "$RES/presence.csv" > "$OUT/presence.log" 2>&1 \
  || { tail -n 20 "$OUT/presence.log"; die "class_presence.py failed"; }
cat "$RES/presence.md"

W=$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))") \
  || die "could not fetch the MiT-B2 weights (set them up as for run_student_segformer.sh)"
echo "MiT weights: $W"

run() { local scale=$1 o="$OUT/$1"; echo; echo "######## 2-3. scale $scale  $(date)"; echo "   progress: tail -f $o.log"
        local common=("${SRC[@]}" "${IMG[@]}" --target-cache "$L_CACHE" --target-img-dirs "$L_IMG"
                      --tau 0.5 --gate-a 47.37 --scale "$scale" --arch segformer-b2 --student-weights "$W"
                      --out "$o" --md "$RES/$scale.md" --json "$RES/$scale.json")
        python scripts/crossdata_student.py "${common[@]}" > "$o.log" 2>&1
        local rc=$?
        if [ $rc -ne 0 ] && grep -qi "out of memory" "$o.log"; then
          if ls "$o"/models/*.pt >/dev/null 2>&1; then
            echo "   !! out of memory after a student was saved; not changing the batch on this --out"
          else
            echo "   out of memory at batch 8 -> batch 4 x 2 accumulation (same effective batch)"
            rm -f "$o/inputs.json"
            python scripts/crossdata_student.py "${common[@]}" --batch 4 --accum 2 > "$o.log" 2>&1
            rc=$?
          fi
        fi
        grep -E "training tiles|training pixels|absent|gate|A \(SAM|seed [0-9]:|SUMMARY" "$o.log" | tail -n 20
        [ $rc -eq 0 ] || { echo "!! scale $scale FAILED (exit $rc) — last lines:"; tail -n 15 "$o.log"; }; }
ONLY=${ONLY:-gsd,native}
[[ ",$ONLY," == *",gsd,"* ]] && run gsd
[[ ",$ONLY," == *",native,"* ]] && run native

echo; echo "==== SUMMARY  (LoveDA, all 1669 tiles, zero LoveDA labels; land cover = the six real classes)"
for s in gsd native; do [ -f "$RES/$s.md" ] && { echo; echo "---- scale $s"; cat "$RES/$s.md"; }; done
grep -h "SUMMARY |" "$OUT"/gsd.log "$OUT"/native.log 2>/dev/null
echo
echo "To save the results:  git add -f results/crossdata && git commit -m 'Cross-dataset student results' && git push"
echo ALL_DONE
