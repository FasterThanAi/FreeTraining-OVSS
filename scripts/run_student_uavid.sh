#!/usr/bin/env bash
# The student on UAVid (prereg/predict_adaptive_fusion.md, part 2): calibrate on the 200 real
# train frames, evaluate on the 70 val frames. TRAINS 22 students (6 at n200, 4 per other arm),
# minutes each once the resized frames are in memory. Resumable: finished students are reloaded.
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   nohup bash scripts/run_student_uavid.sh > ~/logs/student_uavid.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student_uavid.log; do sleep 600; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student_uavid.log
set -u
cd "$(dirname "$0")/.."
OUT=~/outputs/student_uavid; mkdir -p "$OUT"
EXCL='_(flipped|shifted)'
# caches: the corrected vocabulary (low vegetation) if present, else the published one
read TRN VAL VOCAB < <(python - <<'PY'
import glob, numpy as np, os, re
def ok(d, n_min):
    f = [p for p in glob.glob(d + '/*.npz') if not re.search(r'_(flipped|shifted)', os.path.basename(p))]
    return len(f) >= n_min and 'logits' in np.load(f[0]).files
E = os.path.expanduser
for trn, val, voc in ((E('~/outputs/uavid_train_lowveg/cache'), E('~/outputs/uavid_val_lowveg/cache'), 'lowveg'),
                      (E('~/outputs/uavid_train_full/cache'), E('~/outputs/uavid_val_full/cache'), 'published')):
    if os.path.isdir(trn) and os.path.isdir(val) and ok(trn, 200) and ok(val, 70):
        cls = [str(c) for c in np.load(sorted(glob.glob(val + '/*.npz'))[0])['classes']]
        print(trn, val, voc + ':' + '|'.join(cls).replace(' ', '_')); break
else:
    print('- - -')
PY
)
[ "$TRN" != "-" ] || { echo "!! no UAVid train+val --cache-full pair with logits under ~/outputs"; echo ALL_DONE; exit 1; }
echo "UAVid train cache: $TRN"; echo "UAVid val cache:   $VAL"; echo "vocabulary: $VOCAB"
IMG=$(python scripts/find_img_dirs.py --cache "$TRN" "$VAL" --exclude-re "$EXCL" --root ~/SegEarth-OV-3/data ~/data) \
  || { echo "!! images not found: $IMG"; echo ALL_DONE; exit 1; }
echo "UAVid images: $IMG"
U=(--cache "$VAL" --cal-cache "$TRN" --img-dirs $IMG --tau 0.3 --exclude-re "$EXCL")

run() { local tag=$1; shift; echo; echo "######## $tag  $(date)"; echo "   progress: tail -f $OUT/$tag.log"
        python scripts/student_distill.py --name "$tag" --out "$OUT/$tag" --md "$OUT/$tag.md" \
          --json "$OUT/$tag.json" "${U[@]}" "$@" > "$OUT/$tag.log" 2>&1
        local rc=$?
        if [ $rc -ne 0 ] && grep -qi "out of memory" "$OUT/$tag.log"; then
          echo "   out of memory at batch 8 -> batch 4 x 2 accumulation (same effective batch)"
          python scripts/student_distill.py --name "$tag" --out "$OUT/$tag" --md "$OUT/$tag.md" \
            --json "$OUT/$tag.json" "${U[@]}" "$@" --batch 4 --accum 2 > "$OUT/$tag.log" 2>&1
          rc=$?
        fi
        grep -E "exclude-re|^==|chose|seed [0-9]: land|^SUMMARY|^DISCARD|^ADAPTIVE|^ANALYSIS" "$OUT/$tag.log" | tail -n 14
        [ $rc -eq 0 ] || { echo "!! $tag FAILED (exit $rc)"; tail -n 15 "$OUT/$tag.log"; }; }

run uavid_n200 --calib 200
for N in 25 50 100; do run uavid_n$N --calib $N --skip-pl; done
W=$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))") \
  && run uavid_n200_segformer --calib 200 --skip-pl --arch segformer-b2 --student-weights "$W" --analysis --adaptive \
  || echo "!! MiT-B2 weights unavailable; SegFormer arm skipped"

echo; echo "==== SUMMARY  (UAVid val, 70 frames; land cover Δ vs C; 2 seeds; vocabulary $VOCAB)"
python - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
for tag in ('uavid_n25', 'uavid_n50', 'uavid_n100', 'uavid_n200', 'uavid_n200_segformer'):
    f = os.path.join(out, tag + '.json')
    if not os.path.exists(f): print(f'{tag}: (missing)'); continue
    j = json.load(open(f)); s = j['summary']; n = len(j['seeds'])
    pl = f"  FP {s['FP']['d_real']:+.2f} SP {s['SP']['d_real']:+.2f}" if 'FP' in s else ''
    print(f"{tag}: A full {s['A']['full']:.2f} (gate: published 56.87 / low veg 60.40) | C {s['C']['real']:.2f}"
          f" | SS {s['SS']['d_real']:+.2f} ({s['SS']['pos']}/{n}) FS {s['FS']['d_real']:+.2f} ({s['FS']['pos']}/{n})"
          f" FS-SS {s['FS']['real'] - s['SS']['real']:+.2f}{pl} | full: FS {s['FS']['d_full']:+.2f} | α {[r['alpha_SUP'] for r in j['seeds']]}"
          f" | discard A {s['A']['discard']:.2f}% C {s['C']['discard']:.2f}% FS {s['FS']['discard']:.2f}%")
    if 'adaptive' in j:
        a = j['adaptive']
        print(f"   adaptive: FS {a['FS']:.2f} FS+ {a['FSplus']:.2f} CW {a['CW']:.2f} AG {a['AG']:.2f} SS {a['SS']:.2f}"
              f" | tile oracle {a['tile_oracle']:.2f}")
    print('   per class FS − C: ' + ', '.join(
        f"{c} {sum(r['FS']['pc'][i] - r['C']['pc'][i] for r in j['seeds']) / n:+.2f}" for i, c in enumerate(j['classes'])))
PY
echo ALL_DONE
