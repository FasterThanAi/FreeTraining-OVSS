#!/usr/bin/env bash
# The student and the break-even budget on DLRSD (prereg/predict_student_dlrsd.md), plus the
# discard rate after each rung on LoveDA, re-evaluated from the saved student checkpoints.
# GPU, ~3-4 h. Resumable. Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   python scripts/test_student_sink.py
#   nohup bash scripts/run_student_dlrsd.sh > ~/logs/student_dlrsd.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/student_dlrsd.log; do sleep 600; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/student_dlrsd.log
set -u
cd "$(dirname "$0")/.."
OUT=~/outputs/student_dlrsd; mkdir -p "$OUT"
SEG=~/SegEarth-OV-3
imgdir() { (cd "$SEG" && python - "$1" <<'PY'
import os, sys
from mmengine.config import Config
d = Config.fromfile('configs/' + sys.argv[1]).test_dataloader.dataset
print(os.path.abspath(os.path.join(d.data_root, d.data_prefix['img_path'])))
PY
); }
# the published-vocabulary DLRSD --cache-full: 2100 tiles, logits, a _meta.json sidecar
D_CACHE=$(python - <<'PY'
import glob, json, numpy as np, os, re
for d in sorted(glob.glob(os.path.expanduser('~/outputs/*dlrsd*/cache')), key=lambda d: 'dlrsd_full' not in d):
    if re.search(r'v2|vocab|word|head|ctx|feat|proto|student', d): continue
    f = sorted(glob.glob(d + '/*.npz'))
    if len(f) != 2100 or 'logits' not in np.load(f[0]).files: continue
    m = os.path.join(d, '_meta.json')
    if not os.path.exists(m) or json.load(open(m)).get('bg_idx') != 17: continue
    print(d); break
PY
)
[ -n "$D_CACHE" ] || { echo "!! no DLRSD --cache-full with 2100 tiles and bg_idx 17 under ~/outputs"; echo ALL_DONE; exit 1; }
D_IMG=$(imgdir cfg_dlrsd.py)
echo "DLRSD cache: $D_CACHE"; echo "DLRSD images: $D_IMG"

run() { local tag=$1 out=$2; shift 2; echo; echo "######## $tag  $(date)"
        python scripts/student_distill.py --name "$tag" --out "$out/$tag" \
          --md "$out/$tag.md" --json "$out/$tag.json" "$@" > "$out/$tag.log" 2>&1
        local rc=$?
        if [ $rc -ne 0 ] && grep -qi "out of memory" "$out/$tag.log"; then
          echo "   out of memory at batch 8 -> batch 4 x 2 accumulation (same effective batch)"
          python scripts/student_distill.py --name "$tag" --out "$out/$tag" \
            --md "$out/$tag.md" --json "$out/$tag.json" "$@" --batch 4 --accum 2 > "$out/$tag.log" 2>&1
          rc=$?
        fi
        grep -E "^==|stratified split|group-disjoint|chose|seed [0-9]: land|SUMMARY|DISCARD" "$out/$tag.log" | tail -n 12
        [ $rc -eq 0 ] || { echo "!! $tag FAILED (exit $rc) — last lines:"; tail -n 15 "$out/$tag.log"; }; }

D=(--cache "$D_CACHE" --img-dirs "$D_IMG" --tau 0.1 --stratify-re '^([a-z]+)')
# ---- 1. DLRSD, ResNet-18: N = 200 with the PL student, the curve SUP-only
run dlrsd_n200 "$OUT" "${D[@]}" --calib 200
for N in 25 50 100 400; do run dlrsd_n$N "$OUT" "${D[@]}" --calib $N --skip-pl; done

# ---- 2. DLRSD, SegFormer-B2 at N = 200
W=$(python -c "import sys; sys.path.insert(0,'scripts'); from segformer_lite import fetch_mit_weights; print(fetch_mit_weights('b2'))") \
  && run dlrsd_n200_segformer "$OUT" "${D[@]}" --calib 200 --skip-pl --arch segformer-b2 --student-weights "$W" \
  || echo "!! could not fetch the MiT-B2 weights; SegFormer arm skipped"

# ---- 3. LoveDA: how much is still discarded after each rung. Reloads the saved checkpoints
#         (nothing is retrained); writes new .discard.md/.json beside the recorded ones.
L_CACHE=~/outputs/loveda_full_all/cache; L_IMG=$(imgdir cfg_loveda.py)
L=(--cache "$L_CACHE" --img-dirs "$L_IMG" --tau 0.5 --group-block 100)
redo() { local tag=$1 dir=$2; shift 2; echo; echo "######## $tag (re-evaluation)  $(date)"
         [ -d "$dir/$tag/models" ] || { echo "!! $dir/$tag has no checkpoints; skipped"; return; }
         python scripts/student_distill.py --name "$tag" --out "$dir/$tag" "${L[@]}" "$@" \
           --md "$dir/$tag.discard.md" --json "$dir/$tag.discard.json" > "$dir/$tag.discard.log" 2>&1 \
           || { echo "!! $tag re-evaluation FAILED"; tail -n 15 "$dir/$tag.discard.log"; return; }
         grep -E "SUMMARY|DISCARD" "$dir/$tag.discard.log"; }
redo loveda_grp ~/outputs/student
redo loveda_grp ~/outputs/student_segformer --skip-pl --arch segformer-b2

echo; echo "==== SUMMARY"
python - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
def load(p):
    return json.load(open(p)) if os.path.exists(p) else None
print('DLRSD (17 classes, no catch-all: land cover = full mIoU). Δ vs C at the same N, mean of 2 seeds')
for N in (25, 50, 100, 200, 400):
    j = load(os.path.join(out, f'dlrsd_n{N}.json'))
    if not j: print(f'  N={N:3d}  (missing)'); continue
    s = j['summary']; n = len(j['seeds'])
    extra = f"  FP {s['FP']['d_real']:+.2f} ({s['FP']['pos']}/{n})  SP {s['SP']['d_real']:+.2f}" if 'FP' in s else ''
    print(f"  N={N:3d}  calib {j['calib']} eval {j['eval']} | A {s['A']['real']:.2f}  C {s['C']['real']:.2f}"
          f"  | SS {s['SS']['d_real']:+.2f} ({s['SS']['pos']}/{n})  FS {s['FS']['d_real']:+.2f} ({s['FS']['pos']}/{n})"
          f"  FS-SS {s['FS']['real'] - s['SS']['real']:+.2f}{extra}  | α {[r['alpha_SUP'] for r in j['seeds']]}"
          f"  | discard A {s['A']['discard']:.2f}% C {s['C']['discard']:.2f}% FS {s['FS']['discard']:.2f}%")
j = load(os.path.join(out, 'dlrsd_n200_segformer.json'))
if j:
    s = j['summary']
    print(f"  SegFormer-B2 N=200 | C {s['C']['real']:.2f} | SS {s['SS']['d_real']:+.2f}  FS {s['FS']['d_real']:+.2f}"
          f"  FS-SS {s['FS']['real'] - s['SS']['real']:+.2f}  | α {[r['alpha_SUP'] for r in j['seeds']]}")
    print('  per class FS − C: ' + ', '.join(f"{c} {sum(r['FS']['pc'][i] - r['C']['pc'][i] for r in j['seeds']) / len(j['seeds']):+.2f}"
                                       for i, c in enumerate(j['classes'])))
j = load(os.path.join(out, 'dlrsd_n200.json'))
if j:
    print('  ResNet N=200 per class FS − C: ' + ', '.join(
        f"{c} {sum(r['FS']['pc'][i] - r['C']['pc'][i] for r in j['seeds']) / len(j['seeds']):+.2f}"
        for i, c in enumerate(j['classes'])))
print('\nLoveDA: real-class pixels sent to the catch-all (WEEK1 §7: 29.68% at τ = 0.5, all 1669 tiles)')
for tag, d in (('ResNet-18', '~/outputs/student'), ('SegFormer-B2', '~/outputs/student_segformer')):
    j = load(os.path.expanduser(f'{d}/loveda_grp.discard.json'))
    if not j: print(f'  {tag}: (missing)'); continue
    s = j['summary']
    print(f"  {tag} ({j['eval']} held-out tiles) | land cover C {s['C']['real']:.2f} FS {s['FS']['real']:.2f}"
          f" (recorded C 50.08) | discard " + ' → '.join(f"{k} {s[k]['discard']:.2f}%" for k in ('A', 'C', 'FP', 'FS') if k in s))
PY
echo ALL_DONE
