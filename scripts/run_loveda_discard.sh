#!/usr/bin/env bash
# LoveDA: how many real-class pixels are still sent to `background` after each rung
# (published τ, both levers, + student). Reloads the saved student checkpoints; nothing is
# retrained. Same step as part 3 of run_student_dlrsd.sh, on its own so it can run while the
# DLRSD run trains (inference only, ~3 GB of GPU memory). Paste everything after "==== SUMMARY".
#
#   cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate segov3
#   nohup bash scripts/run_loveda_discard.sh > ~/logs/loveda_discard.log 2>&1 &
#   until grep -q ALL_DONE ~/logs/loveda_discard.log; do sleep 300; done
#   sed -n '/==== SUMMARY/,$p' ~/logs/loveda_discard.log
set -u
cd "$(dirname "$0")/.."
SEG=~/SegEarth-OV-3
L_CACHE=~/outputs/loveda_full_all/cache
L_IMG=$(cd "$SEG" && python - <<'PY'
import os
from mmengine.config import Config
d = Config.fromfile('configs/cfg_loveda.py').test_dataloader.dataset
print(os.path.abspath(os.path.join(d.data_root, d.data_prefix['img_path'])))
PY
)
L=(--cache "$L_CACHE" --img-dirs "$L_IMG" --tau 0.5 --group-block 100)
redo() { local tag=$1 dir=$2; shift 2; echo; echo "######## $dir/$tag (re-evaluation)  $(date)"
         [ -d "$dir/$tag/models" ] || { echo "!! $dir/$tag has no checkpoints; skipped"; return; }
         python scripts/student_distill.py --name "$tag" --out "$dir/$tag" "${L[@]}" "$@" \
           --md "$dir/$tag.discard.md" --json "$dir/$tag.discard.json" > "$dir/$tag.discard.log" 2>&1 \
           || { echo "!! re-evaluation FAILED"; tail -n 15 "$dir/$tag.discard.log"; return; }
         grep -E "SUMMARY|DISCARD" "$dir/$tag.discard.log"; }
redo loveda_grp ~/outputs/student_segformer --skip-pl --arch segformer-b2
redo loveda_grp ~/outputs/student

echo; echo "==== SUMMARY  LoveDA, real-class pixels sent to the catch-all (WEEK1 §7: 29.68% at τ = 0.5, all 1669 tiles)"
python - <<'PY'
import json, os
for tag, d, rec in (('SegFormer-B2', '~/outputs/student_segformer', (50.08, 11.59)),
                    ('ResNet-18', '~/outputs/student', (50.08, 10.89))):
    f = os.path.expanduser(f'{d}/loveda_grp.discard.json')
    if not os.path.exists(f): print(f'{tag}: (missing)'); continue
    j = json.load(open(f)); s = j['summary']
    ok = abs(s['C']['real'] - rec[0]) < 0.02 and abs(s['FS']['d_real'] - rec[1]) < 0.02
    print(f"{tag} ({j['eval']} held-out tiles, {len(j['seeds'])} seeds) | land cover C {s['C']['real']:.2f}, "
          f"FS Δ {s['FS']['d_real']:+.2f} | recorded {rec[0]:.2f}, {rec[1]:+.2f}: {'✅ reproduces' if ok else '⛔ DIFFERS'}")
    print('   discard: ' + ' → '.join(f"{k} {s[k]['discard']:.2f}%" for k in ('A', 'C', 'FP', 'FS') if k in s))
    for sd in j['seeds']:
        print(f"   seed {sd['seed']}: " + ', '.join(f"{k} {sd[k]['discard']:.2f}%" for k in ('A', 'C', 'FP', 'FS') if k in sd))
PY
echo ALL_DONE
