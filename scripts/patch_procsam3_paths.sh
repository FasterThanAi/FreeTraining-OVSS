#!/usr/bin/env bash
# Repoint ProC-SAM3's hard-coded author paths (/data/public/sam3/...) to local files.
# PATHS ONLY: the SAM 3 checkpoint and the BPE vocabulary. Qwen/RemoteCLIP paths are left
# alone (not used at evaluation once the shipped prompt pool is frozen). Every edited file
# keeps a .orig backup and the diff is printed. Idempotent. Same spirit as
# patch_coninfer_paths.sh.
#
#   bash ~/FreeTraining-OVSS/scripts/patch_procsam3_paths.sh [REPO] [CKPT]
set -euo pipefail
REPO=${1:-$HOME/ProC-SAM3}
CKPT=${2:-$HOME/SegEarth-OV-3/weights/sam3/sam3.pt}
BPE=$REPO/sam3/assets/bpe_simple_vocab_16e6.txt.gz

[ -f "$REPO/eval.py" ] || { echo "not a ProC-SAM3 checkout: $REPO"; exit 1; }
[ -e "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }
[ -f "$BPE" ] || { echo "BPE vocabulary not found: $BPE"; exit 1; }

FILES=(sam3_segmentor.py sam3_segmentor_cached.py configs/config.py config_qwen3_sam3.py)
for f in "${FILES[@]}"; do
  p=$REPO/$f
  [ -f "$p" ] || { echo "skip (absent): $f"; continue; }
  [ -f "$p.orig" ] || cp -p "$p" "$p.orig"
  sed -e "s#/data/public/sam3/assets/bpe_simple_vocab_16e6.txt.gz#$BPE#g" \
      -e "s#/data/public/sam3/sam3.pt#$CKPT#g" "$p.orig" > "$p"
  echo "=== $f"
  diff "$p.orig" "$p" || true
done

left=$(grep -n "/data/public/sam3" "${FILES[@]/#/$REPO/}" 2>/dev/null || true)
if [ -n "$left" ]; then echo "⛔ sam3 paths still present:"; echo "$left"; exit 1; fi
echo "✅ no /data/public/sam3 path left in the patched files"
sha256sum "$BPE" "$(readlink -f "$CKPT")"
