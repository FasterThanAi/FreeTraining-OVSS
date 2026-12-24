#!/usr/bin/env bash
# One-time setup for CPR-SAM3 (prereg/predict_audit_wave2.md). Creates a SEPARATE env `cprsam3` by
# cloning segov3 (cloning only reads segov3), adds the packages CPR imports that segov3 lacks without
# changing torch / torchvision / numpy / mmcv / mmengine / mmsegmentation, and checks out CPR-SAM3 and
# its pinned SegEarth-OV3 at the exact commits the pre-registration names.
#
#   conda deactivate                          # never from inside segov3
#   bash scripts/setup_cprsam3.sh
#   DINO_LVD=/path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth bash scripts/setup_cprsam3.sh   # if elsewhere
#
# ⚠️ A deviation from CPR's recorded stack (Python 3.12, torch 2.10, mmcv 2.1.0): we run its code on the
# stack this machine can build (Python 3.11, torch 2.4.1+cu121, mmcv 2.2.0), as for ConInfer. Its
# `official` map must reproduce our SegEarth-OV3 rung A (gate G0-C), which is what makes this checkable.
set -euo pipefail
CPR_COMMIT=9ab2f549cdeab6ae312c0e7c816cde6a90b81dd7
UP_COMMIT=87e5cc18c8bc9c0b4713b975587281ac1c97c79a
CPR=${CPR:-$HOME/CPR-SAM3}
DINO_LVD=${DINO_LVD:-$HOME/weights/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}
DINO_REPO=${DINO_REPO:-$HOME/ConInfer/dinov3}       # ConInfer's vendored copy: proven on torch 2.4.1 here
die() { echo "⛔ $*" >&2; exit 1; }

[ "${CONDA_DEFAULT_ENV:-}" = segov3 ] && die "segov3 is active; run 'conda deactivate' first"
set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; set -u
mkdir -p ~/logs
conda list -n segov3 > ~/logs/segov3_before_cprsam3.txt

if ! conda env list | awk '{print $1}' | grep -qx cprsam3; then
  echo "→ cloning segov3 into cprsam3 (segov3 is only read)"
  conda create -y -q -n cprsam3 --clone segov3
fi
set +u; conda activate cprsam3; set -u    # env activation scripts read unset variables (cuda-nvcc)
case "$(command -v pip)" in *envs/cprsam3/*) ;; *) die "pip is not the cprsam3 one: $(command -v pip)";; esac
pip freeze | grep -iE '^(torch|torchvision|numpy|mmcv|mmengine|mmsegmentation)==' > ~/logs/cprsam3_constraints.txt
echo "→ pinned in cprsam3: $(tr '\n' ' ' < ~/logs/cprsam3_constraints.txt)"
pip install -q -c ~/logs/cprsam3_constraints.txt scikit-image scipy pycocotools psutil hydra-core omegaconf \
    iopath timm ftfy regex einops tqdm huggingface_hub typing-extensions packaging
pip freeze | grep -iE '^(torch|torchvision|numpy|mmcv|mmengine|mmsegmentation)==' | diff - ~/logs/cprsam3_constraints.txt \
  || die "a pinned package moved in cprsam3"

checkout() {   # url dir commit
  if [ ! -d "$2/.git" ]; then git clone -q "$1" "$2"; fi
  git -C "$2" fetch -q --depth 1 origin "$3" 2>/dev/null || git -C "$2" fetch -q origin
  git -C "$2" checkout -q "$3"
  [ "$(git -C "$2" rev-parse HEAD)" = "$3" ] || die "$2 is not at $3"
}
checkout https://github.com/Libai247/CPR-SAM3.git "$CPR" "$CPR_COMMIT"
checkout https://github.com/earth-insights/SegEarth-OV-3.git "$CPR/third_party/SegEarth-OV-3" "$UP_COMMIT"
[ -f "$DINO_REPO/hubconf.py" ] || die "no DINOv3 source at $DINO_REPO (set DINO_REPO=...)"
if [ -f "$DINO_REPO/__init__.py" ]; then
  # ConInfer vendors DINOv3 as the PACKAGE itself (its hubconf.py does `from dinov3.hub ...`), while CPR's
  # torch.hub.load expects an upstream repo root that CONTAINS a dinov3/ package. Build that layout with a
  # symlink; nothing in ConInfer changes.
  HUB=$HOME/weights/dinov3_hub; mkdir -p "$HUB"
  ln -sfn "$(readlink -f "$DINO_REPO")" "$HUB/dinov3"
  cp -f "$DINO_REPO/hubconf.py" "$HUB/hubconf.py"
  DINO_REPO=$HUB
  echo "→ DINOv3 hub root: $HUB (dinov3 -> $(readlink "$HUB/dinov3"))"
fi
SAM3=$(readlink -f ~/SegEarth-OV-3/weights/sam3/sam3.pt) || die "no SAM 3 checkpoint at ~/SegEarth-OV-3/weights/sam3/sam3.pt"
[ -f "$DINO_LVD" ] || echo "⚠️  DINOv3 LVD-1689M ViT-L/16 checkpoint not found at $DINO_LVD.
    It is NOT the SAT-493M file ConInfer uses. Download dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
    with the link in the DINOv3 licence email, then re-run this script."
if [ -f "$DINO_LVD" ] && [ "$(stat -c %s "$DINO_LVD")" -lt 100000000 ]; then
  die "$DINO_LVD is only $(du -h "$DINO_LVD" | cut -f1): a failed download (an error page saved as .pth). Look at it with
    head -c 400 $DINO_LVD ; echo
  then download again with a fresh link from the DINOv3 email, the whole link in double quotes."
fi
if [ -f "$DINO_LVD" ]; then     # torch.hub convention: the 8 hex digits in the name start the sha256
  h=$(sha256sum "$DINO_LVD" | cut -c1-8)
  [ "$h" = 8aa4cbdd ] && echo "✅ DINOv3 LVD-1689M checkpoint verified (sha256 $h…)" \
    || echo "⚠️  $DINO_LVD has sha256 $h…, not 8aa4cbdd…. If the file is not ~1.2 GB it is an incomplete
    download: download it again. (The suffix is assumed to be a sha256 prefix, torch.hub's convention.)"
fi

cat > "$CPR/paths.json" <<JSON
{
  "segearthov3_repo": "third_party/SegEarth-OV-3",
  "dinov3_repo": "$DINO_REPO",
  "sam3_checkpoint": "$SAM3",
  "dinov3_checkpoint": "$DINO_LVD",
  "sam3_bpe": "third_party/SegEarth-OV-3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
}
JSON
(cd "$CPR" && python tools/doctor.py --paths paths.json) || echo "⚠️  doctor reported problems (above)"
if [ -f "$DINO_LVD" ]; then   # doctor does not load DINOv3; load it exactly as CPR does (CPU, ~1 min)
  (cd "$CPR" && DINOV3_REPO="$DINO_REPO" python -c "
from cpr_sam3.research.satellite_affinity_sam3.dino import DINOv3DenseExtractor
DINOv3DenseExtractor('$DINO_LVD', 'lvd', device='cpu'); print('✅ DINOv3 ViT-L loads in CPR (strict key check passed)')") \
    || die "CPR cannot load DINOv3 (above)"
fi
set +u; conda deactivate; set -u
conda list -n segov3 | diff -q - ~/logs/segov3_before_cprsam3.txt >/dev/null && echo "✅ segov3 unchanged" \
  || die "segov3's package list changed — stop and check"
echo SETUP_DONE
