#!/usr/bin/env bash
# One-time setup of RSKT-Seg in its OWN conda env `rsktseg` (prereg/predict_rskt_price.md). Never touches segov3.
#   bash scripts/setup_rsktseg.sh 2>&1 | tee ~/logs/setup_rsktseg.log
# Idempotent: finished steps are skipped. The last line must be RSKT-SETUP OK.
#
# Follows the RSKT-Seg README: python 3.8, torch 2.3.0 / torchvision 0.18.0 / torchaudio 2.3.0 with pytorch-cuda 11.8,
# then requirements.txt. One deviation, stated in the pre-registration: detectron2 is built with the GPU hidden
# (CPU-only C++ ops), because the system nvcc (13.x) cannot compile against torch's CUDA 11.8. The model itself runs on
# the GPU through PyTorch; `rskt_cache.py envcheck` fails loudly if any detectron2 CUDA op were needed.
set -u -o pipefail
RROOT=${RSKT_ROOT:-$HOME/RSKT-Seg}
ENV=rsktseg
die() { echo "!! $*" >&2; exit 1; }
act() { set +u; conda activate "$1"; local r=$?; set -u; return $r; }
set +u; source "$(conda info --base)/etc/profile.d/conda.sh" || die "conda not found"; set -u

echo "######## 1 clone"
[ -d "$RROOT/.git" ] || git clone https://github.com/LiBingyu01/RSKT-Seg "$RROOT" || die "clone failed"
echo "RSKT-Seg commit: $(git -C "$RROOT" rev-parse HEAD)"

echo "######## 2 env $ENV (python 3.8)"
conda env list | awk '{print $1}' | grep -qx "$ENV" || conda create -y -n "$ENV" python=3.8 || die "conda create failed"
act "$ENV" || die "cannot activate $ENV"
[ "${CONDA_DEFAULT_ENV:-}" = "$ENV" ] || die "not in $ENV"

echo "######## 3 torch (README versions)"
python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.3.0') else 1)" 2>/dev/null \
  || conda install -y pytorch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 pytorch-cuda=11.8 -c pytorch -c nvidia \
  || die "torch install failed"

echo "######## 4 requirements.txt (without its detectron2 line)"
grep -v -i "detectron2" "$RROOT/requirements.txt" | grep -v '^\s*#' | grep -v '^\s*$' > /tmp/rskt_req.txt
cat /tmp/rskt_req.txt
pip install -r /tmp/rskt_req.txt || die "pip install of RSKT-Seg's requirements failed (paste the error)"

echo "######## 5 detectron2 (C++ ops built with the GPU hidden)"
python -c "import detectron2" 2>/dev/null \
  || CUDA_VISIBLE_DEVICES= FORCE_CUDA=0 pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git' \
  || die "detectron2 build failed (paste the error)"

echo "######## 6 check"
python - <<'PY' || die "check failed"
import torch, detectron2, PIL, numpy
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')
print('detectron2', detectron2.__version__, 'numpy', numpy.__version__)
assert torch.cuda.is_available(), 'no GPU visible in rsktseg'
PY
echo
echo "Still needed by hand (README links), then run the pre-registration's §8 commands:"
echo "  1. RSKT-Seg weights (DLRSD, ViT-L) from the README's OneDrive link  -> \$RSKT_WEIGHTS"
echo "  2. pretrained/ files the configs and RSKT_Seg/third_party/clip.py name:"
grep -n "pretrained/" "$RROOT/configs/vitl_336_DLRSD.yaml" "$RROOT/RSKT_Seg/third_party/clip.py" 2>/dev/null | sed 's/^/     /'
echo "  3. OVRSISBench test LoveDA (README) -> $RROOT/datasets/LoveDA/images_png and masks_png (gate G-env)"
echo RSKT-SETUP OK
