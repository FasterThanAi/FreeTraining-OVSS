#!/usr/bin/env bash
# One-time setup of RSKT-Seg in its OWN conda env `rsktseg` (prereg/predict_rskt_price.md). Never touches segov3.
#   bash scripts/setup_rsktseg.sh 2>&1 | tee ~/logs/setup_rsktseg.log
# Idempotent: finished steps are skipped. The last line must be RSKT-SETUP OK.
#
# Versions follow the RSKT-Seg README (python 3.8, torch 2.3.0 / torchvision 0.18.0 / torchaudio 2.3.0, CUDA 11.8,
# requirements.txt). Two deviations, both install-only:
#  - torch comes from PyTorch's cu118 pip index, because conda's solver installed a CPU-only build (7 Nov);
#  - detectron2's C++ ops are built with the GPU hidden, because the system nvcc (13.x) cannot target CUDA 11.8.
#    The model runs on the GPU through PyTorch; `rskt_cache.py envcheck` fails loudly otherwise.
# Downloads (code paths read 7 Nov from RSKT_Seg/third_party/clip.py, RSKT_Seg_Predictor.py and the configs; the code
# loads from ./pretrained/, although the README says ./pretrain):
#   pretrained/ViT-B-32.pt, ViT-B-16.pt, ViT-L-14-336px.pt   OpenAI CLIP (URLs from clip.py's _MODELS)
#   pretrained/RemoteCLIP-ViT-B-32.pt                         huggingface chendelong/RemoteCLIP
#   pretrained/RSIB.pth                                       the README's DINO Google Drive file, saved under the name
#                                                             the configs load (DINO_WEIGHTS: "pretrained/RSIB.pth")
#   datasets/LoveDA (gate G-env only)                         huggingface dataset kkk2026/OVRSISBenchtest, LoveDA part
# NOT downloadable by script: RSKT-Seg's own checkpoint (shared OneDrive/Baidu folder, see the end of this script).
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

echo "######## 3 torch 2.3.0 + CUDA 11.8 (PyTorch's pip index)"
cuda_ok() { python -c "import torch,sys; sys.exit(0 if torch.__version__.startswith('2.3.0') and torch.version.cuda=='11.8' and torch.cuda.is_available() else 1)" 2>/dev/null; }
if ! cuda_ok; then
  pip install --force-reinstall torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 \
      --index-url https://download.pytorch.org/whl/cu118 || die "torch install failed"
  python -c "import detectron2" 2>/dev/null && pip uninstall -y detectron2     # rebuilt below against this torch
fi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available())"
cuda_ok || die "torch still has no CUDA (paste the line above and the output of nvidia-smi)"

echo "######## 4 requirements.txt (without its detectron2 line)"
grep -v -i "detectron2" "$RROOT/requirements.txt" | grep -v '^\s*#' | grep -v '^\s*$' > /tmp/rskt_req.txt
pip install -r /tmp/rskt_req.txt || die "pip install of RSKT-Seg's requirements failed (paste the error)"
pip install gdown huggingface_hub || die "gdown / huggingface_hub install failed"
cuda_ok || die "a requirement replaced torch with a non-CUDA build"

echo "######## 5 detectron2 (C++ ops built with the GPU hidden)"
python -c "import detectron2" 2>/dev/null \
  || CUDA_VISIBLE_DEVICES= FORCE_CUDA=0 pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git' \
  || die "detectron2 build failed (paste the error)"

echo "######## 6 pretrained/ files"
mkdir -p "$RROOT/pretrained" && cd "$RROOT/pretrained" || die "no $RROOT/pretrained"
get() { [ -s "$1" ] && { echo "  have $1"; return 0; }; echo "  downloading $1"; wget -q --show-progress -O "$1.part" "$2" && mv "$1.part" "$1" || { rm -f "$1.part"; die "download of $1 failed"; }; }
get ViT-B-32.pt https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt
get ViT-B-16.pt https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt
get ViT-L-14-336px.pt https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt
get RemoteCLIP-ViT-B-32.pt https://huggingface.co/chendelong/RemoteCLIP/resolve/main/RemoteCLIP-ViT-B-32.pt
if [ ! -s RSIB.pth ]; then
  echo "  downloading RSIB.pth (the README's DINO file, Google Drive)"
  gdown 1kH0wDM_Hl4sEQJG8JjILCo0RTx65X7zV -O RSIB.pth.part && mv RSIB.pth.part RSIB.pth \
    || { rm -f RSIB.pth.part; die "gdown failed: open https://drive.google.com/file/d/1kH0wDM_Hl4sEQJG8JjILCo0RTx65X7zV/view in a browser and save it as $RROOT/pretrained/RSIB.pth"; }
fi
ls -la "$RROOT/pretrained"

echo "######## 7 OVRSISBench LoveDA test set (gate G-env)"
cd "$RROOT" || die "no $RROOT"
if [ -d datasets/LoveDA/images_png ] && [ -d datasets/LoveDA/masks_png ]; then
  echo "  have datasets/LoveDA ($(ls datasets/LoveDA/images_png | wc -l) images)"
else
  python - "$RROOT" <<'PY' || die "OVRSISBench LoveDA download failed (paste the output)"
import os, sys
from pathlib import Path
from huggingface_hub import list_repo_files, snapshot_download
root = Path(sys.argv[1])
files = list_repo_files('kkk2026/OVRSISBenchtest', repo_type='dataset')
lov = [f for f in files if 'loveda' in f.lower()]
print('  %d files in the dataset repo, %d mention LoveDA; first: %s' % (len(files), len(lov), lov[:5]))
if not lov:
    sys.exit('no LoveDA files in kkk2026/OVRSISBenchtest; paste this output')
dst = root / 'ovrsis_hf'
snapshot_download('kkk2026/OVRSISBenchtest', repo_type='dataset', local_dir=str(dst),
                  allow_patterns=[f for f in lov])
hits = [p.parent for p in dst.rglob('images_png') if (p.parent / 'masks_png').is_dir()]
if not hits:
    arch = [str(p) for p in dst.rglob('*') if p.suffix.lower() in ('.zip', '.tar', '.gz', '.7z')]
    sys.exit('downloaded, but no folder with images_png + masks_png; archives: %s (paste this output)' % arch[:5])
(root / 'datasets').mkdir(exist_ok=True)
link = root / 'datasets' / 'LoveDA'
if link.exists() or link.is_symlink():
    sys.exit('%s exists but lacks images_png/masks_png; move it aside' % link)
os.symlink(hits[0], link)
print('  linked %s -> %s (%d images)' % (link, hits[0], len(list((hits[0] / 'images_png').iterdir()))))
PY
fi

echo "######## 8 check"
python - <<'PY' || die "check failed"
import torch, detectron2, numpy
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.get_device_name(0))
print('detectron2', detectron2.__version__, 'numpy', numpy.__version__)
PY
echo
echo "One file needs your browser: RSKT-Seg's own checkpoint (DLRSD, ViT-L)."
echo "  OneDrive: https://1drv.ms/f/c/69a773fee5342110/EnsFZEJptAlHgHmyPUkdoksBN-SUP9JPdu-VC_ePsCLEtg?e=cEX1oC"
echo "  Baidu:    https://pan.baidu.com/s/1xX6TBLAn3Xypsq-IZI3azw?pwd=USTC  (password USTC)"
echo "  Save it as $RROOT/weights/vitl_336_DLRSD.pth (mkdir -p $RROOT/weights)."
echo RSKT-SETUP OK
