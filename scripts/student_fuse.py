"""The fused decision rule of Idea 3, for the SEGMENTOR (end-to-end eval.py runs).

    pred = argmax_c [ log s_c + log w_c + alpha * log p_student(c) ],  keep if s_pred >= tau_pred

This file is the deployment twin of the cache arithmetic in student_distill.py (predict_logp,
the SUPa/SUPb averaging) and proto_head.hist_split (the argmax). It depends on torch and
segformer_lite only, so the segmentor can load it by file path without putting the whole
scripts directory on sys.path. scripts/test_student_fuse.py checks it against
student_distill.predict_logp and hist_split on the same inputs.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
HERE = Path(__file__).resolve().parent


def _segformer_lite():
    spec = importlib.util.spec_from_file_location('segformer_lite', HERE / 'segformer_lite.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_students(arch, ckpts, nc, device):
    """The cross-fitted SUP students (SUPa, SUPb) of one seed. SegFormer only."""
    if not arch.startswith('segformer-'):
        raise ValueError(f'end-to-end deployment supports segformer-* students, got {arch}')
    sl = _segformer_lite()
    models = []
    for c in ckpts:
        m = sl.build_segformer(nc, arch.split('-')[1], weights=None)
        sd = torch.load(c, map_location='cpu')
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValueError(f'{c}: checkpoint does not match {arch} with {nc} classes '
                             f'(missing {missing[:3]}, unexpected {unexpected[:3]})')
        models.append(m.to(device).eval())
    return models


def load_img(path):
    from PIL import Image
    return (np.asarray(Image.open(path).convert('RGB'), np.float32) / 255.0 - MEAN) / STD


def student_logp(model, img_path):
    """== student_distill.predict_logp: flip-averaged logits, temperature 2, log-softmax."""
    dev = next(model.parameters()).device
    x = torch.from_numpy(load_img(img_path).transpose(2, 0, 1)[None].copy()).to(dev)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                         enabled=dev.type == 'cuda'):
        o = model(x).float()
        o = o + model(torch.flip(x, [3])).float().flip([3])
    return torch.log_softmax(o[0] / 2, 0)                    # (nc, H, W), on the model's device


def ensemble_logp(models, img_path):
    """== student_distill's evaluation: average the two halves' PROBABILITIES, then log."""
    p = torch.stack([student_logp(m, img_path).exp() for m in models]).mean(0)
    return torch.log(p.clamp_min(1e-12))


def fused_argmax(seg_logits, ls, class_scale, alpha):
    """== proto_head.hist_split's argmax on cached scores. seg_logits (nc, H, W) RAW scores;
    they are rounded to float16 first because the cache stored them that way, so ties and
    near-ties break exactly as in the prediction. The threshold is NOT applied here: the caller
    reads the RAW winning score (as for class_scale alone)."""
    s = seg_logits.float().half().float()
    L = torch.log(s.clamp_min(1e-12)) + alpha * ls.float().to(s.device)
    if class_scale is not None:
        L = L + torch.log(class_scale.float().to(s.device)).view(-1, 1, 1)
    return torch.argmax(L, dim=0)
