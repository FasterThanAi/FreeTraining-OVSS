"""The pure-torch AdaptiveConv in coninfer_cache.py must equal SimFeatUp's own reference
`adaptive_conv_py_simple` (copied verbatim from likyoo/SegEarth-OV simfeatup_dev/upsamplers.py).

    python scripts/test_adaptive_conv.py
"""
import importlib.util
import sys
import types
from pathlib import Path

import torch

for n in ['mmengine', 'mmengine.config', 'mmengine.runner', 'segearth_segmentor', 'custom_datasets']:
    sys.modules.setdefault(n, types.ModuleType(n))
sys.modules['mmengine.config'].Config = object
sys.modules['mmengine.runner'].Runner = object
spec = importlib.util.spec_from_file_location('cc', Path(__file__).with_name('coninfer_cache.py'))
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def adaptive_conv_py_simple(input, filters):          # verbatim upstream reference
    b, c, h1, w1 = input.shape
    b, h2, w2, f1, f2 = filters.shape
    assert f1 == f2
    kernel_size = f1
    t_filters = filters.reshape(b, h2, w2, f1 * f2)
    patches = torch.nn.Unfold(kernel_size)(input).view((b, c, f1 * f2, h2, w2))
    return torch.einsum('bhwf,bcfhw->bchw', t_filters, patches)


torch.manual_seed(0)
worst = 0.0
for (b, c, h2, k) in [(1, 8, 9, 3), (2, 16, 14, 7), (1, 32, 28, 11)]:
    x = torch.randn(b, c, h2 + k - 1, h2 + k - 1, dtype=torch.float64)
    f = torch.randn(b, h2, h2, k, k, dtype=torch.float64).softmax(-1)
    ref = adaptive_conv_py_simple(x, f)
    got = cc.AdaptiveConvTorch.apply(x, f)
    err = float((ref - got).abs().max())
    worst = max(worst, err)
    assert got.dtype == x.dtype and got.shape == ref.shape, (got.shape, ref.shape)
# float32 accumulation inside, so compare at float32 precision
assert worst < 1e-4, worst
print(f'adaptive conv: torch fallback == upstream reference, max |diff| {worst:.2e}  ✅')
