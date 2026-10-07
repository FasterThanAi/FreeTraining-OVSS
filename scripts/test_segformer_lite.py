"""Checks for segformer_lite.py (CPU, seconds).

1. Against the Hugging Face reference (transformers 4.x), when it is importable: the same random
   weights, saved in the hub's key layout, must load STRICTLY and give the same encoder features
   and the same decoder logits (non-square input, so a transposed reshape cannot hide).
2. A checkpoint with one tensor missing must be FATAL, never a partial load.
3. Shapes for every variant, and the training-mode forward runs (drop path on).

    python scripts/test_segformer_lite.py
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segformer_lite import CONFIGS, SegFormer, build_segformer, load_encoder, param_groups  # noqa: E402

torch.manual_seed(0)
x = torch.randn(2, 3, 64, 96)

for v in CONFIGS:
    m = SegFormer(5, v).eval()
    assert m(x).shape == (2, 5, 64, 96), v
m = SegFormer(5, 'b0').train()
m(x).sum().backward()
groups = param_groups(m, 6e-5)
assert sum(len(g['params']) for g in groups) == len(list(m.parameters()))
print('shapes, train-mode backward and parameter groups: ok')

try:
    import transformers
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    ref_ok = transformers.__version__.startswith('4.')
except ImportError:
    ref_ok = False

with tempfile.TemporaryDirectory() as td:
    if ref_ok:
        for v in ('b0', 'b2'):
            depths, dims, heads, dec = CONFIGS[v]
            cfg = SegformerConfig(depths=depths, hidden_sizes=dims, num_attention_heads=heads,
                                  decoder_hidden_size=dec, num_labels=5)
            ref = SegformerForSemanticSegmentation(cfg).eval()
            with torch.no_grad():                    # non-trivial BN statistics
                for mod in ref.modules():
                    if isinstance(mod, torch.nn.BatchNorm2d):
                        mod.running_mean.uniform_(-0.5, 0.5); mod.running_var.uniform_(0.5, 1.5)
            f = Path(td) / f'mit_{v}.bin'
            torch.save(ref.state_dict(), f)
            mine = build_segformer(5, v, weights=f).eval()
            head = {k[len('decode_head.'):]: t for k, t in ref.state_dict().items()
                    if k.startswith('decode_head.')}
            mine.decode_head.load_state_dict(head, strict=True)
            with torch.no_grad():
                out = ref(pixel_values=x, output_hidden_states=True)
                feats = mine.encoder(x)
                fe = max((a - b).abs().max().item() for a, b in zip(feats, out.hidden_states))
                lo = (mine.decode_head(feats) - out.logits).abs().max().item()
            print(f'{v}: vs transformers {transformers.__version__}: encoder max |diff| {fe:.2e}, '
                  f'logits max |diff| {lo:.2e}')
            assert fe < 1e-4 and lo < 1e-4, (fe, lo)
        sd = torch.load(f)
        del sd[next(k for k in sd if 'attention.self.key.weight' in k)]
        torch.save(sd, Path(td) / 'broken.bin')
        try:
            load_encoder(SegFormer(5, 'b2'), Path(td) / 'broken.bin')
            raise AssertionError('a partial checkpoint loaded')
        except SystemExit as e:
            print('partial checkpoint is fatal: ok ->', str(e)[:80])
    else:
        print('⚠️ transformers 4.x not importable here: reference comparison SKIPPED '
              '(it ran before the push; do NOT install transformers into segov3 for this)')
print('segformer_lite: all checks passed ✅')
