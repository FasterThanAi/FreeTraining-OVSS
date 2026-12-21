"""SimFeatUp's adaptive convolution in plain torch: the same sum as scripts/coninfer_cache.py's fallback (every recorded
SegEarth-OV run), importable without that script's import-time requirements (it must run inside a CLIP checkout)."""
import torch


def adaptive_conv_offsets(x, filters):
    b, c, h1, w1 = x.shape
    b2, h2, w2, k, k2 = filters.shape
    assert b == b2 and k == k2 and h2 == h1 - k + 1 and w2 == w1 - k + 1
    out = torch.zeros((b, c, h2, w2), dtype=torch.float32, device=x.device)
    f = filters.float()
    for i in range(k):
        for j in range(k):
            out += x[:, :, i:i + h2, j:j + w2].float() * f[:, :, :, i, j].unsqueeze(1)
    return out.to(x.dtype)


class AdaptiveConvTorch:
    @staticmethod
    def apply(x, filters):
        return adaptive_conv_offsets(x, filters)


def install():
    from simfeatup_dev import upsamplers as ups
    if getattr(ups, 'AdaptiveConv', None) is None:
        ups.AdaptiveConv = AdaptiveConvTorch
