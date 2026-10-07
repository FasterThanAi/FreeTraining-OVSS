"""SegFormer (Xie et al., NeurIPS 2021) in plain PyTorch, for the Idea 3 student.

Why a re-implementation and not a library: `segov3` must not gain packages (CLAUDE.md), and
mmseg's MixVisionTransformer needs its registry and a separate weight conversion. This file has
no dependency beyond torch.

⭐ Parameter names follow the Hugging Face checkpoints exactly (`nvidia/mit-b0` ... `mit-b5`,
the ImageNet-1k pretrained encoders), so the published weights load with strict=True and a
missing or misnamed tensor is FATAL rather than silently left at random initialisation.
`scripts/test_segformer_lite.py` checks the encoder AND the decode head against the reference
implementation numerically.

    model = build_segformer(nc=6, variant='b2', weights='path/to/pytorch_model.bin')
    logits = model(x)            # (B, nc, H, W), upsampled to the input size
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# depths, hidden sizes, heads, decoder width -- the published MiT configurations
CONFIGS = {
    'b0': ([2, 2, 2, 2], [32, 64, 160, 256], [1, 2, 5, 8], 256),
    'b1': ([2, 2, 2, 2], [64, 128, 320, 512], [1, 2, 5, 8], 256),
    'b2': ([3, 4, 6, 3], [64, 128, 320, 512], [1, 2, 5, 8], 768),
    'b3': ([3, 4, 18, 3], [64, 128, 320, 512], [1, 2, 5, 8], 768),
    'b4': ([3, 8, 27, 3], [64, 128, 320, 512], [1, 2, 5, 8], 768),
    'b5': ([3, 6, 40, 3], [64, 128, 320, 512], [1, 2, 5, 8], 768),
}
SR = [8, 4, 2, 1]
PATCH = [7, 3, 3, 3]
STRIDE = [4, 2, 2, 2]
MLP_RATIO = 4


class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class PatchEmbed(nn.Module):
    def __init__(self, patch, stride, cin, cout):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, patch, stride, patch // 2)
        self.layer_norm = nn.LayerNorm(cout)

    def forward(self, x):
        x = self.proj(x)
        h, w = x.shape[-2:]
        return self.layer_norm(x.flatten(2).transpose(1, 2)), h, w


class SelfAttn(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.sr_ratio = sr
        if sr > 1:
            self.sr = nn.Conv2d(dim, dim, sr, sr)
            self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        q = self.query(x).view(b, n, self.heads, self.hd).transpose(1, 2)
        kv = x
        if self.sr_ratio > 1:
            kv = self.sr(x.transpose(1, 2).reshape(b, c, h, w)).reshape(b, c, -1).transpose(1, 2)
            kv = self.layer_norm(kv)
        k = self.key(kv).view(b, -1, self.heads, self.hd).transpose(1, 2)
        v = self.value(kv).view(b, -1, self.heads, self.hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)        # scale 1/sqrt(hd), as the reference
        return o.transpose(1, 2).reshape(b, n, c)


class Output(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dense = nn.Linear(dim, dim)

    def forward(self, x):
        return self.dense(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        setattr(self, 'self', SelfAttn(dim, heads, sr))      # HF names this submodule `self`
        self.output = Output(dim)

    def forward(self, x, h, w):
        return self.output(getattr(self, 'self')(x, h, w))


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        return self.dwconv(x.transpose(1, 2).reshape(b, c, h, w)).flatten(2).transpose(1, 2)


class MixFFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.dense1 = nn.Linear(dim, hidden)
        self.dwconv = DWConv(hidden)
        self.dense2 = nn.Linear(hidden, dim)

    def forward(self, x, h, w):
        return self.dense2(F.gelu(self.dwconv(self.dense1(x), h, w)))


class Layer(nn.Module):
    def __init__(self, dim, heads, sr, dp):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(dim)
        self.attention = Attention(dim, heads, sr)
        self.drop_path = DropPath(dp)
        self.layer_norm_2 = nn.LayerNorm(dim)
        self.mlp = MixFFN(dim, dim * MLP_RATIO)

    def forward(self, x, h, w):
        x = x + self.drop_path(self.attention(self.layer_norm_1(x), h, w))
        return x + self.drop_path(self.mlp(self.layer_norm_2(x), h, w))


class MiT(nn.Module):
    """The Mix Transformer encoder. Returns four (B, C_i, H/4..H/32) feature maps."""
    def __init__(self, variant='b2', drop_path=0.1):
        super().__init__()
        depths, dims, heads, _ = CONFIGS[variant]
        dpr = [x.item() for x in torch.linspace(0, drop_path, sum(depths))]
        self.patch_embeddings = nn.ModuleList(
            PatchEmbed(PATCH[i], STRIDE[i], 3 if i == 0 else dims[i - 1], dims[i]) for i in range(4))
        cur, blocks = 0, []
        for i in range(4):
            blocks.append(nn.ModuleList(Layer(dims[i], heads[i], SR[i], dpr[cur + j])
                                        for j in range(depths[i])))
            cur += depths[i]
        self.block = nn.ModuleList(blocks)
        self.layer_norm = nn.ModuleList(nn.LayerNorm(d) for d in dims)

    def forward(self, x):
        feats = []
        for emb, blk, norm in zip(self.patch_embeddings, self.block, self.layer_norm):
            x, h, w = emb(x)
            for layer in blk:
                x = layer(x, h, w)
            x = norm(x)
            x = x.reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()
            feats.append(x)
        return feats


class MLP(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Linear(cin, cout)

    def forward(self, x):
        return self.proj(x.flatten(2).transpose(1, 2))


class DecodeHead(nn.Module):
    """The all-MLP decoder: project, upsample to 1/4, concatenate, fuse, classify."""
    def __init__(self, dims, dec, nc, dropout=0.1):
        super().__init__()
        self.linear_c = nn.ModuleList(MLP(d, dec) for d in dims)
        self.linear_fuse = nn.Conv2d(dec * 4, dec, 1, bias=False)
        self.batch_norm = nn.BatchNorm2d(dec)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Conv2d(dec, nc, 1)

    def forward(self, feats):
        size = feats[0].shape[-2:]
        outs = []
        for f, mlp in zip(feats, self.linear_c):
            b, _, h, w = f.shape
            y = mlp(f).permute(0, 2, 1).reshape(b, -1, h, w)
            outs.append(F.interpolate(y, size=size, mode='bilinear', align_corners=False))
        y = self.activation(self.batch_norm(self.linear_fuse(torch.cat(outs[::-1], 1))))
        return self.classifier(self.dropout(y))


class SegFormer(nn.Module):
    def __init__(self, nc, variant='b2', drop_path=0.1):
        super().__init__()
        _, dims, _, dec = CONFIGS[variant]
        self.encoder = MiT(variant, drop_path)
        self.decode_head = DecodeHead(dims, dec, nc)

    def forward(self, x):
        h, w = x.shape[-2:]
        y = self.decode_head(self.encoder(x))
        return F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False)


def fetch_mit_weights(variant):
    """Download the ImageNet-pretrained MiT encoder from the HF hub (needs huggingface_hub,
    which segov3 already has for SAM 3). Returns a local file path."""
    from huggingface_hub import hf_hub_download
    last = None
    for fn in ('pytorch_model.bin', 'model.safetensors'):
        try:
            return hf_hub_download(f'nvidia/mit-{variant}', fn)
        except Exception as e:                      # noqa: BLE001 -- try the other file name
            last = e
    raise SystemExit(f'could not download nvidia/mit-{variant} ({last}); pass --student-weights')


def read_state(path):
    path = str(path)
    if path.endswith('.safetensors'):
        from safetensors.torch import load_file
        return load_file(path)
    sd = torch.load(path, map_location='cpu')
    return sd.get('state_dict', sd)


def load_encoder(model, path):
    """Load a hub MiT checkpoint into model.encoder, STRICTLY. Returns the number of tensors."""
    sd = read_state(path)
    pre = 'segformer.encoder.'
    enc = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    if not enc:
        raise SystemExit(f'{path}: no "{pre}*" tensors -- not a Hugging Face MiT/SegFormer checkpoint')
    missing, unexpected = model.encoder.load_state_dict(enc, strict=False)
    if missing or unexpected:
        raise SystemExit(f'{path}: encoder weights do not match -- missing {missing[:5]} '
                         f'({len(missing)}), unexpected {unexpected[:5]} ({len(unexpected)}). FATAL: '
                         f'a partial load would train a half-random network.')
    return len(enc)


def build_segformer(nc, variant='b2', weights=None, drop_path=0.1):
    m = SegFormer(nc, variant, drop_path)
    if weights:
        load_encoder(m, weights)
    return m


def param_groups(model, lr, head_mult=10.0, wd=0.01):
    """The SegFormer recipe: decoder at 10x the encoder rate; no decay on norms and biases."""
    groups = {}
    for n, p in model.named_parameters():
        head = n.startswith('decode_head.')
        nodecay = p.ndim == 1
        key = (head, nodecay)
        groups.setdefault(key, []).append(p)
    return [{'params': ps, 'lr': lr * (head_mult if head else 1.0),
             'weight_decay': 0.0 if nodecay else wd} for (head, nodecay), ps in groups.items()]


if __name__ == '__main__':
    m = SegFormer(6, 'b2')
    print(f'SegFormer-B2: {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M parameters')
    print(m(torch.zeros(1, 3, 128, 128)).shape)
