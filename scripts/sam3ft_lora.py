#!/usr/bin/env python
"""LoRA of SAM 3 at 25 tiles against the full fine-tune (prereg/predict_sam3ft_lora.md, L1-L4, amendment A0).

Adapters y = W x + (alpha / r) B A x are attached as forward hooks on nn.Linear modules (no parameter renamed), base
weights frozen. The training loop is sam3_finetune.train_ft with one difference: its gradient gate checks the adapter
groups (trunk, transformer) instead of FT's modules. Everything else (tiles, order, seed, schedule, clip, tau refit,
scoring, the never-labelled unit) runs through the recorded code paths:

    python scripts/sam3ft_lora.py selftest                                                  # CPU
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_lora.py run-n25 --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft_lora --units L25[,L25lr025,L25lr4] [--draws 0]
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/sam3ft_lora.py run-u25 --dataset loveda --config configs/cfg_loveda.py \\
        --img-ev EV --img-cal CAL --out ~/fable_outputs/sam3ft_lora
    python scripts/sam3ft_lora.py card --dir ~/fable_outputs/sam3ft_lora --md results/sam3ft/SCORECARD_lora.md \\
        --json results/sam3ft/sam3ft_lora.json
"""
import argparse
import inspect
import json
import os
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_stageb as sb    # noqa: E402
import sam3_finetune as ft    # noqa: E402

R, ALPHA, LR, SEED = 16, 16, 2e-4, 7000
TRUNK = 'backbone.vision_backbone.trunk.blocks.'
TARGET_PREFIXES = (TRUNK,) + tuple(t + '.' for t in ft.TRAINED if not t.startswith('backbone.'))
# placement control (prereg/predict_lora_place.md): LORA_PLACE=after puts adapters only on the modules the plain
# fine-tune trains after the encoders (no image-encoder blocks); default = the recorded placement
if os.environ.get('LORA_PLACE', '') == 'after':
    TARGET_PREFIXES = tuple(t + '.' for t in ft.TRAINED if not t.startswith('backbone.'))
    PLACE_AFTER = True       # the gradient gate then expects no trunk gradient (there are no trunk adapters)
else:
    PLACE_AFTER = False
NEED = ['trunk', 'transformer']    # the gradient gate's modules; ['transformer'] under LORA_PLACE=after
OLD_NB, NEW_NB = 'if bad or nb == 0:', 'if bad:'
if PLACE_AFTER:
    NEED = ['transformer']
OLD_NEED = "need = ['transformer', 'segmentation_head', 'neck'] + (['trunk'] if spec['top'] else [])"
UNITS = {'L25': ('n25', 1.0), 'L25lr025': ('n25', 0.25), 'L25lr4': ('n25', 4.0),
         'L5': ('n5', 1.0), 'L200': ('n200', 1.0)}      # tag -> (FT unit whose tiles, steps and seed are used, lr x)
REC = Path('~/fable_outputs/sam3ft').expanduser()
REC_U = Path('~/fable_outputs/sam3ft_anchor25').expanduser()
LOSING = ['loveda', 'vaihingen', 'uavid', 'dlrsd']
REGISTRY = {}


# ============================================================================ adapters
class Adapters:
    """LoRA adapters on the target nn.Linear modules of `sam`, as forward hooks. B = 0 at start."""

    def __init__(self, sam, seed=SEED, r=R, alpha=ALPHA, device=None):
        import torch
        self.scale = alpha / r
        self.params, self.handles, self.count, self.names = {}, [], {}, []
        mha = {n for n, m in sam.named_modules() if isinstance(m, torch.nn.MultiheadAttention)}
        g = torch.Generator().manual_seed(seed)
        for name, m in sam.named_modules():
            if not isinstance(m, torch.nn.Linear) or not name.startswith(TARGET_PREFIXES):
                continue
            if name.rsplit('.', 1)[0] in mha:          # out_proj of nn.MultiheadAttention: weight read directly
                continue
            dev = device or m.weight.device
            bound = 1.0 / math.sqrt(m.in_features)     # kaiming_uniform_(a=sqrt(5)), as LoRA's reference code
            A = (torch.rand(r, m.in_features, generator=g) * 2 - 1) * bound
            A = torch.nn.Parameter(A.to(dev), requires_grad=False)
            B = torch.nn.Parameter(torch.zeros(m.out_features, r, device=dev), requires_grad=False)
            self.params[name + '.lora_A'], self.params[name + '.lora_B'] = A, B
            self.count[name] = 0
            self.names.append(name)
            self.handles.append(m.register_forward_hook(self._hook(name, A, B)))

    def _hook(self, name, A, B):
        import torch.nn.functional as F

        def hook(mod, inp, out):
            self.count[name] += 1
            x = inp[0]
            return out + F.linear(F.linear(x, A.to(x.dtype)), B.to(x.dtype)) * self.scale
        return hook

    def trained(self):
        return list(self.params.items())

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def param_groups_lora(sam, top):
    """Replaces ft.param_groups in a LoRA run: the adapter weights only, one AdamW group (lr LR, no weight decay)."""
    ad = REGISTRY.get(id(sam))
    if ad is None:
        raise SystemExit('⛔ LoRA: no adapters attached to this model')
    trained = ad.trained()
    return [dict(params=[p for _, p in trained], lr=LR, base=LR, weight_decay=0.0)], trained


def make_train():
    """sam3_finetune.train_ft with the gradient gate's module list replaced (one substitution, checked)."""
    src = inspect.getsource(ft.train_ft)
    if src.count(OLD_NEED) != 1:
        raise SystemExit('⛔ LoRA: the gradient-gate line of train_ft changed; the substitution would not apply once')
    ns = dict(ft.__dict__)
    src = src.replace(OLD_NEED, 'need = %r' % NEED)
    if PLACE_AFTER:          # no adapter in the image backbone by design: no backbone gradient is expected
        if src.count(OLD_NB) != 1:
            raise SystemExit('⛔ LoRA: the backbone-gradient line of train_ft changed; the substitution would not apply once')
        src = src.replace(OLD_NB, NEW_NB)
    exec(compile(src, '<train_ft_lora>', 'exec'), ns)
    inner = ns['train_ft']

    def train_lora(G, *a, **k):
        ad = REGISTRY[id(G.sam)]
        for n in ad.count:
            ad.count[n] = 0
        out = inner(G, *a, **k)
        fired = [n for n, c in ad.count.items() if c > 0]
        trunk = [n for n in ad.names if n.startswith(TRUNK)]
        miss = [n for n in trunk if ad.count[n] == 0]
        tr = [n for n in fired if n.startswith('transformer.')]
        log = k.get('log') or print
        log('      G-hook: %d adapters, %d fired (trunk %d of %d, transformer %d), %d inert; %d adapter weights %s' % (
            len(ad.names), len(fired), len(trunk) - len(miss), len(trunk), len(tr), len(ad.names) - len(fired),
            sum(p.numel() for p in ad.params.values()), '✅' if not miss and tr else '⛔'))
        if miss or not tr:
            raise SystemExit('⛔ G-hook: adapters attached but never called: %s' % (miss[:5] or 'transformer'))
        out[1]['lora'] = dict(r=R, alpha=ALPHA, lr=LR, n_adapters=len(ad.names), n_fired=len(fired),
                              n_weights=int(sum(p.numel() for p in ad.params.values())))
        return out
    return train_lora


def unit_spec_lora(tag, _orig=ft.unit_spec):
    if tag in UNITS:
        s = dict(_orig(UNITS[tag][0]))
        s['lr'] = UNITS[tag][1]
        return s
    return _orig(tag)


def install():
    """Patch the recorded code paths for a LoRA run (this process only)."""
    orig_init = sb.GPU.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        REGISTRY[id(self.sam)] = Adapters(self.sam)
    sb.GPU.__init__ = init
    ft.param_groups = param_groups_lora
    ft.train_ft = make_train()
    ft.unit_spec = unit_spec_lora


# ============================================================================ scorecard (CPU)
def load_n25(d_out, ds):
    d_out = Path(d_out).expanduser()
    draws = []
    for k in ft.DRAWS:
        fs = dict(LR=d_out / ('F_%s_d%d_L25.npz' % (ds, k)), FT=REC / ('F_%s_d%d_n25.npz' % (ds, k)),
                  FTE=REC / ('F_%s_d%d_E25.npz' % (ds, k)), C=ft.PCD / ('C_%s_d%d_n25.npz' % (ds, k)))
        if not all(f.is_file() for f in fs.values()):
            return None
        z = {n: dict(np.load(f)) for n, f in fs.items()}
        if any(list(z[n]['ev']) != list(z['C']['ev']) for n in z):
            raise SystemExit('⛔ %s draw %d: evaluation tiles differ between LoRA, FT, FTE and Stage C' % (ds, k))
        meta = json.loads(str(z['LR']['meta']))
        u = dict(pub=dict(ev=z['C']['ev']), meta=meta, LR=z['LR']['FT_B'], FT=z['FT']['FT_B'], FTE=z['FTE']['FT_B'],
                 FS=z['C']['FS'], P_C=z['C']['P_C'], P_A=z['C']['P_A'])
        if k == 0:
            for t in ('L25lr025', 'L25lr4'):
                f = d_out / ('F_%s_d0_%s.npz' % (ds, t))
                if f.is_file():
                    u[t] = dict(np.load(f))['FT_B']
        draws.append(u)
    return draws


def load_u25(d_out, ds):
    import sam3ft_scope as zs  # noqa: F401
    draws = []
    for k in ft.DRAWS:
        fl, fr = Path(d_out).expanduser() / ('Y_FT_%s_d%d.npz' % (ds, k)), REC_U / ('Y_FT_%s_d%d.npz' % (ds, k))
        if not (fl.is_file() and fr.is_file()):
            return None
        a, b = dict(np.load(fl)), dict(np.load(fr))
        ma, mb = json.loads(str(a['meta'])), json.loads(str(b['meta']))
        if list(a['ev']) != list(b['ev']) or ma['U'] != mb['U'] or list(ma['cal']) != list(mb['cal']):
            raise SystemExit('⛔ G-same: %s draw %d: LoRA and FT_U25 units differ (tiles or classes)' % (ds, k))
        if not (np.array_equal(a['P'], b['P']) and np.array_equal(a['PA'], b['PA'])):
            raise SystemExit('⛔ G-same: %s draw %d: published arms differ between the LoRA and FT_U25 runs' % (ds, k))
        draws.append(dict(ev=a['ev'], meta=ma, LU=a['X'], SLU=a['SX'], DLU=a['DX'], FTU=b['X'], P=a['P']))
    return draws


def card(d_out):
    import sam3ft_scope as zs
    res = {}
    for ds in ft.DATASETS:
        r = {}
        dr = load_n25(d_out, ds)
        if dr is not None:
            real = dr[0]['meta']['real']
            A = lambda k: (lambda u: u[k])  # noqa: E731
            r['n25'] = dict(FT_LR=sb.diff_ci(ds, dr, A('FT'), A('LR'), real), LR_FS=sb.diff_ci(ds, dr, A('LR'), A('FS'), real),
                            land={k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in dr]))
                                  for k in ('P_A', 'P_C', 'FS', 'FT', 'FTE', 'LR')},
                            info=[u['meta']['info'].get('lora') for u in dr],
                            peak_mb=max(u['meta']['info']['peak_mb'] for u in dr),
                            s_per_step=float(np.mean([u['meta']['info']['s_per_step'] for u in dr])))
            h = {t: sb.land_of(dr[0][t].sum(0), real) for t in ('LR', 'L25lr025', 'L25lr4') if t in dr[0]}
            if len(h) == 3:
                ft0 = sb.land_of(dr[0]['FT'].sum(0), real)
                r['n25']['hind'] = dict(FT_d0=ft0, **h, best=max(h.values()))
        du = load_u25(d_out, ds)
        if du is not None:
            r['u25'] = {key: zs.diff_m(ds, du, 'LU', 'FTU', key) for key in ('U', 'Lab', 'H')}
            m0 = du[0]['meta']
            r['u25']['mean'] = {arm: {k: float(np.mean([zs.metrics(u[arm].sum(0), m0['U'], m0['seen'], m0['real'])[k]
                                                         for u in du])) for k in ('U', 'Lab', 'H')}
                                for arm in ('P', 'FTU', 'LU', 'SLU', 'DLU')}
        if r:
            res[ds] = r
    n25 = [d for d in ft.DATASETS if 'n25' in res.get(d, {})]
    u25 = [d for d in LOSING if 'u25' in res.get(d, {})]
    hind = [d for d in n25 if 'hind' in res[d]['n25']]
    pend = (len(n25) < 5, len(u25) < 4, len(hind) < 5)
    fmt = lambda ds_, f: ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((d,) + tuple(f(d))) for d in ds_) or 'missing'  # noqa: E731
    P = [('L1', '⭐', 'with all classes labelled, the full fine-tune beats LoRA: FT − LR > 0 with interval > 0 on ≥ 3 of 5',
          fmt(n25, lambda d: res[d]['n25']['FT_LR']), None if pend[0] else
          sum(res[d]['n25']['FT_LR'][1] > 0 for d in n25) >= 3),
         ('L2', '', 'LoRA forgets less: LU − FT_U25 on U > 0 with interval > 0 on ≥ 3 of the 4 losing datasets',
          fmt(u25, lambda d: res[d]['u25']['U']), None if pend[1] else sum(res[d]['u25']['U'][1] > 0 for d in u25) >= 3),
         ('L3', '', 'LoRA is the better trade-off: LU − FT_U25 on H > 0 with interval > 0 on ≥ 3 of the 4',
          fmt(u25, lambda d: res[d]['u25']['H']), None if pend[1] else sum(res[d]['u25']['H'][1] > 0 for d in u25) >= 3),
         ('L4', '', 'on draw 0, FT − (best of LoRA\'s three rates, hindsight) has the sign of FT − LR on ≥ 4 of 5',
          ', '.join('%s %+.2f vs %+.2f' % (d, res[d]['n25']['hind']['FT_d0'] - res[d]['n25']['hind']['best'],
                                           res[d]['n25']['FT_LR'][0]) for d in hind) or 'missing',
          None if pend[2] else sum(np.sign(res[d]['n25']['hind']['FT_d0'] - res[d]['n25']['hind']['best'])
                                   == np.sign(res[d]['n25']['FT_LR'][0]) for d in hind) >= 4)]
    return res, P


def recommend(res):
    """If L1 fails: the single fine-tune (FT, FTE, LR) best on the most datasets; ties to fewer trained parameters."""
    order = ['LR', 'FT', 'FTE']                 # fewest trained parameters first
    wins = {a: 0 for a in order}
    for d, r in res.items():
        if 'n25' in r:
            la = r['n25']['land']
            b = max(la[a] for a in order)
            wins[next(a for a in order if la[a] == b)] += 1
    top = max(wins.values())
    return next(a for a in order if wins[a] == top), wins


def cmd_card(a):
    res, P = card(a.dir)
    rec, wins = recommend(res)
    f = lambda x: ('%+.2f [%+.2f, %+.2f]' % tuple(x)) if x else '—'  # noqa: E731
    L = ['# LoRA of SAM 3 at 25 tiles against the full fine-tune: scorecard', '',
         'Generated by `scripts/sam3ft_lora.py card` from `prereg/predict_sam3ft_lora.md`. Land-cover mIoU unless '
         'stated, mean of three draws, 95%% scene-bootstrap intervals (draw-paired, %d resamples). LR = LoRA (r %d, '
         'alpha %d, lr %g) on FT(25)\'s tiles, order and seed; FT, FTE, FS, P_C, P_A = the records on the same tiles. '
         'LU = LoRA on the never-labelled unit (anchor25\'s U25), FT_U25 = its recorded plain fine-tune; U = '
         'never-labelled mIoU, H = harmonic mean of U and labelled mIoU.' % (sb.B_BOOT, R, ALPHA, LR), '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, ft.mark(o)) for k, st, p, m, o in P]
    L += ['', 'If L1 fails, the recommended single fine-tune (rule fixed in advance): %s (best on %s).' % (
        rec, ', '.join('%s %d' % kv for kv in wins.items())), '',
          '| dataset | P_A | P_C | FS | FT | FTE | LR | FT − LR | LR − FS | adapters fired / weights | peak MB | s/step |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        if 'n25' not in r:
            continue
        n = r['n25']
        la = n['land']
        i0 = n['info'][0] or {}
        L.append('| %s | %s | %s | %s | %d / %d | %.0f | %.2f |' % (
            ds, ' | '.join('%.2f' % la[k] for k in ('P_A', 'P_C', 'FS', 'FT', 'FTE', 'LR')), f(n['FT_LR']), f(n['LR_FS']),
            i0.get('n_fired', 0), i0.get('n_weights', 0), n['peak_mb'], n['s_per_step']))
    L += ['', 'Hindsight learning rates, draw 0: ' + '; '.join(
        '%s FT %.2f, LR %.2f, ×0.25 %.2f, ×4 %.2f' % (d, r['n25']['hind']['FT_d0'], r['n25']['hind']['LR'],
                                                     r['n25']['hind']['L25lr025'], r['n25']['hind']['L25lr4'])
        for d, r in res.items() if 'hind' in r.get('n25', {}))]
    L += ['', '| dataset (never-labelled unit) | P: U / Lab / H | FT_U25 | LoRA | LoRA + scope | LoRA + deferral | '
          'LU − FT_U25 on U | on Lab | on H |', '|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        if 'u25' not in r:
            continue
        u = r['u25']
        mm = lambda k: '%.2f / %.2f / %.2f' % (u['mean'][k]['U'], u['mean'][k]['Lab'], u['mean'][k]['H'])  # noqa: E731
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (ds, mm('P'), mm('FTU'), mm('LU'), mm('SLU'), mm('DLU'),
                                                                   f(u['U']), f(u['Lab']), f(u['H'])))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, recommendation_if_L1_fails=rec, wins=wins, predictions=[
            dict(id=k, star=s_, prediction=p, measured=m, ok=o) for k, s_, p, m, o in P]), indent=1,
            default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))    # numpy scalars / arrays


# ============================================================================ self-test (CPU)
def selftest(_a):
    import torch
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Module()
            self.backbone.vision_backbone = torch.nn.Module()
            self.backbone.vision_backbone.trunk = torch.nn.Module()
            blk = torch.nn.Module()
            blk.qkv = torch.nn.Linear(8, 24)
            self.backbone.vision_backbone.trunk.blocks = torch.nn.ModuleList([blk])
            self.transformer = torch.nn.Module()
            self.transformer.lin = torch.nn.Linear(24, 6)
            self.transformer.att = torch.nn.MultiheadAttention(6, 2)
            self.other = torch.nn.Linear(6, 6)              # outside the targets

        def forward(self, x):
            h = self.transformer.lin(self.backbone.vision_backbone.trunk.blocks[0].qkv(x))
            h = self.transformer.att(h, h, h)[0]
            return self.other(h)
    torch.manual_seed(0)
    m = Toy()
    for p_ in m.parameters():
        p_.requires_grad_(False)                         # as sb.GPU does for SAM 3
    x = torch.randn(5, 8)
    y0 = m(x).detach()
    ad = Adapters(m, device='cpu')
    check(sorted(ad.names) == ['backbone.vision_backbone.trunk.blocks.0.qkv', 'transformer.lin'],
          'targets: trunk Linear and transformer Linear; MHA out_proj and modules outside the targets skipped (%s)' % ad.names)
    check(torch.equal(m(x).detach(), y0), 'B = 0: output equals the base model bit for bit')
    REGISTRY[id(m)] = ad
    _, trained = param_groups_lora(m, 0)
    check(len(trained) == 4 and all(n.endswith(('lora_A', 'lora_B')) for n, _ in trained), 'groups hold adapter weights only')
    snap = ft.snapshot(trained)
    with torch.no_grad():
        for n, p in trained:
            if n.endswith('lora_B'):
                p.normal_()
    lin = m.transformer.lin
    A, B = ad.params['transformer.lin.lora_A'], ad.params['transformer.lin.lora_B']
    xi = torch.randn(3, 24)
    ref = xi @ (lin.weight + (ALPHA / R) * B @ A).T + lin.bias
    check(torch.allclose(lin(xi), ref, atol=1e-5), 'hook output equals (W + (alpha/r) B A) x + b')
    check(not torch.equal(m(x).detach(), y0), 'trained B changes the output')
    check(ft.restore(trained, snap) and torch.equal(m(x).detach(), y0), 'restore returns B to 0 and the base output')
    for n_ in ad.count:
        ad.count[n_] = 0
    m(x)
    check(all(c == 1 for c in ad.count.values()), 'each adapter fires once per forward')
    # gradients reach A and B only
    for _, p in trained:
        p.requires_grad_(True)
    with torch.no_grad():
        ad.params['transformer.lin.lora_B'].normal_()
    m(x).sum().backward()
    check(all(p.grad is not None for _, p in trained) and all(p.grad is None for p in m.parameters()),
          'gradients reach the adapters, not the frozen base weights')
    ad.detach()
    REGISTRY.pop(id(m))
    # the training loop is train_ft with one substituted line
    src = inspect.getsource(ft.train_ft)
    check(src.count(OLD_NEED) == 1, 'train_ft has the gradient-gate line exactly once')
    tl = make_train()
    check(callable(tl), 'patched loop compiles')
    new_src = src.replace(OLD_NEED, 'need = %r' % NEED)
    diff = [l for l in new_src.splitlines() if l not in src.splitlines()]
    check(diff == ["                need = ['trunk', 'transformer']"], 'only that line differs (%s)' % diff)
    check(unit_spec_lora('L25') == ft.unit_spec('n25') and unit_spec_lora('L25lr4')['lr'] == 4.0
          and unit_spec_lora('n25') == ft.unit_spec('n25'), 'units: L25 = n25 recipe; hindsight rates as multipliers')
    check(recommend({'a': {'n25': {'land': dict(LR=2, FT=2, FTE=1)}}})[0] == 'LR', 'recommendation tie -> fewer parameters')
    print('SAM3FT-LORA-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    cmd = sys.argv[1:2]
    if cmd == ['selftest']:
        sys.exit(0 if selftest(None) else 1)
    if cmd == ['run-n25']:
        install()
        sys.argv = ['sam3_finetune.py', 'train'] + sys.argv[2:]
        ft.main()
        return
    if cmd == ['run-fuse']:              # LRS: LoRA halves fused with the networks (prereg/predict_sam3ft_lrs.md)
        install()
        import sam3ft_fuse as fu
        sys.argv = ['sam3ft_fuse.py', 'run', '--unit', 'L25'] + sys.argv[2:]
        fu.main()
        return
    if cmd == ['run-u25']:
        install()
        import sam3ft_anchor25 as a25
        sys.argv = ['sam3ft_anchor25.py', 'run', '--arm', 'FT'] + sys.argv[2:]
        a25.main()
        return
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('card')
    p.add_argument('--dir', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    cmd_card(ap.parse_args())


if __name__ == '__main__':
    main()
