#!/usr/bin/env python3
"""A panel of released specialists added to SAM 3 with no labelled tile (prereg/predict_specialist_panel.md).

Specialists (as released, nothing fine-tuned):
  flair   IGNF/FLAIR-INC_rgb_15cl_resnet34-unet  (French aerial land cover, 0.2 m): building, water, field, grass,
          bare soil, and a second tree channel
  road    Rafael990/unet-roads (fAIr; 0.3 m)
  tree    restor/tcd-segformer-mit-b5: the maps already predicted in step A1 (policy R)
Both U-Nets are the segmentation-models-pytorch ResNet-34 U-Net; the architecture is rebuilt here from torchvision so
that nothing is installed, and the checkpoints are read with tensors-only loading.

  predict  (procsam3 python, GPU)  specialist probabilities on the cache grid -> panel_<ds>.npz
  score    (segov3 python, CPU)    composition rules, gates, scorecard
  python scripts/specialist_panel.py selftest            # segov3
  python scripts/specialist_panel.py selftest-predict    # procsam3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NB = 200
WIN = 1024
TOL_LAND = 0.005
FLAIR_REPO, FLAIR_FILE = 'IGNF/FLAIR-INC_rgb_15cl_resnet34-unet', 'FLAIR-INC_rgb_15cl_resnet34-unet_weights.pth'
ROAD_REPO, ROAD_FILE = 'Rafael990/unet-roads', 'unet-roads.pt'
FLAIR_MEAN = np.array([105.08, 110.87, 101.82], np.float32)
FLAIR_STD = np.array([52.17, 45.38, 44.00], np.float32)
FLAIR_OFF = [14, 15, 16, 18]                         # classes switched off in training (model card)
# image scale that brings a dataset to the model's training resolution (prereg section 4)
SCALE = dict(flair=dict(loveda=1.5, potsdam=0.25, vaihingen=0.45, uavid=1.0, dlrsd=1.5),
             road=dict(loveda=1.0, potsdam=1.0 / 6, vaihingen=0.3, uavid=1.0, dlrsd=1.0))
# channel, model, model outputs summed, our class names (fixed concept map)
CHANNELS = [('building', 'flair', [0], ['building', 'buildings']),
            ('water', 'flair', [4], ['water']),
            ('field', 'flair', [8, 10, 11], ['agricultural', 'field']),
            ('grass', 'flair', [9], ['grass']),
            ('bare', 'flair', [3], ['barren', 'bare soil']),
            ('ftree', 'flair', [5, 6], ['forest', 'tree', 'trees']),
            ('road', 'road', None, ['road'])]
TREE_NAMES = ['forest', 'tree', 'trees']
NEW = ['building', 'water', 'field', 'grass', 'bare', 'road']           # classes not used to choose the rule
ALL = NEW + ['tree']                                                    # plus the A1 tree maps
RULES = ['P', 'Q', 'O']                                                 # add-only, quantile, override
# bars (prereg section 6)
GAIN, LOSS = 2.0, -1.0
M1_NEED, M2_SHARE, M2_MIN, M3_NEED, M4_NEED = 2, 0.60, 10000, 4, 3
_G = {}


def channels_for(classes):
    return [(n, m, idx, classes.index([c for c in cls if c in classes][0])) for n, m, idx, cls in CHANNELS
            if any(c in classes for c in cls)]


# ============================================================================ models (procsam3 python)
def build_unet(torch, n_out):
    """segmentation-models-pytorch Unet('resnet34') rebuilt with the same parameter names."""
    import torchvision
    nn, F = torch.nn, torch.nn.functional

    class Block(nn.Module):
        def __init__(s, cin, cout):
            super().__init__()
            s.conv1 = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
            s.conv2 = nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

        def forward(s, x, skip):
            x = F.interpolate(x, scale_factor=2.0, mode='nearest')
            if skip is not None:
                x = torch.cat([x, skip], 1)
            return s.conv2(s.conv1(x))

    class Dec(nn.Module):
        def __init__(s):
            super().__init__()
            s.blocks = nn.ModuleList([Block(768, 256), Block(384, 128), Block(192, 64), Block(128, 32), Block(32, 16)])

    class Unet(nn.Module):
        def __init__(s):
            super().__init__()
            r = torchvision.models.resnet34(weights=None)
            del r.fc, r.avgpool
            s.encoder, s.decoder = r, Dec()
            s.segmentation_head = nn.Sequential(nn.Conv2d(16, n_out, 3, padding=1))

        def forward(s, x):
            e = s.encoder
            f1 = e.relu(e.bn1(e.conv1(x)))
            f2 = e.layer1(e.maxpool(f1))
            f3 = e.layer2(f2)
            f4 = e.layer3(f3)
            y = e.layer4(f4)
            for b, sk in zip(s.decoder.blocks, (f4, f3, f2, f1, None)):
                y = b(y, sk)
            return s.segmentation_head(y)
    return Unet()


def load_models(torch, dev):
    from huggingface_hub import hf_hub_download
    sd = torch.load(hf_hub_download(FLAIR_REPO, FLAIR_FILE), map_location='cpu', weights_only=True)
    pre = 'model.seg_model.'
    flair = build_unet(torch, 19)
    flair.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
    ck = torch.load(hf_hub_download(ROAD_REPO, ROAD_FILE), map_location='cpu', weights_only=True)
    if ck.get('encoder_name') != 'resnet34':
        raise SystemExit('⛔ the road checkpoint is not a ResNet-34 U-Net')
    road = build_unet(torch, 1)
    road.load_state_dict(ck['state_dict'], strict=True)
    return flair.to(dev).eval(), road.to(dev).eval()


def starts(n, win):
    return [0] if n <= win else sorted(set(list(range(0, n - win, win)) + [n - win]))


def windowed(net, x, torch, kind, win=WIN):
    """x (1, 3, H, W). Probabilities (C, H, W): softmax for 'flair', sigmoid for 'road'. Windows are padded to a
    multiple of 32 by reflection; overlaps are averaged. Returns (prob, forward passes)."""
    F = torch.nn.functional
    H, W = x.shape[-2:]
    acc, cnt, n = None, torch.zeros((H, W), device=x.device), 0
    for y0 in starts(H, win):
        for x0 in starts(W, win):
            c = x[:, :, y0:y0 + win, x0:x0 + win]
            h, w = c.shape[-2:]
            ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
            cp = F.pad(c, (0, pw, 0, ph), mode='reflect' if ph < h and pw < w else 'replicate')
            lg = net(cp)[:, :, :h, :w]
            p = lg.softmax(1)[0] if kind == 'flair' else lg.sigmoid()[0]
            if acc is None:
                acc = torch.zeros((p.shape[0], H, W), device=x.device)
            acc[:, y0:y0 + h, x0:x0 + w] += p
            cnt[y0:y0 + h, x0:x0 + w] += 1
            n += 1
    return acc / cnt, n


def prep_input(rgb, kind, scale, torch, dev):
    F = torch.nn.functional
    a = rgb.astype(np.float32)
    a = (a - FLAIR_MEAN) / FLAIR_STD if kind == 'flair' else a / 255.0
    x = torch.from_numpy(a.transpose(2, 0, 1)[None].copy()).to(dev)
    if scale != 1.0:
        hw = (max(32, int(round(x.shape[-2] * scale))), max(32, int(round(x.shape[-1] * scale))))
        x = F.interpolate(x, size=hw, mode='bilinear', align_corners=False, antialias=scale < 1)
    return x


def to_grid(p, raw_shape, k, torch):
    F = torch.nn.functional
    if tuple(p.shape[-2:]) != tuple(raw_shape):
        p = F.interpolate(p[None], size=tuple(raw_shape), mode='bilinear', align_corners=False,
                          antialias=p.shape[-2] > raw_shape[0])[0]
    return (p[:, ::k, ::k].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


def cmd_predict(a):
    import torch
    from PIL import Image
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((Path(a.a1).expanduser() / 'manifest.json').read_text())
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev != 'cuda' and not a.allow_cpu:
        raise SystemExit('⛔ no GPU visible')
    flair, road = load_models(torch, dev)
    fair = Path(a.fair_dir)
    with torch.inference_mode():
        for ds in a.datasets:
            f = out / ('panel_%s.npz' % ds)
            if f.exists() and not a.limit:
                print('  %s: done before' % ds)
                continue
            classes = json.loads((fair / ('%s_SegEarth-OV3.json' % ds)).read_text())['classes']
            ch = channels_for(classes)
            k, tiles = man[ds]['k'], man[ds]['tiles']
            if a.limit:
                tiles = tiles[:a.limit]
            P, sec, fw, off = [], dict(flair=0.0, road=0.0), dict(flair=0, road=0), []
            if dev == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            for i, (stem, img, npz) in enumerate(tiles):
                rgb = np.asarray(Image.open(img).convert('RGB'))
                raw = np.load(npz)['gt'].shape
                want = (len(range(0, raw[0], k)), len(range(0, raw[1], k)))
                t0 = time.time()
                pf, n = windowed(flair, prep_input(rgb, 'flair', SCALE['flair'][ds], torch, dev), torch, 'flair')
                if dev == 'cuda':
                    torch.cuda.synchronize()
                sec['flair'] += time.time() - t0
                fw['flair'] += n
                off.append(float(pf[FLAIR_OFF].sum(0).mean()))
                rows = []
                for name, model, idx, _ in ch:
                    if model == 'flair':
                        rows.append(pf[idx].sum(0))
                    else:
                        t0 = time.time()
                        pr, n = windowed(road, prep_input(rgb, 'road', SCALE['road'][ds], torch, dev), torch, 'road')
                        if dev == 'cuda':
                            torch.cuda.synchronize()
                        sec['road'] += time.time() - t0
                        fw['road'] += n
                        rows.append(None)
                        road_p = pr[0]
                grid_f = to_grid(torch.stack([r for r in rows if r is not None]), raw, k, torch)
                cur = np.zeros((len(ch),) + want, np.uint8)
                j = 0
                for q, r in enumerate(rows):
                    if r is None:
                        cur[q] = to_grid(road_p[None], raw, k, torch)[0]
                    else:
                        cur[q] = grid_f[j]
                        j += 1
                if cur.shape[1:] != want:
                    raise SystemExit('⛔ G-grid: %s %s: map %s, cache grid %s' % (ds, stem, cur.shape[1:], want))
                if i == 0:                                                         # G-det
                    p2, _ = windowed(flair, prep_input(rgb, 'flair', SCALE['flair'][ds], torch, dev), torch, 'flair')
                    if not torch.equal(p2, pf):
                        raise SystemExit('⛔ G-det: %s: the same tile gave two different maps' % ds)
                P.append(cur)
                if (i + 1) % 300 == 0:
                    print('    %s %d / %d' % (ds, i + 1, len(tiles)), flush=True)
            if float(np.mean(off)) > 0.01:
                raise SystemExit('⛔ G-map: %s: the switched-off FLAIR classes carry %.3f of the probability; the '
                                 'class order is not the one assumed' % (ds, np.mean(off)))
            cost = dict(n=len(tiles), peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else 0.0,
                        s_flair=sec['flair'] / len(tiles), s_road=sec['road'] / len(tiles),
                        fw_flair=fw['flair'] / len(tiles), fw_road=fw['road'] / len(tiles), off=float(np.mean(off)))
            print('PREDICT %s DONE: %d tiles, channels %s, flair %.2f s/tile, road %.2f s/tile, peak %.1f GB, '
                  'switched-off mass %.4f' % (ds, len(tiles), [c[0] for c in ch], cost['s_flair'], cost['s_road'],
                                              cost['peak_gb'], cost['off']), flush=True)
            if a.limit:
                continue
            np.savez_compressed(f, stems=np.array([t[0] for t in tiles]), chans=np.array([c[0] for c in ch]),
                                cost=json.dumps(cost), **{'p%d' % i: x for i, x in enumerate(P)})


# ============================================================================ composition (segov3 python)
def sam_decide(flat, bg, edges, removed=None):
    """Published rule. removed: (P, nc) bool, classes taken out of the argmax per pixel. Returns (decision, raw)."""
    sc = flat if removed is None else np.where(removed, -np.inf, flat)
    p = sc.argmax(1)
    raw = flat[np.arange(len(flat)), p]
    b = np.clip((raw * NB).astype(np.int32), 0, NB - 1)
    return np.where((p != bg) & (b >= edges[p]), p, bg), raw


def compose(d1, s1, flat, bg, edges, yes, cls, u_spec, u_sam):
    """yes (n_ch, P) bool, cls (n_ch,) dataset class of each channel, u_spec (n_ch, P) percentile of each channel's
    probability, u_sam (P,) percentile of SAM 3's winning score. Returns {rule: decision}."""
    n = yes.sum(0)
    first = np.argmax(yes, 0)
    out = {'P': np.where(n == 1, cls[first], d1)}                     # add-only; specialists that disagree: SAM 3
    us = np.where(yes, u_spec, -1.0)
    best = us.argmax(0)
    top = us[best, np.arange(yes.shape[1])]
    out['Q'] = np.where((n >= 1) & ((d1 == bg) | (top > u_sam) | (d1 == cls[best])), cls[best], d1)
    removed = np.zeros(flat.shape, bool)                              # override: a specialist's "no" removes its class
    for q, c in enumerate(cls):
        removed[:, c] |= ~yes[q]
    dx, _ = sam_decide(flat, bg, edges, removed)
    out['O'] = np.where(n == 1, cls[first], dx)
    return out


def _hist_tile(i):
    from fair_eval import load_tile
    L, gt = load_tile(_G['tiles'][i][1], _G['k'])
    flat = L.reshape(L.shape[0], -1).T
    d1, s1 = sam_decide(flat, _G['bg'], _G['edges'])
    X = _G['maps'](i)
    return (np.stack([np.bincount(x.ravel(), minlength=256) for x in X]),
            np.bincount(np.clip((s1 * NB).astype(np.int32), 0, NB - 1), minlength=NB))


def _score_tile(i):
    from fair_eval import load_tile
    nc, bg = _G['nc'], _G['bg']
    ncp = max(nc, bg + 1)
    L, gt = load_tile(_G['tiles'][i][1], _G['k'])
    X = _G['maps'](i)
    if X.shape[1:] != gt.shape:
        raise SystemExit('⛔ G-grid: %s: specialist maps %s, cache grid %s' % (_G['tiles'][i][0], X.shape[1:], gt.shape))
    m = gt > 0
    names, cls = _G['names'], _G['cls']
    arms = _G['arms']
    K = np.zeros((len(arms), nc, ncp), np.int64)
    AN = np.zeros((len(names), 9), np.int64)
    if not m.any():
        return i, K, AN
    flat, g0 = L[:, m].T, gt[m].astype(np.int64) - 1
    X = X[:, m]
    base = g0 * ncp

    def conf(d):
        return np.bincount(base + d, minlength=nc * ncp).reshape(nc, ncp)
    d1, s1 = sam_decide(flat, bg, _G['edges'])
    K[arms.index('A')] = conf(d1)
    pc_, _ = sam_decide(flat * _G['w_c'], bg, _G['e_c'])               # C: scaled argmax, raw score thresholded
    pw = (flat * _G['w_c']).argmax(1)
    rw = flat[np.arange(len(flat)), pw]
    K[arms.index('C')] = conf(np.where((pw != bg) & (np.clip((rw * NB).astype(np.int32), 0, NB - 1) >= _G['e_c'][pw]),
                                       pw, bg))
    yes = X >= 128
    u_spec = np.stack([_G['cdf'][q][X[q]] for q in range(len(names))])
    u_sam = _G['cdf_sam'][np.clip((s1 * NB).astype(np.int32), 0, NB - 1)]
    for pan, members in (('NEW', NEW), ('ALL', ALL)):
        sel = [q for q, n in enumerate(names) if n in members]
        if not sel:
            for r in RULES:
                K[arms.index(pan + '_' + r)] = conf(d1)
            continue
        dec = compose(d1, s1, flat, bg, _G['edges'], yes[sel], cls[sel], u_spec[sel], u_sam)
        for r in RULES:
            K[arms.index(pan + '_' + r)] = conf(dec[r])
    for q, n in enumerate(names):
        c = cls[q]
        K[arms.index('one_' + n)] = conf(np.where(yes[q], c, d1))
        y, t = yes[q], g0 == c
        a1 = y & (d1 != c) & (d1 != bg)
        a2 = ~y & (d1 == c)
        a3 = y & (d1 == bg)
        AN[q] = [(a1 & t).sum(), (a1 & (g0 == d1)).sum(), a1.sum(), (a2 & t).sum(), a2.sum(), (a3 & t).sum(), a3.sum(),
                 (y & t).sum(), (y | t).sum()]
    if not np.all(K.sum((1, 2)) == m.sum()):
        raise SystemExit('⛔ a labelled pixel is not counted once')
    return i, K, AN


def cmd_score(a):
    import multiprocessing as mp
    import prompt_ceiling as pc
    from point_budget import edges_of, land_full, scene_keys_of, boot_weights, iou_batch
    out, a1 = Path(a.out).expanduser(), Path(a.a1).expanduser()
    res, gates, cost = {}, {}, {}
    for ds in a.datasets:
        f = out / ('panel_%s.npz' % ds)
        if not f.exists():
            print('  %s: no predictions' % ds)
            continue
        z = np.load(f, allow_pickle=False)
        zt = np.load(a1 / ('tree_%s.npz' % ds), allow_pickle=False)
        S = pc.selection(ds, a.fair_dir, a.alt_root, draw=0)
        rec, nc, bg, real, s0 = S['rec'], S['nc'], S['bg'], S['real'], S['s0']
        ev = sorted(S['ev'])
        if [str(s) for s in z['stems']] != [str(s) for s in ev] or [str(s) for s in zt['stems']] != [str(s) for s in ev]:
            raise SystemExit('⛔ %s: the predicted tiles are not the recorded evaluation tiles of draw 0' % ds)
        names = [str(c) for c in z['chans']] + ['tree']
        cls = np.array([channels_for(rec['classes'])[q][3] for q in range(len(names) - 1)]
                       + [rec['classes'].index([c for c in TREE_NAMES if c in rec['classes']][0])])
        tree_stack = zt['P'] if 'P' in zt.files else None
        # read every map before the worker pool starts: forked workers must not share one open archive
        mem = [np.concatenate([z['p%d' % i], (tree_stack[i][1] if tree_stack is not None else zt['p%d' % i][1])[None]], 0)
               for i in range(len(ev))]                                                  # tree: policy R

        def maps(i, mem=mem):
            return mem[i]
        arms = ['A', 'C'] + [p + '_' + r for p in ('NEW', 'ALL') for r in RULES] + ['one_' + n for n in names]
        _G.update(nc=nc, bg=bg, k=S['k'], tiles=[(s, S['files_ev'][s]) for s in ev], maps=maps, names=names, cls=cls,
                  arms=arms, edges=edges_of(np.full(nc, S['tau'])), w_c=np.asarray(s0['w'], np.float32),
                  e_c=edges_of(s0['tau_c']))
        T = len(ev)
        hs, hm = np.zeros((len(names), 256)), np.zeros(NB)
        with mp.get_context('fork').Pool(a.workers) as pool:
            for h1, h2 in pool.imap_unordered(_hist_tile, range(T), chunksize=4):
                hs += h1
                hm += h2
        _G.update(cdf=np.cumsum(hs, 1) / hs.sum(1, keepdims=True), cdf_sam=np.cumsum(hm) / hm.sum())
        ncp = max(nc, bg + 1)
        K = np.zeros((T, len(arms), nc, ncp), np.int64)
        AN = np.zeros((len(names), 9), np.int64)
        with mp.get_context('fork').Pool(a.workers) as pool:
            for i, k_, an in pool.imap_unordered(_score_tile, range(T), chunksize=4):
                K[i] = k_
                AN += an
        lA, lC = (float(land_full(K[:, j].sum(0), real)[0]) for j in range(2))
        gates[ds] = dict(A=[lA, s0['A_land']], C=[lC, s0['C_land']])
        print('  %s gates: A %.3f vs %.3f | C %.3f vs %.3f' % (ds, lA, s0['A_land'], lC, s0['C_land']))
        if abs(lA - s0['A_land']) > TOL_LAND or abs(lC - s0['C_land']) > TOL_LAND:
            raise SystemExit('⛔ G-A/C: %s does not reproduce the recorded land-cover mIoU' % ds)
        res[ds] = analyse(ds, dict(real=real, classes=rec['classes'], names=names, cls=cls.tolist(), arms=arms), K, AN, ev)
        ref = json.loads((REPO / 'results' / 'conflict' / 'conflict.json').read_text())['results'][ds]['rules']['RR2']['land'][0]
        got = res[ds]['arms']['one_tree']['land'][0]
        gates[ds]['tree'] = [got, ref]
        if abs(got - ref) > 0.01:
            raise SystemExit('⛔ G-tree: %s: tree add-only %+.3f, the conflict scorecard says %+.3f' % (ds, got, ref))
        cost[ds] = json.loads(str(z['cost']))
    if not res:
        raise SystemExit('no predictions to score')
    rows, L = render(res, gates, cost)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(dict(
        predictions=[dict(key=k, text=t, measured=m, ok=bool(o)) for k, _, t, m, o in rows], branch=branch(rows),
        results=res, gates=gates, cost=cost), indent=1))
    for r in rows:
        print('| %s | %s | %s | %s |' % (r[0], r[2][:60], r[3][:260], '✅' if r[4] else '⛔'))
    print('- ' + branch(rows))


def analyse(ds, meta, K, AN, ev):
    from point_budget import scene_keys_of, boot_weights, land_full, iou_batch
    real, arms = meta['real'], meta['arms']
    T = K.shape[0]
    W = boot_weights(scene_keys_of(ds, list(ev)), 0)
    Kb = (W @ K.reshape(T, -1).astype(np.float64)).reshape((len(W),) + K.shape[1:])
    land, full = land_full(Kb, real)

    def ci(v):
        return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]
    r = dict(n_tiles=T, n_scenes=len(set(scene_keys_of(ds, list(ev)))), A_land=float(land[0, 0]),
             A_full=float(full[0, 0]), C_minus_A=float(land[0, 1] - land[0, 0]), arms={}, cells={})
    for j, arm in enumerate(arms[2:], 2):
        r['arms'][arm] = dict(land=ci(land[:, j] - land[:, 0]), full=ci(full[:, j] - full[:, 0]))
    iouA = iou_batch(K[:, 0].sum(0))
    for q, n in enumerate(meta['names']):
        an = AN[q].astype(float)
        r['cells'][n] = dict(cls=meta['classes'][meta['cls'][q]], sam_iou=float(iouA[meta['cls'][q]]),
                             spec_iou=float(100 * an[7] / max(an[8], 1)), conflict_px=int(an[2]),
                             spec_right=float(an[0] / max(an[2], 1)), sam_right=float(an[1] / max(an[2], 1)),
                             veto_px=int(an[4]), veto_truth=float(an[3] / max(an[4], 1)), fill_px=int(an[6]),
                             fill_truth=float(an[5] / max(an[6], 1)), gain=r['arms']['one_' + n]['land'][0])
    per = {}
    for arm in ('NEW_P', 'ALL_P'):
        v = iou_batch(K[:, arms.index(arm)].sum(0))
        per[arm] = {meta['classes'][c]: [float(iouA[c]), float(v[c])] for c in range(len(meta['classes']))}
    r['per_class'] = per
    return r


def predictions(res):
    dss = [d for d in DATASETS if d in res]
    n = len(dss)

    def need(k):
        return min(k, n)

    def ok_panel(arm, k):
        c = [res[d]['arms'][arm] for d in dss]
        good = sum(x['land'][0] >= GAIN and x['land'][1] > 0 for x in c)
        safe = all(x['land'][0] >= LOSS and x['full'][0] >= LOSS for x in c)
        return good >= need(k) and safe

    def fmt(arm):
        return ', '.join('%s %+.2f [%+.2f, %+.2f] (full %+.2f)' % (d, *res[d]['arms'][arm]['land'],
                                                                 res[d]['arms'][arm]['full'][0]) for d in dss)
    rows = [('M1', '⭐', 'kill line, classes not used to choose the rule (building, water, field, grass, bare soil, '
             'road): add-only adds ≥ +%.1f land-cover with interval above 0 on ≥ %d of %d, and no dataset loses more '
             'than %.1f (land-cover or full)' % (GAIN, M1_NEED, n, -LOSS), fmt('NEW_P'), ok_panel('NEW_P', M1_NEED))]
    cells = [(d, k, c) for d in dss for k, c in res[d]['cells'].items() if k != 'tree' and c['conflict_px'] >= M2_MIN]
    w = sum(c['spec_right'] > c['sam_right'] for _, _, c in cells)
    rows.append(('M2', '', 'the asymmetry holds on new classes: when the specialist says "yes" against another SAM 3 '
                 'class, it is right more often than SAM 3 in ≥ %d%% of dataset-class cells'
                 % round(100 * M2_SHARE), '%d of %d cells; ' % (w, len(cells)) + ', '.join(
                     '%s %s %.0f%%/%.0f%%' % (d, k, 100 * c['spec_right'], 100 * c['sam_right']) for d, k, c in cells),
                 len(cells) > 0 and w >= M2_SHARE * len(cells)))
    b = sum(res[d]['arms']['NEW_P']['land'][0] >= res[d]['arms']['NEW_O']['land'][0] for d in dss)
    rows.append(('M3', '', 'adding is safer than overriding: add-only ≥ override on ≥ %d of %d' % (M3_NEED, n),
                 ', '.join('%s %+.2f vs %+.2f' % (d, res[d]['arms']['NEW_P']['land'][0],
                                                 res[d]['arms']['NEW_O']['land'][0]) for d in dss), b >= need(M3_NEED)))
    rows.append(('M4', '', 'the whole panel with the tree model: ≥ +%.1f with interval above 0 on ≥ %d of %d, safe on '
                 'all' % (GAIN, M4_NEED, n), fmt('ALL_P'), ok_panel('ALL_P', M4_NEED)))
    rows.append(('M5', '', 'quantile arbitration is safe: the whole panel loses more than %.1f on no dataset' % -LOSS,
                 fmt('ALL_Q'), all(res[d]['arms']['ALL_Q']['land'][0] >= LOSS and res[d]['arms']['ALL_Q']['full'][0] >= LOSS
                                   for d in dss)))
    hit = sum(res[d]['arms']['ALL_P']['land'][0] >= res[d]['C_minus_A'] for d in dss)
    rows.append(('M6', '', 'zero labels reach 200 labelled tiles somewhere: whole panel ≥ tuned SAM 3 on ≥ 1 dataset',
                 ', '.join('%s %+.2f vs %+.2f' % (d, res[d]['arms']['ALL_P']['land'][0], res[d]['C_minus_A'])
                           for d in dss), hit >= 1))
    return rows


def branch(rows):
    ok = {r[0]: r[4] for r in rows}
    if ok['M1']:
        return ('M1 ✅: "specialists add, never veto" holds on classes that did not choose the rule. It is a method '
                'candidate: next, the prior-art reading, more specialists per class, and the label curve against it.')
    if ok['M2']:
        return ('M1 ⛔, M2 ✅: the asymmetry is real but the gain is not large or safe enough. Report the conflict '
                'study; no method claim.')
    return 'M1 ⛔, M2 ⛔: the tree result does not carry over to other classes and specialists. Reported as such.'


def render(res, gates, cost):
    rows = predictions(res)
    L = ['# A panel of released specialists added to untuned SAM 3: scorecard (prereg/predict_specialist_panel.md)', '',
         'Generated by `scripts/specialist_panel.py score`. Base A: published SegEarth-OV3, no labelled tile. '
         'Specialists as released: FLAIR-INC ResNet-34 U-Net (building, water, field, grass, bare soil, second tree '
         'channel), fAIr road U-Net, and the tree-cover maps of step A1. A specialist says "yes" at probability '
         '≥ 0.5. Rules: add-only (a single "yes" sets the class; a "no" removes nothing; specialists that disagree '
         'leave SAM 3\'s decision), quantile, override. No label is used by any rule. Gains over A, land-cover '
         '(real-class) mIoU unless marked full; 95% scene bootstrap; draw-0 evaluation tiles.', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    for k, star, text, meas, ok in rows:
        L.append('| %s | %s | %s | %s | %s |' % (k, star, text, meas, '✅' if ok else '⛔'))
    L += ['', '**Branch:** ' + branch(rows), '', '## Gates and cost', '',
          '| dataset | tiles | scenes | A ours / record | C ours / record | tree add-only = conflict scorecard | '
          'FLAIR s/tile | road s/tile | peak GB |', '|' + '---|' * 9]
    for d, r in res.items():
        g, c = gates[d], cost.get(d, {})
        L.append('| %s | %d | %d | %.2f / %.2f | %.2f / %.2f | %+.2f / %+.2f | %s | %s | %s |' % (
            d, r['n_tiles'], r['n_scenes'], *g['A'], *g['C'], *g['tree'],
            *['%.2f' % c[k] if k in c else '—' for k in ('s_flair', 's_road', 'peak_gb')]))
    L += ['', '## Panels (gain over A; land-cover [interval] / full)', '',
          '| dataset | new classes: add-only | new: quantile | new: override | whole panel: add-only | whole: quantile '
          '| whole: override | 200 tiles (C − A) |', '|' + '---|' * 8]
    for d, r in res.items():
        L.append('| %s | ' % d + ' | '.join('%+.2f [%+.2f, %+.2f] / %+.2f' % (*r['arms'][p]['land'], r['arms'][p]['full'][0])
                                            for p in ('NEW_P', 'NEW_Q', 'NEW_O', 'ALL_P', 'ALL_Q', 'ALL_O'))
                 + ' | %+.2f |' % r['C_minus_A'])
    L += ['', '## One specialist class at a time (add-only) and who is right in a conflict', '',
          '| dataset | channel → class | SAM 3 IoU | specialist IoU | gain alone | specialist yes vs another SAM 3 '
          'class: pixels; specialist right / SAM 3 right | SAM 3 says the class, specialist no: truth is the class | '
          'SAM 3 silent, specialist yes: truth is the class |', '|' + '---|' * 8]
    for d, r in res.items():
        for k, c in r['cells'].items():
            L.append('| %s | %s → %s | %.1f | %.1f | %+.2f | %d; %.0f%% / %.0f%% | %.0f%% of %d | %.0f%% of %d |' % (
                d, k, c['cls'], c['sam_iou'], c['spec_iou'], c['gain'], c['conflict_px'], 100 * c['spec_right'],
                100 * c['sam_right'], 100 * c['veto_truth'], c['veto_px'], 100 * c['fill_truth'], c['fill_px']))
    L += ['', '## Per-class IoU: published SAM 3 → whole panel, add-only', '']
    for d, r in res.items():
        L.append('- **%s:** ' % d + '; '.join('%s %.1f → %.1f' % (n, v[0], v[1]) for n, v in r['per_class']['ALL_P'].items()))
    return rows, L


# ============================================================================ self-tests
def selftest(a):
    rng = np.random.default_rng(2)
    ok = True

    def chk(n, c):
        nonlocal ok
        ok &= bool(c)
        print('  %s %s' % ('✅' if c else '⛔', n))
    from point_budget import edges_of
    nc, bg, P = 6, 0, 5000
    flat = np.clip(rng.random((P, nc)).astype(np.float32), 0, 0.999)
    e = edges_of(np.full(nc, 0.6))
    d1, s1 = sam_decide(flat, bg, e)
    cls = np.array([2, 4])
    X = rng.integers(0, 256, (2, P)).astype(np.uint8)
    yes = X >= 128
    cdf = np.stack([np.cumsum(np.bincount(x, minlength=256)) / P for x in X])
    cs = np.cumsum(np.bincount(np.clip((s1 * NB).astype(int), 0, NB - 1), minlength=NB)) / P
    o = compose(d1, s1, flat, bg, e, yes, cls, np.stack([cdf[q][X[q]] for q in range(2)]),
                cs[np.clip((s1 * NB).astype(int), 0, NB - 1)])
    one = yes.sum(0) == 1
    chk('add-only: a single yes sets its class', np.array_equal(o['P'][one], cls[np.argmax(yes, 0)][one]))
    chk('add-only: no yes, or two specialists that disagree, leave SAM 3 untouched', np.array_equal(o['P'][~one], d1[~one]))
    chk('add-only never removes a SAM 3 class without a yes', np.array_equal(o['P'][yes.sum(0) == 0], d1[yes.sum(0) == 0]))
    chk('quantile changes only pixels with a yes', np.array_equal(o['Q'][yes.sum(0) == 0], d1[yes.sum(0) == 0]))
    chk('quantile fills silence with the stronger yes', (o['Q'][(d1 == bg) & (yes.sum(0) > 0)] != bg).all())
    v = ~yes[0] & (d1 == 2) & (yes.sum(0) == 0)
    chk('override removes a class its specialist denies', v.any() and (o['O'][v] != 2).all())
    yes0 = np.zeros_like(yes)
    o0 = compose(d1, s1, flat, bg, e, yes0, cls, np.zeros((2, P)), np.zeros(P))
    chk('silent specialists: add-only and quantile equal SAM 3', np.array_equal(o0['P'], d1) and np.array_equal(o0['Q'], d1))
    chk('channels follow the class names', [c[0] for c in channels_for(['road', 'building', 'grass', 'tree', 'car', 'clutter'])]
        == ['building', 'grass', 'ftree', 'road'] and channels_for(['background', 'water'])[0][3] == 1)

    def cell(sr, sa, px=50000):
        return dict(conflict_px=px, spec_right=sr, sam_right=sa)

    def fab(g, f, o_, c):
        arm = lambda x: dict(land=[x, x - .5, x + .5], full=[x + f, 0, 0])               # noqa: E731
        return dict(arms=dict(NEW_P=arm(g), NEW_O=arm(o_), ALL_P=arm(g + 1), ALL_Q=arm(g)), C_minus_A=c,
                    cells=dict(building=cell(.7, .2) if g > 1 else cell(.2, .7), tree=cell(.9, .1)))
    good = {d: fab(3.0, 0.0, 1.0, 3.5) for d in DATASETS}
    bad = {d: fab(-2.0, -1.0, -1.0, 5.0) for d in DATASETS}
    chk('evaluator: planted pass', all(x[4] for x in predictions(good)))
    chk('evaluator: planted fail', not any(x[4] for x in predictions(bad)))
    mid = {d: dict(fab(0.5, 0.0, 0.0, 5.0), cells=dict(building=cell(.7, .2))) for d in DATASETS}
    chk('three branches', len({branch(predictions(good)), branch(predictions(bad)), branch(predictions(mid))}) == 3)
    print('SPECIALIST-PANEL-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def selftest_predict(a):
    import torch
    ok = True

    def chk(n, c):
        nonlocal ok
        ok &= bool(c)
        print('  %s %s' % ('✅' if c else '⛔', n))
    m = build_unet(torch, 19).eval()
    ks = list(m.state_dict().keys())
    chk('U-Net has the checkpoint\'s parameter names', 'encoder.conv1.weight' in ks and 'decoder.blocks.0.conv1.0.weight'
        in ks and 'segmentation_head.0.bias' in ks and tuple(m.state_dict()['decoder.blocks.0.conv1.0.weight'].shape)
        == (256, 768, 3, 3) and tuple(m.state_dict()['decoder.blocks.4.conv1.0.weight'].shape) == (16, 32, 3, 3))
    with torch.inference_mode():
        chk('output has the input size', tuple(m(torch.zeros(1, 3, 96, 160)).shape) == (1, 19, 96, 160))
        fake = lambda x: torch.cat([x[:, :1] * 40, -x[:, :1] * 40], 1)                    # noqa: E731
        x = torch.zeros(1, 3, 85, 85); x[..., 40:] = 1.0
        p, n = windowed(fake, x, torch, 'flair')
        chk('odd-sized tile: padded, cropped back, one pass', p.shape == (2, 85, 85) and n == 1 and p[0, :, 50:].min() > 0.99)
        x = torch.zeros(1, 3, 1536, 1536); x[..., 800:] = 1.0
        p, n = windowed(fake, x, torch, 'flair')
        chk('large tile: four windows, overlaps averaged', n == 4 and p[0, :, 900:].min() > 0.99 and p[0, :, :700].max() < 0.51)
        g = to_grid(p[:1], (1024, 1024), 2, torch)
        chk('grid shape and byte range', g.shape == (1, 512, 512) and g.max() == 255)
        rgb = np.full((64, 64, 3), 128, np.uint8)
        xi = prep_input(rgb, 'flair', 1.5, torch, 'cpu')
        chk('normalisation and scaling', xi.shape == (1, 3, 96, 96) and abs(float(xi[0, 0, 0, 0]) - (128 - 105.08) / 52.17) < 1e-4
            and abs(float(prep_input(rgb, 'road', 1.0, torch, 'cpu').max()) - 128 / 255) < 1e-6)
    print('SPECIALIST-PANEL-PREDICT-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['selftest', 'selftest-predict', 'predict', 'score'])
    ap.add_argument('--out', default='~/fable_outputs/panel')
    ap.add_argument('--a1', default='~/fable_outputs/a1_tree')
    ap.add_argument('--datasets', nargs='+', default=DATASETS)
    ap.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
    ap.add_argument('--alt-root', default='~/outputs/resolve_hist')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--allow-cpu', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--md', default=str(REPO / 'results' / 'specialist_panel' / 'SCORECARD.md'))
    ap.add_argument('--json', default=str(REPO / 'results' / 'specialist_panel' / 'specialist_panel.json'))
    a = ap.parse_args()
    {'selftest': selftest, 'selftest-predict': selftest_predict, 'predict': cmd_predict, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
