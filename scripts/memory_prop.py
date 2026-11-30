#!/usr/bin/env python3
"""Map-scale label propagation through SAM 3's tracker memory, phase 0 (prereg/predict_memory_prop.md).

A labelled tile is frame 0 of a "video" of crops that walk away from it in steps of half a tile; its ground-truth
masks (one tracked object per class) are carried along by SAM 3's frozen tracker. Targets are 1, 2, 3 tiles away and
share no pixel with the anchor. Arms: P (published SegEarth-OV3 on the target), TP (propagated where claimed, P
elsewhere; primary), T (propagated only), J (jump: anchor then target, no overlap), D (anchor of another area).

  python scripts/memory_prop.py selftest                       # CPU: geometry, claim rule, fallback, scorecard
  cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/memory_prop.py run --config configs/cfg_potsdam.py \
      --out ~/fable_outputs/memory_prop/potsdam [--layout results/context_check/loveda_map.json] [--limit 2]
  python scripts/memory_prop.py card --dirs potsdam=...,vaihingen=...,loveda=... --md results/memory_prop/SCORECARD.md
"""
import argparse, json, os, sys, tempfile, time, zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DIRS = {'E': (1, 0), 'S': (0, 1), 'W': (-1, 0), 'N': (0, -1)}
STEPS = 6                     # frames 0..6 at half-tile stride: targets at frames 2, 4, 6 (d = 1, 2, 3)
TARGETS = {1: 2, 2: 4, 3: 6}
PER_AREA, MAX_ANCHORS, MIN_SHARE = 4, 60, 0.001
SELF_MIN, PUB_MIN = 95.0, 0.9999
BAR1 = 1.0
B_RESAMPLES = 1000


# ============================================================================ geometry (pure)
def path_boxes(box, direction, steps=STEPS):
    """Frames of a path: the anchor box shifted by t half-tiles in `direction`, t = 0..steps."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w % 2 or h % 2:
        raise SystemExit(f'⛔ tile {w}x{h} is not even; half-tile stride undefined')
    dx, dy = DIRS[direction]
    sx, sy = w // 2, h // 2
    return [(x0 + dx * t * sx, y0 + dy * t * sy, x1 + dx * t * sx, y1 + dy * t * sy) for t in range(steps + 1)]


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def check_geom(frames):
    """G-geom: consecutive frames overlap exactly half a tile; targets share no pixel with the anchor."""
    w, h = frames[0][2] - frames[0][0], frames[0][3] - frames[0][1]
    for a, b in zip(frames, frames[1:]):
        if overlap(a, b) != w * h // 2:
            raise SystemExit(f'⛔ G-geom: frames {a} {b} overlap {overlap(a, b)} px, not {w * h // 2}')
    for d, t in TARGETS.items():
        if overlap(frames[0], frames[t]):
            raise SystemExit(f'⛔ G-geom: target d={d} shares pixels with the anchor')


class Area:
    """One orthophoto (pasted canvas) or one layout component (LayoutCanvas), with coverage from the boxes alone."""

    def __init__(self, name, tiles, th, tw, layout):
        self.name, self.tiles, self.th, self.tw, self.layout = name, sorted(tiles), th, tw, layout
        self.W = max(b[2] for _, b in tiles)
        self.H = max(b[3] for _, b in tiles)
        if layout:
            self.cells = {(b[0] // tw, b[1] // th) for _, b in tiles}
        else:
            self.cov = np.zeros((self.H, self.W), bool)
            for _, (x0, y0, x1, y1) in tiles:
                self.cov[y0:y1, x0:x1] = True
        self.img = self.raw = None

    def covered(self, b):
        x0, y0, x1, y1 = b
        if x0 < 0 or y0 < 0 or x1 > self.W or y1 > self.H:
            return False
        if self.layout:
            return all((i, j) in self.cells for j in range(y0 // self.th, (y1 - 1) // self.th + 1)
                       for i in range(x0 // self.tw, (x1 - 1) // self.tw + 1))
        return bool(self.cov[y0:y1, x0:x1].all())

    def load(self, load_img, load_raw):
        import context_pad as cp
        import context_spill as cs
        if self.layout:
            self.img = cs.LayoutCanvas(self.tiles, load_img, self.th, self.tw)
            self.raw = cs.LayoutCanvas(self.tiles, load_raw, self.th, self.tw)
        else:
            r, q = cp.paste(self.tiles, load_img), cp.paste(self.tiles, load_raw)
            if r is None or q is None:
                raise SystemExit(f'⛔ {self.name}: tiles do not paste into one canvas')
            self.img, self.raw = r[0], q[0]

    def unload(self):
        self.img = self.raw = None

    def crop(self, b):
        x0, y0, x1, y1 = b
        return np.ascontiguousarray(self.img[y0:y1, x0:x1]), np.ascontiguousarray(self.raw[y0:y1, x0:x1])


def ok_dirs(area, box):
    return [d for d in DIRS if all(area.covered(f) for f in path_boxes(box, d))]


def select_anchors(areas, seed, per_area=PER_AREA, cap=MAX_ANCHORS):
    """Seeded, independent of the order areas are listed in. Returns [(area, stem, box, dirs)]."""
    picks = []
    for name in sorted(areas):
        ar = areas[name]
        cand = [(s, b, ok_dirs(ar, b)) for s, b in ar.tiles]
        cand = [c for c in cand if c[2]]
        if not cand:
            continue
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        idx = rng.choice(len(cand), size=min(per_area, len(cand)), replace=False)
        picks += [(name,) + cand[i] for i in sorted(idx)]
    if len(picks) > cap:
        rng = np.random.default_rng([seed, 7])
        picks = [picks[i] for i in sorted(rng.choice(len(picks), size=cap, replace=False))]
    return picks


def pick_donors(anchors, seed):
    """For each anchor, an anchor of ANOTHER area (seeded)."""
    rng = np.random.default_rng([seed, 11])
    out = {}
    for a in anchors:
        others = [b for b in anchors if b[0] != a[0]]
        if not others:
            raise SystemExit('⛔ control D needs anchors in at least two areas')
        out[a[1]] = others[int(rng.integers(len(others)))]
    return out


# ============================================================================ decisions (pure)
def cond_masks(gt, nc, min_share=MIN_SHARE):
    """{class: bool mask} for classes covering >= min_share of the anchor (ignore = nc is in no mask)."""
    n = gt.size
    return {int(c): gt == c for c in range(nc) if (gt == c).sum() >= max(1, min_share * n)}


def decide(classes, logits, bg):
    """logits (k, H, W) for `classes`; returns (decision with unclaimed = bg, claimed mask)."""
    if not len(classes):
        h, w = logits.shape[1:]
        return np.full((h, w), bg, np.int64), np.zeros((h, w), bool)
    i = logits.argmax(0)
    claimed = logits.max(0) > 0
    dec = np.asarray(classes, np.int64)[i]
    return np.where(claimed, dec, bg), claimed


def fallback(dec, claimed, pub):
    return np.where(claimed, dec, pub)


# ============================================================================ metrics (pure)
def confusion(gt, pred, nc):
    m = gt < nc
    return np.bincount(nc * gt[m].astype(np.int64) + pred[m].astype(np.int64), minlength=nc * nc).reshape(nc, nc)


def miou(C, keep):
    I = np.diag(C).astype(float)
    U = C.sum(0) + C.sum(1) - I
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(U > 0, 100 * I / U, np.nan)
    return float(np.nanmean(v[keep]))


def boot_diff(recs, ka, kb, keep, n=B_RESAMPLES, seed=0):
    """recs: [(area, {key: C})]. Mean difference and 95% interval of mIoU(ka) - mIoU(kb), areas resampled."""
    areas = sorted({a for a, _ in recs})
    by = {a: [r for b, r in recs if b == a] for a in areas}

    def stat(sel):
        Ca = sum(r[ka] for a in sel for r in by[a] if ka in r and kb in r)
        Cb = sum(r[kb] for a in sel for r in by[a] if ka in r and kb in r)
        return miou(Ca, keep) - miou(Cb, keep)
    point = stat(areas)
    rng = np.random.default_rng(seed)
    bs = [stat(list(rng.choice(areas, size=len(areas), replace=True))) for _ in range(n)]
    bs = [b for b in bs if np.isfinite(b)]
    return [point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


# ============================================================================ one anchor (injectable)
def run_anchor(anchor, area, donor_crop, track, pub, nc, bg, timing):
    """track(frames, cond, want) -> {frame_idx: (classes, logits)}; pub(img) -> decision.
    Returns {key: confusion}, stats."""
    name, stem, box, dirs = anchor
    rec, st = {}, {}
    a_img, a_raw = area.crop(box)
    import context_pad as cp
    a_gt = cp.gt_from_raw(a_raw, RZL[0], nc)
    cond = cond_masks(a_gt, nc)
    d_img, d_gt = donor_crop
    d_cond = cond_masks(d_gt, nc)
    for di in dirs:
        frames = path_boxes(box, di)
        check_geom(frames)
        crops = [area.crop(f) for f in frames]
        t0 = time.perf_counter()
        out = track([c[0] for c in crops], cond, [0] + list(TARGETS.values()))
        timing.append((time.perf_counter() - t0) / len(frames))
        cls0, lg0 = out[0]
        dec0, _ = decide(cls0, lg0, bg)
        rec[f'{di}_0_self'] = confusion(a_gt, dec0, nc)
        for d, t in TARGETS.items():
            img, raw = crops[t]
            gt = cp.gt_from_raw(raw, RZL[0], nc)
            p = pub(img)
            cls, lg = out[t]
            dec, claimed = decide(cls, lg, bg)
            rec[f'{di}_{d}_P'] = confusion(gt, p, nc)
            rec[f'{di}_{d}_TP'] = confusion(gt, fallback(dec, claimed, p), nc)
            rec[f'{di}_{d}_T'] = confusion(gt, dec, nc)
            lab = gt < nc
            st[f'{di}_{d}_claimed'] = float(claimed[lab].mean()) if lab.any() else float('nan')
            st[f'{di}_{d}_absent'] = float(np.isin(gt[lab], list(cond), invert=True).mean()) if lab.any() else float('nan')
            for arm, (fimg, fcond) in (('J', (a_img, cond)), ('D', (d_img, d_cond))):
                o = track([fimg, img], fcond, [1])
                c2, l2 = o[1]
                dj, cj = decide(c2, l2, bg)
                rec[f'{di}_{d}_{arm}'] = confusion(gt, fallback(dj, cj, p), nc)
    return rec, st


RZL = [True]                   # reduce_zero_label of the dataset being run (set by cmd_run / selftest)


# ============================================================================ GPU run
def build_tracker(seg3, ckpt):
    import torch
    sys.path.insert(0, str(seg3))
    from sam3.model_builder import build_tracker as bt
    m = bt(apply_temporal_disambiguation=False, with_backbone=True)
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    ck = ck.get('model', ck)
    own = set(m.state_dict())
    sd = {k[len('tracker.'):]: v for k, v in ck.items() if k.startswith('tracker.')}
    sd.update({k.replace('detector.', '', 1): v for k, v in ck.items()
               if k.startswith('detector.backbone.') and k.replace('detector.', '', 1) in own})
    mk, uk = m.load_state_dict(sd, strict=False)
    if mk or uk:
        raise SystemExit(f'⛔ G-load: missing {len(mk)} {mk[:4]}, unexpected {len(uk)} {uk[:4]}')
    print(f'  G-load ✅ tracker + backbone: {len(sd)} tensors, 0 missing, 0 unexpected', flush=True)
    return m.cuda().eval()


def make_track(tr):
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    size = tr.image_size

    def prep(img):
        t = TF.to_tensor(TF.resize(Image.fromarray(img), size=(size, size)))
        return ((t - 0.5) / 0.5).half()

    def track(frames, cond, want):
        h, w = frames[0].shape[:2]
        classes = sorted(cond)
        res = {}
        if not classes:
            return {i: ([], np.zeros((0, h, w), np.float32)) for i in want}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            stt = tr.init_state(video_height=h, video_width=w, num_frames=len(frames))
            stt['images'] = torch.stack([prep(f) for f in frames]).cuda()
            for c in classes:
                tr.add_new_mask(stt, frame_idx=0, obj_id=c, mask=torch.from_numpy(cond[c]))
            for fi, ids, _, vid, _ in tr.propagate_in_video(stt, start_frame_idx=0, max_frame_num_to_track=len(frames),
                                                             reverse=False, tqdm_disable=True, propagate_preflight=True):
                if fi in want:
                    if list(ids) != classes:
                        raise SystemExit(f'⛔ tracker object ids {list(ids)} != classes {classes}')
                    res[fi] = (classes, vid[:, 0].float().cpu().numpy())
        return res
    return track


def cmd_run(a):
    sys.path.insert(0, os.getcwd())
    try:
        import segearthov3_segmentor  # noqa: F401
        import custom_datasets        # noqa: F401
        import custom_transforms      # noqa: F401
    except ImportError as e:
        raise SystemExit(f'⛔ run from inside ~/SegEarth-OV-3 ({e})')
    import torch
    from PIL import Image
    from mmseg.apis import init_model, inference_model
    import context_pad as cp
    import context_spill as cs

    stems, img_dir, ann_dir, ext, aext, rzl = cp.dataset(a.config)
    RZL[0] = rzl
    names = cp.class_names(a.config)
    nc = len(names)
    load_img = lambda s: np.array(Image.open(img_dir / f'{s}{ext}').convert('RGB'))  # noqa: E731
    load_raw = lambda s: np.array(Image.open(ann_dir / f'{s}{aext}'))                # noqa: E731
    th, tw = load_img(stems[0]).shape[:2]
    if a.layout:
        boxes, unplaced, sha = cs.load_layout(a.layout, stems, th, tw)
        print(f'  layout {a.layout}: {len(boxes)} placed, {len(unplaced)} unplaced', flush=True)
    else:
        boxes = cp.boxes_for(stems, cp.choose_order(stems, load_img, print))
    by = {}
    for s, (ar, b) in boxes.items():
        by.setdefault(ar, []).append((s, b))
    areas = {n: Area(n, t, th, tw, bool(a.layout)) for n, t in by.items()}
    anchors = select_anchors(areas, a.seed)
    donors = pick_donors(anchors, a.seed)
    if a.limit:
        anchors = anchors[:a.limit]
    print(f'  {len(areas)} areas, {len(anchors)} anchors, {sum(len(x[3]) for x in anchors)} paths; tile {tw}x{th}', flush=True)
    out = Path(a.out).expanduser()
    (out / 'anchors').mkdir(parents=True, exist_ok=True)

    model = init_model(a.config, device='cuda')
    bg = int(model.bg_idx)
    real = [c for c in range(nc) if c != bg]
    tmpd = Path(tempfile.mkdtemp(prefix='mprop_'))
    tmp = tmpd / 'w.png'

    def pub(img):
        Image.fromarray(img).save(tmp)
        return inference_model(model, str(tmp)).pred_sem_seg.data[0].cpu().numpy().astype(np.int64)

    tr = build_tracker(Path(a.seg3).expanduser(), Path(a.ckpt).expanduser())
    track = make_track(tr)
    (out / 'meta.json').write_text(json.dumps(dict(config=a.config, layout=a.layout, classes=names, bg=bg, real=real,
                                                   tile=[th, tw], anchors=[x[:2] + (list(x[2]), x[3]) for x in anchors],
                                                   donors={k: v[1] for k, v in donors.items()}, seed=a.seed), indent=1))
    torch.cuda.reset_peak_memory_stats()
    timing, pub_t, t0 = [], [], time.time()
    self_C = np.zeros((nc, nc), np.int64)
    done = 0
    for name in sorted({x[0] for x in anchors}):
        ar = areas[name]
        mine = [x for x in anchors if x[0] == name]
        todo = [x for x in mine if not (out / 'anchors' / f'{x[1]}.npz').exists()]
        if not todo:
            done += len(mine)
            continue
        ar.load(load_img, load_raw)
        for x in todo:
            stem, box = x[1], x[2]
            dn = donors[stem]
            d_img = load_img(dn[1])
            d_gt = cp.gt_from_raw(load_raw(dn[1]), rzl, nc)
            if done < 5:                                   # G-pub on the first anchors
                c_img, c_raw = ar.crop(box)
                if not np.array_equal(c_raw, load_raw(stem)):
                    raise SystemExit(f'⛔ G-pub: ground-truth crop of {stem} differs from its tile file')
                p1, p2 = pub(c_img), pub(load_img(stem))
                agree = float((p1 == p2).mean())
                print(f'  G-pub {stem}: decision agreement {agree:.6f}', flush=True)
                if agree < PUB_MIN:
                    raise SystemExit(f'⛔ G-pub: canvas crop and tile file give different published decisions ({agree:.6f})')
            t1 = time.perf_counter()
            rec, st = run_anchor(x, ar, (d_img, d_gt), track, pub, nc, bg, timing)
            pub_t.append(time.perf_counter() - t1)
            for k, C in rec.items():
                if k.endswith('_self'):
                    self_C += C
            np.savez_compressed(out / 'anchors' / f'{stem}.npz', area=name, keys=np.array(list(rec)),
                                C=np.stack(list(rec.values())), stats=json.dumps(st))
            done += 1
            if done == 5 or done == len(anchors):
                g = miou(self_C, real)
                print(f'  G-self after {done} anchors: land-cover mIoU on frame 0 = {g:.2f} (>= {SELF_MIN})', flush=True)
                if g < SELF_MIN:
                    raise SystemExit('⛔ G-self: the tracker does not reproduce the anchor masks on frame 0')
            print(f'  [{done}/{len(anchors)}] {stem} ({len(x[3])} dirs) {(time.time() - t0) / 60:.1f} min, '
                  f'{np.median(timing):.2f} s/frame', flush=True)
        ar.unload()
    tmp.unlink(missing_ok=True)
    tmpd.rmdir()
    (out / 'timing.json').write_text(json.dumps(dict(
        s_per_frame=float(np.median(timing)) if timing else None, s_per_anchor=float(np.median(pub_t)) if pub_t else None,
        peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, gpu=torch.cuda.get_device_name(0)), indent=1))
    (out / '_done').write_text('ok\n')
    print('MEMPROP RUN DONE', flush=True)


# ============================================================================ scorecard
def load_dir(d):
    d = Path(d).expanduser()
    meta = json.loads((d / 'meta.json').read_text())
    recs, stats = [], []
    for f in sorted((d / 'anchors').glob('*.npz')):
        z = np.load(f)
        rec = {str(k): C for k, C in zip(z['keys'], z['C'])}
        recs.append((str(z['area']), rec))
        stats.append(json.loads(str(z['stats'])))
    t = json.loads((d / 'timing.json').read_text()) if (d / 'timing.json').exists() else {}
    return meta, recs, stats, t


def per_target(recs):
    """Split each anchor's record into one record per (direction, d) target, so pooling and pairing are by target."""
    out = []
    for area, rec in recs:
        tg = {}
        for k, C in rec.items():
            di, d, arm = k.split('_')
            tg.setdefault((di, int(d)), {})[arm] = C
        out += [(area, d, v) for (di, d), v in tg.items()]
    return out


def score_ds(meta, recs, stats, timing):
    nc, bg = len(meta['classes']), meta['bg']
    real = [c for c in range(nc) if c != bg]
    allc = list(range(nc))
    tg = per_target(recs)
    r = dict(n_anchors=len(recs), n_areas=len({a for a, _ in recs}), arms={}, ci={}, desc={}, timing=timing)
    self_C = sum(v['self'] for a, d, v in tg if d == 0)
    r['self'] = miou(self_C, real)
    for d in (1, 2, 3):
        rd = [(a, v) for a, dd, v in tg if dd == d]
        r['desc'][f'n_targets_{d}'] = len(rd)
        for arm in ('P', 'TP', 'T', 'J', 'D'):
            C = sum(v[arm] for _, v in rd)
            r['arms'][f'{arm}_{d}'] = dict(land=miou(C, real), full=miou(C, allc),
                                           per_class=[float(x) for x in
                                                      np.where((C.sum(0) + C.sum(1) - np.diag(C)) > 0,
                                                               100 * np.diag(C) / np.maximum(C.sum(0) + C.sum(1) - np.diag(C), 1),
                                                               np.nan)])
        r['ci'][f'TP_P_{d}'] = boot_diff(rd, 'TP', 'P', real)
        r['ci'][f'TP_P_full_{d}'] = boot_diff(rd, 'TP', 'P', allc)
        r['ci'][f'TP_J_{d}'] = boot_diff(rd, 'TP', 'J', real)
        r['ci'][f'TP_D_{d}'] = boot_diff(rd, 'TP', 'D', real)
        r['ci'][f'T_P_{d}'] = boot_diff(rd, 'T', 'P', real)
        cl = [v for s in stats for k, v in s.items() if k.endswith(f'_{d}_claimed') and np.isfinite(v)]
        ab = [v for s in stats for k, v in s.items() if k.endswith(f'_{d}_absent') and np.isfinite(v)]
        r['desc'][f'claimed_{d}'] = float(np.mean(cl)) if cl else None
        r['desc'][f'absent_{d}'] = float(np.mean(ab)) if ab else None
    return r


def predictions(S):
    def n_ok(f):
        return sum(bool(f(r)) for r in S.values())
    ds = list(S)
    fmt = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'  # noqa: E731
    P = []
    P.append(('Q1', '⭐', 'one labelled tile carries usable labels one tile away: TP − P at d = 1 (land-cover) ≥ +1.0, interval above 0, on ≥ 2 of 3',
              ', '.join(f"{d} {fmt(S[d]['ci']['TP_P_1'])}" for d in ds),
              n_ok(lambda r: r['ci']['TP_P_1'][0] >= BAR1 and r['ci']['TP_P_1'][1] > 0) >= 2))
    P.append(('Q2', '', 'the overlap matters: TP(path) − J at d = 1 > 0, interval above 0, on ≥ 2 of 3',
              ', '.join(f"{d} {fmt(S[d]['ci']['TP_J_1'])}" for d in ds),
              n_ok(lambda r: r['ci']['TP_J_1'][0] > 0 and r['ci']['TP_J_1'][1] > 0) >= 2))
    P.append(('Q3', '', 'the place matters: TP(path) − D at d = 1 > 0, interval above 0, on ≥ 2 of 3',
              ', '.join(f"{d} {fmt(S[d]['ci']['TP_D_1'])}" for d in ds),
              n_ok(lambda r: r['ci']['TP_D_1'][0] > 0 and r['ci']['TP_D_1'][1] > 0) >= 2))
    P.append(('Q4', '', 'it reaches three tiles: TP − P at d = 3 > 0, interval above 0, on ≥ 2 of 3',
              ', '.join(f"{d} {fmt(S[d]['ci']['TP_P_3'])}" for d in ds),
              n_ok(lambda r: r['ci']['TP_P_3'][0] > 0 and r['ci']['TP_P_3'][1] > 0) >= 2))
    P.append(('Q5', '', 'safety: TP − P at d = 1 not below −1.0 on any dataset (land-cover and full)',
              ', '.join(f"{d} {S[d]['ci']['TP_P_1'][0]:+.2f} / full {S[d]['ci']['TP_P_full_1'][0]:+.2f}" for d in ds),
              all(r['ci']['TP_P_1'][0] >= -1.0 and r['ci']['TP_P_full_1'][0] >= -1.0 for r in S.values())))
    return P


def branch(P):
    v = {p[0]: p[4] for p in P}
    if v['Q1']:
        s = ('Q1 ✅: phase 1 gets its own pre-registration (in-area labels at 5 and 25 tiles against FT and FTS on the '
             'same tiles, and fused with them); GPU budget estimated first, more than a day needs the user\'s approval.')
        if not v['Q2']:
            s += ' Q2 ⛔: the gain is not from the overlapping path; phase 1 uses the jump form.'
        return s
    return ('Q1 ⛔: no phase 1. Root-cause check of the run first (gates, code, logs); then reported as a measured '
            'negative, with Q2–Q4 and the decay curve as descriptive findings.')


def cmd_card(a):
    S, metas = {}, {}
    for item in a.dirs.split(','):
        name, d = item.split('=')
        meta, recs, stats, t = load_dir(d)
        if not recs:
            raise SystemExit(f'⛔ {name}: no anchor records in {d}')
        S[name], metas[name] = score_ds(meta, recs, stats, t), meta
    P = predictions(S)
    L = ['# Map-scale label propagation through SAM 3\'s tracker, phase 0: scorecard (generated by `scripts/memory_prop.py card`)',
         '', 'Pre-registration: `prereg/predict_memory_prop.md`. Land-cover mIoU (catch-all excluded) pooled over targets; '
         'intervals: 95% bootstrap over areas (1000 resamples), paired by target. Targets share no pixel with the anchor.',
         '', 'Gates: ' + '; '.join(f"{n} G-self {S[n]['self']:.2f}" for n in S) + ' (G-load, G-geom, G-pub checked in the run log)',
         '', '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += [f'| {i} | {s} | {t} | {m} | {"✅" if ok else "⛔"} |' for i, s, t, m, ok in P]
    L += ['', f'**Branch (pre-registered):** {branch(P)}', '']
    for n, r in S.items():
        names = metas[n]['classes']
        L += [f'## {n} ({r["n_anchors"]} anchors, {r["n_areas"]} areas)', '',
              '| d | targets | P | TP | T | J | D | TP − P | TP − J | TP − D | T − P | claimed | class absent from anchor |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for d in (1, 2, 3):
            A = r['arms']
            f = lambda v: f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'  # noqa: E731
            L.append(f"| {d} | {r['desc'][f'n_targets_{d}']} | {A[f'P_{d}']['land']:.2f} | {A[f'TP_{d}']['land']:.2f} | "
                     f"{A[f'T_{d}']['land']:.2f} | {A[f'J_{d}']['land']:.2f} | {A[f'D_{d}']['land']:.2f} | "
                     f"{f(r['ci'][f'TP_P_{d}'])} | {f(r['ci'][f'TP_J_{d}'])} | {f(r['ci'][f'TP_D_{d}'])} | "
                     f"{f(r['ci'][f'T_P_{d}'])} | {100 * (r['desc'][f'claimed_{d}'] or 0):.1f}% | "
                     f"{100 * (r['desc'][f'absent_{d}'] or 0):.1f}% |")
        L += ['', 'Full mIoU, P / TP: ' + '; '.join(f"d={d} {r['arms'][f'P_{d}']['full']:.2f} / {r['arms'][f'TP_{d}']['full']:.2f}"
                                                   for d in (1, 2, 3)), '',
              '| class | ' + ' | '.join(f'P d={d} | TP d={d}' for d in (1, 2, 3)) + ' |',
              '|---|' + '---|' * 6]
        for c, cn in enumerate(names):
            L.append(f'| {cn} | ' + ' | '.join(f"{r['arms'][f'P_{d}']['per_class'][c]:.1f} | {r['arms'][f'TP_{d}']['per_class'][c]:.1f}"
                                               for d in (1, 2, 3)) + ' |')
        t = r['timing']
        if t:
            L += ['', f"Cost: {t.get('s_per_frame', 0):.2f} s per tracked frame, {t.get('s_per_anchor', 0):.0f} s per anchor "
                      f"(all arms), peak {t.get('peak_mb', 0):.0f} MB ({t.get('gpu', '')})."]
        L.append('')
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(L) + '\n')
    js = dict(per=S, predictions=[dict(id=i, text=t, measured=m, ok=bool(ok)) for i, _, t, m, ok in P], branch=branch(P))
    Path(a.json).write_text(json.dumps(js, indent=1, default=float))
    print('\n'.join(L[:12 + len(P)]))


# ============================================================================ self-test (CPU)
def selftest():
    import context_pad as cp  # noqa: F401  (the helpers it uses must import)
    RZL[0] = False
    nc, bg, tw, th = 4, 3, 16, 12
    ok = True

    def world(x, y):                    # a class field with no symmetry: diagonal bands, period 21
        return ((x + 2 * y) // 7) % 3

    Hc, Wc = 6 * th, 8 * tw
    yy, xx = np.mgrid[0:Hc, 0:Wc]
    cls = world(xx, yy)
    img = np.stack([xx % 256, yy % 256, (xx // 256) * 16 + yy // 256], -1).astype(np.uint8)   # colour = position
    raw = cls.astype(np.uint8)
    raw[0, 0] = 255                                            # one ignore pixel (gt_from_raw maps it to nc)
    tiles = [(f'a_{i}_{j}', (i * tw, j * th, (i + 1) * tw, (j + 1) * th)) for i in range(8) for j in range(6)]
    load_i = {s: img[b[1]:b[3], b[0]:b[2]] for s, b in tiles}
    load_r = {s: raw[b[1]:b[3], b[0]:b[2]] for s, b in tiles}
    for layout in (False, True):
        ar = Area('a', tiles, th, tw, layout)
        ar.load(load_i.__getitem__, load_r.__getitem__)
        # geometry
        f = path_boxes((2 * tw, 2 * th, 3 * tw, 3 * th), 'E')
        check_geom(f)
        ok &= f[2][0] == 3 * tw and f[6][0] == 5 * tw and f[1][0] == 2 * tw + tw // 2
        fS = path_boxes((2 * tw, 0, 3 * tw, th), 'S')
        ok &= fS[2][1] == th and fS[4][1] == 2 * th
        ok &= ar.covered((0, 0, tw, th)) and not ar.covered((-1, 0, tw - 1, th)) and not ar.covered((7 * tw + 1, 0, 8 * tw + 1, th))
        fW = path_boxes((5 * tw, 0, 6 * tw, th), 'W')
        fN = path_boxes((0, 4 * th, tw, 5 * th), 'N')
        ok &= fW[2][0] == 4 * tw and fW[6][0] == 2 * tw and fN[2][1] == 3 * th and fN[6][1] == th
        ok &= ok_dirs(ar, (0, 0, tw, th)) == ['E', 'S']              # 8 x 6 tiles: E needs 3 more columns, S 3 rows
        ok &= ok_dirs(ar, (3 * tw, 3 * th, 4 * tw, 4 * th)) == ['E', 'W', 'N']
        c_img, c_raw = ar.crop((tw, th, 2 * tw, 2 * th))
        ok &= np.array_equal(c_img, load_i['a_1_1']) and np.array_equal(c_raw, load_r['a_1_1'])

        # oracle tracker: decodes absolute position from colour, returns the TRUE class field (frame 0: the masks)
        def oracle(frames, cond, want):
            out = {}
            for i in want:
                fr = frames[i].astype(np.int64)
                x, y = fr[..., 0] + 256 * (fr[..., 2] // 16), fr[..., 1] + 256 * (fr[..., 2] % 16)
                truth = world(x, y)
                cl = sorted(cond)
                lg = np.stack([np.where(truth == c, 5.0, -5.0) for c in cl]) if cl else np.zeros((0,) + truth.shape)
                if i == 0:
                    lg = np.stack([np.where(cond[c], 5.0, -5.0) for c in cl])
                out[i] = (cl, lg)
            return out

        def dead(frames, cond, want):
            return {i: (sorted(cond), -5.0 * np.ones((len(cond),) + frames[i].shape[:2])) for i in want}

        pub = lambda im: np.full(im.shape[:2], 1, np.int64)  # noqa: E731
        anc = ('a', 'a_1_1', (tw, th, 2 * tw, 2 * th), ok_dirs(ar, (tw, th, 2 * tw, 2 * th)))
        donor = (np.ascontiguousarray(img[0:th, 6 * tw:7 * tw]), cp.gt_from_raw(raw[0:th, 6 * tw:7 * tw], False, nc))
        rec, st = run_anchor(anc, ar, donor, oracle, pub, nc, bg, [])
        real = [0, 1, 2]
        for di in anc[3]:
            ok &= miou(rec[f'{di}_0_self'], real) == 100.0
            ok &= miou(rec[f'{di}_1_TP'], real) == 100.0 and miou(rec[f'{di}_3_TP'], real) == 100.0
            ok &= miou(rec[f'{di}_1_P'], real) < 60
        rd, _ = run_anchor(anc, ar, donor, dead, pub, nc, bg, [])
        for k in rd:
            if k.endswith('_TP') or k.endswith('_J') or k.endswith('_D'):
                ok &= np.array_equal(rd[k], rd[k[:-len(k.split('_')[-1])] + 'P'])       # nothing claimed: TP == P
        # a direction sign error would decode a different field: shift the oracle by one tile and TP must break
        def shifted(frames, cond, want):
            o = oracle(frames, cond, want)
            return {i: (c, np.roll(l, tw // 2, axis=2) if i else l) for i, (c, l) in o.items()}
        rs, _ = run_anchor(anc, ar, donor, shifted, pub, nc, bg, [])
        ok &= miou(rs[f'{anc[3][0]}_1_TP'], real) < 100.0
        ar.unload()
        if not ok:
            print('FAIL at layout =', layout)
            break

    # claim rule and fallback
    dec, cl = decide([0, 2], np.array([[[1.0, -1.0]], [[3.0, -2.0]]]), bg)
    ok &= dec.tolist() == [[2, bg]] and cl.tolist() == [[True, False]]
    ok &= fallback(dec, cl, np.array([[1, 1]])).tolist() == [[2, 1]]
    ok &= cond_masks(np.array([[0, 0, 1, 4]]), 4, 0.3).keys() == {0}
    # selection is seeded and order-free, donors come from other areas
    areas = {n: Area(n, [(f'{n}_{i}_{j}', (i * tw, j * th, (i + 1) * tw, (j + 1) * th)) for i in range(8) for j in range(6)],
                     th, tw, False) for n in ('p', 'q', 'r')}
    s1 = select_anchors(areas, 0)
    s2 = select_anchors(dict(reversed(list(areas.items()))), 0)
    ok &= [x[1] for x in s1] == [x[1] for x in s2] and len(s1) == 12
    dn = pick_donors(s1, 0)
    ok &= all(dn[x[1]][0] != x[0] for x in s1)
    # bootstrap: identical arms give 0 [0, 0]; scorecard on a fake world
    C = np.array([[5, 1, 0, 0], [0, 4, 1, 0], [1, 0, 6, 0], [0, 0, 0, 2]])
    recs = [(a, {'X': C, 'Y': C}) for a in 'pqr']
    ok &= boot_diff(recs, 'X', 'Y', [0, 1, 2]) == [0.0, 0.0, 0.0]
    ok &= abs(miou(C, [0, 1, 2]) - np.mean([5 / 7, 4 / 6, 6 / 8]) * 100) < 1e-9
    fake = []
    rng = np.random.default_rng(1)
    for a in 'pqrs':
        rec = {'E_0_self': np.diag([10, 10, 10, 10])}
        for d in (1, 2, 3):
            Pm = np.diag([5, 5, 5, 5]) + rng.integers(0, 3, (4, 4))
            rec.update({f'E_{d}_P': Pm, f'E_{d}_TP': Pm + np.diag([3, 3, 3, 0]), f'E_{d}_T': Pm, f'E_{d}_J': Pm,
                        f'E_{d}_D': Pm})
        fake.append((a, rec))
    meta = dict(classes=['a', 'b', 'c', 'bg'], bg=3)
    S = {n: score_ds(meta, fake, [{}] * 4, {}) for n in ('x', 'y', 'z')}
    P = predictions(S)
    ok &= [p[4] for p in P] == [True, True, True, True, True]
    ok &= S['x']['self'] == 100.0
    print('MEMPROP-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    r = sp.add_parser('run')
    r.add_argument('--config', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--layout', default=None)
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--seg3', default='~/SegEarth-OV-3')
    r.add_argument('--ckpt', default='~/SegEarth-OV-3/weights/sam3/sam3.pt')
    c = sp.add_parser('card')
    c.add_argument('--dirs', required=True)
    c.add_argument('--md', required=True)
    c.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    if a.cmd == 'run':
        cmd_run(a)
    else:
        cmd_card(a)


if __name__ == '__main__':
    main()
