"""
Idea 3 — does a TRAINED student add evidence beyond the calibrated training-free teacher?

WHY. Everything that reshapes the DECISION of a training-free pipeline works (per-class τ,
per-class scale); everything that reshapes its EVIDENCE has failed, and three label-free routes
to the decision are closed (AGREEMENT_RESULTS). What is left on Potsdam / Vaihingen after both
levers is mostly ONE confusion (grass↔tree, +7.96 / +6.59 peeking, ERROR_CEILINGS), and SAM 3's
scores separate that pair at AUC 0.83 only, so further gain needs NEW evidence.

THE TEST. A small segmentation network trained on the target imagery is the cheapest source of
new evidence. Two students, both judged against the teacher under EQUAL calibration (the audit
rule: a gain that a 200-tile calibration also buys is not evidence):

  PL    trained on the calibrated teacher's own decisions over all target tiles
        (pseudo-labels; label-free beyond the 200 tiles the teacher's levers already use)
  SUP   trained on the 200 labelled calibration tiles themselves — the reviewer's question:
        "why not just train a segmenter on the 200 tiles you label anyway?"

Fusion, fitted on the 200 calibration tiles together with both levers:

    pred = argmax_c [ log s_c + log w_c + α · log p_student(c) ],   keep if s_pred ≥ τ_pred

α = 0 is the teacher with both levers (rung C) exactly, and α is chosen from a grid that contains
0, so the fit can always fall back to the teacher. SUP students are CROSS-FITTED: two students,
each trained on one half of the calibration tiles and scored on the other, so α, w, τ are never
fitted on pixels a student was trained on. On evaluation tiles the two are averaged.

ARMS on the held-out evaluation tiles (Δ against C):
  A   published τ             C   teacher + both levers (the method today)
  FP  C fused with PL         FS  C fused with SUP
  SP  PL student alone        SS  SUP student alone (argmax, no threshold)

Phases are resumable (pseudo-labels and checkpoints are kept under --out).

    python scripts/student_distill.py --name potsdam --cache ~/outputs/potsdam_full/cache \
        --img-dirs ~/SegEarth-OV-3/data/potsdam/img_dir/val --tau 0.1 \
        --out ~/outputs/student/potsdam --md out.md --json out.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels                                                     # noqa: E402
from tau_oracle import confusion_at, per_class_iou, NBINS         # noqa: E402
from proto_head import hist_split, fit_scale_split                # noqa: E402
from vocab_calibrate import fast_fit_tau                          # noqa: E402

ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
IGNORE = 255
EXTS = ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp')


# ------------------------------------------------------------------ teacher rule
def teacher_decision(L, w, tau, bg):
    """L (nc, H, W) raw scores -> (pred, kept) under scale w and per-class τ on the RAW score."""
    pred = np.argmax(L * w[:, None, None], 0)
    conf = np.take_along_axis(L, pred[None], 0)[0]
    kept = (pred == bg) | (conf >= tau[pred])
    return pred, kept


def pseudo_label(L, w, tau, bg):
    """The teacher's calibrated decision as a training label. A pixel the threshold
    discards is IGNORED, not taught as the catch-all: a discard means 'not confident'."""
    pred, kept = teacher_decision(L, w, tau, bg)
    return np.where(kept, pred, IGNORE).astype(np.uint8)


def discard_rate(C, bg):
    """% of REAL-class labelled pixels assigned to the discard target (the catch-all, or the
    unscored sink): WEEK1 §7's 29.68%, measured on whatever rule produced C. The student-alone
    arms have no threshold, so they are not given one."""
    real = [c for c in range(C.shape[0]) if c != bg]
    return float(100.0 * C[real, bg].sum() / max(C[real].sum(), 1))


def scores(C, bg):
    v = per_class_iou(C)
    return float(np.nanmean(v)), float(np.nanmean([v[c] for c in range(len(v)) if c != bg])), v


def fit_rule(S, Lp, G, alpha, bg, nc):
    """(w, τ) for a fusion weight α on calibration pixels; returns w, τ, objective."""
    w = fit_scale_split(S, Lp, G, alpha, bg, nc)
    H = hist_split(S, Lp, G, w, alpha, nc, NBINS)
    t = fast_fit_tau(H, bg, NBINS, rounds=3)
    return w, t, scores(confusion_at(H, t, bg, NBINS), bg)[1]


# ------------------------------------------------------------------ the student
def build_model(nc, arch, torch, pretrained=True, weights=None):
    nn = torch.nn
    F = torch.nn.functional
    if arch.startswith('segformer-'):                  # the stronger student (segformer_lite.py)
        from segformer_lite import build_segformer, fetch_mit_weights
        v = arch.split('-')[1]
        if pretrained and not weights:
            weights = fetch_mit_weights(v)
        return build_segformer(nc, v, weights=weights if pretrained else None)
    if arch == 'tiny':                                  # synthetic tests only
        class Tiny(nn.Module):
            def __init__(s):
                super().__init__()
                s.f = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, nc, 1))

            def forward(s, x):
                return s.f(x)
        return Tiny()
    import torchvision
    wts = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    r = torchvision.models.resnet18(weights=wts)

    class FPN(nn.Module):
        """ResNet-18 encoder + a light FPN decoder at 1/4 resolution."""
        def __init__(s):
            super().__init__()
            s.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
            s.l1, s.l2, s.l3, s.l4 = r.layer1, r.layer2, r.layer3, r.layer4
            s.lat = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in (64, 128, 256, 512)])
            s.head = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128),
                                   nn.ReLU(), nn.Conv2d(128, nc, 1))

        def forward(s, x):
            h, w = x.shape[-2:]
            c1 = s.l1(s.stem(x)); c2 = s.l2(c1); c3 = s.l3(c2); c4 = s.l4(c3)
            p = s.lat[3](c4)
            for lat, c in ((s.lat[2], c3), (s.lat[1], c2), (s.lat[0], c1)):
                p = lat(c) + F.interpolate(p, size=c.shape[-2:], mode='bilinear', align_corners=False)
            return F.interpolate(s.head(p), size=(h, w), mode='bilinear', align_corners=False)
    return FPN()


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


_RESIZED = {}


def load_img(path, shape=None):
    """Normalised RGB. With `shape` (H, W) the image is resized to it when it differs: a cache
    written with --cache-stride k (UAVid, stride 4) holds labels and scores at 1/k of the frame,
    and the student must see the image on that same grid.

    Resized frames are kept in memory as uint8 (UAVid: ~1.5 MB each at 960x540). Decoding a
    3840x2160 PNG costs ~0.4 s, and training draws 8 per iteration, so without this a UAVid
    student spent hours in PNG decoding. The cached array is the same uint8 the uncached path
    builds, so results are bit-identical. Tiles already on the cache grid (every other dataset)
    take the original path and are not cached."""
    from PIL import Image
    key = (str(path), None if shape is None else tuple(shape))
    a = _RESIZED.get(key)
    if a is None:
        im = Image.open(path).convert('RGB')
        if shape is not None and im.size != (shape[1], shape[0]):
            im = im.resize((shape[1], shape[0]), Image.BILINEAR)
            a = _RESIZED[key] = np.asarray(im)
        else:
            a = np.asarray(im)
    return (a.astype(np.float32) / 255.0 - MEAN) / STD


def train_student(items, nc, args, seed, torch, log):
    """items: list of (img_path, label_fn). Fixed iteration budget for every arm."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(nc, args.arch, torch, pretrained=not args.no_pretrained,
                        weights=args.student_weights).to(dev)
    if args.arch.startswith('segformer-'):
        # the SegFormer recipe: AdamW, decoder at 10x, wd 0.01, linear warm-up, then poly
        from segformer_lite import param_groups
        opt = torch.optim.AdamW(param_groups(model, args.lr), lr=args.lr)
        wu = min(150, args.iters // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: min(1.0, (i + 1) / max(1, wu)) * (1 - i / args.iters) ** 0.9)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (1 - i / args.iters) ** 0.9)
    lossf = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    model.train()
    t0 = time.time()
    for it in range(args.iters):
        opt.zero_grad()
        for _acc in range(args.accum):               # accum 1 = the original loop exactly
            xs, ys = [], []
            for j in rng.integers(0, len(items), args.batch):
                y = items[j][1](); x = load_img(items[j][0], y.shape)
                H, W = y.shape
                cs = min(args.crop, H, W)
                r0, c0 = rng.integers(0, H - cs + 1), rng.integers(0, W - cs + 1)
                x, y = x[r0:r0 + cs, c0:c0 + cs], y[r0:r0 + cs, c0:c0 + cs]
                k = int(rng.integers(0, 4))
                x, y = np.rot90(x, k), np.rot90(y, k)
                if rng.random() < 0.5:
                    x, y = x[:, ::-1], y[:, ::-1]
                xs.append(np.ascontiguousarray(x.transpose(2, 0, 1))); ys.append(np.ascontiguousarray(y))
            x = torch.from_numpy(np.stack(xs)).to(dev)
            y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(dev)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                out = model(x)
            loss = lossf(out.float(), y)
            (loss / args.accum).backward()
        opt.step(); sched.step()
        if (it + 1) % max(1, args.iters // 10) == 0:
            mem = (f', peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB'
                   if dev == 'cuda' else '')
            log(f'    iter {it + 1}/{args.iters} loss {loss.item():.4f} ({time.time() - t0:.0f}s{mem})')
    model.eval()
    return model


def predict_logp(model, img_path, torch, shape=None):
    dev = next(model.parameters()).device
    x = torch.from_numpy(load_img(img_path, shape).transpose(2, 0, 1)[None].copy()).to(dev)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                         enabled=dev.type == 'cuda'):
        o = model(x).float()
        o = o + model(torch.flip(x, [3])).float().flip([3])      # cheap flip-averaging
    return torch.log_softmax(o[0] / 2, 0).cpu().numpy()       # (nc, H, W)


# ------------------------------------------------------------------ end-to-end deployment
DEPLOY = '''# GENERATED by scripts/student_distill.py --deploy-cfg-dir ({tag}) -- do not hand-edit.
# Rung {rung} of the end-to-end check (prereg/predict_student_e2e.md), seed {seed}, on the
# {nev} held-out tiles in the ann_file below. Predicted from the cache for THIS seed:
#     full mIoU {pf:.2f} · land cover {pr:.2f}
#     per class: {pcs}
_base_ = './{base}'
{model}
test_dataloader = dict(dataset=dict(ann_file='{split}'))
'''


def write_deploy(a, out, seed, ev, nc, bg, names, wT, tT, fusSUP, r, log):
    d = Path(a.deploy_cfg_dir).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    split = (out / f'e2e_split_s{seed}.txt').resolve()
    split.write_text('\n'.join(ev) + '\n')
    fuse = (HERE / 'student_fuse.py').resolve()
    ckpts = [str((out / 'models' / f'{k}_s{seed}.pt').resolve()) for k in ('SUPa', 'SUPb')]
    al, wS, tS, _ = fusSUP
    fl = lambda v: ', '.join(f'{float(x):.6g}' for x in v)        # noqa: E731
    models = {
        'A': '',
        'C': f'model = dict(class_scale=[{fl(wT)}], prob_thd=[{fl(tT)}])\n',
        'FS': (f'model = dict(class_scale=[{fl(wS)}], prob_thd=[{fl(tS)}],\n'
               f'             student=dict(fuse={str(fuse)!r}, arch={a.arch!r},\n'
               f'                          ckpts={ckpts!r}, alpha={float(al)}))\n'),
    }
    pred = {'tag': a.name, 'seed': seed, 'n_eval': len(ev), 'classes': list(names), 'bg': bg,
            'split': str(split), 'cfgs': {}}
    for k, mdl in models.items():
        pcs = ', '.join(f'{names[c]} {r[k]["pc"][c]:.2f}' for c in range(nc))
        fn = d / f'cfg_{a.name}_e2e_{k}.py'
        fn.write_text(DEPLOY.format(tag=a.name, rung=k, seed=seed, nev=len(ev), pf=r[k]['full'],
                                    pr=r[k]['real'], pcs=pcs, base=a.base_cfg, model=mdl,
                                    split=split))
        pred['cfgs'][k] = str(fn)
        pred[k] = r[k]
    pf = out / f'e2e_pred_s{seed}.json'
    pf.write_text(json.dumps(pred, indent=1))
    log(f'  e2e: wrote {", ".join(Path(v).name for v in pred["cfgs"].values())} -> {d}; '
        f'prediction {pf}')


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--cache', required=True, help='teacher --cache-full of the EVALUATION tiles')
    ap.add_argument('--cal-cache', default=None,
                    help='teacher cache to draw the labelled calibration tiles from (default: --cache; '
                         'then calibration tiles are removed from evaluation)')
    ap.add_argument('--img-dirs', nargs='+', required=True)
    ap.add_argument('--tau', type=float, required=True)
    ap.add_argument('--calib', type=int, default=200)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--group-re', default=None,
                    help='regex whose group(1) is the scene of a tile; calibration takes whole scenes')
    ap.add_argument('--group-block', type=int, default=0,
                    help='scene = numeric tile id // N (a proxy where names carry no scene)')
    ap.add_argument('--stratify-re', default=None,
                    help='regex whose group(1) is a tile\'s stratum (DLRSD: the scene category, '
                         '"^([a-z]+)"); calibration takes the same number of tiles from every stratum. '
                         'For datasets whose classes live in one stratum, where a scene-disjoint '
                         'draw would leave a class with no labelled pixel')
    ap.add_argument('--exclude-re', default=None,
                    help='drop tiles whose name matches (UAVid train: the augmented copies, '
                         '"_(flipped|shifted)") from calibration, evaluation and the PL pool')
    ap.add_argument('--px', type=int, default=10000, help='calibration pixels per tile for fitting')
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--lr', type=float, default=None,
                    help='default 3e-4 (resnet18), 6e-5 encoder / 6e-4 decoder (segformer-*)')
    ap.add_argument('--arch', default='resnet18',
                    choices=['resnet18', 'tiny'] + [f'segformer-b{i}' for i in range(6)])
    ap.add_argument('--student-weights', default=None,
                    help='segformer-*: local Hugging Face nvidia/mit-bX checkpoint (else downloaded)')
    ap.add_argument('--accum', type=int, default=1,
                    help='gradient accumulation steps (effective batch = batch x accum)')
    ap.add_argument('--no-pretrained', action='store_true')
    ap.add_argument('--adaptive', action='store_true',
                    help='with --analysis: also fit and score the pre-registered adaptive rule AG, '
                         'the confidence-weighted baseline CW and FS+ (prereg/predict_adaptive_fusion.md)')
    ap.add_argument('--analysis', action='store_true',
                    help='also measure the recovery precision of every rule and the adaptive-fusion '
                         'ceiling (student_analysis.py) on the evaluation tiles')
    ap.add_argument('--skip-pl', action='store_true',
                    help='train only the SUP students (learning curves over the labelled budget)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--deploy-cfg-dir', default=None,
                    help='write eval.py configs for A / C / FS of the (single) seed into this '
                         'directory (the SegEarth-OV-3 configs dir) plus the held-out split')
    ap.add_argument('--base-cfg', default=None, help='with --deploy-cfg-dir: e.g. cfg_potsdam.py')
    ap.add_argument('--md', default=None)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    if a.deploy_cfg_dir and (len(a.seeds) != 1 or not a.base_cfg):
        raise SystemExit('--deploy-cfg-dir needs exactly one --seeds value and --base-cfg')
    if a.deploy_cfg_dir and not a.arch.startswith('segformer-'):
        raise SystemExit('--deploy-cfg-dir: the segmentor deploys segformer-* students only')
    if a.lr is None:
        a.lr = 6e-5 if a.arch.startswith('segformer-') else 3e-4
    import torch

    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / 'pl').mkdir(exist_ok=True); (out / 'models').mkdir(exist_ok=True)
    logf = open(out / 'log.txt', 'a')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()

    ev_dir = Path(a.cache).expanduser()
    cal_dir = Path(a.cal_cache).expanduser() if a.cal_cache else ev_dir
    # ⛔ resumable outputs must not outlive their inputs: checkpoints trained on one cache were
    # silently reloaded for another would score a student that never saw these labels.
    stamp = {'cache': str(ev_dir.resolve()), 'cal_cache': str(cal_dir.resolve()), 'arch': a.arch}
    sf = out / 'inputs.json'
    if sf.exists() and json.loads(sf.read_text()) != stamp:
        raise SystemExit(f'{out} was produced from different inputs {sf.read_text()}; '
                         f'delete it or use another --out (fatal: its checkpoints would be reused)')
    sf.write_text(json.dumps(stamp))
    LB = labels.from_cache(ev_dir)
    nc, bg = LB.n, LB.bg - 1
    real = [c for c in range(nc) if c != bg]
    ev_files = {p.stem: p for p in sorted(ev_dir.glob('*.npz'))}
    cal_files = {p.stem: p for p in sorted(cal_dir.glob('*.npz'))}
    if a.exclude_re:
        import re
        ex = re.compile(a.exclude_re)
        n0 = len(ev_files) + (len(cal_files) if cal_dir != ev_dir else 0)
        ev_files = {k: v for k, v in ev_files.items() if not ex.search(k)}
        cal_files = {k: v for k, v in cal_files.items() if not ex.search(k)}
        n1 = len(ev_files) + (len(cal_files) if cal_dir != ev_dir else 0)
        print(f'  --exclude-re {a.exclude_re!r}: {n0 - n1} tiles dropped, {n1} kept')
        if not ev_files or not cal_files:
            raise SystemExit('--exclude-re removed every tile of a cache; fatal')
    if cal_dir != ev_dir and set(ev_files) & set(cal_files):
        raise SystemExit(f'{len(set(ev_files) & set(cal_files))} tile names occur in both caches; '
                         f'images would be ambiguous — fatal')
    rs = np.random.default_rng(a.split_seed)
    if a.stratify_re and (a.group_re or a.group_block):
        raise SystemExit('--stratify-re and --group-re/--group-block are opposite corrections; '
                         'pick the one the data needs (DLRSD_RESULTS §7)')
    if a.stratify_re:
        # ⭐ STRATIFIED calibration: the same number of tiles from every stratum, the rest spread
        # one each over randomly chosen strata. DLRSD needs this, not group-disjointness: five of
        # its classes live in at most two of the 21 scene categories (airplane, dock, tanks in
        # exactly one), so holding a category out would leave a class with no labelled pixel.
        # Each DLRSD image is a separate UC Merced scene, so no tile has a near-duplicate neighbour.
        if cal_dir != ev_dir:
            raise SystemExit('--stratify-re only applies when calibration and evaluation share one cache')
        import re
        rx = re.compile(a.stratify_re)
        strata = {}
        for st_ in sorted(cal_files):
            m = rx.search(st_)
            if not m:
                raise SystemExit(f'--stratify-re matches no stratum in tile {st_!r}; fatal')
            strata.setdefault(m.group(1), []).append(st_)
        keys = sorted(strata)
        per, extra = divmod(a.calib, len(keys))
        bonus = set(rs.permutation(keys)[:extra].tolist())
        cal = []
        for k in keys:
            take = per + (k in bonus)
            if take > len(strata[k]):
                raise SystemExit(f'stratum {k} has {len(strata[k])} tiles, {take} requested; fatal')
            cal += rs.choice(strata[k], take, replace=False).tolist()
        cal = sorted(cal)
        ev = sorted(set(ev_files) - set(cal))
        print(f'  stratified split: {len(keys)} strata; {per}{"-" + str(per + 1) if extra else ""} '
              f'calibration tiles from each ({len(cal)} total); evaluation {len(ev)} tiles')
    elif a.group_re or a.group_block:
        # ⛔ GROUP-DISJOINT calibration: whole scenes go to calibration, and every scene that
        # contributes a calibration tile is removed from evaluation. A random tile split puts
        # labelled tiles next to evaluation tiles of the same scene, which a trained student can
        # memorise and a 2N-parameter calibration cannot (the UAVid leak, +0.54 and two folds).
        if cal_dir != ev_dir:
            raise SystemExit('--group-re/--group-block only apply when calibration and evaluation '
                             'share one cache')
        import re
        rx = re.compile(a.group_re) if a.group_re else None

        def grp(s):
            if rx:
                m = rx.search(s)
                if not m:
                    raise SystemExit(f'--group-re matches no group in tile {s!r}; fatal')
                return m.group(1)
            return str(int(re.sub(r'\D', '', s)) // a.group_block)
        groups = {}
        for s in sorted(cal_files):
            groups.setdefault(grp(s), []).append(s)
        if len(groups) < 3:
            raise SystemExit(f'only {len(groups)} groups found; fatal')
        cal, used = [], []
        for gname in rs.permutation(sorted(groups)):
            if len(cal) >= a.calib:
                break
            members = groups[gname]
            take = a.calib - len(cal)
            cal += members if len(members) <= take else rs.choice(members, take, replace=False).tolist()
            used.append(gname)
        cal = sorted(cal)
        ev = sorted(s for g, m in groups.items() if g not in used for s in m)
        print(f'  group-disjoint split: {len(groups)} groups; calibration from {len(used)} '
              f'({", ".join(map(str, used))}); evaluation {len(ev)} tiles from the other '
              f'{len(groups) - len(used)}')
    else:
        cal = sorted(rs.choice(sorted(cal_files), a.calib, replace=False).tolist())
        ev = sorted(set(ev_files) - (set(cal) if cal_dir == ev_dir else set()))
    if len(ev) < 20:
        raise SystemExit(f'only {len(ev)} evaluation tiles left after taking {len(cal)} calibration '
                         f'tiles; fatal')
    (out / 'split_calib.txt').write_text('\n'.join(cal) + '\n')     # the draw, for audit
    (out / 'split_eval.txt').write_text('\n'.join(ev) + '\n')
    pool = {**ev_files, **cal_files}                     # every tile with imagery: the PL pool

    imgs = {}
    for d in a.img_dirs:
        for p in Path(d).expanduser().iterdir():
            if p.suffix.lower() in EXTS:
                imgs.setdefault(p.stem, p)
    miss = [s for s in pool if s not in imgs]
    if miss:
        raise SystemExit(f'{len(miss)} tiles have no image in --img-dirs (e.g. {miss[:3]}); fatal')
    log(f'== {a.name}: {nc} classes {LB.names}, catch-all {LB.catch_all or "none (unscored sink)"} | calib {len(cal)} | '
        f'eval {len(ev)} | PL pool {len(pool)} | published τ {a.tau}')

    # ---- calibration pixels (fixed subsample) and the teacher's levers
    rp = np.random.default_rng(a.split_seed + 1)
    Sc, Gc, sel, shapes = [], [], {}, {}
    for s in cal:
        z = np.load(cal_files[s])
        if 'logits' not in z.files:
            raise SystemExit(f'{s}: no `logits` — this needs a --cache-full teacher cache')
        L = z['logits'].astype(np.float32); gt = z['gt'].astype(np.int64)
        idx = np.flatnonzero(gt.ravel() > 0)
        if len(idx) == 0:
            continue
        idx = rp.choice(idx, min(a.px, len(idx)), replace=False)
        sel[s] = idx
        shapes[s] = gt.shape
        Sc.append(L.reshape(nc, -1)[:, idx].T); Gc.append(gt.ravel()[idx])
    Sc, Gc = np.concatenate(Sc), np.concatenate(Gc).astype(np.int32)
    wT, tT, objT = fit_rule(Sc, None, Gc, 0.0, bg, nc)
    log(f'teacher levers on {len(Sc)} calibration px: objective {objT:.2f} | '
        f'w {np.round(wT, 3).tolist()} | τ {np.round(tT, 3).tolist()}')

    # ---- pseudo-labels for the whole pool, and their quality where labels exist
    qual = np.zeros((nc, nc + 1), np.int64)              # gt × (label or ignore)
    for i, (s, f) in enumerate([] if a.skip_pl else sorted(pool.items())):
        pf = out / 'pl' / f'{s}.npz'
        z = np.load(f)
        if not pf.exists():
            np.savez_compressed(pf, y=pseudo_label(z['logits'].astype(np.float32), wT, tT, bg))
        y = np.load(pf)['y']; gt = z['gt'].astype(np.int64); m = gt > 0
        qual += np.bincount((gt[m] - 1) * (nc + 1) + np.minimum(y[m], nc),
                            minlength=nc * (nc + 1)).reshape(nc, nc + 1)
        if (i + 1) % 250 == 0 or i + 1 == len(pool):
            log(f'  pseudo-labels {i + 1}/{len(pool)}')
    cov = 1 - qual[:, nc].sum() / qual.sum() if qual.sum() else float('nan')
    acc = np.trace(qual[:, :nc]) / qual[:, :nc].sum() if qual[:, :nc].sum() else float('nan')
    log(f'pseudo-labels: coverage {cov:.1%}, accuracy where labelled {acc:.1%} (diagnostic, labels used)')

    def _gt(f):
        g = np.load(f)['gt'].astype(np.int64)
        return np.where(g > 0, g - 1, IGNORE).astype(np.uint8)

    def pl_label(s):
        return lambda: np.load(out / 'pl' / f'{s}.npz')['y']

    res = []
    for seed in a.seeds:
        rh = np.random.default_rng(1000 + seed)
        perm = rh.permutation(len(cal))
        halves = [sorted(cal[i] for i in perm[: len(cal) // 2]), sorted(cal[i] for i in perm[len(cal) // 2:])]
        specs = {} if a.skip_pl else {'PL': [(imgs[s], pl_label(s)) for s in sorted(pool)]}
        specs |= {'SUPa': [(imgs[s], (lambda f: lambda: _gt(f))(cal_files[s])) for s in halves[0]],
                  'SUPb': [(imgs[s], (lambda f: lambda: _gt(f))(cal_files[s])) for s in halves[1]]}
        models = {}
        for arm, items in specs.items():
            ck = out / 'models' / f'{arm}_s{seed}.pt'
            m = build_model(nc, a.arch, torch, pretrained=False)
            if ck.exists():
                m.load_state_dict(torch.load(ck, map_location='cpu'))
                m.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
                log(f'  seed {seed} {arm}: loaded {ck.name}')
            else:
                log(f'  seed {seed} {arm}: training on {len(items)} tiles, {a.iters} iters')
                m = train_student(items, nc, a, seed, torch, log)
                torch.save(m.state_dict(), ck)
            models[arm] = m

        # ---- calibration-pixel student log-probs (SUP cross-fitted)
        kinds = ('SUP',) if a.skip_pl else ('PL', 'SUP')
        Lp = {k: [] for k in kinds}
        for s in sel:
            if 'PL' in Lp:
                Lp['PL'].append(predict_logp(models['PL'], imgs[s], torch, shapes[s]).reshape(nc, -1)[:, sel[s]].T)
            other = models['SUPb'] if s in halves[0] else models['SUPa']
            Lp['SUP'].append(predict_logp(other, imgs[s], torch, shapes[s]).reshape(nc, -1)[:, sel[s]].T)
        Lp = {k: np.concatenate(v).astype(np.float32) for k, v in Lp.items()}
        fus, fits = {}, {}
        for k in kinds:
            best = None
            for al in ALPHAS:
                w, t, ob = (wT, tT, objT) if al == 0 else fit_rule(Sc, Lp[k], Gc, al, bg, nc)
                fits[(k, al)] = (w, t)
                log(f'  seed {seed} fuse {k} α={al}: calibration objective {ob:.2f}')
                if best is None or ob > best[3] + 1e-9:
                    best = (al, w, t, ob)
            fus[k] = best
            log(f'  seed {seed} {k}: chose α={best[0]}')
        adapt = None
        if a.adaptive and 'SUP' in Lp:
            from student_analysis import conf_gain, agreement, fit_agreement_table, decide
            gC = conf_gain(Sc, Lp['SUP'])
            cw = None
            for al in ALPHAS:
                w, t, ob = (wT, tT, objT) if al == 0 else fit_rule(Sc, gC * Lp['SUP'], Gc, al, bg, nc)
                if cw is None or ob > cw[3] + 1e-9:
                    cw = (al, w, t, ob)
            log(f'  seed {seed} CW (confidence-weighted): chose α={cw[0]}, calibration objective {cw[3]:.2f}')
            # FS+: the deployed α OR the student alone, whichever scores better on calibration
            gsel = Gc.astype(np.int64) - 1
            Css = np.bincount(gsel * nc + Lp['SUP'].argmax(1), minlength=nc * nc).reshape(nc, nc)
            ob_ss = scores(Css, bg)[1]
            fsplus = 'SS' if ob_ss > fus['SUP'][3] + 1e-9 else f'a={fus["SUP"][0]:g}'
            log(f'  seed {seed} FS+: student alone {ob_ss:.2f} vs FS {fus["SUP"][3]:.2f} on calibration -> {fsplus}')
            # AG: per-tile option from tile agreement, fitted on calibration tiles
            tid = np.concatenate([np.full(len(sel[s_]), i) for i, s_ in enumerate(sel)])
            T = len(sel)
            names_ = [f'a={al:g}' for al in ALPHAS] + ['SS']
            corr = np.zeros((T, len(names_)), np.int64)
            realc = gsel != bg
            for j, al in enumerate(ALPHAS):
                w, t = fits[('SUP', al)]
                lab = decide(Sc, Lp['SUP'], w, al, t, bg, NBINS)
                corr[:, j] = np.bincount(tid[(lab == gsel) & realc], minlength=T)
            corr[:, -1] = np.bincount(tid[(Lp['SUP'].argmax(1) == gsel) & realc], minlength=T)
            off = np.concatenate([[0], np.cumsum([len(sel[s_]) for s_ in sel])])
            r_t = np.array([agreement(Sc[off[i]:off[i + 1]], Lp['SUP'][off[i]:off[i + 1]], wT)
                            for i in range(T)])
            table = fit_agreement_table(r_t, corr, names_, f'a={fus["SUP"][0]:g}')
            log(f'  seed {seed} AG: agreement quartile edges {np.round(table["edges"], 3).tolist()} '
                f'-> options {table["pick"]}')
            adapt = dict(cw=cw, fsplus=fsplus, table=table)

        # ---- evaluation pass, exact over every labelled pixel
        Hs = {k: np.zeros((nc, nc, NBINS), np.int64) for k in ('A', 'C', 'FP', 'FS')
              if not (a.skip_pl and k == 'FP')}
        Cs = {k: np.zeros((nc, nc), np.int64) for k in ('SP', 'SS') if not (a.skip_pl and k == 'SP')}
        ones = np.ones(nc)
        an = None
        if a.analysis:
            from student_analysis import Analysis
            opts = {'A': (ones, np.full(nc, a.tau), 0, None), 'C': (wT, tT, 0, None),
                    'FS': (fus['SUP'][1], fus['SUP'][2], fus['SUP'][0], 'SUP'),
                    'SS': (None, None, None, 'student')}
            if 'PL' in fus:
                opts['FP'] = (fus['PL'][1], fus['PL'][2], fus['PL'][0], 'PL')
            grid = []
            for al in ALPHAS:
                nm = f'a={al:g}'
                opts[nm] = (*fits[('SUP', al)], al, 'SUP' if al else None)
                grid.append(nm)
            dep = f'a={fus["SUP"][0]:g}'
            ad = None
            if adapt is not None:
                opts['CW'] = (adapt['cw'][1], adapt['cw'][2], adapt['cw'][0], 'CW' if adapt['cw'][0] else None)
                opts['FS+'] = opts[adapt['fsplus']]
                ad = dict(table=adapt['table'], w=wT)
            an = Analysis(nc, bg, NBINS, opts, grid + ['SS'], dep, adaptive=ad)
        for i, s in enumerate(ev):
            z = np.load(ev_files[s])
            gt = z['gt'].astype(np.int64); m = gt > 0
            if not m.any():
                continue
            S = z['logits'].astype(np.float32).reshape(nc, -1)[:, m.ravel()].T
            G = gt[m].astype(np.int32)
            lp = None if a.skip_pl else \
                predict_logp(models['PL'], imgs[s], torch, gt.shape).reshape(nc, -1)[:, m.ravel()].T
            pa = np.exp(predict_logp(models['SUPa'], imgs[s], torch, gt.shape).reshape(nc, -1)[:, m.ravel()].T)
            pb = np.exp(predict_logp(models['SUPb'], imgs[s], torch, gt.shape).reshape(nc, -1)[:, m.ravel()].T)
            ls = np.log(np.maximum((pa + pb) / 2, 1e-12)).astype(np.float32)
            Hs['A'] += hist_split(S, None, G, ones, 0, nc, NBINS)
            Hs['C'] += hist_split(S, None, G, wT, 0, nc, NBINS)
            if lp is not None:
                Hs['FP'] += hist_split(S, lp, G, fus['PL'][1], fus['PL'][0], nc, NBINS)
            Hs['FS'] += hist_split(S, ls, G, fus['SUP'][1], fus['SUP'][0], nc, NBINS)
            if lp is not None:
                Cs['SP'] += np.bincount((G - 1) * nc + lp.argmax(1), minlength=nc * nc).reshape(nc, nc)
            Cs['SS'] += np.bincount((G - 1) * nc + ls.argmax(1), minlength=nc * nc).reshape(nc, nc)
            if an is not None:
                an.add_tile(S, G, ls, lp)
            if (i + 1) % 250 == 0 or i + 1 == len(ev):
                log(f'  seed {seed} eval {i + 1}/{len(ev)}')
        taus = {'A': np.full(nc, a.tau), 'C': tT, 'FS': fus['SUP'][2]}
        if 'PL' in fus:
            taus['FP'] = fus['PL'][2]
        r = {'seed': seed, 'alpha_PL': fus['PL'][0] if 'PL' in fus else None, 'alpha_SUP': fus['SUP'][0]}
        for k, H in Hs.items():
            Cm = confusion_at(H, taus[k], bg, NBINS)
            fu, rl, v = scores(Cm, bg)
            r[k] = dict(full=fu, real=rl, pc=[float(x) for x in v], discard=discard_rate(Cm, bg))
        for k, Cm in Cs.items():
            fu, rl, v = scores(Cm, bg)
            r[k] = dict(full=fu, real=rl, pc=[float(x) for x in v])
        log(f'  seed {seed}: land cover ' + ' | '.join(f'{k} {r[k]["real"]:.2f}'
                                                     for k in ('A', 'C', 'FP', 'FS', 'SP', 'SS') if k in r))
        if an is not None:
            # ⛔ GATE: the per-pixel path must reproduce the histogram path exactly, or nothing
            # below describes the rule that was scored.
            for k in [k for k in ('A', 'C', 'FS', 'FP') if k in Hs]:
                ref = confusion_at(Hs[k], taus[k], bg, NBINS)
                if not np.array_equal(an.C[k][:, :ref.shape[1]], ref):
                    raise SystemExit(f'⛔ analysis gate: per-pixel {k} differs from the histogram '
                                     f'path by {int(np.abs(an.C[k][:, :ref.shape[1]] - ref).sum())} px; fatal')
            if not np.array_equal(an.C['SS'][:, :nc], Cs['SS']):
                raise SystemExit('⛔ analysis gate: per-pixel SS differs from the confusion path; fatal')
            ana = {'gate': 'per-pixel == histogram, exact', 'tiles': an.tiles,
                   'deployed_alpha': fus['SUP'][0],
                   'fixed': {k: scores(an.C[k], bg)[1] for k in grid},
                   'tile_oracle': scores(an.C['tile_oracle'], bg)[1],
                   'pixel_oracle': scores(an.C['pixel_oracle'], bg)[1],
                   'choice': {k: v for k, v in an.choice.items() if v},
                   'recovery': {x: an.recovery(x) for x in an.rec}}
            if adapt is not None:
                ana['adaptive'] = dict(
                    FS=r['FS']['real'], SS=r['SS']['real'], CW=scores(an.C['CW'], bg)[1],
                    FSplus=scores(an.C['FS+'], bg)[1], AG=scores(an.C['AG'], bg)[1],
                    AG_full=scores(an.C['AG'], bg)[0], cw_alpha=adapt['cw'][0], fsplus=adapt['fsplus'],
                    table=adapt['table'], ag_choice=an.ag_choice,
                    AG_pc=[float(x) for x in scores(an.C['AG'], bg)[2]])
                ad_ = ana['adaptive']
                log(f'  seed {seed} ADAPTIVE | FS {ad_["FS"]:.2f} | FS+ {ad_["FSplus"]:.2f} | CW {ad_["CW"]:.2f} '
                    f'| AG {ad_["AG"]:.2f} | SS {ad_["SS"]:.2f} | tile oracle {ana["tile_oracle"]:.2f} '
                    f'| AG tiles {an.ag_choice}')
            r['analysis'] = ana
            rc = ana['recovery']
            log(f'  seed {seed} ANALYSIS gate ✅ | FS {r["FS"]["real"]:.2f} SS {r["SS"]["real"]:.2f} | '
                f'best fixed α on eval {max(ana["fixed"].values()):.2f} | tile oracle {ana["tile_oracle"]:.2f} '
                f'| pixel oracle {ana["pixel_oracle"]:.2f} | tiles choose {ana["choice"]}')
            log(f'  seed {seed} RECOVERY vs A: ' + ' | '.join(
                f'{x} recovers {v["recovered"]:.2f}% of real px at {v["correct"]:.1f}% correct '
                f'({v["wrong_per_right"]:.2f} wrong/right), newly discards {v["newly"]:.2f}%'
                for x, v in rc.items()))
        res.append(r)
        if a.deploy_cfg_dir:
            write_deploy(a, out, seed, ev, nc, bg, LB.names, wT, tT, fus['SUP'], r, log)

    # ------------------------------------------------------------------ report
    arms = [k for k in ['A', 'C', 'FP', 'FS', 'SP', 'SS'] if k in res[0]]
    names = {'A': 'teacher, published τ', 'C': 'teacher + both levers (the method)',
             'FP': '⭐ C fused with PL student (label-free beyond the 200 tiles)',
             'FS': 'C fused with SUP student (200 labelled tiles, cross-fitted)',
             'SP': 'PL student alone', 'SS': 'SUP student alone'}

    def mean(k, met):
        return float(np.mean([r[k][met] for r in res]))

    def dlt(k, met):
        x = np.array([r[k][met] - r['C'][met] for r in res])
        return float(x.mean()), int((x > 0).sum())
    md = [f'# Student distillation under equal calibration — {a.name}\n',
          f'- {len(cal)} labelled calibration tiles · {len(ev)} evaluation tiles · PL pool {len(pool)} · '
          f'published τ {a.tau} · student {a.arch}, {a.iters} iters, batch {a.batch}, seeds {a.seeds}',
          f'- pseudo-labels: coverage **{cov:.1%}**, accuracy where labelled **{acc:.1%}**',
          f'- fitted α: PL {[r["alpha_PL"] for r in res]}, SUP {[r["alpha_SUP"] for r in res]}\n',
          '| arm | what | land cover | Δ vs C | seeds > C | full | Δ vs C | real px discarded |',
          '|---|---|---|---|---|---|---|---|']
    for k in arms:
        dr, pr = dlt(k, 'real'); df, _ = dlt(k, 'full')
        dc = f'{mean(k, "discard"):.2f}%' if 'discard' in res[0][k] else '— (no threshold)'
        md.append(f'| **{k}** | {names[k]} | {mean(k, "real"):.2f} | **{dr:+.2f}** | {pr}/{len(res)} | '
                  f'{mean(k, "full"):.2f} | {df:+.2f} | {dc} |')
    md += ['\n## Per-class IoU (mean over seeds)\n', '| class | ' + ' | '.join(arms) + ' |',
           '|---' * (len(arms) + 1) + '|']
    for c in range(nc):
        md.append(f'| {LB.names[c]}{" *(catch-all)*" if c == bg else ""} | '
                  + ' | '.join(f'{np.mean([r[k]["pc"][c] for r in res]):.2f}' for k in arms) + ' |')
    pq = qual[:, :nc].diagonal() / np.maximum(qual[:, :nc].sum(0), 1)
    md += ['\n## Pseudo-label precision per class (labels used, diagnostic)\n',
           '| class | precision | share of class pixels labelled |', '|---|---|---|']
    for c in range(nc):
        md.append(f'| {LB.names[c]} | {pq[c]:.1%} | {qual[c, :nc].sum() / max(qual[c].sum(), 1):.1%} |')
    if 'analysis' in res[0]:
        A_ = [r['analysis'] for r in res]
        mn = lambda f: float(np.mean([f(x) for x in A_]))          # noqa: E731
        md += ['\n## Recovery precision (evaluation tiles; vs rung A, real-class pixels)\n',
               '| rule | discard A | discard rule | recovered | of which correct | wrong per right | newly discarded |',
               '|---|---|---|---|---|---|---|']
        for x in A_[0]['recovery']:
            md.append(f'| {x} | ' + ' | '.join(
                f'{mn(lambda q: q["recovery"][x][k]):.2f}{u}' for k, u in
                (('discard_A', '%'), ('discard_X', '%'), ('recovered', '%'), ('correct', '%'),
                 ('wrong_per_right', ''), ('newly', '%'))) + ' |')
        md += ['\n## Adaptive-fusion ceiling (land cover; oracles PEEK at the labels)\n',
               '| rule | land cover | Δ vs deployed FS |', '|---|---|---|']
        fs = mean('FS', 'real')
        for nm in A_[0]['fixed']:
            md.append(f'| fixed {nm} (its own fitted w, τ) | {mn(lambda q: q["fixed"][nm]):.2f} | '
                      f'{mn(lambda q: q["fixed"][nm]) - fs:+.2f} |')
        md += [f'| student alone (SS) | {mean("SS", "real"):.2f} | {mean("SS", "real") - fs:+.2f} |',
               f'| ⛔ tile oracle (best option per tile) | {mn(lambda q: q["tile_oracle"]):.2f} | '
               f'{mn(lambda q: q["tile_oracle"]) - fs:+.2f} |',
               f'| ⛔ pixel oracle (C, SS or FS right) | {mn(lambda q: q["pixel_oracle"]):.2f} | '
               f'{mn(lambda q: q["pixel_oracle"]) - fs:+.2f} |',
               f'\n- deployed α {[q["deployed_alpha"] for q in A_]}; tile-oracle choices {[q["choice"] for q in A_]}']
    text = '\n'.join(md)
    log('\n' + text)
    if a.md:
        Path(a.md).expanduser().parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).expanduser().write_text(text)
    summ = dict(name=a.name, classes=LB.names, bg=bg, calib=len(cal), eval=len(ev), pl_cov=float(cov),
                pl_acc=float(acc), seeds=res,
                summary={k: dict(real=mean(k, 'real'), full=mean(k, 'full'),
                                 d_real=dlt(k, 'real')[0], d_full=dlt(k, 'full')[0],
                                 pos=dlt(k, 'real')[1],
                                 **({'discard': mean(k, 'discard')} if 'discard' in res[0][k] else {}))
                         for k in arms})
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(summ, indent=1))
    S_ = summ['summary']
    log(f'SUMMARY | {a.name} | C {S_["C"]["real"]:.2f} | ' + ' | '.join(
        f'{k} {S_[k]["d_real"]:+.2f} ({S_[k]["pos"]}/{len(res)})' for k in ('A', 'FP', 'FS', 'SP', 'SS') if k in S_)
        + f' | α PL {[r["alpha_PL"] for r in res]} SUP {[r["alpha_SUP"] for r in res]}')
    if 'analysis' in res[0]:
        A_ = [r['analysis'] for r in res]
        mn = lambda f: float(np.mean([f(x) for x in A_]))          # noqa: E731
        if 'adaptive' in A_[0]:
            summ['adaptive'] = {k: mn(lambda q: q['adaptive'][k]) for k in ('FS', 'SS', 'CW', 'FSplus', 'AG', 'AG_full')}
            summ['adaptive']['tile_oracle'] = mn(lambda q: q['tile_oracle'])
            summ['adaptive']['best_fixed'] = mn(lambda q: max(q['fixed'].values()))
            sa_ = summ['adaptive']
            log(f'ADAPTIVE | FS {sa_["FS"]:.2f} | FS+ {sa_["FSplus"]:.2f} | CW {sa_["CW"]:.2f} | AG {sa_["AG"]:.2f} '
                f'| SS {sa_["SS"]:.2f} | best fixed {sa_["best_fixed"]:.2f} | tile oracle {sa_["tile_oracle"]:.2f}')
        summ['analysis'] = dict(
            best_fixed=mn(lambda q: max(q['fixed'].values())), tile_oracle=mn(lambda q: q['tile_oracle']),
            pixel_oracle=mn(lambda q: q['pixel_oracle']),
            recovery={x: {k: mn(lambda q: q['recovery'][x][k]) for k in A_[0]['recovery'][x]}
                      for x in A_[0]['recovery']})
        if a.json:
            Path(a.json).expanduser().write_text(json.dumps(summ, indent=1))
        sa = summ['analysis']
        log(f'ANALYSIS | FS {S_["FS"]["real"]:.2f} | SS {S_["SS"]["real"]:.2f} | best fixed α {sa["best_fixed"]:.2f} | '
            f'tile oracle {sa["tile_oracle"]:.2f} | pixel oracle {sa["pixel_oracle"]:.2f} | recovery: ' + ' | '.join(
                f'{x} {v["recovered"]:.2f}% at {v["correct"]:.1f}% correct, newly {v["newly"]:.2f}%'
                for x, v in sa['recovery'].items()))
    log('DISCARD | real-class px to the discard target: ' + ' | '.join(
        f'{k} {S_[k]["discard"]:.2f}%' for k in ('A', 'C', 'FP', 'FS') if k in S_ and 'discard' in S_[k]))


if __name__ == '__main__':
    main()
