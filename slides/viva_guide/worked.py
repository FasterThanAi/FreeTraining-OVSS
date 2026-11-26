"""Worked example for the viva guide: real LoveDA scores from the recorded SegEarth-OV3 cache.
Reads ~/outputs/loveda_full_all/cache (published SegEarth-OV3, all 7 class scores per pixel), CPU only.
1. Gate: refit per-class tau on the 200 calibration tiles (the 1669 val tiles minus ~/splits/loveda_heldout.txt)
   and compare with the recorded deployed vector [.19 .675 .175 .375 .41 .565] (tau_deploy.md, seed 0).
2. With the recorded fold-mean scale vector (ARGMAX_SCALING_RESULTS.md), refit tau given the scale.
3. Pick one held-out rural tile rich in water; write image / GT / three label maps, per-class IoU, example pixels.
"""
import json, os, sys
import numpy as np
from PIL import Image

C = os.path.expanduser('~/outputs/loveda_full_all/cache')
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
names = ['background', 'building', 'road', 'water', 'barren', 'forest', 'agricultural']
PUB = 0.5
TAU_REC = [0.5, 0.190, 0.675, 0.175, 0.375, 0.410, 0.565]
W_REC = np.array([0.41, 0.59, 0.98, 2.55, 1.07, 1.54, 1.02], np.float32)
held = [l.strip() for l in open(os.path.expanduser('~/splits/loveda_heldout.txt')) if l.strip()]
allt = sorted(f[:-4] for f in os.listdir(C) if f.endswith('.npz'))
cal = sorted(set(allt) - set(held))
print('tiles', len(allt), 'held', len(held), 'cal', len(cal))
NB = 200
rng = np.random.default_rng(0)


def load(t):
    z = np.load(f'{C}/{t}.npz')
    return z['logits'].astype(np.float32), z['gt'].astype(np.int64) - 1  # -1 = no data


def hist(tiles, w, npx=40000):
    """H[c_true(0..6 or 7 for none), c_won, bin] and K[c] (true pixel counts)."""
    H = np.zeros((7, 7, NB + 1), np.int64)
    for t in tiles:
        L, g = load(t)
        L = L.reshape(7, -1); g = g.reshape(-1)
        idx = rng.choice(g.size, npx, replace=False)
        L = L[:, idx]; g = g[idx]
        m = g >= 0
        L = L[:, m]; g = g[m]
        won = (L * w[:, None]).argmax(0)
        s = L[won, np.arange(won.size)]
        b = np.clip(np.rint(s * NB).astype(int), 0, NB)
        np.add.at(H, (g, won, b), 1)
    return H


def fit_tau(H):
    tau = [PUB]
    K = H.sum((1, 2))
    for c in range(1, 7):
        best = (-1, None)
        for k in range(NB + 1):  # keep pixels with bin >= k
            N = H[:, c, k:].sum(); TP = H[c, c, k:].sum()
            iou = TP / (N + K[c] - TP) if (N + K[c] - TP) else 0
            if iou > best[0] + 1e-12:
                best = (iou, k / NB)
        tau.append(best[1])
    return tau


H1 = hist(cal, np.ones(7, np.float32))
tau_b = fit_tau(H1)
print('refit tau (no scale):', tau_b, 'recorded:', TAU_REC)
H2 = hist(cal, W_REC)
tau_c = fit_tau(H2)
print('refit tau given scale:', tau_c)


def rule(L, w, tau):
    won = (L * w[:, None, None]).argmax(0)
    s = np.take_along_axis(L, won[None], 0)[0]
    t = np.array(tau, np.float32)[won]
    out = np.where(s >= t, won, 0)
    return out, won, s


def ious(p, g):
    r = {}
    for c in range(7):
        m = g >= 0
        tp = ((p == c) & (g == c) & m).sum(); u = (((p == c) | (g == c)) & m).sum()
        r[names[c]] = None if (g == c).sum() == 0 else round(100 * tp / u, 2)
    return r


# choose a held-out tile (rural or urban) that shows both effects; stated as chosen in the guide
TAU_FIX = None
cand = []
for t in held:
    L, g = load(t)
    land = [c for c in range(1, 7) if (g == c).mean() > 0.03]
    if 3 not in land or len(land) < 4:
        continue
    a, _, _ = rule(L, np.ones(7, np.float32), [PUB] * 7)
    b, _, _ = rule(L, np.ones(7, np.float32), tau_b)
    c_, _, _ = rule(L, W_REC, tau_c)
    def lm(p):
        v = [x for k, x in ious(p, g).items() if k != 'background' and x is not None]
        return float(np.mean(v))
    cand.append((lm(b) - lm(a), lm(c_) - lm(b), t, len(land)))
good = [x for x in cand if x[0] > 2 and x[1] > 2]
print('n cand', len(cand), 'n both', len(good))
good.sort(key=lambda x: min(x[0], x[1]), reverse=True)
print(good[:10])
cand = [(0, 0, x[2], 0) for x in good]
t = cand[0][2]
L, g = load(t)
one = np.ones(7, np.float32)
A, wonA, sA = rule(L, one, [PUB] * 7)
B, _, _ = rule(L, one, tau_b)
Cm, wonC, sC = rule(L, W_REC, tau_c)
pal = np.array([[255, 255, 255], [255, 0, 0], [255, 255, 0], [0, 0, 255], [159, 129, 183], [0, 255, 0],
                [255, 195, 128]], np.uint8)
img = Image.open(f'/home/priyanshu/data/loveda/img_dir/val/{t}.png').convert('RGB')
img.resize((512, 512)).save(f'{OUT}/tile_img.png')
gv = np.where(g >= 0, g, 0)
for nm, arr in [('tile_gt', gv), ('tile_A', A), ('tile_B', B), ('tile_C', Cm)]:
    im = pal[arr]
    im[g < 0] = [0, 0, 0] if nm == 'tile_gt' else im[g < 0]
    Image.fromarray(im).resize((512, 512), Image.NEAREST).save(f'{OUT}/{nm}.png')


def summ(p):
    m = g >= 0
    land = m & (g > 0)
    return dict(iou=ious(p, g),
                silent_land=round(100 * ((p == 0) & land).sum() / land.sum(), 2),
                wrong_land=round(100 * ((p != 0) & (p != g) & land).sum() / land.sum(), 2),
                correct_land=round(100 * ((p == g) & land).sum() / land.sum(), 2))


res = dict(tile=t, tau_recorded=TAU_REC, tau_refit=tau_b, scale=W_REC.tolist(), tau_given_scale=tau_c,
           gt_share={names[c]: round(100 * (g == c).sum() / (g >= 0).sum(), 2) for c in range(7)},
           A=summ(A), B=summ(B), C=summ(Cm))
for k in 'ABC':
    ii = [v for kk, v in res[k]['iou'].items() if kk != 'background' and v is not None]
    res[k]['land_mIoU_tile'] = round(float(np.mean(ii)), 2)

# example pixels
ex = {}
Lf = L.reshape(7, -1); gf = g.reshape(-1); Af = A.reshape(-1); Bf = B.reshape(-1); Cf = Cm.reshape(-1)
H_, W_ = g.shape


def pick(mask, key):
    ids = np.flatnonzero(mask)
    if ids.size:
        i = int(ids[rng.integers(ids.size)])
        ex[key] = dict(row=i // W_, col=i % W_, truth=names[gf[i]],
                       scores={names[c]: round(float(Lf[c, i]), 3) for c in range(7)},
                       scaled={names[c]: round(float(Lf[c, i] * W_REC[c]), 3) for c in range(7)},
                       A=names[Af[i]], B=names[Bf[i]], C=names[Cf[i]])
        ex[key]['count_in_tile'] = int(mask.sum())


pick((gf == 3) & (Af == 0) & (Bf == 3), 'water_saved_by_threshold')
pick((gf == 3) & (Bf != 3) & (Bf != 0) & (Cf == 3), 'water_saved_by_scale')
pick((gf == 6) & (Af == 6) & (Bf == 6), 'agri_correct_unchanged')
pick((gf != 3) & (gf >= 0) & (Af == 0) & (Bf == 3), 'water_wrongly_added')
pick((gf == 5) & (Bf == 6) & (Cf == 5), 'forest_saved_by_scale')
res['pixels'] = ex
# share of all pixels of the tile in each transition
res['transitions'] = {
    'bg_to_correct_A_to_B': int(((Af == 0) & (Bf == gf) & (gf > 0)).sum()),
    'bg_to_wrong_A_to_B': int(((Af == 0) & (Bf != gf) & (Bf != 0) & (gf >= 0)).sum()),
    'correct_to_bg_A_to_B': int(((Af == gf) & (gf > 0) & (Bf == 0)).sum()),
    'pixels_valid': int((gf >= 0).sum())}
json.dump(res, open(f'{OUT}/worked.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
