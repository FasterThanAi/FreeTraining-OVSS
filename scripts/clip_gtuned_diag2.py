"""Second step of the G-tuned diagnosis: which classes carry the miss, and are their scale and threshold determined by the 25
labelled tiles? GPU once (unadapted scores), then CPU refits. Diagnostic only.
    cd ~/SegEarth-OV && python ~/fable-ovss/scripts/clip_gtuned_diag2.py --dataset dlrsd --draw 1 --tmp DIR --out F.json"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def refit(job):
    from student_distill import fit_rule
    f, seed, sd, nc, bg = job
    z = np.load(f)
    X = z['X'] if not seed else (z['X'] + np.random.default_rng(seed).normal(0, sd, z['X'].shape)).astype(np.float16).astype(np.float32)
    w, t, o = fit_rule(X, None, z['g'], 0.0, bg, nc)
    return np.asarray(w, float), np.asarray(t, float), float(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='dlrsd')
    ap.add_argument('--draw', type=int, default=1)
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import clip_adapt as ca
    import prompt_stageb as sb
    M = ca.Clip(a.dataset)
    S = ca.draw_sel(a.dataset, a.draw, M)
    nc, bg, real, cl = S['nc'], S['bg'], S['real'], S['rec']['classes']
    cn = sb.cal_subset(S, 25)
    G = {s: ca.gt_of(S, s, True) for s in cn}
    idx = ca.cal_index(G, cn, a.draw, 25)
    g = np.concatenate([G[s].ravel()[idx[s]] for s in cn if s in idx]).astype(np.int32)
    X = np.concatenate([M.score(ca.img_fn(a.dataset, True)(s), S['grid'], {'P': None})['P'].reshape(nc, -1)[:, idx[s]].T for s in cn if s in idx]).astype(np.float32)
    f = Path(a.tmp) / 'cal.npz'
    np.savez(f, X=X, g=g)
    E = [(M.score(ca.img_fn(a.dataset, False)(s), S['grid'], {'P': None})['P'], ca.gt_of(S, s)) for s in S['ev300']]
    print('scored', flush=True)
    del M
    jobs = [(str(f), 0, 0., nc, bg)] + [(str(f), i, sd, nc, bg) for sd in (.0003, .001) for i in range(1, 13)]
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(refit, jobs))
    z = np.load(ca.REC_K / ('K_%s_d%d.npz' % (a.dataset, a.draw)))['K_C'].sum(0)
    n25 = np.bincount(g - 1, minlength=nc)
    C = [sum(ca.fused(L, gt, None, (0.0, w, t, o), bg, nc) for L, gt in E) for w, t, o in R]
    I = np.array([sb.iou_batch(c[None].astype(float))[0] for c in C])
    rec = sb.iou_batch(z[None].astype(float))[0]
    W, T = np.array([r[0] for r in R]), np.array([r[1] for r in R])
    land = [sb.land_of(c, real) for c in C]
    print('record %.2f, ours %.2f; objective %.3f..%.3f' % (sb.land_of(z, real), land[0], min(r[2] for r in R), max(r[2] for r in R)))
    print('land-cover over refits: noise 0.0003 %.2f..%.2f, noise 0.001 %.2f..%.2f' % (min(land[1:13]), max(land[1:13]), min(land[13:]), max(land[13:])))
    print('class            pixels in 25  IoU record  ours   refits min..max   scale min..max   threshold min..max')
    for c in range(nc):
        print('%-16s %8d  %8.2f %8.2f   %5.1f..%5.1f   %5.2f..%5.2f   %.3f..%.3f' % (cl[c], n25[c], rec[c], I[0, c], I[:, c].min(), I[:, c].max(),
                                                                                    W[:, c].min(), W[:, c].max(), T[:, c].min(), T[:, c].max()))
    Path(a.out).expanduser().write_text(json.dumps(dict(record=sb.land_of(z, real), land=land, objective=[r[2] for r in R], classes=cl, pixels=n25.tolist(),
                                                        iou_record=rec.tolist(), iou=I.tolist(), w=W.tolist(), tau=T.tolist()), indent=1))
    print('DIAG2 DONE')


if __name__ == '__main__':
    main()
