"""Why the tuned rule misses its record (gate G-tuned): is it the scores, the pixels, or the fit? Labelled tiles are scored by
this run's code and by the published segmentor; the rule is fitted on each; both rules and the recorded one are applied to the
same evaluation scores. Diagnostic only: nothing is chosen here.
    cd ~/SegEarth-OV && python ~/fable-ovss/scripts/clip_gtuned_diag.py --dataset dlrsd --draw 1 --out results.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clip_adapt as ca       # noqa: E402
import prompt_stageb as sb    # noqa: E402
import prompt_stagec as sc    # noqa: E402
from student_distill import fit_rule   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='dlrsd')
ap.add_argument('--draw', type=int, default=1)
ap.add_argument('--out', required=True)
a = ap.parse_args()
M = ca.Clip(a.dataset)
S = ca.draw_sel(a.dataset, a.draw, M)
nc, bg, real, d = S['nc'], S['bg'], S['real'], a.draw
cn, im, ie = sb.cal_subset(S, 25), ca.img_fn(a.dataset, True), ca.img_fn(a.dataset, False)
G = {s: ca.gt_of(S, s, True) for s in cn}
idx = ca.cal_index(G, cn, d, 25)
g = np.concatenate([G[s].ravel()[idx[s]] for s in cn if s in idx]).astype(np.int32)
px = lambda L, s: L.reshape(nc, -1)[:, idx[s]].T.astype(np.float32)   # noqa: E731
ours = np.concatenate([px(M.score(im(s), S['grid'], {'P': None})['P'], s) for s in cn if s in idx])
pub = np.concatenate([px(M.published(im(s), S['grid']), s) for s in cn if s in idx])
z = np.load(ca.REC_K / ('K_%s_d%d.npz' % (a.dataset, d)))
rec = json.loads(str(z['meta']))
print('record meta keys', list(rec), {k: (list(v) if isinstance(v, dict) else type(v).__name__) for k, v in rec.items()})
R = dict(ours=fit_rule(ours, None, g, 0.0, bg, nc), published=fit_rule(pub, None, g, 0.0, bg, nc))
for i in range(4):          # the fit under score changes of the size of the float16 rounding between the two routes
    r = np.random.default_rng(i)
    R['noise%d' % i] = fit_rule((ours + r.normal(0, float(np.abs(ours - pub).std()), ours.shape)).astype(np.float32), None, g, 0.0, bg, nc)
par = rec.get('params', rec.get('rule', {}))
C = {k: 0 for k in R}
for s in S['ev300']:
    L, gt = M.score(ie(s), S['grid'], {'P': None})['P'], ca.gt_of(S, s)
    for k, (w, t, o) in R.items():
        C[k] = C[k] + ca.fused(L, gt, None, (0.0, w, t, o), bg, nc)
out = dict(dataset=a.dataset, draw=d, pixels=len(g), score_diff_mean=float(np.abs(ours - pub).mean()), score_diff_max=float(np.abs(ours - pub).max()),
           record=sb.land_of(z['K_C'].sum(0), real), rules={k: dict(land=sb.land_of(C[k].sum(0) if C[k].ndim == 3 else C[k], real), objective=float(o),
                                                                   w=np.asarray(w).tolist(), tau=np.asarray(t).tolist()) for k, (w, t, o) in R.items()})
Path(a.out).expanduser().write_text(json.dumps(out, indent=1))
print('pixels %d, score difference mean %.6f max %.4f, record %.2f' % (len(g), out['score_diff_mean'], out['score_diff_max'], out['record']))
for k, v in out['rules'].items():
    print('  %-10s objective on the 25 tiles %.4f  land-cover on evaluation %.2f' % (k, v['objective'], v['land']))
