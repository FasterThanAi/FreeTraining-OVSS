"""Per-pixel analysis of the fused-student rule, for student_distill.py --analysis.

Two questions, answered on the evaluation tiles in one pass:

1. RECOVERY PRECISION. Of the real-class pixels the published pipeline (rung A) sends to the
   discard target, how many does a rule X (C, FS, FP) give back, and how many of those are
   right? Plus the pixels X newly discards. Same accounting as DISCARD_AFTER_RESULTS.md, where
   both levers recover at 79.2% correct and lowering the global τ at 36.6%.

2. THE ADAPTIVE-FUSION CEILING. The deployed rule uses ONE student weight α per dataset. What
   would choosing per TILE be worth, with perfect knowledge?
     fixed-α table   every α of the grid, each with its own fitted (w, τ), scored on evaluation
     tile oracle     each tile takes the option (any α of the grid, or the student alone) that
                     labels most of its real-class pixels correctly -- peeking at the labels
     pixel oracle    a pixel counts as right if C, the student or FS gets it right -- an upper
                     bound on ANY rule choosing between those three per pixel
   Both oracles PEEK; they bound what an adaptive method could reach, they are not methods.

Every decision replicates proto_head.hist_split + tau_oracle.confusion_at exactly (same dtypes,
same bin rule), and student_distill checks the A / C / FS confusions computed here against the
histogram path before any of this is reported.
"""
import numpy as np


def decide(S, Ls, w, alpha, tau, bg, nbins):
    """Final label per pixel (0..nc-1, or bg) under: argmax_c log s_c + log w_c + α·Ls_c,
    keep if the RAW winning score's bin clears τ of the winner. S (P, nc) float32."""
    lw = np.log(np.asarray(w, np.float64))
    L = np.log(np.maximum(S, 1e-12)) + lw                      # == hist_split
    if alpha:
        L = L + alpha * Ls
    pred = np.argmax(L, axis=1)
    conf = S[np.arange(len(S)), pred]
    b = np.clip((conf * nbins).astype(np.int32), 0, nbins - 1)
    edges = np.clip(np.rint(np.asarray(tau, float) * nbins).astype(int), 0, nbins)
    disc = (pred == bg) | (b < edges[np.minimum(pred, len(edges) - 1)])
    return np.where(disc, bg, pred)


class Analysis:
    def __init__(self, nc, bg, nbins, options, selectable, deployed, adaptive=None):
        """options: name -> (w, tau, alpha, uses) with uses in {None, 'SUP', 'PL'} or 'student'
        for the student alone. selectable: names the tile oracle may choose from. deployed: the
        option the tile oracle prefers on a tie (the fixed-α rule actually deployed)."""
        self.nc, self.bg, self.nbins = nc, bg, nbins
        self.npred = max(nc, bg + 1)
        self.opt = options
        self.sel = [deployed] + [s for s in selectable if s != deployed]
        self.C = {k: np.zeros((nc, self.npred), np.int64) for k in options}
        self.C['tile_oracle'] = np.zeros((nc, self.npred), np.int64)
        self.C['pixel_oracle'] = np.zeros((nc, self.npred), np.int64)
        self.choice = {k: 0 for k in self.sel}
        # adaptive = dict(table=..., w=...): AG picks an option per tile from its agreement
        self.adaptive = adaptive
        if adaptive:
            self.C['AG'] = np.zeros((nc, self.npred), np.int64)
            self.ag_choice = {}
        self.tiles = 0
        self.rec = {}                                           # per rule X: per-class counters

    def _conf(self, g, lab):
        return np.bincount(g * self.npred + lab, minlength=self.nc * self.npred).reshape(self.nc, self.npred)

    def add_tile(self, S, G, ls, lp=None):
        g = G.astype(np.int64) - 1
        lab = {}
        for k, (w, tau, alpha, uses) in self.opt.items():
            if uses == 'student':
                lab[k] = np.argmax(ls, axis=1)
            elif uses == 'CW':
                lab[k] = decide(S, conf_gain(S, ls) * ls, w, alpha, tau, self.bg, self.nbins)
            else:
                lab[k] = decide(S, ls if uses == 'SUP' else lp, w, alpha if uses else 0, tau,
                                self.bg, self.nbins)
        conf = {k: self._conf(g, v) for k, v in lab.items()}
        for k, c in conf.items():
            self.C[k] += c
        real = g != self.bg
        if self.adaptive:
            pick = apply_table(self.adaptive['table'], agreement(S, ls, self.adaptive['w']))
            self.C['AG'] += conf[pick]
            self.ag_choice[pick] = self.ag_choice.get(pick, 0) + 1
        best = max(self.sel, key=lambda k: (int(((lab[k] == g) & real).sum()), -self.sel.index(k)))
        self.C['tile_oracle'] += conf[best]
        self.choice[best] += 1
        self.tiles += 1
        right = (lab['C'] == g) | (lab['FS'] == g) | (lab['SS'] == g)
        self.C['pixel_oracle'] += self._conf(g, np.where(right, g, lab['FS']))
        dA = (lab['A'] == self.bg) & real
        for x in [k for k in ('C', 'FS', 'FP') if k in lab]:
            dX = (lab[x] == self.bg) & real
            rec = dA & ~dX
            r = self.rec.setdefault(x, dict(real=np.zeros(self.nc, np.int64), dA=np.zeros(self.nc, np.int64),
                                            dX=np.zeros(self.nc, np.int64), rec=np.zeros(self.nc, np.int64),
                                            ok=np.zeros(self.nc, np.int64), new=np.zeros(self.nc, np.int64)))
            for key, mask in (('real', real), ('dA', dA), ('dX', dX), ('rec', rec),
                              ('ok', rec & (lab[x] == g)), ('new', ~dA & dX)):
                r[key] += np.bincount(g[mask], minlength=self.nc)

    def recovery(self, x):
        r = self.rec[x]
        R, dA, dX, rec, ok, new = (int(r[k].sum()) for k in ('real', 'dA', 'dX', 'rec', 'ok', 'new'))
        assert dA - dX == rec - new, 'recovery accounting identity violated'
        return dict(discard_A=100.0 * dA / R, discard_X=100.0 * dX / R, recovered=100.0 * rec / R,
                    correct=100.0 * ok / max(rec, 1), newly=100.0 * new / R,
                    wrong_per_right=(rec - ok) / max(ok, 1))


# ------------------------------------------------------------------ the pre-registered adaptive rule
# prereg/predict_adaptive_fusion.md. Everything here is label-free AT INFERENCE; its few numbers
# are fitted on the same 200 calibration tiles as the levers, with cross-fitted student scores.

def conf_gain(S, ls):
    """CW, the confidence-weighted baseline: a per-pixel multiplier on the student term,
    g = 2·c_s / (c_s + c_t), where c = 1 − H/log(nc) is each model's normalised confidence
    (the teacher's scores renormalised to sum to one). g = 1 when both are equally sure,
    so CW with weight α reduces to FS with α where the models are equally confident."""
    nc = S.shape[1]
    p = np.exp(ls.astype(np.float64))
    cs = 1 - (-(p * ls).sum(1)) / np.log(nc)
    q = np.maximum(S.astype(np.float64), 1e-12)
    q = q / q.sum(1, keepdims=True)
    ct = 1 - (-(q * np.log(q)).sum(1)) / np.log(nc)
    return (2 * cs / np.maximum(cs + ct, 1e-12)).astype(np.float32)[:, None]


def agreement(S, ls, w):
    """AG's one tile feature: the share of pixels where calibrated SAM 3's argmax (lever 2,
    before any threshold) and the student's argmax name the same class. No labels."""
    a = np.argmax(np.log(np.maximum(S, 1e-12)) + np.log(np.asarray(w, np.float64)), axis=1)
    return float((a == np.argmax(ls, axis=1)).mean())


def fit_agreement_table(r_tiles, correct, names, deployed, nbins=4):
    """AG: quartile bins of tile agreement over the calibration tiles; in each bin, the option
    (an α of the grid, or the student alone) labelling most calibration pixels correctly.
    correct: (T, len(names)) correct real-class pixel counts per calibration tile. Ties go to
    the deployed α, so a bin with no signal falls back to FS."""
    edges = np.quantile(r_tiles, np.linspace(0, 1, nbins + 1)[1:-1]) if len(r_tiles) else np.array([])
    b = np.digitize(r_tiles, edges)
    order = [deployed] + [n for n in names if n != deployed]
    pick = []
    for k in range(nbins):
        tot = correct[b == k].sum(0) if (b == k).any() else np.zeros(len(names))
        pick.append(max(order, key=lambda n: (tot[names.index(n)], -order.index(n))))
    return dict(edges=[float(e) for e in edges], pick=pick)


def apply_table(table, r):
    return table['pick'][int(np.digitize([r], table['edges'])[0])]
