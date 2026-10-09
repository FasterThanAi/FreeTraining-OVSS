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
    def __init__(self, nc, bg, nbins, options, selectable, deployed):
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
            else:
                lab[k] = decide(S, ls if uses == 'SUP' else lp, w, alpha if uses else 0, tau,
                                self.bg, self.nbins)
        conf = {k: self._conf(g, v) for k, v in lab.items()}
        for k, c in conf.items():
            self.C[k] += c
        real = g != self.bg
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
