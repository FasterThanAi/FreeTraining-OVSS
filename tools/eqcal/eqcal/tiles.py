"""The tile format, a writer for it, and a reader that also accepts SegEarth-style caches.

Native format: one directory per (method, dataset) holding

    meta.json      {"method": ..., "dataset": ..., "classes": [...], "tau": <published threshold>,
                    "catch_all": "<class name>" or null, "ignore_index": 255}
    <tile>.npz     scores  float16/32 (C, H, W)  the per-class scores the method's own argmax runs
                                                 over, in [0, 1], after any gating it applies
                   gt      int (H, W)            class index 0..C-1, ignore_index for unlabelled

The published decision this protocol assumes is the one every training-free OVSS pipeline in
SegEarth-OV's lineage uses: pred = argmax_c scores[c], then pred = catch-all where
scores[pred] < tau. With "catch_all": null, sub-threshold pixels go to an unscored sink.

Tile names matter only for scene grouping (--scene-re / --scene-block); keep the scene id in them.
"""
import json
from pathlib import Path

import numpy as np

META = 'meta.json'


def save_tile(out_dir, name, scores, gt, ignore_index=255):
    """Write one tile. scores: (C, H, W) in [0, 1]; gt: (H, W) class indices or ignore_index."""
    s = np.asarray(scores)
    g = np.asarray(gt)
    if s.ndim != 3 or g.shape != s.shape[1:]:
        raise ValueError(f'scores {s.shape} and gt {g.shape} do not match: need (C,H,W) and (H,W)')
    if s.min() < 0 or s.max() > 1:
        raise ValueError('scores must lie in [0, 1]: the threshold grid is over [0, 1]')
    bad = (g != ignore_index) & ((g < 0) | (g >= s.shape[0]))
    if bad.any():
        raise ValueError(f'{int(bad.sum())} gt pixels are neither a class index nor ignore_index')
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out_dir) / f'{name}.npz', scores=s.astype(np.float16),
                        gt=g.astype(np.int16))


def save_meta(out_dir, classes, tau, catch_all=None, method='', dataset='', ignore_index=255, **extra):
    if catch_all is not None and catch_all not in classes:
        raise ValueError(f'catch_all {catch_all!r} is not one of the classes')
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    m = dict(method=method, dataset=dataset, classes=list(classes), tau=float(tau),
             catch_all=catch_all, ignore_index=ignore_index, **extra)
    (Path(out_dir) / META).write_text(json.dumps(m, indent=1))


# Older caches carry no bg_idx; there the catch-all is located by name, as the paper's scripts do.
CATCH_ALL_ALIASES = ['background', 'clutter', 'unlabeled', 'unlabelled', 'void', 'ignore', 'other', 'misc']


def catch_all_index(classes, bg_idx, where):
    """The class index sub-threshold pixels go to: a catch-all found by name; else, where bg_idx
    points past the class list, an unscored sink; else refuse. Never guess (guessing made a real
    class the discard target once, and the tables still looked plausible)."""
    low = [c.lower() for c in classes]
    named = next((low.index(a) for a in CATCH_ALL_ALIASES if a in low), None)
    if named is not None:
        if bg_idx is not None and int(bg_idx) != named:
            raise SystemExit(f'{where}: bg_idx {bg_idx} in _meta.json but the catch-all `{classes[named]}` '
                             f'is class {named}; fatal')
        return named
    if bg_idx is not None and int(bg_idx) >= len(classes):
        return len(classes)
    raise SystemExit(f'{where}: no catch-all among {classes} and no sink bg_idx in _meta.json; fatal '
                     f'(the discard target is not derivable from the arrays)')


class TileSet:
    """Reads either format. Attributes: names (sorted stems), classes, nc, bg (catch-all index, or
    nc for a sink), tau, stride (pixel stride the files were written at), fmt."""

    def __init__(self, d, exclude_re=None):
        import re
        self.dir = Path(d).expanduser()
        files = sorted(self.dir.glob('*.npz'))
        if exclude_re:
            rx = re.compile(exclude_re)
            files = [f for f in files if not rx.search(f.stem)]
        if not files:
            raise SystemExit(f'no tiles (*.npz) under {self.dir}')
        self.files = {f.stem: f for f in files}
        self.names = sorted(self.files)
        z = np.load(files[0], allow_pickle=True)
        if (self.dir / META).is_file() and 'scores' in z.files:
            m = json.loads((self.dir / META).read_text())
            self.fmt, self.classes = 'native', [str(c) for c in m['classes']]
            self.nc = len(self.classes)
            ca = m.get('catch_all')
            self.bg = self.classes.index(ca) if ca is not None else self.nc
            self.tau = m.get('tau')
            self.ignore = int(m.get('ignore_index', 255))
            self.stride = int(m.get('stride', 1) or 1)
            self.method, self.dataset = m.get('method', ''), m.get('dataset', '')
        elif 'logits' in z.files:
            # SegEarth-OV3 / ConInfer caches written by this project (measure_discard_rate.py and
            # coninfer_cache.py with --cache-full): gt is 1-indexed with 0 = ignore, and _meta.json
            # carries bg_idx (0-based), the published prob_thd and the pixel stride.
            m = self.dir / '_meta.json'
            m = json.loads(m.read_text()) if m.is_file() else {}
            self.fmt = 'segearth'
            if 'classes' in z.files:
                self.classes = [str(c) for c in z['classes']]
            elif 'classes' in m:
                self.classes = [str(c) for c in m['classes']]
            else:
                raise SystemExit(f'{self.dir}: no class list in the tiles or _meta.json; fatal')
            self.nc = len(self.classes)
            self.bg = catch_all_index(self.classes, m.get('bg_idx'), self.dir)
            self.tau, self.ignore = m.get('prob_thd'), None
            self.stride = int(m.get('stride', 1) or 1)
            self.method, self.dataset = m.get('method', ''), m.get('dataset', '')
        else:
            raise SystemExit(f'{files[0]} is neither format: need `scores` + {META}, or `logits` + _meta.json')
        if self.bg > self.nc:
            raise SystemExit(f'catch-all index {self.bg} outside 0..{self.nc}; fatal')

    def load(self, name, k=1):
        """Labelled pixels of one tile on the grid arr[::k, ::k]: (S (n, nc) float32, G (n,) class+1,
        gt grid (h, w) with 0 = ignore, for hashing)."""
        z = np.load(self.files[name])
        if self.fmt == 'native':
            L = z['scores'][:, ::k, ::k].astype(np.float32)
            g = z['gt'][::k, ::k].astype(np.int32)
            gt = np.where((g == self.ignore) | (g < 0) | (g >= self.nc), 0, g + 1).astype(np.int32)
        else:
            L = z['logits'][:, ::k, ::k].astype(np.float32)
            gt = z['gt'][::k, ::k].astype(np.int32)
        if L.shape[0] != self.nc:
            raise SystemExit(f'{name}: {L.shape[0]} score channels for {self.nc} classes; fatal')
        m = gt > 0
        return L[:, m].T, gt[m], gt
