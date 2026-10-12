"""Which LoveDA classes exist in the other datasets, and how often?

For every source dataset and every LoveDA class (configs/crossdata_loveda.json maps the names):

  present      at least one labelled pixel of the class
  pixel share  % of the dataset's labelled pixels that map to the class
  tile freq    % of tiles with at least one pixel of it, and with at least 5% of the tile
  from         the dataset's own classes that map to it

plus each dataset's own classes with their shares, the share that is IGNORED (ambiguous classes,
never used for training), the ground size of a pixel, and the totals over all sources. With
--target-cache the same table is printed for LoveDA itself, as a DESCRIPTION of the test set only:
nothing from it is used for training or fitting.

Reads the ground truth stored in each SAM 3 cache (no images needed, except to report the pixel
ground size). CPU, minutes.

    python scripts/class_presence.py --map configs/crossdata_loveda.json \
        --source potsdam=~/outputs/potsdam_full/cache --source dlrsd=~/outputs/dlrsd_full/cache ... \
        --target-cache ~/outputs/loveda_full_all/cache --md out.md --json out.json --csv out.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from crossdata import IGNORE, Source, find_images, grid_gsd, load_map, parse_kv  # noqa: E402

BIG = 0.05          # "the class covers at least 5% of the tile"


def count(src, log):
    """per-tile pixel counts of every raw mask value: (tiles, n+1)."""
    n = len(src.names)
    stems = sorted(src.files)
    T = np.zeros((len(stems), n + 1), np.int64)
    for i, s in enumerate(stems):
        g = src.gt(s).astype(np.int64)
        if g.max() > n:
            raise SystemExit(f'{src.name} {s}: mask value {g.max()} > {n} classes; fatal')
        T[i] = np.bincount(g.ravel(), minlength=n + 1)
        if (i + 1) % 500 == 0 or i + 1 == len(stems):
            log(f'  {src.name}: {i + 1}/{len(stems)} tiles')
    return stems, T


def summarise(src, T, tgt):
    """-> dict with the native and target tables of one dataset."""
    n = len(src.names)
    lab = T[:, 1:]                                  # labelled pixels per native class
    tot = int(lab.sum())
    tile_px = lab.sum(1)
    native = []
    for i, nm in enumerate(src.names):
        c = lab[:, i]
        native.append(dict(name=nm, to=src.dest[nm], px=int(c.sum()),
                           share=100 * c.sum() / max(tot, 1),
                           tiles=100 * np.mean(c > 0)))
    target = []
    for k, t in enumerate(tgt):
        cols = [i for i, nm in enumerate(src.names) if src.dest[nm] == t]
        c = lab[:, cols].sum(1) if cols else np.zeros(len(T), np.int64)
        frac = c / np.maximum(tile_px, 1)
        target.append(dict(cls=t, present=bool(c.sum() > 0), px=int(c.sum()),
                           share=100 * c.sum() / max(tot, 1), tiles=100 * np.mean(c > 0),
                           tiles_big=100 * np.mean(frac >= BIG),
                           frm=[src.names[i] for i in cols]))
    ign = [i for i, nm in enumerate(src.names) if src.dest[nm] == 'ignore']
    ign_px = int(lab[:, ign].sum()) if ign else 0
    return dict(name=src.name, tiles=len(T), excluded=src.excluded, labelled_px=tot,
                nodata_px=int(T[:, 0].sum()), ignored_px=ign_px,
                ignored_share=100 * ign_px / max(tot, 1), native=native, target=target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--source', action='append', required=True, help='NAME=CACHE_DIR (repeatable)')
    ap.add_argument('--img', action='append', default=[],
                    help='NAME=IMAGE_DIR (optional; only used to report the pixel ground size)')
    ap.add_argument('--target-cache', default=None, help='LoveDA cache: describe the test set (not used for training)')
    ap.add_argument('--md'); ap.add_argument('--json'); ap.add_argument('--csv')
    a = ap.parse_args()
    cmap = load_map(a.map)
    tgt = cmap['target_classes']
    lines = []

    def log(s=''):
        print(s, flush=True)

    def out(s=''):
        print(s, flush=True); lines.append(s)

    srcs = {k: Source(k, v, cmap) for k, v in parse_kv(a.source, '--source').items()}
    imgs = parse_kv(a.img, '--img')
    res = {}
    for k, src in srcs.items():
        stems, T = count(src, log)
        r = summarise(src, T, tgt)
        if k in imgs and src.gsd is not None:
            sample = stems[:: max(1, len(stems) // 25)][:25]
            im = find_images(sample, imgs[k])
            g = [grid_gsd(src, s, im[s]) for s in sample]
            r['grid_gsd_m'] = float(np.median(g))
        r['native_gsd_m'] = src.gsd
        res[k] = r
    if a.target_cache:
        t = Source('loveda', [a.target_cache], cmap)
        if t.names != tgt:
            raise SystemExit(f'target cache classes {t.names} != map target_classes {tgt}; fatal')
        _, T = count(t, log)
        tres = summarise(t, T, tgt)
    else:
        tres = None

    names = list(res)
    out('# Which LoveDA classes exist in the source datasets')
    out('')
    out(f'Map: `{a.map}`. Shares are of each dataset\'s labelled pixels. Tile frequency: % of tiles '
        f'with ≥1 pixel of the class (and with ≥{BIG:.0%} of the tile).')
    out('')
    out('## The datasets')
    out('')
    out('| dataset | tiles | labelled pixels | ignored (ambiguous) | ground size of a pixel |')
    out('|---|---|---|---|---|')
    for k in names:
        r = res[k]
        g = (f"{r['grid_gsd_m']:.3f} m on the cache grid ({r['native_gsd_m']} m native)"
             if r.get('grid_gsd_m') else (f"{r['native_gsd_m']} m native" if r['native_gsd_m'] else '?'))
        ex = f" (+{r['excluded']} excluded)" if r['excluded'] else ''
        out(f"| {k} | {r['tiles']}{ex} | {r['labelled_px']:,} | {r['ignored_share']:.2f}% | {g} |")
    out('')
    out('## Each LoveDA class in each source')
    out('')
    out('Cell: present? · pixel share · tile frequency (≥5% of tile) · from which source classes.')
    out('')
    out('| LoveDA class | ' + ' | '.join(names) + ' | all sources | in how many |')
    out('|---|' + '---|' * len(names) + '---|---|')
    mapped_tot = sum(sum(t['px'] for t in res[k]['target']) for k in names)
    summary = {}
    for j, c in enumerate(tgt):
        cells, px, nsrc = [], 0, 0
        for k in names:
            t = res[k]['target'][j]
            px += t['px']; nsrc += t['present']
            if t['present']:
                cells.append(f"✅ {t['share']:.2f}% · {t['tiles']:.1f}% ({t['tiles_big']:.1f}%) · "
                             f"{', '.join(t['frm'])}")
            else:
                cells.append('⛔ absent')
        summary[c] = dict(px=px, share_of_training=100 * px / max(mapped_tot, 1), n_sources=nsrc,
                          sources=[k for k in names if res[k]['target'][j]['present']])
        out(f"| **{c}** | " + ' | '.join(cells) +
            f" | {px:,} px · {summary[c]['share_of_training']:.2f}% of training px | {nsrc} of {len(names)} |")
    out('')
    out('"% of training px" is the share among all pixels that are used for training (ignored pixels '
        'excluded), before the per-dataset balancing in the sampler.')
    seen = {nrow['name'] for k in names for nrow in res[k]['native']}
    approx = {k: v for k, v in cmap.get('approximate', {}).items() if k in seen}
    if approx:
        out('')
        out('⚠️ Approximate mappings: ' + '; '.join(f"`{k}`: {v}" for k, v in approx.items()))
    out('')
    out('## Each source\'s own classes')
    for k in names:
        out('')
        out(f'**{k}**')
        out('')
        out('| class | → LoveDA | pixels | share | tile frequency |')
        out('|---|---|---|---|---|')
        for nrow in res[k]['native']:
            out(f"| {nrow['name']} | {nrow['to']} | {nrow['px']:,} | {nrow['share']:.2f}% | {nrow['tiles']:.1f}% |")
    if tres:
        out('')
        out('## LoveDA itself — a description of the TEST set, never used for training or fitting')
        out('')
        out('| class | pixel share | tile frequency (≥5% of tile) |')
        out('|---|---|---|')
        for t in tres['target']:
            out(f"| {t['cls']} | {t['share']:.2f}% | {t['tiles']:.1f}% ({t['tiles_big']:.1f}%) |")
    absent = [c for c in tgt if summary[c]['n_sources'] == 0]
    out('')
    if absent:
        out(f'⛔ **Absent from every source: {", ".join(absent)}.** The student cannot learn these; on '
            f'LoveDA they are left to SAM 3 alone.')
    else:
        out('✅ Every LoveDA class has training pixels in at least one source.')
    rare = [c for c in tgt if summary[c]['n_sources'] == 1]
    if rare:
        out(f'⚠️ Present in only ONE source: {", ".join(rare)} '
            f'({", ".join(summary[c]["sources"][0] for c in rare)}). What the student learns about '
            f'these comes from a single sensor and region.')

    if a.md:
        Path(a.md).expanduser().write_text('\n'.join(lines) + '\n')
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(
            dict(map=a.map, target_classes=tgt, sources=res, summary=summary, target=tres), indent=1))
    if a.csv:
        rows = ['dataset,loveda_class,present,pixels,pixel_share_pct,tile_freq_pct,tile_freq_big_pct,from']
        for k in names:
            for t in res[k]['target']:
                rows.append(f"{k},{t['cls']},{int(t['present'])},{t['px']},{t['share']:.4f},"
                            f"{t['tiles']:.2f},{t['tiles_big']:.2f},{'|'.join(t['frm'])}")
        if tres:
            for t in tres['target']:
                rows.append(f"loveda(test),{t['cls']},{int(t['present'])},{t['px']},{t['share']:.4f},"
                            f"{t['tiles']:.2f},{t['tiles_big']:.2f},")
        Path(a.csv).expanduser().write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
