"""Diagnostic of the OEM_CONFIRM stop of 23 Dec 18:34 (LoRA, partition 1, draw 0, CUDA OOM). Nothing is scored.
  tiles : CPU. Which training steps have no labelled pixel, per partition and draw.
  gpu N : GPU, from ~/SegEarth-OV-3. The recorded unit's first N steps with the peak allocated memory of every step."""
import inspect
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oem_equal as oe          # noqa: E402
oe.install()
import prompt_ceiling as pc     # noqa: E402
import prompt_stageb as sb      # noqa: E402
import sam3_finetune as ft      # noqa: E402
from fair_eval import load_tile  # noqa: E402

REAL = list(range(1, 9))


def unit(d, p):
    S = pc.selection(oe.DS, draw=d)
    cn = sb.cal_subset(S, 25)
    seed = ft.sb_seed(d, 'n25')
    U = [c for i, c in enumerate(REAL) if i % 3 == p]
    return S, cn, seed, U, ft.tile_seq(len(cn), 250, seed)


if sys.argv[1] == 'tiles':
    for d in range(3):
        for p in range(3):
            S, cn, seed, U, seq = unit(d, p)
            e = set()
            for i, s in enumerate(cn):
                g = np.array(load_tile(S['files_cal'][s], 1)[1])
                g[np.isin(g, [c + 1 for c in U])] = 0
                if not (g > 0).any():
                    e.add(i)
            print('draw %d partition %d: %d empty tiles, empty steps %s' % (d, p, len(e), [k + 1 for k, i in enumerate(seq) if i in e][:12]))
    sys.exit(0)
import torch                    # noqa: E402
import sam3ft_lora as lr        # noqa: E402
lr.install()
N = int(sys.argv[2])
os.environ['SB_UNSEEN_PART'] = '1'
D = Path('~/SegEarth-OV-3/data/OpenEarthMap').expanduser()
S, cn, seed, U, seq = unit(0, 1)
G = sb.GPU(oe.DS, 'configs/cfg_openearthmap.py')
G.check_cls(S)
skip = [q for q in range(len(G.words)) if int(G.qidx[q]) in U]
real_sched, st = ft.sched, []


def sched(step, steps):                # called once at the start of every step
    st.append(torch.cuda.max_memory_allocated() / 2 ** 30)
    torch.cuda.reset_peak_memory_stats()
    return real_sched(step, 250)


ns = ft.train_ft.__closure__           # the loop reads `sched` from the globals of the re-compiled function
for c in ns or ():
    if callable(c.cell_contents) and hasattr(c.cell_contents, '__globals__') and 'sched' in c.cell_contents.__globals__:
        c.cell_contents.__globals__['sched'] = sched
orig_seq = ft.tile_seq
try:
    ft.train_ft(G, cn, lambda s: sb.img_of(s, D / 'train/images'), lambda s: load_tile(S['files_cal'][s], 1)[1], dict(ft.unit_spec('U25')),
                seed=seed, ignore=U, skip=skip, log=print, steps=N)
    st.append(torch.cuda.max_memory_allocated() / 2 ** 30)
except torch.OutOfMemoryError as e:
    print('OOM at step', len(st), str(e)[:160])
    st.append(torch.cuda.max_memory_allocated() / 2 ** 30)
print('peak GiB per step (step: peak):', ', '.join('%d: %.2f' % (k, v) for k, v in enumerate(st) if k))
