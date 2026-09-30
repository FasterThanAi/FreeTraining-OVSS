"""Checks for self_exemplar_screen.py. CPU; needs numpy, opencv, torch.

    python scripts/test_self_exemplar.py

1. seed_thresholds: the 90%-precision bin, cumulative from the top; None if unreachable.
2. partners: the most-confused real partner, catch-all excluded.
3. boxes_for: small components -> their bbox; a large component -> a 5% square
   centred inside it; at most 3, largest first; tiny components dropped.
4. infer() with no boxes == the REFERENCE segmentor's _inference_single_view,
   extracted from reference/segearthov3_segmentor.py and run on a fake processor
   (the offline form of gate G0); with boxes, only the prompted query changes,
   and prompts never leak from one query into the next.
5. analyse on a synthetic three-arm cache: an arm whose exemplars genuinely
   separate the pair gains, the gate reads it, and the AUC rises.
"""
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import self_exemplar_screen as sep                                   # noqa: E402


def t_seed_partner():
    H = np.zeros((3, 3, 200), np.int64)
    H[1, 1, 150:] = 90;  H[2, 1, 150:] = 10          # class 1: 90% precise from bin 150
    H[1, 1, 100:150] = 10; H[2, 1, 100:150] = 90      # ...and much worse below
    H[2, 2, :] = 5; H[1, 2, :] = 5                     # class 2 never reaches 90%
    s = sep.seed_thresholds(H, bg=0)
    assert s[1] == 150 / 200 and s[2] is None, s
    assert sep.partners(H, bg=0) == {1: 2, 2: 1}
    print('1-2. seed thresholds and partners                 ok')


def t_boxes():
    m = np.zeros((100, 100), bool)
    m[10:14, 10:14] = True                    # 16 px  -> bbox
    m[50:52, 50:51] = True                    # 2 px   -> dropped (< 0.1% = 10 px)
    m[60:100, 0:100] = True                   # large  -> 5% square inside it
    m[20:24, 80:84] = True                    # 16 px
    b = sep.boxes_for(m)
    assert len(b) == 3, b
    big = b[0]
    assert abs(big[2] * big[3] - 0.05) < 0.01, big            # ~5% of the image
    assert 0.6 <= big[1] <= 1.0                                 # centred in the big region
    assert all(0 <= v <= 1 for bb in b for v in bb)
    assert sep.boxes_for(np.zeros((50, 50), bool)) == []
    print('3. boxes: bbox / interior square / floor / K      ok')


def t_infer():
    import torch
    import torch.nn.functional as F

    class FakeProc:
        def __init__(s):
            s.calls = []

        def set_image(s, image, state=None):
            return {'img': image}

        def reset_all_prompts(s, st):
            for k in ('text', 'boxes', 'semantic_mask_logits', 'masks_logits',
                      'object_score', 'presence_score'):
                st.pop(k, None)

        def _out(s, st):
            g = torch.Generator().manual_seed(hash(st['text']) % 1000)
            base = torch.rand(1, 1, 8, 8, generator=g)
            n_pos = sum(1 for _, l in st.get('boxes', []) if l)
            st['semantic_mask_logits'] = (base + 0.1 * n_pos).clamp(0, 1)
            st['masks_logits'] = torch.rand(2, 1, 8, 8, generator=g)
            st['object_score'] = torch.tensor([0.6, 0.3])
            st['presence_score'] = torch.tensor(0.9)
            return st

        def set_text_prompt(s, state, prompt):
            assert 'boxes' not in state, 'a box leaked from the previous query'
            state['text'] = prompt
            return s._out(state)

        def add_geometric_prompt(s, box, label, state):
            state.setdefault('boxes', []).append((box, label))
            return s._out(state)

    class Model:
        pass

    m = Model()
    m.processor, m.device = FakeProc(), 'cpu'
    m.query_words = ['road', 'tree', 'grass']
    m.num_queries = 3
    m.use_transformer_decoder = m.use_sem_seg = m.use_presence_score = True
    m.presence_log = []

    # the REFERENCE method, extracted verbatim and bound to the fake model
    src = (HERE.parent / 'reference' / 'segearthov3_segmentor.py').read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == '_inference_single_view')
    ns = {'torch': torch, 'F': F, 'np': np}
    exec(compile(ast.Module([fn], []), 'ref', 'exec'), ns)

    class Img:
        size = (16, 16)
    ref = ns['_inference_single_view'](m, Img())[0].float().numpy()
    state = m.processor.set_image(Img())
    mine = sep.infer(m, state, 16, 16, {}, torch, F)
    assert np.abs(ref - mine).max() < 1e-6, np.abs(ref - mine).max()
    ex = sep.infer(m, state, 16, 16, {1: [([.5, .5, .1, .1], True)]}, torch, F)
    assert np.abs(ex[0] - mine[0]).max() < 1e-6 and np.abs(ex[2] - mine[2]).max() < 1e-6
    assert (ex[1] - mine[1]).mean() > 0.01
    print('4. infer == reference _inference_single_view; boxes local  ok')


def t_analyse():
    rng = np.random.default_rng(0)
    classes = ['road', 'building', 'grass', 'tree', 'car', 'clutter']
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        recs = []
        for a in sep.ARMS:
            (td / a).mkdir()
            (td / a / '_meta.json').write_text(json.dumps(dict(bg_idx=5, classes=classes)))
        for t in range(40):
            gt = rng.integers(1, 7, (32, 32)).astype(np.uint8)
            base = rng.uniform(0, .4, (6, 32, 32))
            for c in range(6):
                base[c][gt == c + 1] += 0.35
            # grass/tree confusion: T mixes them; E1 separates them
            g, tr = gt == 3, gt == 4
            T = base.copy()
            T[2][tr] += rng.uniform(0, .4, tr.sum())
            T[3][g] += rng.uniform(0, .4, g.sum())
            E1 = base.copy()
            E2 = T * 0.98
            for a, S in zip(sep.ARMS, (T, E1, E2)):
                L = np.clip(S, 0, 1).astype(np.float16)
                np.savez_compressed(td / a / f't{t:02d}.npz', logits=L, gt=gt,
                                    classes=np.array(classes))
            recs.append(dict(stem=f't{t:02d}', g0_maxdiff=0.0, g1_mean_abs=0.05,
                             had_exemplars=True, n_pos={'tree': 1, 'grass': 1}))
        (td / 'tiles.jsonl').write_text('\n'.join(json.dumps(r) for r in recs) + '\n')
        (td / '_done').write_text('40 tiles\n')
        r = subprocess.run([sys.executable, str(HERE / 'self_exemplar_screen.py'), 'analyse',
                            '--out', str(td), '--subsample', '500',
                            '--json', str(td / 'o.json')], capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit('analyse failed')
        j = json.loads((td / 'o.json').read_text())
        assert j['summary']['E1-C']['mean'] > 1.0 and j['summary']['E1-C']['gate'], j['summary']
        assert j['auc']['E1'] > j['auc']['T'] + 0.03, j['auc']
        assert j['summary']['E2-C']['mean'] < j['summary']['E1-C']['mean']
        print(f"5. analyse: E1 − T at C {j['summary']['E1-C']['mean']:+.2f}, "
              f"AUC {j['auc']['T']:.3f} -> {j['auc']['E1']:.3f}      ok")


if __name__ == '__main__':
    t_seed_partner()
    t_boxes()
    t_infer()
    t_analyse()
    print('\nALL PASS')
