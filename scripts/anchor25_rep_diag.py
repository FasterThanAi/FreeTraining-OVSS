#!/usr/bin/env python
"""Root cause of the G-rep' stop on DLRSD (anchor25 run, 3 Dec 2026): is it our scoring path or training noise?

W-probe: this script's own R path (sam3ft_anchor25.cmd_run, arm R, unchanged), except that training is replaced by
loading the recorded FT(25) weights (W_<ds>_d0_n25.pt, bf16, the file sam3ft_pixels reloaded to 43.19 = record).
If the scoring path is right, the land-cover is the recorded FT(25) within 0.30 (G-W's tolerance).
The second test (a plain same-seed retrain, arm R, separate output folder) is run by the runner with the unchanged script.

    python scripts/anchor25_rep_diag.py wprobe <sam3ft_anchor25 run arguments, --arm R>
    python scripts/anchor25_rep_diag.py selftest
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sam3ft_anchor25 as m   # noqa: E402
import sam3_finetune as ft    # noqa: E402

REC = Path('~/fable_outputs/sam3ft').expanduser()


def load_into(trained, W):
    """copy recorded weights into the trained parameters; returns the names that were missing or extra."""
    import torch
    names = [n for n, _ in trained]
    miss, extra = sorted(set(names) - set(W)), sorted(set(W) - set(names))
    if miss or extra:
        return miss, extra
    with torch.no_grad():
        for n, p in trained:
            p.copy_(W[n].to(device=p.device, dtype=p.dtype))
    return miss, extra


def wprobe(argv):
    import torch
    ds = argv[argv.index('--dataset') + 1]
    W = torch.load(REC / ('W_%s_d0_n25.pt' % ds), map_location='cpu')

    def fake_train(arm, G, tiles, img_dir, raw_gt, spec, seed, U, skip, teacher=None, log=None, steps=None):
        if arm != 'R':
            raise SystemExit('wprobe: arm R only')
        _, trained = ft.param_groups(G.sam, spec['top'])
        miss, extra = load_into(trained, W)
        if miss or extra:
            raise SystemExit('wprobe: weight names differ (missing %d, extra %d)' % (len(miss), len(extra)))
        log('    wprobe: recorded weights W_%s_d0_n25.pt loaded into %d tensors (no training)' % (ds, len(trained)))
        return None, dict(loss=[1.0, 0.0], s_per_step=0.0, wprobe=True)
    m.train_arm = fake_train
    sys.argv = ['sam3ft_anchor25.py', 'run'] + argv
    m.main()


def selftest():
    import torch
    lin = torch.nn.Linear(3, 2)
    trained = list(lin.named_parameters())
    W = {n: (p.detach() + 1).to(torch.bfloat16) for n, p in trained}
    miss, extra = load_into(trained, W)
    ok = not miss and not extra and all(torch.equal(p.detach(), W[n].float()) for n, p in trained)
    miss, extra = load_into(trained, {'weight': W['weight']})
    ok &= miss == ['bias'] and not extra
    print('ANCHOR25-REPDIAG-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    if sys.argv[1:2] == ['selftest']:
        sys.exit(0 if selftest() else 1)
    if sys.argv[1:2] != ['wprobe']:
        raise SystemExit(__doc__)
    wprobe(sys.argv[2:])
