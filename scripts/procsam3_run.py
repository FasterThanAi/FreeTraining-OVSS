"""Run ProC-SAM3's own eval.py unchanged, except that its prompt-pool REGENERATION is disabled.

Why: eval.py calls check_and_generate_expanded_prompt_pool(), which decides to rebuild the
prompt pool with Qwen3-VL under conditions that depend on file names and file timestamps.
We must evaluate the SHIPPED pool (the published method), never a regenerated one. This
wrapper replaces only that check: it requires the config's `expanded_prompt_pool_path` to
exist, prints its sha256, and refuses to continue otherwise. Everything else -- model,
inference, metric -- is their code, called through their main().

    conda activate procsam3 && cd ~/ProC-SAM3
    PYTHONPATH=$PWD:$PWD/configs python ~/FreeTraining-OVSS/scripts/procsam3_run.py \
        ./configs/cfg_loveda_local.py
"""
import hashlib
import importlib
import os
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: procsam3_run.py CONFIG [eval.py args...]')
    root = os.getcwd()
    if not os.path.isfile(os.path.join(root, 'eval.py')):
        raise SystemExit('run from inside ~/ProC-SAM3 (eval.py not found in cwd)')
    for p in (os.path.join(root, 'configs'), root):
        if p not in sys.path:
            sys.path.insert(0, p)
    E = importlib.import_module('eval')

    def frozen_check(cfg, args):
        m = cfg.get('model', {})
        if not m.get('enable_expanded_prompt', False):
            print('[frozen] expanded prompts disabled in config; nothing to check')
            return
        if hasattr(E, 'normalize_optimize_method'):
            m['optimize_method'] = E.normalize_optimize_method(m.get('optimize_method', 'guided'))
        p = m.get('expanded_prompt_pool_path')
        if not p or not os.path.isfile(p):
            raise SystemExit(f'[frozen] prompt pool {p!r} not found -- refusing to regenerate')
        print(f'[frozen] using SHIPPED prompt pool {p}')
        print(f'[frozen] sha256 {sha256(p)}')
        cfg.model = m

    if not hasattr(E, 'check_and_generate_expanded_prompt_pool'):
        raise SystemExit('eval.py has no check_and_generate_expanded_prompt_pool; wrapper out of date')
    E.check_and_generate_expanded_prompt_pool = frozen_check
    sys.argv = ['eval.py'] + sys.argv[1:]
    E.main()


if __name__ == '__main__':
    main()
