"""Register DLRSDDataset in a repo that lacks it (the upstream SegEarth-OV clone).

Loaded by coninfer_cache.py --extra-module. The class body lives in
configs/segearth/dlrsd_dataset.py (the definition the SAM 3 runs used), executed here with
the imports it expects, so the two code paths cannot drift apart.
"""
from pathlib import Path

from mmseg.datasets import BaseSegDataset          # noqa: F401  (used by the executed body)
from mmseg.registry import DATASETS                # noqa: F401

if 'DLRSDDataset' not in DATASETS.module_dict:
    exec((Path(__file__).resolve().parents[1] / 'segearth' / 'dlrsd_dataset.py').read_text())
