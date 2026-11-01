"""Register GID5Dataset in a repo that lacks it (the upstream SegEarth-OV clone).

Loaded by coninfer_cache.py --extra-module. The class body is configs/segearth/gid_dataset.py, the definition
copied verbatim from SegEarth-OV-3, so the SAM 3 and CLIP runs read the labels the same way.
"""
from pathlib import Path

from mmseg.datasets import BaseSegDataset          # noqa: F401  (used by the executed body)
from mmseg.registry import DATASETS                # noqa: F401

if 'GID5Dataset' not in DATASETS.module_dict:
    exec((Path(__file__).resolve().parents[1] / 'segearth' / 'gid_dataset.py').read_text())
