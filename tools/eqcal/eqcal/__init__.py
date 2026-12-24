"""eqcal: equal-calibration evaluation of training-free open-vocabulary segmentation.

Report a method's published number beside the same labelled budget spent per class, with
scene-unit intervals, and compare methods on identical calibration draws. numpy only.
"""
from .tiles import save_tile, save_meta, TileSet        # noqa: F401

__version__ = '0.1.0'
