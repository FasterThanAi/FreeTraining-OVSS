"""Register UAVidDataset in a repo that lacks it (RSCLIP's checkout ships no UAVid class).

Loaded by coninfer_cache.py --extra-module, for RSCLIP on UAVid (prereg/predict_audit_wave2.md,
secondary dataset). The class is copied verbatim from upstream SegEarth-OV's custom_datasets.py,
the definition every recorded CLIP UAVid number used.
"""
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS

if 'UAVidDataset' not in DATASETS.module_dict:
    @DATASETS.register_module()
    class UAVidDataset(BaseSegDataset):
        """UAVid dataset. convert Moving_Car to Static_Car"""
        METAINFO = dict(
            classes=('background', 'building', 'road', 'car', 'tree', 'vegetation', 'human'),
            palette=[[0, 0, 0], [128, 0, 0], [128, 64, 128], [192, 0, 192],
                     [0, 128, 0], [128, 128, 0], [64, 64, 0]])

        def __init__(self, img_suffix='.png', seg_map_suffix='.png', reduce_zero_label=False,
                     ignore_index=255, **kwargs) -> None:
            super().__init__(img_suffix=img_suffix, seg_map_suffix=seg_map_suffix,
                             reduce_zero_label=reduce_zero_label, ignore_index=ignore_index, **kwargs)
