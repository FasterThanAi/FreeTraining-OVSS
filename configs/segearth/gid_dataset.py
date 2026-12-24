# GID5Dataset, copied verbatim from SegEarth-OV-3/custom_datasets.py (upstream main, read 1 Nov 2026).
# Appended to the clone's custom_datasets.py by scripts/run_gid.sh ONLY if the clone lacks the class
# (older clones predate it). prereg/predict_gid.md §1a. Class 0 'unlabeled' is SCORED (reduce_zero_label=False).
@DATASETS.register_module()
class GID5Dataset(BaseSegDataset):
    """GID 5-class (6 classes including background) dataset."""
    
    METAINFO = dict(
        classes=('unlabeled', 'built-up', 'farmland', 'forest', 'meadow', 'water'),
        palette=[[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 255, 255], [255, 255, 0], [0, 0, 255]]
    )

    def __init__(self,
                 img_suffix='.png',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)

