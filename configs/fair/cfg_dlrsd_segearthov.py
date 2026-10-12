# DLRSD for the CLIP family, run from the upstream SegEarth-OV clone (copied into its configs/
# by scripts/run_fair_eval.sh). SegEarth-OV ships no DLRSD config, so this mirrors its other
# configs (448 resize, sliding window from base_config) and our SAM 3 DLRSD config for the rest:
# the same 17 verbatim class names, the same reference tau 0.1 and the same unscored sink
# bg_idx=17 (configs/segearth/cfg_dlrsd.py, prereg/predict_dlrsd.md). Fixed in
# prereg/predict_realistic_eval.md before any CLIP DLRSD cache exists.
_base_ = './base_config.py'

model = dict(
    name_path='./configs/cls_dlrsd.txt',
    prob_thd=0.1,
    bg_idx=17,
)

dataset_type = 'DLRSDDataset'
data_root = 'data/DLRSD'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(448, 448), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=True,
        data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val'),
        pipeline=test_pipeline))
