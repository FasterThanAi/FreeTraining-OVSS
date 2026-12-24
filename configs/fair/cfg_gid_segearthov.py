# GID for SegEarth-OV, run from the upstream likyoo/SegEarth-OV clone (copied into its configs/ by
# scripts/run_gid.sh). SegEarth-OV ships no GID config, so this mirrors its own cfg_openearthmap.py: the other
# dataset whose catch-all is label 0 and scored (448 resize, prob_thd 0.1, reduce_zero_label False). Vocabulary
# identical to the SAM 3 run (configs/segearth/cls_gid.txt). Fixed in prereg/predict_gid.md §1c before any GID run.
# ⚠️ prob_thd 0.1 cannot fire for a softmax over 6 classes (top score >= 1/6): rung A is the plain argmax (H4).
_base_ = './base_config.py'

model = dict(
    name_path='./configs/cls_gid.txt',
    prob_thd=0.1,
    bg_idx=0,
)

dataset_type = 'GID5Dataset'
data_root = ''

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
        reduce_zero_label=False,
        data_prefix=dict(img_path='data/GID/images', seg_map_path='data/GID/labels'),
        pipeline=test_pipeline))
