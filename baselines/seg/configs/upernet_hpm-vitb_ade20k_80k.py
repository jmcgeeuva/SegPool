# ADE20K UperNet transfer for ViT-B/16 encoders pre-trained with the original HPM code.
#
# = mmseg v0.30.0 configs/mae/upernet_mae-base_fp16_8x2_512x512_160k_ade20k.py (the config the
# HPM README points to; MAE ViT-B 1600ep -> 48.13 mIoU single-scale there), with:
#   * 80k iterations instead of 160k: HPM's 200-epoch rows (MAE 40.5 / HPM 42.1, arXiv Tab. 5)
#     use an 80k schedule; 160k is only for their 800/1600-epoch rows.
#   * 4 GPUs x 4 images (total batch 16, same as 8 x 2).
#   * checkpoint every 4k iters (resumable 12 h links), eval every 8k + at the end.
# Everything else (UperNet + aux FCN, 512 crops, AdamW lr 1e-4, wd 0.05, layer decay 0.65,
# drop path 0.1, poly decay with 1500-iter linear warmup, fp16, zero-init rel-pos bias,
# slide inference 512/341 single scale) is unchanged from the mmseg MAE config.
#
# The backbone checkpoint is given at launch: --cfg-options model.pretrained=<converted.pth>
_base_ = ['../mmsegmentation/configs/mae/upernet_mae-base_fp16_8x2_512x512_160k_ade20k.py']

data_root = '/scratch/tkg5kq/datasets/ade20k/ADEChallengeData2016'
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=5,
    train=dict(data_root=data_root),
    val=dict(data_root=data_root),
    test=dict(data_root=data_root))

model = dict(pretrained=None)

runner = dict(type='IterBasedRunner', max_iters=80000)
checkpoint_config = dict(by_epoch=False, interval=4000, max_keep_ckpts=2)
evaluation = dict(interval=8000, metric='mIoU', pre_eval=True, save_best='mIoU')
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
