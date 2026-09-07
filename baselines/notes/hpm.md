# HPM — Hard Patch Mining

Wang, Song, Fan, Yang, Song, Tian, Zhang, Ye. *Hard Patch Mining for Masked
Image Modeling*, CVPR 2023. <https://github.com/Haochen-Wang409/HPM> @ `c15ae90`

**The closest competitor**, and the most conspicuous omission from the earlier
abstract. Prioritised in the ports for that reason.

## What it is

Trains an auxiliary predictor of the per-patch reconstruction loss and masks the
patches it scores hardest. In `models_mae_learn_loss.py` the predictor is a head
on the decoder (`decoder_pred_losspred`) producing one scalar per patch, and it
is supervised on the **relative** ordering of losses rather than their absolute
values — the loss scale drifts over training while the ranking is what the
masking decision actually consumes. An easy-to-hard curriculum interpolates from
random masking toward fully predicted-hard masking. There is also a
`vis_mask_ratio` that additionally corrupts the visible tokens.

## How it differs from this project

The mechanism is genuinely close: both learn an input-conditioned scorer, both
rank patches, both take a top-k, both run a curriculum from random toward
learned. The differences are:

1. **What supervises the scorer.** HPM's predictor is trained against a
   *measured* signal — the reconstruction error the previous mask produced. This
   project's learned generators receive gradient only through the straight-
   through estimator from the reconstruction loss itself. HPM's signal is
   stronger and better conditioned; that is a real advantage of theirs and
   should be said plainly rather than argued around.
2. **Where the scorer sits.** HPM's predictor is on the decoder and sees every
   patch through a full reconstruction. The port here puts it on the encoder's
   patch embeddings so it is a `MaskGenerator` like every other arm, which means
   it is supervised only on patches that were actually masked — a biased sample,
   and the bias is a function of the policy. Documented in the port's docstring.
3. **The curriculum.** HPM implements its own easy-to-hard schedule. This
   project already has that mechanism as `learned_fraction_schedule` rho(t), so
   the port consumes the shared one. Running `hpm` with the curriculum
   reproduces the intent; running it at rho = 1 gives the ablated always-hard
   version. **This unification is a claim the code makes:** HPM's curriculum and
   the predecessor work's random-to-learned ramp are the same knob.

## What it needs

A standard MAE codebase (`main_pretrain.py` / `main_finetune.py` /
`main_linprob.py`, plus `main_knn.py`). No requirements.txt; expects `timm`
around 0.3.2/0.4.x, which is the usual MAE-lineage friction — `timm` 1.x moved
`timm.models.layers` and the ViT internals. Budget an afternoon for pinning.
