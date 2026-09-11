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
random masking toward predicted-hard masking. There is also a `vis_mask_ratio`
that additionally corrupts the visible tokens; it **defaults to 0.0** and the
published recipe in `PRETRAIN.md` does not set it, so it is not part of the
headline result.

Reported: ViT-B/16, IN1K, 200 epochs, fine-tune top-1 **82.2 → 83.0 (+0.8)**;
mIoU 40.5 → 42.1. Real, reproduced at ViT-L, but one recipe, one scale, and no
parameter-matched control.

## Three things in the code the paper's framing does not lead with

Read out of `baselines/hpm` @ `c15ae90`. All three change what a fair comparison
looks like, and the first two were previously stated backwards in this file.

**1. The curriculum caps at rho = 0.5.** `generate_mask`
(`models_mae_learn_loss.py:259`):

```python
keep_ratio = float((epoch + 1) / total_epoch) * 0.5
len_loss   = int((L - len_keep) * keep_ratio)   # patches taken from the predictor
```

The learned fraction ramps linearly from ~0 to 0.5 and stops there. Averaged
over a 200-epoch run that is rho ≈ 0.25. **HPM is about three-quarters random
masking over the course of training, and never less than half.** Any claim about
"learned masking" from this paper is a claim about a policy applied to at most
half the budget, mixed with random the rest of the way.

**2. The mask comes from an EMA copy fed the FULL unmasked image.**
`engine_pretrain.py:64-70` runs `model_ema.ema(samples, mask=visible_mask)` with
`visible_mask` all zeros, and generates the mask from *that* model's loss
predictions. The scorer is momentum-smoothed and sees every patch uncorrupted;
the online model never chooses its own mask. This project has no teacher, so the
port has neither — that is the real unported difference.

**3. Their own abstract says the masking may not be the mechanism.** Verbatim:
*"we empirically find that solely introducing the loss prediction objective
leads to powerful representations."* The auxiliary loss-prediction task has its
own gradient into the decoder and encoder, and the headline number confounds it
with the mask it produces. A `loss-prediction head + random masking` arm
separates them, and costs almost nothing to run here because the port already
has the head.

**Not a difference, contrary to what this file used to claim:** the supervision
scope. `engine_pretrain.py:105` passes `loss_pred[:, -mask_num:]` against the
masked-patch loss matrix, so the reference also trains its predictor only on
patches that were actually masked. Both see the same biased sample, and in both
the bias is a function of the policy.

## How it differs from this project

Both learn an input-conditioned scorer, rank patches, take a top-k, and run a
curriculum from random toward learned. What remains:

1. **What supervises the scorer.** HPM's predictor is trained against a
   *measured* signal — the reconstruction error the previous mask produced. This
   project's learned generators receive gradient only through the straight-
   through estimator from the reconstruction loss itself. HPM's signal is
   stronger and better conditioned; that is a real advantage of theirs and
   should be said plainly rather than argued around.
2. **The teacher.** See (2) above. HPM's policy is an EMA scorer on the clean
   image; the port's is an online scorer on masked-path patch embeddings.
3. **The curriculum is the same knob.** `learned_fraction_schedule` rho(t)
   expresses HPM's schedule exactly, as `start: 0.0, final: 0.5,
   warmup_epochs: 0`. **Run the `hpm` arm that way.** rho = 1 is an always-hard
   ablation the reference implementation never uses; reporting it as the HPM
   baseline is a strawman. That the two curricula are one mechanism is a claim
   the code makes, not just the write-up.

## What it needs

A standard MAE codebase (`main_pretrain.py` / `main_finetune.py` /
`main_linprob.py`, plus `main_knn.py`). No requirements.txt; expects `timm`
around 0.3.2/0.4.x, which is the usual MAE-lineage friction — `timm` 1.x moved
`timm.models.layers` and the ViT internals. Budget an afternoon for pinning.
