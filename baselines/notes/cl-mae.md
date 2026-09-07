# CL-MAE — Curriculum-Learned Masked Autoencoders

Madan, Ristea, Nasrollahi, Moeslund, Ionescu. *CL-MAE: Curriculum-Learned Masked
Autoencoders*, WACV 2024. <https://github.com/ristea/cl-mae> @ `2a72773`

Overlaps this project's ramp-up schedule directly, so the difference needs to be
exact.

## What it is

A learnable masking module (`masking_net`, used by
`MaskedAutoencoder.curriculum_masking` in `models_mae.py`) trained jointly with
the MAE, under a curriculum that moves the masks from easy to hard by flipping
the sign of the masking module's objective partway through training. Four loss
terms (`models_mae.py`, ~line 365):

```python
loss_reconst  # reconstruction on removed patches
loss_gauss    # lambda * exp(alpha*(m - 0.5)^2) / beta  -> pushes m toward 0 or 1
loss_kl       # lambda * [KL(mean(m) || 0.25) + KL(mean(1-m) || 0.75)]
loss_diversity# discourages the same mask for every sample
```

## How it differs from this project — read this before writing the related work

CL-MAE's `loss_kl` **is** a soft ratio constraint: it pulls the mean mask value
toward a fixed 0.75 masked / 0.25 kept. In this project's terms that is exactly
`enforcement: penalty`, which is implemented here as the *ablation*, not the
method. So:

- **CL-MAE constrains the ratio softly, in the loss.** The realized ratio can
  drift; three auxiliary losses with three weights hold it approximately in
  place, and `loss_gauss` is separately needed to keep the mask from settling at
  intermediate values.
- **This project constrains it exactly, by construction.** Top-k over `k = r(t)*N`
  makes the ratio a fact about the selection rather than a target it is pulled
  toward, and a hard binary mask makes `loss_gauss` unnecessary — there are no
  intermediate values to discourage.

The curricula also differ in kind. CL-MAE's runs from easy to hard by reversing
the masking module's objective. This project's `learned_fraction_schedule`
rho(t) interpolates between a random mask and a policy-driven one at a fixed
ratio; `ratio_schedule` r(t) is a separate axis. Neither reverses an objective.

Worth running: it is the fairest available point of comparison for "a soft ratio
penalty plus regularisers" against "a hard budget", which is the central design
choice here.

## What it needs

Standard MAE codebase, no requirements.txt, same `timm` version friction as HPM.
Entry points: `main_pretrain.py`, `main_finetune.py`, `main_linprobe.py`,
`main_zeroshot.py`.
