# Unimodal Learned Masking

A standalone masked-image-modelling codebase in which **the masking policy is the
only variable**. MAE-style: reconstruct masked patches from visible patches. No
text, no cross-modal path, no second modality to route around a bad mask.

Formulation:

```
z̃_i = z_i − m_i · (z_i − z_MASK_i)          m_i = 0 keeps, m_i = 1 replaces
M    = f_θ(Z)
L    = (1 / Ω(I^M)) · ‖ I^M − φ(I_m) ‖₁      over masked patches only
```

Everything below the mask generator — encoder, decoder, loss, schedule, data,
seeds — is shared code that no mask source can override.

## The three things this repository is built to answer

**1. The setup must not confound the claim.** A learned mask winning inside a
four-loss multimodal model is not evidence about masking. Here there is one loss
and one modality, so a difference between two runs is a difference between two
mask policies.

**2. Collapse must be structurally impossible, not merely discouraged.** The
scheduled ratio `r(t)` is enforced by top-k selection: exactly `k = r(t)·N`
patches are masked at every step, for every source. A mask that "masks nothing"
is not unlikely, it is unrepresentable. The mask is also binary in the forward
pass via a straight-through estimator, closing the partial-leak path — with a
soft `m = 0.9`, ten percent of the original token survives into `z̃` and the
model can lower the loss by shrinking `m` uniformly instead of choosing better
patches. Both alternatives (`enforcement: penalty`, `mask_mode: soft`) are
implemented as ablations, so the constraint's value can be shown rather than
asserted. See `tests/test_ratio_invariant.py`.

**3. The effect must survive multiple seeds and a parameter-matched control.**
`scripts/aggregate.py` refuses to emit a single-seed number without an explicit
override. `random_param_matched` instantiates and optimises the full generator
while masking at random, so the "it's just extra parameters" objection has an
answer that no comparison against prior work can provide.

## Quickstart

```bash
conda activate bound                                  # torch 2.5.1, timm 1.0.19

python -m data.prepare.fetch --list                   # what is staged
python -m data.prepare.fetch stl10 cifar10            # login node only

python -m unittest discover -s tests                  # 96 tests, ~2 min
python main.py --list-sources                         # every mask source

sbatch scripts/slurm/smoke.sbatch unet                # 1 GPU, 256 images, 2 epochs
sbatch scripts/slurm/pretrain.sbatch configs/pretrain/imagenet100.yaml unet 0

MASK_SOURCES="random unet hpm" SEEDS="0 1 2 3 4" \
  sbatch --array=0-14%4 scripts/slurm/sweep.sbatch configs/pretrain/imagenet100.yaml

python scripts/aggregate.py runs/imagenet100
```

Any config key is overridable from the command line, and every override is
echoed:

```bash
python main.py pretrain -c configs/pretrain/stl10.yaml \
  --set mask.source=unet --set mask.kwargs.enforcement=penalty --seed 3
```

## Mask sources

All thirteen implement one `MaskGenerator` interface, receive the same `r(t)`
schedule object, and run through the same budget enforcement and mask
application. The baselines are ablations of this code, not separate
reimplementations — which is what lets the paper claim the formulation unifies
them.

| | source | what it is |
|---|---|---|
| **learned** | `mlp` | norm → linear → head; per-patch, no interaction |
| | `self_attn` | norm → self-attention → head |
| | `unet` | norm → 2-D U-Net over the patch grid → head |
| **heuristic** | `random` | uniform, exactly `r(t)` |
| | `block` | BEiT-style block-wise, trimmed to exactly `k` |
| | `grid` | equal masked density per cell |
| **prior work** | `attmask_high` | mask the most `[CLS]`-attended patches |
| | `attmask_hint` | as above, revealing hints from the top-`show_max` pool |
| | `hpm` | mask patches whose reconstruction loss is predicted highest |
| **controls** | `random_param_matched` | same parameters and compute, random mask |
| | `static_learned` | `M` is a free parameter vector, not conditioned on `Z` |
| | `permuted` | trained mask, patch assignment permuted (eval only) |
| | `inverted` | complement of the learned mask (eval only) |

## Two schedules, and why

`r(t)` — **the mask ratio.** Shared by every source, from one place. Default
constant 0.75.

`ρ(t)` — **the learned fraction**: how much of the `k`-patch budget the scorer
chooses versus random fill. Ignored by non-learned sources. Because it
redistributes a budget `r(t)` has already fixed, it *cannot* change the realized
ratio.

They are separate because collapsing them breaks. A mask-*ratio* ramp from 1.0
masks every patch during the hold period: the encoder sees no visible tokens,
and top-k with `k = N` selects everything regardless of score, so `f_θ` receives
no gradient that distinguishes patches. The predecessor work ramped `random_ratio`
— which is `1 − ρ` — not the mask ratio. Both are expressible
(`Schedule.maskvlm_literal`, `LearnedFraction.maskvlm_curriculum`); only the
sane one is the default.

## Diagnostics

Every run logs, per epoch: realized mask ratio against `r(t)` (the headline
collapse figure), mean `m` separately from the hard ratio (soft-mode collapse is
invisible to a hard-ratio check), per-patch frequency entropy and its full map,
mask overlap IoU between epochs on a fixed probe batch, and score spatial
variance. An automatic detector warns on drift or degeneracy, writes
`warnings.log`, and drops a `FLAGGED` file that `aggregate.py` excludes from
reported means unless `--include-flagged`.

Metrics go to `metrics.jsonl` (the source of truth, read by `aggregate.py`) and
are mirrored to W&B in offline mode. Aggregation never depends on a dashboard.

## Evaluation, in priority order

1. **Linear probe** — the headline
2. **kNN** — no fitted parameters, so a probe recipe cannot rescue it
3. **Fine-tune** — measures the recipe as much as the initialisation
4. **PSNR / SSIM** — *supporting only.* Reconstruction fidelity is a poor proxy
   for representation quality in MIM and moves with the mask ratio. Computed,
   plotted, never led with.

Pascal VOC segmentation transfer is **registered and not implemented**:
`tasks/segmentation.py` raises with the full sketch, and the dataset entry,
config entry and eval-task hook all exist, so adding it is one file.

## Layout

```
configs/          base.yaml + per-experiment overrides via _base_
data/             datasets.py registry; prepare/fetch.py stages to shared storage
models/
  backbone.py     ViT encoder, split so masking happens at patch-embed output
  decoder.py      MAE decoder, self-attention only
  mae.py          encoder + generator + decoder + loss
  masking/
    base.py       MaskGenerator interface, registry, apply_mask, enforcement, STE
    schedule.py   r(t) and rho(t) — shared by ALL sources
    learned.py    mlp / self_attn / unet
    heuristic.py  random / block / grid
    prior.py      attmask_high / attmask_hint / hpm
    controls.py   random_param_matched / static_learned / permuted / inverted
engine/           pretrain, finetune, eval, diagnostics, logging, visualize
tasks/            segmentation.py — VOC hooks, NotImplementedError
scripts/          slurm/ templates, aggregate.py
baselines/        external repos, pinned, with per-repo comparison notes
tests/            34 tests; the ratio invariant is the load-bearing one
```

## Decisions on the record

- **ViT-B/16, random init.** Not ImageNet-pretrained: pretrained weights already
  encode what is salient, which is most of what a mask policy should discover.
- **STL-10 upsampled to 224/patch 16**, matching ImageNet-100's 14×14 grid, so
  one model geometry serves both pretraining sets. Cost: the target's high
  frequencies are interpolation, which inflates PSNR — identical across arms,
  so it affects no comparison. Native 96/patch 8 is a one-line config change.
- **Substitution, not token dropping.** A policy choosing *which* patches to
  mask needs gradient through the mask value; a hard gather has none. Costs a
  full-length encoder forward, equally for every arm.
- **`enforcement: topk` and `mask_mode: hard` are the defaults**; `penalty` and
  `soft` exist to be shown failing.
- **W&B offline + JSONL**, not TensorBoard: W&B is already installed,
  TensorBoard is not, and run grouping is the multi-seed primitive needed here.

## Relationship to the predecessor work

Ported from a multimodal MaskVLM extension (not modified by this project). Three
things found in that code that this one changes deliberately — details in the
relevant docstrings:

- Its U-Net was **1-D over the flattened token sequence**, so patches 13 and 14
  were treated as neighbours while sitting at opposite ends of adjacent rows.
  Here it is 2-D over the patch grid.
- Its `mlp_gate` constructed a `LayerNorm` and never applied it, so "same head,
  different body" was not true of the code. All three learned bodies now share
  `norm → proj`.
- Its straight-through surrogate was a plain `sigmoid(scores)`, unrelated to the
  top-k threshold. The default here (`ste: threshold`) centres the surrogate on
  the k-th score, making it an actual relaxation of the selection event.
  `ste: sigmoid` reproduces the old behaviour.
