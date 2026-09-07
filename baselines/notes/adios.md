# ADIOS — Adversarial Inference-Occlusion Self-supervision

Shi, Siddharth, Torr, Kosiorek. *Adversarial Masking for Self-Supervised
Learning*, ICML 2022. <https://github.com/YugeTen/adios> @ `21c6f23`

**Highest priority baseline.** The closest prior work to this project, and the
one whose evaluation protocol this project adopts (ImageNet-100 + STL-10
pretraining, transfer to CIFAR-10/100, Flowers102, iNaturalist).

## What it is

Learns a masking function and an encoder simultaneously under an **adversarial**
objective. The masking model is a U-Net that emits N masking slots; the
occlusion model is a standard SSL method (SimCLR, BYOL, SimSiam) from solo-learn.
The masker maximises the SSL loss while the encoder minimises it, so the mask
learns to hide whatever the encoder currently finds easy.

## How it differs from this project — the actual novelty claim

Both learn a mask generator conditioned on the input, and both use a U-Net for
it. The difference is **what stops the mask from collapsing**:

- **ADIOS needs an adversary.** Nothing in a reconstruction objective alone
  prevents "mask nothing"; ADIOS makes the mask's objective the *opposite* of
  the encoder's, so a degenerate mask is penalised by construction. It also
  carries sparsity/entropy penalties on the mask to keep the slots non-trivial.
- **This project uses a constrained ratio schedule instead.** The mask budget
  `k = r(t) * N` is satisfied exactly by top-k selection at every step, so a
  collapsed mask is not merely discouraged but unrepresentable. No adversary, no
  second optimisation problem, no min-max instability.

That substitution — a hard constraint in place of an adversarial game — is the
novelty claim, and `mask.source=unet` with `enforcement=topk` versus
`enforcement=penalty` is the ablation that supports it.

Secondary differences: ADIOS is contrastive/distillation-based (the mask feeds
an SSL objective over two views); this project is reconstruction-based and
unimodal. ADIOS masks in pixel space with N slots; this project masks token
embeddings with a single binary mask.

## Initialisation: from scratch, no pretrained weights

Verified in the code, because the README's wording is ambiguous and easy to
misread:

- `src/utils/backbones.py` builds every ViT with `pretrained=False` hardcoded --
  `vit_tiny` (:83), `vit_small` (:92), `vit_base` (:101), `vit_large` (:110).
- The ResNets are `torchvision.models.resnet18/resnet50` called with no
  `weights` argument, which defaults to `None`, i.e. random init.
- `src/methods/base.py:183` is `self.encoder = self.base_model(**kwargs)` where
  kwargs are only `zero_init_residual` (ResNet) or `img_size` (ViT). There is no
  path that loads ImageNet weights.

**`--pretrained_dir` is not an ImageNet initialisation.** It loads ADIOS's own
published SSL checkpoints -- the OUTPUT of their pretraining -- for evaluation
and transfer. The word "pretrained" is doing double duty in the upstream README.

The same is true of every other baseline here: AttMask, HPM, SemMAE and CL-MAE
all pretrain from scratch. (HPM declares a `--finetune` argument in
`main_pretrain.py` and never reads it.) That is the norm for self-supervised
pretraining and it is why this project's `model.pretrained` defaults to false.

Note also that ADIOS's code supports `vit_base` even though only ResNet-18
(ImageNet-100) and ViT-tiny (ImageNet100S) checkpoints were released. An ADIOS
ViT-B/16 run on ImageNet-100 is therefore trainable rather than merely
downloadable -- that, not the released ResNet-18 checkpoint, is the external
comparison that would actually be matched to this project.

## What it needs

Old and pinned hard: `torch==1.9.1`, `torchvision==0.10.1`,
`pytorch-lightning==1.4.7`, `lightning-bolts>=0.4.0`. **These will not coexist
with the torch 2.5.1 environment this project uses** — it needs its own conda
env. Built on solo-learn, so the training entry points (`main_pretrain.py`,
`main_linear.py`, `main_knn.py`) are the solo-learn ones and are well trodden.

```bash
conda create -n adios python=3.8 -y && conda activate adios
pip install -r requirements.txt && pip install -e .
```

Expect friction from the pytorch-lightning 1.4.x pin: its API moved
substantially and nothing newer is a drop-in.
