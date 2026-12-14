"""Ports of prior masking policies into this project's MaskGenerator interface.

These are ports, not vendored code. Each policy is re-expressed as a `score()`
(and where the selection is not a plain ranking, a `select()`), so it consumes
the same r(t) schedule and the same budget enforcement as every other arm. That
is what makes them comparisons under matched conditions rather than numbers
copied from a paper trained under a different recipe. The original authors'
repositories live under baselines/ and are run standalone for reference numbers.

Every deviation from the published method is stated in the class docstring.

    attmask_high / attmask_hint
        Kakogeorgiou et al., "What to Hide from Your Students: Attention-Guided
        Masked Image Modeling", ECCV 2022.
    (hpm -- our port of Wang et al., CVPR 2023 -- was retired on 2026-11-26 to
    "workdir/Old SegPool Code"; use HPM's original code (main_pretrain.py).)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MASK_GENERATORS, MaskGenerator, _exact_topk, register_mask_generator
from .learned import LearnedMaskBase


class _AttMaskBase(MaskGenerator):
    """Attention-guided masking.

    AttMask ranks patches by the attention the [CLS] token pays to them in the
    last block, averaged over heads, and masks the most-attended ones. The
    original computes this from the momentum TEACHER of a self-distillation
    setup (DINO / iBOT). There is no teacher here -- this is unimodal MAE-style
    pretraining -- so the attention comes from an extra no-grad forward pass of
    the encoder itself over the UNMASKED tokens. That is the closest available
    analogue: attention over a complete image, from a network that is not being
    updated by this pass.

    The model runs that pass and supplies the map as ctx['cls_attention'];
    `requires_cls_attention` is the flag it checks.
    """

    is_learned = False
    requires_cls_attention = True

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        attention = ctx.get("cls_attention")
        if attention is None:
            raise ValueError(
                f"{self.registry_name!r} needs ctx['cls_attention'] -- the encoder's "
                f"[CLS]-to-patch attention over the unmasked image. The model sets "
                f"this when the generator declares requires_cls_attention."
            )
        if attention.shape != tokens.shape[:2]:
            raise ValueError(
                f"cls_attention {tuple(attention.shape)} does not match the patch "
                f"grid {tuple(tokens.shape[:2])}"
            )
        return attention.float()


@register_mask_generator("attmask_high")
class AttMaskHigh(_AttMaskBase):
    """AttMask-High: mask the k most-attended patches.

    Hides whatever the encoder currently considers most informative, forcing
    reconstruction from context rather than from the discriminative region.
    """


@register_mask_generator("attmask_hint")
class AttMaskHint(_AttMaskBase):
    """AttMask-Hint: mask the most-attended patches but leave a few of them visible.

    The paper's observation is that hiding an object completely can make the task
    unsolvable rather than merely hard, so a small random subset of the MOST
    attended tokens is revealed as a hint about what is there.

    Faithful to the reference implementation in two details that are easy to get
    wrong (baselines/attmask/attmask.py):

    - Hints are drawn from the top `show_max` fraction of tokens by attention,
      NOT uniformly from the whole masked set. Revealing a random masked patch
      is not a hint about the object; revealing one of the most salient ones is.
    - The number revealed is `show_max * mask_ratio * N`, i.e. the reference's
      `show_ratio = show_max * pred_ratio` -- 10% of the mask budget at the
      defaults, drawn from a pool that is 10% of all tokens.

    One required deviation: the reference simply unmasks the hints, so its
    realized ratio drops below the nominal one. Here the revealed patches are
    removed from contention and the shared top-k pulls in the next most-attended
    patches instead, keeping the budget at exactly k. Without that, this arm
    would mask fewer patches than every other arm and the comparison would carry
    the very confound this project is built to remove.
    """

    def __init__(self, *, show_max: float = 0.10, hint_ratio: float | None = None,
                 **kwargs):
        super().__init__(**kwargs)
        if not 0.0 < show_max <= 1.0:
            raise ValueError(f"show_max must be in (0, 1], got {show_max}")
        self.show_max = show_max
        # hint_ratio overrides the reference's show_max * mask_ratio coupling,
        # for an ablation on how much of the object to reveal.
        self.hint_ratio = hint_ratio

    def select(self, scores: torch.Tensor, k: int, ctx: dict) -> torch.Tensor:
        fraction = self.hint_ratio if self.hint_ratio is not None else self.show_max
        num_hints = int(fraction * k)
        pool_size = max(num_hints, int(self.show_max * self.num_patches))
        if num_hints == 0 or pool_size == 0:
            return _exact_topk(scores, k, gumbel=self.gumbel and self.training,
                               tau=self.tau)

        scores_f32 = scores.float()
        pool_idx = torch.topk(scores_f32, min(pool_size, self.num_patches),
                              dim=-1).indices                          # (B, pool)
        # Sample without replacement from the most-attended pool, as the
        # reference does with multinomial over its top mask.
        slot = torch.topk(torch.rand(pool_idx.shape, device=scores.device),
                          num_hints, dim=-1).indices
        hint_idx = pool_idx.gather(1, slot)
        revealed = scores_f32.scatter(1, hint_idx, float("-inf"))
        return _exact_topk(revealed, k, gumbel=False).to(scores.dtype)
