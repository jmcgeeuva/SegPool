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
    hpm
        Wang et al., "Hard Patch Mining for Masked Image Modeling", CVPR 2023.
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


@register_mask_generator("hpm")
class HardPatchMining(LearnedMaskBase):
    """Hard Patch Mining: mask the patches whose reconstruction loss is predicted
    to be highest.

    HPM trains an auxiliary predictor of the per-patch reconstruction loss and
    masks the patches it scores hardest, under an easy-to-hard curriculum. The
    predictor is trained on the RELATIVE ordering of losses rather than their
    absolute values, because the loss scale drifts over training while the
    ranking is what the masking decision actually consumes.

    Three deviations from the reference implementation, read out of its code
    rather than its paper (baselines/hpm @ c15ae90):

    1. WHERE THE SCORER SITS, AND WHAT IT SEES. The reference puts the predictor
       on a second decoder branch and -- this is the part the paper does not
       emphasise -- runs it on an EMA COPY OF THE MODEL FED THE FULL UNMASKED
       IMAGE (`engine_pretrain.py:64-70`: `model_ema.ema(samples,
       mask=visible_mask)` with `visible_mask` all zeros), then generates the
       mask from that. The scorer is therefore momentum-smoothed and sees every
       patch uncorrupted. Here it is a `MaskGenerator` like every other source,
       reading the online model's patch embeddings, with no EMA and no second
       forward. That is the substantive gap, and closing it would mean adding a
       teacher this project does not otherwise have.

       NOT a deviation, contrary to what this docstring used to claim: the
       supervision scope. The reference also trains its predictor only on masked
       patches -- `engine_pretrain.py:105` passes `loss_pred[:, -mask_num:]`
       against the masked-patch loss matrix. Both see the same biased sample,
       and the bias is a function of the policy in both.

    2. THE CURRICULUM CAPS AT rho = 0.5. `generate_mask` sets
       `keep_ratio = (epoch + 1) / total_epoch * 0.5`, so the fraction of the
       budget taken from the predictor ramps linearly from ~0 to 0.5 and stops
       there. Averaged over a 200-epoch run that is rho ~ 0.25: HPM is about
       three-quarters random masking, and never less than half.

       The equivalent schedule here is start=0.0, final=0.5, warmup_epochs=0.
       Running `hpm` at rho = 1 is NOT HPM -- it is an always-hard ablation the
       reference implementation never uses, and reporting it as the HPM baseline
       would be a strawman.

    3. PAIR SAMPLING. The reference forms all L x L pairs over the masked set
       (~21.6k at 147 masked patches); `max_pairs` subsamples. A random
       subsample of the same distribution, and cheap.

    The relative-ranking objective is a pairwise BCE over patches within each
    sample: sigma(pred_i - pred_j) should match 1[loss_i > loss_j].
    """

    #: HPM is supervised by its own ranking loss, so the selection path is
    #: detached and L_MAE cannot reach the scorer through the straight-through
    #: estimator. The reference has no gradient path here at all -- its mask
    #: comes from a no-grad EMA forward -- so this is fidelity, not a fix.
    #:
    #: It is NOT what makes this arm mask low-variance patches. That happens
    #: with the flag set too, and it appears to be correct behaviour: under
    #: norm_pix_loss each target patch is standardised by its own std, and
    #: measured on this project's own checkpoints per-patch loss is weakly
    #: ANTI-correlated with patch pixel variance (Spearman -0.01 to -0.13
    #: across four checkpoints, n=64). A faithful hard-patch miner trained on
    #: that signal should prefer flat patches. See update_content.
    detach_scores = True

    def __init__(self, *, arch: str = "self_attn", aux_weight: float = 1.0,
                 max_pairs: int = 256, **kwargs):
        if arch not in ("mlp", "self_attn", "unet"):
            raise ValueError(f"hpm arch must be mlp|self_attn|unet, got {arch!r}")
        self._arch = arch
        super().__init__(**kwargs)
        self.aux_weight = aux_weight
        self.max_pairs = max_pairs

    def _build_body(self, dim: int, num_heads: int) -> nn.Module:
        """Reuse whichever learned body the config asks for.

        The difficulty predictor is a scorer like any other; what distinguishes
        HPM is the ranking objective that supervises it, not the architecture.
        Sharing the bodies with the learned arms means an `hpm` vs `self_attn`
        comparison isolates the objective rather than confounding it with
        capacity.
        """
        return MASK_GENERATORS[self._arch](
            num_patches=self.num_patches, embed_dim=self.embed_dim,
            grid_size=self.grid_size, ratio_schedule=self.ratio_schedule,
            hidden_dim=dim, num_heads=num_heads,
        ).body

    def _apply_body(self, h: torch.Tensor) -> torch.Tensor:
        if self._arch != "unet":
            return self.body(h)
        batch, num_patches, dim = h.shape
        height, width = self.grid_size
        grid = h.transpose(1, 2).reshape(batch, dim, height, width)
        grid = self.body(grid)
        return grid.reshape(batch, dim, num_patches).transpose(1, 2)

    def post_reconstruction_loss(self, ctx: dict):
        target = ctx.get("recon_per_patch")
        predicted = ctx.get("_scores_live")
        if target is None or predicted is None or not self.training:
            return None
        return self.aux_weight * self._ranking_loss(
            predicted, target.detach(), ctx.get("recon_per_patch_valid")
        )

    def _ranking_loss(self, predicted: torch.Tensor, target: torch.Tensor,
                      valid: torch.Tensor | None) -> torch.Tensor:
        """Pairwise BCE on the predicted ordering of per-patch losses.

        Pairs are formed by shuffling the patch axis and pairing each patch with
        its partner in the shuffle, capped at `max_pairs` pairs per sample -- an
        all-pairs objective is N^2 = 38k comparisons per sample at 196 patches
        and buys nothing over a random subsample of the same distribution.
        """
        batch, num_patches = predicted.shape
        num_pairs = min(self.max_pairs, num_patches)
        perm = torch.argsort(torch.rand_like(predicted), dim=-1)[:, :num_pairs]
        partner = torch.argsort(torch.rand_like(predicted), dim=-1)[:, :num_pairs]

        pred_gap = predicted.gather(1, perm) - predicted.gather(1, partner)
        true_gap = target.gather(1, perm) - target.gather(1, partner)
        label = (true_gap > 0).to(pred_gap.dtype)

        weight = None
        if valid is not None:
            weight = (valid.gather(1, perm) * valid.gather(1, partner)).to(pred_gap.dtype)
            if weight.sum() == 0:
                return predicted.new_zeros(())
        return F.binary_cross_entropy_with_logits(
            pred_gap, label, weight=weight,
            reduction="sum" if weight is not None else "mean",
        ) / (weight.sum() if weight is not None else 1.0)
