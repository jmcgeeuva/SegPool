"""Controls.

These exist to answer an objection that no comparison against prior work can
answer: that any gain comes from adding parameters which are functions of the
input, rather than from the masking policy those parameters produce. A win over
AttMask or HPM does not address that; a win over `random_param_matched` does.

    random_param_matched : same generator, same parameters, same forward compute
                           on Z -- but the mask is drawn at random. Isolates the
                           POLICY from the PARAMETERS.
    static_learned       : M is a free parameter vector, not conditioned on Z.
                           Isolates "learned" from "input-dependent".
    permuted             : a trained learned mask with its patch assignment
                           randomly permuted. Preserves the ratio and every
                           marginal statistic of the mask; destroys only the
                           alignment between mask and image content.
    inverted             : the complement of the learned mask. Expected to hurt.
                           If it does not, the learned policy is not doing what
                           it claims and something upstream is broken.

`permuted` and `inverted` wrap an already-trained generator and are evaluation-
time only. `random_param_matched` and `static_learned` are trained from scratch.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .base import MASK_GENERATORS, MaskGenerator, register_mask_generator
from .learned import LearnedMaskBase


@register_mask_generator("random_param_matched")
class RandomParamMatched(MaskGenerator):
    """Random masking with a fully instantiated, optimized generator attached.

    Two variants, because they answer slightly different versions of the
    objection and a reviewer may ask for either:

    grad_path='dead'
        The generator runs on Z and its output is discarded. Parameter count,
        optimizer state and forward FLOPs on the signal all match the learned
        arm; the parameters receive (numerically zero) gradients so DDP does not
        need find_unused_parameters. Weakness a reviewer can name: the
        parameters are effectively inert, so this does not control for the
        optimizer dynamics of a second module that is actually training.

    grad_path='aux'
        The generator is trained against a target that has nothing to do with
        masking -- regressing a fixed random per-patch vector -- so it receives
        real gradients and accumulates real Adam state while its output still
        never reaches the mask. Controls for optimizer dynamics as well, at the
        cost of an arbitrary `aux_weight`.

    In both variants `score()` returns noise, so the mask is uniformly random at
    exactly r(t), identical in distribution to the `random` source.
    """

    is_learned = False

    def __init__(self, *, arch: str = "unet", grad_path: str = "dead",
                 aux_weight: float = 1.0, aux_seed: int = 0, **kwargs):
        super().__init__(**kwargs)
        if grad_path not in ("dead", "aux"):
            raise ValueError(f"grad_path must be 'dead' or 'aux', got {grad_path!r}")
        if arch not in MASK_GENERATORS or not issubclass(MASK_GENERATORS[arch], LearnedMaskBase):
            raise ValueError(
                f"arch={arch!r} is not a learned generator. Choose one of "
                f"{sorted(n for n, c in MASK_GENERATORS.items() if issubclass(c, LearnedMaskBase))}"
            )
        self.grad_path = grad_path
        self.aux_weight = aux_weight
        # The matched generator. Constructed with the same arguments as the arm
        # it is matching, so the parameter count is equal by construction rather
        # than by a number copied into a config.
        self.matched = MASK_GENERATORS[arch](**kwargs)

        if grad_path == "aux":
            generator = torch.Generator().manual_seed(aux_seed)
            target = torch.randn(1, self.num_patches, generator=generator)
            self.register_buffer("aux_target", target, persistent=True)

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        # Run the matched generator for its parameters and its compute, then throw
        # the result away. `matched.score` is called directly rather than
        # `matched.forward` so no second budget enforcement happens.
        matched_scores = self.matched.score(tokens, ctx)
        ctx["_matched_scores"] = matched_scores
        return torch.rand(tokens.shape[:2], device=tokens.device, dtype=torch.float32)

    def forward(self, tokens: torch.Tensor, epoch: int, ctx: Optional[dict] = None):
        ctx = ctx if ctx is not None else {}
        out = super().forward(tokens, epoch, ctx)
        matched_scores = ctx.pop("_matched_scores")

        if self.grad_path == "dead":
            # Multiplying by zero keeps the matched parameters in the autograd
            # graph -- so every rank produces a gradient for them and DDP stays on
            # the fast path -- while contributing exactly nothing to the loss.
            out.aux_loss = out.aux_loss + 0.0 * matched_scores.sum()
        else:
            target = self.aux_target.expand_as(matched_scores).to(matched_scores.dtype)
            out.aux_loss = out.aux_loss + self.aux_weight * nn.functional.mse_loss(
                matched_scores, target
            )
        return out


@register_mask_generator("static_learned")
class StaticLearnedMask(MaskGenerator):
    """M is a free parameter vector of shape (1, N), independent of Z.

    Learned, but not input-dependent: the policy it can express is "these
    positions are always the ones worth masking". If it matches the conditional
    generators, the gain was never about reading the image.
    """

    is_learned = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.static_scores = nn.Parameter(torch.zeros(1, self.num_patches))
        nn.init.normal_(self.static_scores, std=0.02)

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        return self.static_scores.expand(tokens.shape[0], -1)


class _WrappedControl(MaskGenerator):
    """Base for controls that transform a trained generator's scores at eval time.

    Refuses to run in training mode. These controls describe a transformation of
    an already-learned policy; training through one would produce a policy that
    had adapted to the transformation, which measures something else entirely.
    """

    is_learned = False

    def __init__(self, *, wrapped: str = "unet", **kwargs):
        super().__init__(**kwargs)
        if wrapped not in MASK_GENERATORS:
            raise ValueError(f"unknown wrapped source {wrapped!r}")
        self.inner = MASK_GENERATORS[wrapped](**kwargs)
        self.wrapped_name = wrapped

    def _guard(self) -> None:
        if self.training:
            raise RuntimeError(
                f"{self.registry_name!r} is an evaluation-time control and cannot be "
                f"trained: it transforms an already-learned policy, so training "
                f"through it would produce a policy adapted to the transformation. "
                f"Load a checkpoint and run with the model in eval mode."
            )

    def load_inner_state_dict(self, state_dict: dict, prefix: str = "mask_generator.") -> None:
        """Load a trained generator's weights into `self.inner`.

        A checkpoint from a learned run stores the generator under
        `mask_generator.*`; here the same weights belong under
        `mask_generator.inner.*`, so the prefix is rewritten rather than the
        checkpoint being re-saved.
        """
        inner_state = {
            key[len(prefix):]: value
            for key, value in state_dict.items() if key.startswith(prefix)
        }
        if not inner_state:
            raise KeyError(f"no keys under {prefix!r} in the checkpoint")
        missing, unexpected = self.inner.load_state_dict(inner_state, strict=False)
        if missing:
            raise KeyError(f"checkpoint is missing generator weights: {sorted(missing)}")


@register_mask_generator("permuted")
class PermutedMask(_WrappedControl):
    """A trained learned mask with its patch assignment randomly permuted.

    Permuting the SCORES, not the resulting binary mask, keeps the score
    distribution exactly intact -- same values, same ranks, same resulting ratio
    -- and moves only which patch each score belongs to. The single thing that
    changes relative to the learned arm is the alignment between the mask and
    the image content, which is precisely the thing being claimed.
    """

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        self._guard()
        scores = self.inner.score(tokens, ctx)
        perm = torch.argsort(torch.rand_like(scores), dim=-1)
        return scores.gather(1, perm)


@register_mask_generator("inverted")
class InvertedMask(_WrappedControl):
    """Masks the complement of what the learned policy would mask.

    Negating the scores makes the shared top-k select the k LOWEST-scoring
    patches, i.e. exactly the ones the policy wanted to keep visible. This should
    be the worst-performing arm in the study. If it is not, the policy is not
    ranking patches by anything meaningful and every other result is suspect.
    """

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        self._guard()
        return -self.inner.score(tokens, ctx)
