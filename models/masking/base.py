"""The MaskGenerator interface, the registry, and the shared mask application.

Everything that produces a mask in this project -- the learned generators, the
heuristic baselines, the ports of prior policies, and the controls -- is a
subclass of `MaskGenerator` and is selected by config string. A subclass
implements `score()` and, if it needs structured selection, `select()`. It does
NOT implement the budget, the schedule, the straight-through estimator, or the
substitution into the token sequence: those live here and are therefore
bit-identical across every arm of every experiment.

That is the whole design argument. The claim being tested is about the masking
POLICY, so the policy must be the only thing that varies. Anything a subclass
could reimplement is something that could silently differ between a learned run
and its baseline, which is exactly the failure the predecessor work was
criticised for.

Masking convention, used everywhere without exception:

    z_tilde_i = z_i - m_i * (z_i - z_MASK_i)

    m_i = 0  ->  keep the original token
    m_i = 1  ->  replace it with the learnable mask token

Variables are named `mask_value` / `is_masked` / `mask_prob` rather than a bare
`m` so the direction cannot be misread at a call site.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Type

import torch
import torch.nn as nn

from .schedule import LearnedFraction, Schedule

# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

MASK_GENERATORS: Dict[str, Type["MaskGenerator"]] = {}


def register_mask_generator(name: str) -> Callable[[Type["MaskGenerator"]], Type["MaskGenerator"]]:
    def wrap(cls: Type["MaskGenerator"]) -> Type["MaskGenerator"]:
        if name in MASK_GENERATORS:
            raise KeyError(f"mask generator {name!r} is already registered "
                           f"by {MASK_GENERATORS[name].__name__}")
        cls.registry_name = name
        MASK_GENERATORS[name] = cls
        return cls
    return wrap


def build_mask_generator(name: str, **kwargs) -> "MaskGenerator":
    if name not in MASK_GENERATORS:
        raise KeyError(
            f"unknown mask source {name!r}. Registered: {sorted(MASK_GENERATORS)}"
        )
    return MASK_GENERATORS[name](**kwargs)


# --------------------------------------------------------------------------- #
# Output container
# --------------------------------------------------------------------------- #

@dataclass
class MaskOutput:
    """What every mask source returns.

    mask_value : (B, N) the m_i that enters the substitution. Carries gradient to
                 the generator under the straight-through estimator. Binary in
                 the forward pass when mask_mode='hard'.
    is_masked  : (B, N) binary, DETACHED. Selects which patches enter the
                 reconstruction loss and defines Omega. Never used in a gradient
                 path -- the loss normalisation must not be differentiable
                 through the mask, or shrinking the mask lowers the loss for free.
    scores     : (B, N) raw per-patch scores, or None for sources that have none.
                 Diagnostics only.
    aux_loss   : scalar tensor added to the total loss (penalty enforcement, the
                 param-matched control's auxiliary path). Zero for most sources.
    ratio_target : r(t) for this epoch, for logging against the realized ratio.
    """

    mask_value: torch.Tensor
    is_masked: torch.Tensor
    scores: Optional[torch.Tensor]
    aux_loss: torch.Tensor
    ratio_target: float
    #: std(scores/tau) / GUMBEL_STD under Gumbel sampling; -1.0 when not sampling.
    policy_snr: float = -1.0
    #: fraction of patches whose straight-through surrogate still has usable
    #: derivative. Falls toward 1/N when the surrogate saturates and the policy
    #: stops learning, while loss, ratio and entropy all still look healthy.
    surrogate_active: float = 1.0

    @property
    def realized_ratio(self) -> torch.Tensor:
        """Fraction of patches actually masked, as the decoder sees it."""
        return self.is_masked.float().mean()

    @property
    def realized_soft_ratio(self) -> torch.Tensor:
        """mean(m). Differs from realized_ratio only under mask_mode='soft',
        where it is the quantity that can drift toward zero (collapse)."""
        return self.mask_value.float().mean()


class _GradientReversal(torch.autograd.Function):
    """Identity forward, negated-and-scaled gradient backward.

    Placed on the mask value only, so within a single backward pass the encoder,
    decoder and mask token still MINIMISE the reconstruction loss while f_theta
    MAXIMISES it. One loss, one optimiser, no alternating updates.
    """

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.scale * grad_output, None


def reverse_gradient(x: torch.Tensor, scale: float) -> torch.Tensor:
    return _GradientReversal.apply(x, scale)


def apply_mask(tokens: torch.Tensor,
               mask_value: torch.Tensor,
               mask_token: torch.Tensor) -> torch.Tensor:
    """z_tilde = z - m * (z - z_MASK), computed as (1 - m) * z + m * z_MASK.

    tokens     : (B, N, D)
    mask_value : (B, N)
    mask_token : (1, 1, D) or (1, N, D)

    The two forms are the same function with the same gradients, but only the
    second is EXACT for a binary mask: 0 * z is exactly 0 and 1 * z_MASK exactly
    z_MASK in every float format. The first is not. Under bf16 autocast its
    subtraction left a rounding residue of the original token at every masked
    position (~1e-4 against |z| ~ 0.1, linearly decodable to R^2 = 0.34), and a
    model trained that way reconstructed by reading the residue instead of the
    context: L1 0.21 with it, 0.93 without. tests/test_masking.py asserts exact
    equality under bf16 so the leak cannot return.
    """
    if mask_value.dim() != 2:
        raise ValueError(f"mask_value must be (B, N), got {tuple(mask_value.shape)}")
    m = mask_value.unsqueeze(-1).to(tokens.dtype)
    return (1 - m) * tokens + m * mask_token.to(tokens.dtype)


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #

class MaskGenerator(nn.Module, ABC):
    """Base class. Subclasses implement `score`; the rest is shared.

    Args:
        num_patches      : N
        embed_dim        : D of the token the scorer sees
        grid_size        : (H, W) patch grid, for spatially structured sources
        ratio_schedule   : r(t). SHARED across every source in a run.
        learned_fraction : rho(t). Ignored unless `is_learned`.
        enforcement      : 'topk'    -> exactly k = r(t)*N masked, by construction
                           'penalty' -> soft penalty lambda*(mean(m) - r(t))^2
        mask_mode        : 'hard' -> binary forward pass, straight-through gradient
                           'soft' -> continuous m in [0,1] reaches the encoder
        penalty_weight   : lambda, used only under 'penalty'
        gumbel           : sample the mask via perturb-and-top-k instead of
                           taking a deterministic top-k. OFF by default -- the
                           noise has a fixed scale of pi/sqrt(6) while a scorer's
                           outputs start near 0.05, so without a small tau the
                           sampler, not the policy, decides the mask. See
                           `_exact_topk` and MaskOutput.policy_snr.
        tau              : temperature of the relaxation / Gumbel-sigmoid
        ste              : 'threshold' -> surrogate centred on the top-k boundary
                           'sigmoid'   -> plain sigmoid(scores), the predecessor's
                                          estimator, kept for reproduction
        adversarial      : lambda for gradient reversal into f_theta. 0 (default)
                           minimises the reconstruction loss; > 0 maximises it.
        normalize_scores : standardise the scores per sample before selection.
        detach_generator_input : score a detached copy of the tokens, so f_theta's
                           gradient never reaches the encoder.

    ON `normalize_scores`. Top-k depends only on the RANKING, so the overall
    scale of the scores is a free direction that no term in the loss opposes --
    and left free it runs away. Across three 200-epoch runs the scores grew from
    ~0.1 to ~1.4e6, with the generator's head weight norm going 22.7 -> 54.

    Making the surrogate scale-invariant stopped it saturating, but not this: the
    surrogate's gradient with respect to the raw scores carries a 1/std factor,
    so as the scale grows the RELATIVE step on the ranking shrinks as 1/std^2 and
    the policy freezes. All three learned runs reached epoch-overlap IoU 1.0000 --
    a frozen ranking -- while the loss, the ratio, the entropy and the active
    surrogate fraction all looked healthy.

    Standardising pins the scale by construction. It is applied BEFORE the
    gradient is taken, not detached, so the component of the gradient that would
    merely rescale every score maps to no change in the output and receives no
    gradient: the runaway direction is removed rather than fought. Being affine
    and monotonic, it leaves the ranking -- and therefore every mask and every
    realized ratio -- untouched.

    ON `detach_generator_input`. The tokens feed BOTH the substitution and
    f_theta, so without detaching, f_theta's gradient path runs back into the
    encoder -- measured at 7.3% of the encoder's total gradient. Under gradient
    reversal that component is sign-flipped too, which trains the encoder to
    make the masker's job harder: a second adversarial game nobody asked for,
    between the encoder and a policy that reads it.

    Detaching makes f_theta a policy ON the representation rather than a second
    force shaping it, which is what the study is actually about. Default True.
    False reproduces joint encoder/policy training.

    ON `adversarial`. Trained to MINIMISE reconstruction loss, a learned policy
    converges on masking whatever is cheapest to reconstruct -- measured on this
    project's own STL-10 run, masked patches carried 31% less pixel detail than
    visible ones, stable from epoch 49. That is not the collapse the ratio
    constraint prevents; it is the objective working as written, because masking
    an informative patch costs more loss than masking a flat one.

    Every prior method flips this sign: ADIOS makes the masker maximise the SSL
    loss, HPM masks the highest predicted loss, AutoMAE is adversarial. They need
    extra machinery to stop a maximising mask from running away -- ADIOS adds
    sparsity and entropy penalties, CL-MAE adds a KL ratio term plus a
    binarisation term plus a diversity term.

    Here the budget is already pinned by construction: a maximising mask cannot
    mask more, only redistribute exactly k patches toward the hardest ones. That
    is the claim this flag exists to test -- a hard constraint should make the
    adversarial objective safe to optimise directly, with none of the
    regularisers.
    """

    #: set True by learned sources; gates the learned_fraction curriculum
    is_learned: bool = False
    #: True when the SELECTION path must not carry gradient back into score().
    #:
    #: Declared and never read until now. A source with its own supervised
    #: objective otherwise receives TWO independent gradients: its own loss, and
    #: the straight-through estimator from L_MAE, which pushes toward whatever
    #: is cheapest to mask. The reference HPM has no such path at all -- its
    #: mask comes from a no-grad forward of an EMA copy -- so True reproduces
    #: the reference and keeps `hpm` vs `self_attn` an objective comparison
    #: rather than an objective-plus-an-extra-gradient one.
    #:
    #: WHAT THIS DOES NOT EXPLAIN. It was introduced on the hypothesis that the
    #: estimator was inverting the hpm arm's ranking -- score/pixel-variance
    #: correlation running +0.24 -> -0.22 over 85 epochs. It is not: the run
    #: with this flag set reproduces the same trace (+0.29 -> -0.29 by epoch
    #: 97). The hypothesis was wrong and the flag is kept on fidelity grounds
    #: alone. See `engine.diagnostics.MaskDiagnostics.update_content` for what
    #: the sign of that correlation actually means under norm_pix_loss.
    #:
    #: False for mlp/self_attn/unet, whose ONLY training signal is that
    #: estimator -- detaching them would freeze the policy at initialisation.
    detach_scores: bool = True
    registry_name: str = "<unregistered>"

    def __init__(
        self,
        *,
        num_patches: int,
        embed_dim: int,
        grid_size: tuple[int, int],
        ratio_schedule: Schedule,
        learned_fraction: Optional[LearnedFraction] = None,
        enforcement: str = "topk",
        mask_mode: str = "hard",
        penalty_weight: float = 1.0,
        gumbel: bool = False,
        tau: float = 1.0,
        ste: str = "threshold",
        adversarial: float = 0.0,
        normalize_scores: bool = True,
        detach_generator_input: bool = True,
        **_unused,
    ) -> None:
        super().__init__()
        if enforcement not in ("topk", "penalty"):
            raise ValueError(f"enforcement must be 'topk' or 'penalty', got {enforcement!r}")
        if mask_mode not in ("hard", "soft"):
            raise ValueError(f"mask_mode must be 'hard' or 'soft', got {mask_mode!r}")
        if ste not in ("threshold", "sigmoid"):
            raise ValueError(f"ste must be 'threshold' or 'sigmoid', got {ste!r}")

        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.grid_size = tuple(grid_size)
        if self.grid_size[0] * self.grid_size[1] != num_patches:
            raise ValueError(
                f"grid_size {self.grid_size} does not tile {num_patches} patches"
            )
        self.ratio_schedule = ratio_schedule
        self.learned_fraction = learned_fraction
        self.enforcement = enforcement
        self.mask_mode = mask_mode
        self.penalty_weight = penalty_weight
        self.gumbel = gumbel
        self.tau = tau
        self.ste = ste
        self.adversarial = float(adversarial)
        self.normalize_scores = bool(normalize_scores)
        self.detach_generator_input = bool(detach_generator_input)

        # Gradient reversal acts on mask_value, which carries no gradient at all
        # when the selection path is detached -- so this combination silently
        # does nothing rather than doing the opposite of what it says.
        if self.adversarial > 0.0 and self.detach_scores:
            raise ValueError(
                f"{type(self).__name__}: adversarial={self.adversarial} has no "
                f"effect when detach_scores is True -- the reversed gradient has "
                f"no path to the scorer. Either train this source by its own "
                f"objective or by gradient reversal, not both."
            )

    # -- subclass hooks -------------------------------------------------------

    @abstractmethod
    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Per-patch mask scores (B, N). Higher = more likely to be masked."""

    def post_reconstruction_loss(self, ctx: dict) -> Optional[torch.Tensor]:
        """Auxiliary loss that needs this step's reconstruction error.

        Called by the model AFTER the decoder has run, with the per-patch error
        in ctx. Returns None for every source except HPM, whose difficulty
        predictor is supervised by exactly that signal. It is a separate hook
        rather than part of forward() because the mask has to exist before the
        reconstruction it is scored against does.
        """
        return None

    def select(self, scores: torch.Tensor, k: int, ctx: dict) -> torch.Tensor:
        """Choose exactly k patches from `scores`. Returns a hard (B, N) mask.

        Overridden by sources whose selection is structured (block, grid) rather
        than a ranking. Whatever the override does, it must return exactly k
        ones per row -- `_check_budget` asserts it.
        """
        return _exact_topk(scores, k, gumbel=self.gumbel and self.training,
                           tau=self.tau)

    # -- shared machinery -----------------------------------------------------

    def forward(self, tokens: torch.Tensor, epoch: int, ctx: Optional[dict] = None) -> MaskOutput:
        # `ctx or {}` would substitute a fresh dict for an empty one, so a
        # subclass that writes into ctx and reads it back after super().forward()
        # would silently lose the value. Bind by identity instead.
        ctx = {} if ctx is None else ctx
        batch, num_patches, _ = tokens.shape
        if num_patches != self.num_patches:
            raise ValueError(
                f"{self.registry_name}: expected {self.num_patches} patches, "
                f"got {num_patches}"
            )

        ratio_target = self.ratio_schedule.at(epoch)
        scores = self.score(tokens.detach() if self.detach_generator_input else tokens, ctx)
        if self.normalize_scores:
            centred = scores - scores.mean(dim=-1, keepdim=True)
            scores = centred / centred.std(dim=-1, keepdim=True).clamp_min(1e-6)
        if scores.shape != (batch, num_patches):
            raise ValueError(
                f"{self.registry_name}.score returned {tuple(scores.shape)}, "
                f"expected {(batch, num_patches)}"
            )

        # Kept undetached so a source with a post-reconstruction objective (HPM)
        # can supervise the very scores that produced this step's mask, without
        # a second forward pass through the scorer.
        ctx["_scores_live"] = scores

        # The SELECTION path is separate from the SUPERVISION path. A source
        # that is trained by its own objective takes a detached copy here, so
        # L_MAE cannot reach its scorer through the straight-through estimator
        # and fight that objective. See `detach_scores`.
        selection = scores.detach() if self.detach_scores else scores

        if self.enforcement == "topk":
            mask_value, is_masked = self._enforce_topk(selection, epoch, ctx)
            aux_loss = scores.new_zeros(())
        else:
            mask_value, is_masked, aux_loss = self._enforce_penalty(selection, ratio_target)

        if self.adversarial > 0.0:
            mask_value = reverse_gradient(mask_value, self.adversarial)

        return MaskOutput(
            mask_value=mask_value,
            is_masked=is_masked,
            scores=scores.detach(),
            aux_loss=aux_loss,
            ratio_target=ratio_target,
            policy_snr=self._policy_snr(scores),
            surrogate_active=ctx.pop("_surrogate_active", 1.0),
        )

    def _policy_snr(self, scores: torch.Tensor) -> float:
        """How much of the selection the POLICY decides, versus the Gumbel noise.

        Reported as std(scores / tau) / GUMBEL_STD. Near zero means the sampler
        is choosing patches essentially at random no matter what f_theta learned
        -- a failure that leaves the loss, the ratio and the entropy all looking
        normal. Infinite (returned as -1, "not applicable") when Gumbel sampling
        is off and the selection is a deterministic top-k.
        """
        # Only meaningful for a source that HAS a policy. For `random` and the
        # heuristics the scores are noise by construction, so a low ratio of
        # score spread to Gumbel spread is the intended behaviour, not a fault.
        if not (self.is_learned and self.gumbel and self.training):
            return -1.0
        with torch.no_grad():
            spread = float(scores.float().std(dim=-1).mean()) / max(self.tau, 1e-6)
        return spread / GUMBEL_STD

    def _enforce_topk(self, scores: torch.Tensor, epoch: int, ctx: dict):
        """Exactly k = round(r(t) * N) patches masked, always."""
        k = self.ratio_schedule.num_masked(epoch, self.num_patches)

        # The learned/random split of the budget. Only learned sources have a
        # curriculum; for everything else k_learned == k and the branch is inert.
        # Either way the TOTAL is k, so the realized ratio is identical across
        # sources by construction -- that is the invariant this project needs.
        if self.is_learned and self.learned_fraction is not None:
            k_learned = self.learned_fraction.num_learned(epoch, k)
        else:
            k_learned = k

        if k_learned > 0:
            hard = self.select(scores, k_learned, ctx)
        else:
            hard = torch.zeros_like(scores)
        # The scorer's own picks, before the random fill -- so a source can
        # compare the loss on the patches it chose with the loss on random ones.
        ctx["_learned_pick"] = hard.detach()

        k_random = k - k_learned
        if k_random > 0:
            hard = hard + _random_fill(hard, k_random)

        _check_budget(hard, k, self.registry_name)

        soft = self._surrogate(scores, k)
        with torch.no_grad():
            derivative = soft.float() * (1 - soft.float())
            ctx["_surrogate_active"] = float((derivative > 1e-6).float().mean())
        if self.mask_mode == "hard":
            mask_value = hard + (soft - soft.detach())
        else:
            # Soft path: a continuous m reaches the encoder, so a fraction of the
            # original token survives into z_tilde. This is the leak the hard
            # path closes; it exists to be shown failing, not to be used.
            mask_value = soft
        return mask_value, hard.detach()

    def _enforce_penalty(self, scores: torch.Tensor, ratio_target: float):
        """No budget by construction. mean(m) is pulled toward r(t) by a penalty,
        so the realized ratio is free to drift -- including to zero."""
        if self.gumbel and self.training:
            mask_prob = _gumbel_sigmoid(scores, self.tau)
        else:
            mask_prob = torch.sigmoid(scores / self.tau)

        hard = (mask_prob > 0.5).float()
        if self.mask_mode == "hard":
            mask_value = hard + (mask_prob - mask_prob.detach())
        else:
            mask_value = mask_prob

        aux_loss = self.penalty_weight * (mask_prob.mean() - ratio_target) ** 2
        return mask_value, hard.detach(), aux_loss

    def _surrogate(self, scores: torch.Tensor, k: int) -> torch.Tensor:
        """Differentiable stand-in for the top-k selection.

        'threshold' centres a sigmoid on the k-th largest score, so the surrogate
        is a relaxation of the actual selection event and the gradient is largest
        for patches near the decision boundary -- the ones whose selection could
        plausibly flip.

        'sigmoid' is the predecessor repo's estimator: a plain elementwise
        sigmoid, unrelated to the threshold, giving every patch the same
        gradient shape whether or not it was selected. Kept so its runs can be
        reproduced, not because it is correct. It saturates the same way and is
        not protected by the rescaling below.

        THE GAP IS MEASURED IN UNITS OF THE SCORE SPREAD, not in raw units.
        Top-k depends only on the ranking, so nothing in the loss constrains the
        magnitude of the scores -- and left unconstrained they grow without
        bound. On this project's first full STL-10 run they went from 0.07 to
        2.2e5, a factor of three million, and because a raw-unit sigmoid is NOT
        scale-invariant it saturated: by epoch 49 of 200, 99.5% of patches had
        exactly zero surrogate derivative and only the single patch at the
        decision boundary still received gradient. The policy froze -- overlap
        IoU reached 1.0000 -- while every other diagnostic looked healthy, since
        the ratio, the entropy and the loss were all fine.

        Dividing by the per-sample standard deviation makes the surrogate as
        scale-invariant as the selection it approximates, so tau is a
        temperature in units of the score distribution rather than an absolute
        one that silently expires.
        """
        scores_f32 = scores.float()
        if self.ste == "sigmoid":
            return torch.sigmoid(scores_f32 / self.tau).to(scores.dtype)
        k_eff = max(1, min(k, self.num_patches))
        threshold = torch.topk(scores_f32, k_eff, dim=-1).values[..., -1:].detach()
        scale = scores_f32.std(dim=-1, keepdim=True).detach().clamp_min(1e-6)
        return torch.sigmoid((scores_f32 - threshold) / (self.tau * scale)).to(scores.dtype)

    def extra_repr(self) -> str:
        objective = ("adversarial(%g)" % self.adversarial
                     if self.adversarial > 0 else "minimising")
        objective += "" if self.detach_generator_input else "+joint"
        objective += "" if self.normalize_scores else "+unnormalised"
        return (f"source={self.registry_name}, enforcement={self.enforcement}, "
                f"mask_mode={self.mask_mode}, ste={self.ste}, tau={self.tau}, "
                f"objective={objective}, {self.ratio_schedule.describe()}")


# --------------------------------------------------------------------------- #
# Selection primitives
# --------------------------------------------------------------------------- #

#: Standard deviation of the standard Gumbel distribution, pi / sqrt(6).
#: The scale the scores have to compete with under perturb-and-top-k.
GUMBEL_STD = math.pi / math.sqrt(6.0)


def _exact_topk(scores: torch.Tensor, k: int, gumbel: bool = False,
                tau: float = 1.0) -> torch.Tensor:
    """Hard (B, N) mask with exactly k ones per row.

    Scatter on the top-k indices rather than thresholding with `>=`: a threshold
    comparison selects more than k rows whenever scores tie, which under fp16 is
    not rare and would silently break the ratio guarantee.

    The top-k runs in float32. Under autocast the scores arrive as fp16, where
    the Gumbel perturbation's tail can round to +/-inf and produce NaN.

    THE TEMPERATURE IS LOAD-BEARING when `gumbel` is set. Perturb-and-top-k
    samples k patches without replacement from softmax(scores / tau), so the
    noise it adds has a fixed scale of pi/sqrt(6) ~ 1.28 while a freshly
    initialised scorer produces scores with a standard deviation around 0.05.
    Adding the noise to unscaled scores therefore makes the selection ~96%
    noise, which silently turns every learned arm into `random` while every
    other diagnostic still looks healthy. Dividing by tau first is what makes
    tau an actual exploration control rather than a dead argument.
    """
    scores_f32 = scores.float() / max(tau, 1e-6)
    if gumbel:
        noise = torch.rand_like(scores_f32).clamp_(1e-6, 1.0 - 1e-6)
        scores_f32 = scores_f32 - torch.log(-torch.log(noise))
    idx = torch.topk(scores_f32, k, dim=-1).indices
    hard = torch.zeros_like(scores_f32)
    hard.scatter_(1, idx, 1.0)
    return hard.to(scores.dtype)


def _random_fill(hard: torch.Tensor, k_random: int) -> torch.Tensor:
    """Draw k_random additional patches uniformly from the complement of `hard`."""
    with torch.no_grad():
        noise = torch.rand_like(hard.float())
        noise = noise.masked_fill(hard.bool(), -1.0)
        idx = torch.topk(noise, k_random, dim=-1).indices
        fill = torch.zeros_like(hard)
        fill.scatter_(1, idx, 1.0)
    return fill


def _gumbel_sigmoid(logits: torch.Tensor, tau: float) -> torch.Tensor:
    """Binary-concrete relaxation: sigmoid((logits + Logistic(0,1)) / tau).

    The logistic noise is the difference of two Gumbels, which is what makes this
    the two-category Gumbel-softmax written in one dimension.
    """
    logits_f32 = logits.float()
    u = torch.rand_like(logits_f32).clamp_(1e-6, 1.0 - 1e-6)
    logistic_noise = torch.log(u) - torch.log1p(-u)
    return torch.sigmoid((logits_f32 + logistic_noise) / tau).to(logits.dtype)


def _check_budget(hard: torch.Tensor, k: int, name: str) -> None:
    """The ratio guarantee, asserted where it is produced rather than trusted.

    This is cheap (one sum over a (B, N) byte-valued tensor) and it is the single
    invariant the whole comparison rests on, so it runs in every forward pass
    rather than behind a debug flag.
    """
    counts = hard.sum(dim=-1)
    if not torch.all(counts == k):
        raise RuntimeError(
            f"{name}: mask budget violated -- expected exactly {k} masked patches "
            f"per sample, got min={counts.min().item():.0f} "
            f"max={counts.max().item():.0f}. The realized ratio must match r(t) "
            f"for every mask source or the baselines are not comparable."
        )
