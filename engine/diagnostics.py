"""Mask diagnostics, aimed squarely at the collapse question.

A reviewer asked what structurally prevents the mask from converging to "mask
nothing". The answer has to be a mechanism in the code AND a figure, so these
metrics exist to produce that figure. The headline one is `realized_ratio`
against `ratio_target` over epochs: a collapsing run and a non-collapsing run
plotted side by side answer the question faster than a paragraph does.

Under `enforcement='topk'` the realized ratio equals r(t) by construction, so
that curve is flat-on-target by design -- that IS the result, and the comparison
plot is against an `enforcement='penalty'` run where it is free to drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class CollapseThresholds:
    """Tolerances for the automatic collapse detector.

    ratio_tolerance: absolute drift of the realized (or soft) ratio from r(t)
        that counts as collapse. 0.05 is well outside anything topk enforcement
        can produce (it produces exactly 0.0) and well inside the drift a
        genuinely collapsing penalty run shows.
    min_frequency_entropy: normalised entropy of the per-patch selection
        frequency. 1.0 means every patch is masked equally often over the epoch,
        which is what random masking gives. A policy that fixates on the same
        patches every time drives this down. 0.8 leaves room for a strongly
        preferential but still varied policy.
    min_score_spread: std(scores) / mean(|scores|), averaged over samples. Near
        zero means the scorer assigns every patch essentially the same value, so
        the selection is decided by tie-breaking noise -- degenerate even though
        the ratio looks perfect.

        RELATIVE, not absolute, because top-k is scale-invariant and the sources
        do not share a scale. AttMask's scores are a softmax over 196 patches, so
        they sit around 5e-3 with a standard deviation of 3e-3; a learned
        scorer's logits sit around 4e-2 with a standard deviation of 5e-2. An
        absolute threshold that admits the second flags the first as collapsed
        while it is working perfectly well. On the relative measure those are
        0.59 and 1.26, against 3e-7 for a genuinely degenerate scorer.
    min_surrogate_active: fraction of patches whose straight-through surrogate
        still has usable derivative. Top-k depends only on the ranking, so
        nothing constrains the magnitude of the scores; left unchecked they grow
        without bound and a raw-unit sigmoid surrogate saturates. On the first
        full STL-10 run the scores went from 0.07 to 2.2e5 and by epoch 49 of 200
        only the single patch at the decision boundary still received gradient --
        while loss, ratio and entropy all looked healthy the whole way. 0.05
        is well above the 1/N floor that total saturation produces.
    min_policy_snr: std(scores/tau) / GUMBEL_STD under Gumbel sampling. Below
        this, the Gumbel noise rather than the policy is deciding which patches
        get masked, and a learned arm is silently behaving like `random` while
        the loss, the ratio and the entropy all look normal. 0.25 is where the
        policy still moves a meaningful fraction of the selection.
    """

    ratio_tolerance: float = 0.05
    min_frequency_entropy: float = 0.80
    min_score_spread: float = 0.01
    min_policy_snr: float = 0.25
    min_surrogate_active: float = 0.05


@dataclass
class MaskDiagnostics:
    """Accumulates mask statistics over one epoch.

    Every accumulator is a tensor on the training device so `update` adds no
    host synchronisation to the training step; the reduction to Python floats
    happens once per epoch in `summary`.
    """

    num_patches: int
    device: torch.device
    thresholds: CollapseThresholds = field(default_factory=CollapseThresholds)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        z = lambda: torch.zeros((), device=self.device, dtype=torch.float64)
        self._patch_counts = torch.zeros(self.num_patches, device=self.device,
                                         dtype=torch.float64)
        self._samples = z()
        self._steps = z()
        self._ratio_sum = z()
        self._soft_ratio_sum = z()
        self._target_sum = z()
        self._score_std_sum = z()
        self._score_spread_sum = z()
        self._surrogate_active_sum = z()
        self._content_rho_sum = z()
        self._content_steps = z()
        self._var_masked_sum = z()
        self._var_visible_sum = z()
        self._snr_sum = z()
        self._snr_steps = z()

    @staticmethod
    def _spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Mean per-sample Spearman rank correlation between two (B, N) tensors."""
        ra = a.argsort(-1).argsort(-1).double()
        rb = b.argsort(-1).argsort(-1).double()
        ra = ra - ra.mean(-1, keepdim=True)
        rb = rb - rb.mean(-1, keepdim=True)
        return ((ra * rb).sum(-1) /
                (ra.norm(dim=-1) * rb.norm(dim=-1)).clamp_min(1e-9)).mean()

    @torch.no_grad()
    def update_content(self, mask_out, patch_variance: torch.Tensor) -> None:
        """Correlate the mask with how much detail each patch carries.

        THE question a reviewer asks about a learned mask is what stops it
        reaching a trivial solution. The ratio constraint blocks "mask nothing",
        but it does not block "mask whatever is cheapest to reconstruct" -- and a
        policy trained to MINIMISE reconstruction loss has exactly that
        incentive, because masking a low-information patch costs the loss less
        than masking a detailed one.

        `mask/content_rho` is the rank correlation between the mask score and
        per-patch pixel variance:

            ~0   the mask is content-agnostic (random, grid, block)
            < 0  the mask prefers FLAT patches
            > 0  the mask prefers DETAILED patches

        READ THE SIGN WITH CARE UNDER norm_pix_loss, which is the default. The
        gloss this docstring used to carry -- negative means "taking the easy
        way out" -- is the RAW-PIXEL intuition, and norm_pix_loss removes its
        premise: each target patch is standardised by its own mean and std, so
        a flat patch's target is its own faint texture amplified to unit
        variance, i.e. close to unpredictable noise, while a high-contrast
        patch keeps structure that survives standardisation and can be
        predicted.

        Measured on this project's own `random` checkpoints (n=64 images, four
        checkpoints, one fixed mask), per-patch loss is weakly ANTI-correlated
        with patch pixel variance: Spearman -0.085, -0.062, -0.132, -0.014 at
        epochs 49/99/149/199. So under norm_pix_loss a correctly functioning
        hard-patch miner is EXPECTED to show content_rho < 0, and the `hpm` arm
        doing so is not evidence of degeneracy. Use
        `scripts/analysis/decompose_patch_loss.py` to re-measure the sign before reading
        anything into it for a given dataset or loss configuration.

        `mask/variance_ratio` is the same story in raw units: mean patch variance
        of masked patches over that of visible ones. 1.0 is content-agnostic.
        """
        scores = mask_out.scores
        if scores is None:
            return
        self._content_rho_sum += self._spearman(scores.double(), patch_variance.double())
        is_masked = mask_out.is_masked.bool()
        if is_masked.any() and (~is_masked).any():
            self._var_masked_sum += patch_variance[is_masked].double().mean()
            self._var_visible_sum += patch_variance[~is_masked].double().mean()
        self._content_steps += 1

    @torch.no_grad()
    def update(self, mask_out) -> None:
        is_masked = mask_out.is_masked.double()
        batch = is_masked.shape[0]
        self._patch_counts += is_masked.sum(dim=0)
        self._samples += batch
        self._steps += 1
        self._ratio_sum += is_masked.mean()
        self._surrogate_active_sum += float(getattr(mask_out, 'surrogate_active', 1.0))
        self._soft_ratio_sum += mask_out.mask_value.detach().double().mean()
        self._target_sum += float(mask_out.ratio_target)
        if mask_out.scores is not None:
            scores = mask_out.scores.double()
            self._score_std_sum += scores.std(dim=-1).mean()
            self._score_spread_sum += (scores.std(dim=-1)
                                       / scores.abs().mean(dim=-1).clamp_min(1e-12)).mean()
        if getattr(mask_out, 'policy_snr', -1.0) >= 0.0:
            self._snr_sum += float(mask_out.policy_snr)
            self._snr_steps += 1

    @torch.no_grad()
    def all_reduce(self) -> None:
        """Sum every accumulator across ranks, so the epoch summary describes the
        whole run rather than rank 0's slice of it."""
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()):
            return
        for tensor in (self._patch_counts, self._samples, self._steps,
                       self._ratio_sum, self._soft_ratio_sum,
                       self._target_sum, self._score_std_sum,
                       self._score_spread_sum, self._snr_sum, self._snr_steps,
                       self._surrogate_active_sum,
                       self._content_rho_sum, self._content_steps,
                       self._var_masked_sum, self._var_visible_sum):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def summary(self) -> dict:
        steps = self._steps.clamp_min(1)
        frequency = (self._patch_counts / self._samples.clamp_min(1))    # (N,)

        # Normalised entropy of the per-patch selection frequency, treating the
        # frequency map as a distribution over patches. 1.0 = every patch chosen
        # equally often (random masking); lower = the policy fixates.
        probs = frequency / frequency.sum().clamp_min(1e-12)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
        normalized_entropy = entropy / torch.log(
            torch.tensor(float(self.num_patches), device=self.device, dtype=torch.float64)
        )

        return {
            "mask/realized_ratio": float(self._ratio_sum / steps),
            "mask/soft_ratio": float(self._soft_ratio_sum / steps),
            "mask/ratio_target": float(self._target_sum / steps),
            "mask/ratio_error": float((self._ratio_sum - self._target_sum) / steps),
            "mask/frequency_entropy": float(normalized_entropy),
            "mask/frequency_std": float(frequency.std()),
            "mask/frequency_max": float(frequency.max()),
            "mask/frequency_min": float(frequency.min()),
            "mask/score_spatial_std": float(self._score_std_sum / steps),
            "mask/score_spread": float(self._score_spread_sum / steps),
            # -1 = deterministic top-k, no sampling noise to compete with.
            "mask/policy_snr": (float(self._snr_sum / self._snr_steps)
                                if float(self._snr_steps) > 0 else -1.0),
            "mask/surrogate_active": float(self._surrogate_active_sum / steps),
            "mask/content_rho": (float(self._content_rho_sum / self._content_steps)
                                 if float(self._content_steps) > 0 else 0.0),
            "mask/variance_ratio": (float(self._var_masked_sum
                                          / self._var_visible_sum.clamp_min(1e-12))
                                    if float(self._var_visible_sum) > 0 else 1.0),
            "_frequency_map": frequency.float().cpu(),
        }

    def check_collapse(self, summary: dict) -> list[str]:
        """Return a list of human-readable collapse warnings. Empty is healthy.

        Both the hard and the soft ratio are checked. Under mask_mode='soft' the
        hard ratio can sit exactly on target while mean(m) drifts toward zero --
        that is the partial-leak collapse, where every patch is nominally masked
        but only faintly, and it is invisible to a hard-ratio check alone.
        """
        warnings: list[str] = []
        target = summary["mask/ratio_target"]
        tol = self.thresholds.ratio_tolerance

        for key, label in (("mask/realized_ratio", "realized ratio"),
                           ("mask/soft_ratio", "soft ratio mean(m)")):
            drift = summary[key] - target
            if abs(drift) > tol:
                direction = "BELOW" if drift < 0 else "above"
                warnings.append(
                    f"{label} {summary[key]:.4f} is {abs(drift):.4f} {direction} "
                    f"r(t)={target:.4f} (tolerance {tol})"
                    + (" -- the mask is vanishing" if drift < -tol else "")
                )

        if summary["mask/frequency_entropy"] < self.thresholds.min_frequency_entropy:
            warnings.append(
                f"per-patch frequency entropy {summary['mask/frequency_entropy']:.4f} "
                f"< {self.thresholds.min_frequency_entropy}: the policy is masking "
                f"nearly the same patches every step"
            )
        active = summary.get("mask/surrogate_active", 1.0)
        if active < self.thresholds.min_surrogate_active:
            warnings.append(
                f"surrogate active fraction {active:.4f} < "
                f"{self.thresholds.min_surrogate_active}: the straight-through "
                f"estimator has saturated and almost no patch receives gradient, "
                f"so the policy has stopped learning even though the ratio, "
                f"entropy and loss all look healthy"
            )

        snr = summary.get("mask/policy_snr", -1.0)
        if 0.0 <= snr < self.thresholds.min_policy_snr:
            warnings.append(
                f"policy signal-to-noise {snr:.4f} < {self.thresholds.min_policy_snr}: "
                f"the Gumbel perturbation, not f_theta, is deciding which patches "
                f"are masked -- this arm is behaving like `random` regardless of "
                f"what it learned. Lower mask.kwargs.tau or set gumbel: false"
            )
        spread = summary.get("mask/score_spread", 0.0)
        if 0.0 < spread < self.thresholds.min_score_spread:
            warnings.append(
                f"relative score spread {spread:.2e} < "
                f"{self.thresholds.min_score_spread}: scores are near-identical "
                f"across patches, so selection is decided by tie-breaking noise"
            )
        return warnings


class MaskStability:
    """Mask overlap between consecutive epochs on a FIXED probe batch.

    Is the policy converging or thrashing? Measured on the same images every
    epoch, with the generator in eval mode, so the only thing that can move the
    mask is the policy itself -- not augmentation, not the data order.

    Reported as IoU: 1.0 means the policy is unchanged since last epoch, and a
    value near r(t) means the two masks agree no more than two independent
    random masks of that ratio would.
    """

    def __init__(self) -> None:
        self._previous: torch.Tensor | None = None

    @torch.no_grad()
    def update(self, is_masked: torch.Tensor) -> dict:
        current = is_masked.detach().bool().cpu()
        if self._previous is None or self._previous.shape != current.shape:
            self._previous = current
            return {}
        intersection = (current & self._previous).sum(dim=-1).float()
        union = (current | self._previous).sum(dim=-1).float().clamp_min(1.0)
        iou = (intersection / union).mean()
        self._previous = current
        return {"mask/epoch_overlap_iou": float(iou)}
