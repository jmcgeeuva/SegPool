"""The pretraining model: encoder + mask generator + decoder.

    z         = patch_embed(image)                     (B, N, D)
    m         = f_theta(z)                             (B, N)     -- the policy
    z_tilde   = z - m * (z - z_MASK)                              -- substitution
    pred      = decoder(encoder(z_tilde))              (B, N, C*P*P)
    L         = (1 / Omega) * || target - pred ||_1  over masked patches only

The only thing that differs between experiments is where `m` comes from.
Everything else in this file is shared by every arm.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .backbone import ViTEncoder
from .decoder import MAEDecoder
from .masking import MaskOutput, apply_mask, build_mask_generator
from .masking.schedule import LearnedFraction, Schedule
from .patchify import patchify


class MaskedAutoencoder(nn.Module):
    """Args:
        mask_source     : registry name, e.g. 'unet', 'random', 'hpm'
        mask_kwargs     : per-source options (arch, hint_ratio, grad_path, ...)
        ratio_schedule  : r(t). One object, shared with every source.
        learned_fraction: rho(t). Ignored by non-learned sources.
        loss_type       : 'l1' (default, matching the project's formulation) or 'l2'
        norm_pix_loss   : normalise each patch target by its own mean/std before
                          the loss, as in MAE. Improves representation quality and
                          makes the loss scale-free, at the cost of making the
                          raw pixel PSNR harder to interpret -- which is one more
                          reason PSNR is not the headline metric here.
        mask_token_per_position : z_MASK_i varies with i rather than being one
                          shared token. Off by default; the formulation permits
                          either and one shared token is the standard choice.
    """

    def __init__(
        self,
        *,
        mask_source: str,
        ratio_schedule: Schedule,
        learned_fraction: Optional[LearnedFraction] = None,
        mask_kwargs: Optional[dict] = None,
        model_name: str = "vit_base_patch16_224",
        img_size: int = 224,
        patch_size: int = 16,
        pretrained: bool = False,
        in_channels: int = 3,
        decoder_dim: int = 512,
        decoder_depth: int = 4,
        decoder_heads: int = 16,
        loss_type: str = "l1",
        norm_pix_loss: bool = True,
        mask_token_per_position: bool = False,
    ):
        super().__init__()
        if loss_type not in ("l1", "l2"):
            raise ValueError(f"loss_type must be 'l1' or 'l2', got {loss_type!r}")

        self.encoder = ViTEncoder(
            model_name=model_name, img_size=img_size,
            patch_size=patch_size, pretrained=pretrained,
        )
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.grid_size = self.encoder.grid_size
        self.num_patches = self.encoder.num_patches
        self.loss_type = loss_type
        self.norm_pix_loss = norm_pix_loss

        self.mask_generator = build_mask_generator(
            mask_source,
            num_patches=self.num_patches,
            embed_dim=self.encoder.embed_dim,
            grid_size=self.grid_size,
            ratio_schedule=ratio_schedule,
            learned_fraction=learned_fraction,
            **(mask_kwargs or {}),
        )
        self.mask_source = mask_source

        num_tokens = self.num_patches if mask_token_per_position else 1
        self.mask_token = nn.Parameter(torch.zeros(1, num_tokens, self.encoder.embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.decoder = MAEDecoder(
            embed_dim=self.encoder.embed_dim,
            patch_dim=in_channels * patch_size * patch_size,
            num_patches=self.num_patches,
            decoder_dim=decoder_dim,
            depth=decoder_depth,
            num_heads=decoder_heads,
            num_prefix_tokens=self.encoder.num_prefix_tokens,
        )

    # -- targets --------------------------------------------------------------

    def build_target(self, images: torch.Tensor):
        """Patchified target, plus the statistics needed to undo the standardisation.

        Returns (target, patch_mean, patch_std). The statistics are computed from
        the RAW patches and must be carried alongside the target, because once
        the target is standardised they are no longer recoverable from it -- its
        per-patch mean is 0 and its per-patch std is 1 by construction.

        Failing to carry them is not a hypothetical: the visualisation and the
        PSNR/SSIM metric both tried to invert the standardisation using
        statistics taken from the ALREADY-standardised target, which is exactly
        the no-op `pred * 1 + 0`. Predictions were then handed to a denormaliser
        expecting pixel-space values, which is why reconstructions rendered as
        flat colour casts.
        """
        target = patchify(images, self.patch_size)
        if not self.norm_pix_loss:
            return target, None, None
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True, unbiased=False)
        std = torch.sqrt(var + 1e-6)
        return (target - mean) / std, mean, std

    def to_pixel_space(self, patches: torch.Tensor,
                       patch_mean: Optional[torch.Tensor],
                       patch_std: Optional[torch.Tensor]) -> torch.Tensor:
        """Undo the norm_pix_loss standardisation, back to normalised-image space.

        A no-op when norm_pix_loss is off. Note this hands the prediction the
        per-patch mean and standard deviation of the TARGET -- information the
        model never predicted. That makes any reconstruction metric computed
        downstream optimistic, and is one more reason PSNR/SSIM are supporting
        numbers here rather than headline ones.
        """
        if patch_mean is None or patch_std is None:
            return patches
        return patches * patch_std + patch_mean

    # -- forward --------------------------------------------------------------

    def forward(self, images: torch.Tensor, epoch: int = 0,
                seg_labels: Optional[torch.Tensor] = None) -> dict:
        """seg_labels: (B, H, W) region ids of THIS view, from a precomputed cache
        (data/segcache.py). When given, segpool uses them instead of segmenting."""
        tokens = self.encoder.embed_patches(images)

        ctx: dict = {}
        if getattr(self.mask_generator, "requires_cls_attention", False):
            # AttMask ranks patches by the encoder's own attention over the
            # COMPLETE image, so this pass sees unmasked tokens. It runs under
            # no_grad inside cls_attention -- the attention is a policy input,
            # not a differentiable path, and treating it as one would let the
            # encoder learn to make itself easy to mask.
            ctx["cls_attention"] = self.encoder.cls_attention(tokens)

        if (getattr(self.mask_generator, "requires_segmentation", False)
                and self.mask_generator.training):
            # segpool builds its target by merging the reconstruction loss with a
            # segmentation of THIS view -- the augmented crop, not the source
            # image -- or the regions would not line up with the patches. Only
            # while training: the target feeds a training loss and nothing else,
            # and the segmenter is not free.
            ctx["seg_labels"] = (seg_labels if seg_labels is not None
                                 else self.mask_generator.segment_batch(images))

        mask_out: MaskOutput = self.mask_generator(tokens, epoch, ctx)
        masked_tokens = apply_mask(tokens, mask_out.mask_value, self.mask_token)

        encoded = self.encoder.forward_tokens(masked_tokens)
        pred = self.decoder(encoded)

        target, patch_mean, patch_std = self.build_target(images)
        loss, per_patch = self._reconstruction_loss(pred, target, mask_out.is_masked)

        # HPM's difficulty predictor is supervised by the error the mask it chose
        # actually produced, so the hook runs after the decoder rather than
        # inside the generator's forward.
        ctx["recon_per_patch"] = per_patch
        ctx["recon_per_patch_valid"] = mask_out.is_masked
        extra_aux = self.mask_generator.post_reconstruction_loss(ctx)

        aux_loss = mask_out.aux_loss
        if extra_aux is not None:
            aux_loss = aux_loss + extra_aux

        return {
            "loss": loss + aux_loss,
            "recon_loss": loss.detach(),
            "aux_loss": aux_loss.detach() if torch.is_tensor(aux_loss) else aux_loss,
            "pred": pred,
            "target": target,
            # Carried so the standardisation can be inverted downstream; None
            # when norm_pix_loss is off.
            "patch_mean": patch_mean,
            "patch_std": patch_std,
            "mask_out": mask_out,
            "recon_per_patch": per_patch,
            # Scalars a mask source reports about its own supervision, e.g.
            # segpool's agreement with its target; averaged into the epoch log.
            "mask_metrics": {key[len("metric/"):]: value for key, value in ctx.items()
                             if key.startswith("metric/")},
            # segpool's regions and the target G it just trained against, for the
            # end-of-epoch figure. None for every other source, and in eval.
            "seg_labels": ctx.get("seg_labels"),
            "segpool_target": ctx.get("segpool_target"),
            "segpool_target_valid": ctx.get("segpool_target_valid"),
        }

    def _reconstruction_loss(self, pred: torch.Tensor, target: torch.Tensor,
                             is_masked: torch.Tensor):
        """L = (1 / Omega(I^M)) * || I^M - phi(I_m) ||_1, over masked patches only.

        `is_masked` is detached by construction (MaskOutput guarantees it). That
        matters: if Omega were differentiable through the mask, the model could
        lower the loss by masking fewer patches instead of reconstructing them
        better, which is the collapse this project exists to prevent.
        """
        error = (pred - target).abs() if self.loss_type == "l1" else (pred - target) ** 2
        per_patch = error.mean(dim=-1)                                   # (B, N)
        weight = is_masked.to(per_patch.dtype)
        loss = (per_patch * weight).sum() / weight.sum().clamp_min(1.0)
        return loss, per_patch.detach()

    # -- parameter groups -----------------------------------------------------

    def param_groups(self, weight_decay: float = 0.05,
                     mask_generator_lr_scale: float = 1.0) -> list[dict]:
        """Separate the mask generator so its learning rate can be scaled.

        Also excludes every 1-D parameter (norms, biases) from weight decay.
        NOTE: `mask_token`, `cls_token` and `pos_embed` are (1, *, D) tensors,
        so `ndim > 1` puts them in the DECAY group. This matches original MAE /
        HPM (whose add_weight_decay also only skips 1-D params), and every
        500-epoch run used it, so do not change it mid-study: z_MASK shrinks
        from |z|~0.26 (epoch 50) to ~0.14 (epoch 500), against |patch token|~11.
        Consequence: replacing even 10% of patches with the mask token shifts
        the [CLS] feature (cos 0.92 to clean) enough to break a probe trained on
        clean features. Use token-drop occlusion for evaluation.
        """
        generator_params = set(id(p) for p in self.mask_generator.parameters())
        groups = {
            "decay": {"params": [], "weight_decay": weight_decay, "lr_scale": 1.0},
            "no_decay": {"params": [], "weight_decay": 0.0, "lr_scale": 1.0},
            "gen_decay": {"params": [], "weight_decay": weight_decay,
                          "lr_scale": mask_generator_lr_scale},
            "gen_no_decay": {"params": [], "weight_decay": 0.0,
                             "lr_scale": mask_generator_lr_scale},
        }
        for param in self.parameters():
            if not param.requires_grad:
                continue
            is_gen = id(param) in generator_params
            decays = param.ndim > 1
            key = ("gen_" if is_gen else "") + ("decay" if decays else "no_decay")
            groups[key]["params"].append(param)
        return [g for g in groups.values() if g["params"]]
