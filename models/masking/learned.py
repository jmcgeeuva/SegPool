"""Learned mask generators: M = f_theta(Z).

Three architectures, differing only in the body that sits between a shared
input projection and a shared scalar head:

    mlp        norm -> proj -> (identity) -> head
    self_attn  norm -> proj -> self-attention -> head
    unet       norm -> proj -> 2-D U-Net over the patch grid -> head

Deliberate departures from the predecessor implementation, each for a reason:

1. All three share `norm -> proj`. In the predecessor, `mlp_gate` constructed a
   LayerNorm and never applied it, so the "same head, different body" claim was
   not actually true of the code.

2. The U-Net is 2-D over the (H, W) patch grid, not 1-D over the flattened token
   sequence. A 1-D convolution treats patch 13 and patch 14 as neighbours when
   they sit at opposite ends of adjacent rows, which discards the spatial
   inductive bias that is the only reason to reach for a U-Net -- and it is
   precisely the bias ADIOS's U-Net masking model does have.

3. The body runs at `hidden_dim` (default 256) rather than the full embedding
   width. At D = 768 a 3x3 conv U-Net is ~32M parameters, comparable to the
   encoder itself, which would hand a reviewer the "it is just extra parameters"
   objection for free. Running all three bodies at the same reduced width also
   makes ARCHITECTURE the variable across the three arms rather than capacity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MaskGenerator, register_mask_generator


def _init_small(module: nn.Module) -> None:
    """Small init so scores start near-uniform.

    At initialisation the scorer should not prefer any patch: with std 0.02 the
    spread of scores is small relative to the Gumbel noise, so early selection is
    effectively random and the policy has to be learned rather than inherited
    from the initialisation.
    """
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class _UNet2d(nn.Module):
    """Two-level U-Net over the patch grid. Input/output: (B, C, H, W).

    `F.interpolate` targets the skip connection's exact spatial size rather than
    a scale factor, so odd grids (14 -> 7 -> 3) round-trip correctly.
    """

    def __init__(self, dim: int):
        super().__init__()
        conv = lambda cin, cout: nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU()
        )
        self.enc1 = conv(dim, dim)
        self.enc2 = conv(dim, dim)
        self.bottleneck = conv(dim, dim)
        self.dec2 = conv(dim * 2, dim)
        self.dec1 = conv(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        x = self.enc2(F.max_pool2d(s1, 2, ceil_mode=True))
        s2 = x
        x = self.bottleneck(F.max_pool2d(s2, 2, ceil_mode=True))
        x = F.interpolate(x, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec2(torch.cat([x, s2], dim=1))
        x = F.interpolate(x, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec1(torch.cat([x, s1], dim=1))


class _SelfAttn(nn.Module):
    """Pre-norm self-attention block over the token axis. (B, N, C) -> (B, N, C)."""

    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        out, _ = self.attn(h, h, h, need_weights=False)
        return x + out


class LearnedMaskBase(MaskGenerator):
    """Shared scaffolding for the three learned generators.

    Args (beyond MaskGenerator's):
        hidden_dim   : width of the body
        num_heads    : heads for the self-attention body
        use_pos_embed: add a learnable positional embedding before scoring.

    `use_pos_embed` defaults to False, matching the predecessor, where masking
    was applied to `patch_embed` output BEFORE the ViT's positional embedding was
    added. That makes the score a pure function of patch CONTENT: an `mlp`
    scorer structurally cannot learn "mask the centre of the image", because it
    never sees where a patch is. Whether that is a feature or a handicap is an
    empirical question, so it is a flag rather than a hard-coded choice.
    """

    is_learned = True
    #: The straight-through estimator is the ONLY training signal these three
    #: have. Detaching the selection path would leave the scorer at its
    #: initialisation for the whole run.
    detach_scores = False

    def __init__(self, *, hidden_dim: int = 256, num_heads: int = 8,
                 use_pos_embed: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.use_pos_embed = use_pos_embed

        self.norm = nn.LayerNorm(self.embed_dim)
        self.proj = nn.Linear(self.embed_dim, hidden_dim)
        self.body = self._build_body(hidden_dim, num_heads)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        if use_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, self.embed_dim))
            nn.init.normal_(self.pos_embed, std=0.02)
        else:
            self.pos_embed = None

        _init_small(self.proj)
        _init_small(self.body)
        _init_small(self.head)

    def _build_body(self, dim: int, num_heads: int) -> nn.Module:
        raise NotImplementedError

    def _apply_body(self, h: torch.Tensor) -> torch.Tensor:
        return self.body(h)

    def score(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed
        h = self.proj(self.norm(tokens))
        h = self._apply_body(h)
        return self.head(h).squeeze(-1)


@register_mask_generator("mlp")
class MLPMask(LearnedMaskBase):
    """norm -> linear -> head. Per-patch, content-only, no interaction between
    patches: the score of patch i depends on patch i alone."""

    def _build_body(self, dim: int, num_heads: int) -> nn.Module:
        return nn.Sequential(nn.GELU(), nn.Linear(dim, dim), nn.GELU())


@register_mask_generator("self_attn")
class SelfAttnMask(LearnedMaskBase):
    """norm -> self-attention -> head. Scores can depend on the whole image, and
    the policy is permutation-equivariant unless `use_pos_embed` is set."""

    def _build_body(self, dim: int, num_heads: int) -> nn.Module:
        return _SelfAttn(dim, num_heads)


@register_mask_generator("unet")
class UNetMask(LearnedMaskBase):
    """norm -> 2-D U-Net over the patch grid -> head. The closest architectural
    analogue to ADIOS's masking model, and the arm where the comparison to it is
    most direct."""

    def _build_body(self, dim: int, num_heads: int) -> nn.Module:
        return _UNet2d(dim)

    def _apply_body(self, h: torch.Tensor) -> torch.Tensor:
        batch, num_patches, dim = h.shape
        height, width = self.grid_size
        grid = h.transpose(1, 2).reshape(batch, dim, height, width)
        grid = self.body(grid)
        return grid.reshape(batch, dim, num_patches).transpose(1, 2)
