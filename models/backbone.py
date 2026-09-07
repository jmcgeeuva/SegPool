"""ViT encoder.

Masking in this project SUBSTITUTES a learnable token rather than dropping the
masked patches, following the formulation

    z_tilde_i = z_i - m_i * (z_i - z_MASK_i)

so the encoder always sees all N tokens. This differs from MAE, which drops
masked patches and feeds only the visible ones to the encoder. The substitution
form is required here: a policy that decides WHICH patches to mask must be able
to receive gradient through the mask value, and dropping tokens makes the
selection a hard non-differentiable gather with nothing to differentiate. It is
also what SimMIM does, and what the predecessor multimodal work did.

The cost is real -- the encoder runs on N tokens rather than 0.25N -- and it is
the same cost for every arm, so it does not affect any comparison.
"""

from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn


class ViTEncoder(nn.Module):
    """timm ViT split so masking can happen between patch embedding and blocks.

    Args:
        model_name : timm model. When `pretrained` is set, the weights TAG must be
                     given explicitly (e.g. `vit_base_patch16_224.mae`) -- an
                     untagged name resolves to whatever timm currently considers
                     default, which changes across releases. In timm 1.0.19
                     `vit_base_patch16_224` resolves to `augreg2_in21k_ft_in1k`,
                     a later recipe than the `augreg_in21k_ft_in1k` the
                     predecessor multimodal work used. Two runs a year apart
                     would silently start from different weights.
        img_size   : input resolution; the positional embedding is resampled if
                     it differs from the checkpoint's.
        pretrained : ImageNet-pretrained init. FALSE is the right default for a
                     masking study -- pretrained weights already encode what is
                     salient, which is most of what the mask policy is supposed
                     to be discovering, so starting from them hands every
                     learned arm part of the answer.
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        img_size: int = 224,
        patch_size: int = 16,
        pretrained: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        if pretrained and "." not in model_name:
            raise ValueError(
                f"model.pretrained is true but model.name={model_name!r} carries no "
                f"weights tag, so timm would pick its current default and the run "
                f"would not be reproducible across timm versions. Name the tag, "
                f"e.g. '{model_name}.augreg_in21k_ft_in1k' (what the predecessor "
                f"multimodal work used) or '{model_name}.mae' (MAE self-supervised)."
            )
        self.vit = timm.create_model(
            model_name, pretrained=pretrained, img_size=img_size,
            patch_size=patch_size, drop_path_rate=drop_path_rate, num_classes=0,
        )
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = self.vit.embed_dim
        self.grid_size = tuple(self.vit.patch_embed.grid_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.num_prefix_tokens = self.vit.num_prefix_tokens

    # -- staged forward -------------------------------------------------------

    def embed_patches(self, images: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, N, D), before positional embedding and [CLS].

        Masking is applied to this output. A mask generator therefore scores
        POSITION-FREE patch content unless it adds its own positional embedding
        (see LearnedMaskBase.use_pos_embed).
        """
        return self.vit.patch_embed(images)

    def forward_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, N, D) -> (B, num_prefix + N, D). Adds [CLS] and position."""
        x = self.vit._pos_embed(tokens)
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)
        x = self.vit.blocks(x)
        return self.vit.norm(x)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Unmasked encode, for linear probe / kNN / finetune."""
        return self.forward_tokens(self.embed_patches(images))

    def pool(self, encoded: torch.Tensor, mode: str = "cls") -> torch.Tensor:
        """Sequence -> single vector. 'cls' or 'mean' over patch tokens."""
        if mode == "cls":
            if self.num_prefix_tokens == 0:
                return encoded.mean(dim=1)
            return encoded[:, 0]
        if mode == "mean":
            return encoded[:, self.num_prefix_tokens:].mean(dim=1)
        raise ValueError(f"pool mode must be 'cls' or 'mean', got {mode!r}")

    # -- attention readout ----------------------------------------------------

    @torch.no_grad()
    def cls_attention(self, tokens: torch.Tensor) -> torch.Tensor:
        """[CLS]-to-patch attention of the last block, averaged over heads.

        Recomputed from the last block's qkv projection rather than read out of
        the forward pass: timm runs attention through fused scaled-dot-product
        attention, which never materialises the attention matrix. Recomputing
        one block's attention costs a single extra matmul and keeps the encoder
        on the fast path for every arm that does not need this.

        Consumed by the AttMask ports. Returns (B, N), softmax-normalised over
        patches (the [CLS] self-attention column is dropped and the remainder
        renormalised, so the values sum to 1 across patches).
        """
        if self.num_prefix_tokens == 0:
            raise RuntimeError("cls_attention needs a [CLS] token; this ViT has none")

        x = self.vit._pos_embed(tokens)
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)
        for block in self.vit.blocks[:-1]:
            x = block(x)
        last = self.vit.blocks[-1]
        h = last.norm1(x)

        attn = last.attn
        batch, seq, dim = h.shape
        qkv = attn.qkv(h).reshape(batch, seq, 3, attn.num_heads, dim // attn.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])

        scale = 1.0 / math.sqrt(q.shape[-1])
        # Only the [CLS] query row is needed, so score one query against all keys
        # instead of forming the full seq x seq matrix.
        cls_q = q[:, :, 0:1] * scale                       # (B, heads, 1, head_dim)
        logits = (cls_q @ k.transpose(-2, -1)).squeeze(2)  # (B, heads, seq)
        weights = logits.softmax(dim=-1).mean(dim=1)       # (B, seq)

        patch_weights = weights[:, self.num_prefix_tokens:]
        return patch_weights / patch_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
