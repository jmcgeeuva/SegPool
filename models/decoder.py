"""MAE-style reconstruction decoder.

Plain self-attention blocks and a linear projection to pixel space. There is no
cross-attention and no conditioning input: this is the unimodal setting, and the
absence of a second modality is the point of the project. In the predecessor
multimodal work the decoder cross-attended to text, which meant the network
could route around a bad mask through the text embedding -- exactly the
confound that made the masking claim unidentifiable.

The decoder is deliberately shallower than MAE's (4 blocks rather than 8). It
is identical across every arm, so it cannot affect a comparison, and halving it
buys back time for the seed replication the study needs more.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from timm.models.vision_transformer import Block


class MAEDecoder(nn.Module):
    """(B, prefix + N, D_enc) -> (B, N, C * P * P).

    Args:
        embed_dim   : encoder width
        patch_dim   : C * P * P, the per-patch pixel target
        num_patches : N
        decoder_dim / depth / num_heads : decoder capacity
        num_prefix_tokens : [CLS] etc. Carried through the decoder blocks so the
            patch tokens can attend to the global summary, then dropped before
            the pixel projection.
    """

    def __init__(
        self,
        embed_dim: int,
        patch_dim: int,
        num_patches: int,
        decoder_dim: int = 512,
        depth: int = 4,
        num_heads: int = 16,
        num_prefix_tokens: int = 1,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.embed = nn.Linear(embed_dim, decoder_dim, bias=True)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_prefix_tokens + num_patches, decoder_dim)
        )
        self.blocks = nn.ModuleList([
            Block(decoder_dim, num_heads, mlp_ratio=mlp_ratio, qk_norm=True)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Linear(decoder_dim, patch_dim, bias=True)

        nn.init.normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        x = self.embed(encoded) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x)[:, self.num_prefix_tokens:]
