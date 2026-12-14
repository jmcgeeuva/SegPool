"""The ViT encoder used by every evaluation, and the loader for converted checkpoints."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block


class ViTEncoder(nn.Module):
    """timm ViT whose patch embedding and blocks can be called separately."""

    def __init__(self, model_name: str = "vit_base_patch16_224", img_size: int = 224,
                 patch_size: int = 16):
        super().__init__()
        self.vit = timm.create_model(model_name, pretrained=False, img_size=img_size,
                                     patch_size=patch_size, drop_path_rate=0.0, num_classes=0)
        self.embed_dim = self.vit.embed_dim
        self.grid_size = tuple(self.vit.patch_embed.grid_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.num_prefix_tokens = self.vit.num_prefix_tokens

    def embed_patches(self, images: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, N, D), before the positional embedding and [CLS]."""
        return self.vit.patch_embed(images)

    def forward_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, N, D) -> (B, num_prefix + N, D). Adds [CLS] and position."""
        x = self.vit._pos_embed(tokens)
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)
        x = self.vit.blocks(x)
        return self.vit.norm(x)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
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


class _UnusedDecoder(nn.Module):
    """Never run. See load_encoder."""

    def __init__(self, embed_dim, patch_dim, num_tokens, dim, depth, heads):
        super().__init__()
        self.embed = nn.Linear(embed_dim, dim, bias=True)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio=4.0, qk_norm=True)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, patch_dim, bias=True)
        nn.init.normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def load_encoder(config: dict, checkpoint: str, device: torch.device) -> ViTEncoder:
    """Load the encoder written by tools/convert_checkpoint.py.

    The paper's evaluations built an encoder, a mask token and a decoder, in that order, before
    loading the weights. Only the encoder is used, but building the rest advances the random
    generator, which later seeds the probe's crops and the fine-tuning head. The two unused parts
    are still initialised (and discarded) so that the same seed gives the paper's numbers.
    """
    cfg = config["model"]
    encoder = ViTEncoder(cfg["name"], cfg["img_size"], cfg["patch_size"])
    nn.init.normal_(torch.zeros(1, 1, encoder.embed_dim), std=0.02)
    _UnusedDecoder(encoder.embed_dim, 3 * cfg["patch_size"] ** 2,
                   encoder.num_prefix_tokens + encoder.num_patches,
                   cfg["decoder_dim"], cfg["decoder_depth"], cfg["decoder_heads"])

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    weights = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
    encoder.load_state_dict(weights, strict=True)
    return encoder.to(device).eval()
