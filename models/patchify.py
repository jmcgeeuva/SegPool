"""Image <-> patch-sequence conversion.

Ported from the predecessor repository (MaskVLM/source/masking/patchify.py),
generalised to a non-square image size and an explicit channel count.
"""

from __future__ import annotations

import torch


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, N, C * P * P)"""
    batch, channels, height, width = images.shape
    p = patch_size
    if height % p or width % p:
        raise ValueError(f"image {height}x{width} is not divisible by patch size {p}")
    h, w = height // p, width // p
    x = images.reshape(batch, channels, h, p, w, p)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(batch, h * w, channels * p * p)


def unpatchify(patches: torch.Tensor, patch_size: int,
               grid_size: tuple[int, int], channels: int = 3) -> torch.Tensor:
    """(B, N, C * P * P) -> (B, C, H, W)"""
    batch = patches.shape[0]
    p = patch_size
    h, w = grid_size
    x = patches.reshape(batch, h, w, channels, p, p)
    x = x.permute(0, 3, 1, 4, 2, 5)
    return x.reshape(batch, channels, h * p, w * p)


def unpatchify_scalar(values: torch.Tensor, patch_size: int,
                      grid_size: tuple[int, int]) -> torch.Tensor:
    """(B, N) -> (B, 1, H, W), filling each patch with its scalar value.

    Used to render a mask or a per-patch score as an image-shaped overlay.
    """
    batch = values.shape[0]
    p = patch_size
    h, w = grid_size
    x = values.reshape(batch, h, w)
    x = x[:, :, None, :, None].expand(batch, h, p, w, p)
    return x.reshape(batch, 1, h * p, w * p)
