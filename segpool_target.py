# The SegPool target, used by the original-HPM-code SegPool arm (segpool_hpm.py).
#
# Moved here on 2026-11-26 from learnable_masks/models/masking/segpool.py, byte for
# byte, when our own pipeline's HPM and SegPool were retired to "Old SegPool Code".
# Every SegPool run in HPM's code before that date imported this exact function
# from the old location; the code is unchanged.
from __future__ import annotations

import torch


def pooled_loss_ground_truth(loss: torch.Tensor, labels: torch.Tensor,
                             valid: torch.Tensor | None,
                             patch_size: int,
                             shrinkage: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-patch loss merged with a segmentation, average-pooled to patches.

    loss      : (B, N) per-patch loss, N = (H / patch_size) * (W / patch_size)
    labels    : (B, H, W) integer region ids -- a partition, every pixel in one region
    valid     : (B, N) bool, which patches carry a real measurement; None = all
    shrinkage : in [0, 1], how far a measured patch is pulled onto its pooled
                value; 1 = fully (the pooled target), 0 = not at all (its own loss)

    Returns (G, G_valid), both (B, N).

    Three steps, per image:

      region mean   every pixel carries the loss of the patch it sits in, and a
                    region's mean is taken over its VALID pixels -- so it is the
                    area-weighted mean of the measured patch losses it overlaps.
                    Defined for regions of any size, including ones smaller than
                    a patch.
      patch pool    each patch averages the region means over its pixels,
                    skipping pixels whose region had no valid pixel. A patch on
                    a boundary gets the area-weighted blend of its regions.
      shrinkage     a MEASURED patch becomes shrinkage * pooled + (1 - shrinkage)
                    * its own loss. An unmeasured patch keeps the pooled value --
                    it has no loss of its own to blend in. G_valid is unchanged:
                    a measured patch always lies in a region with a mean.

    With `valid` all True this is exactly column 5 of the sam_preview figure.
    """
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")
    batch, height, width = labels.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    if loss.shape != (batch, grid_h * grid_w):
        raise ValueError(f"loss {tuple(loss.shape)} does not match a "
                         f"{grid_h}x{grid_w} grid of {patch_size}px patches")
    if valid is None:
        valid = torch.ones_like(loss, dtype=torch.bool)

    def to_pixels(t):
        return (t.reshape(batch, grid_h, grid_w)
                 .repeat_interleave(patch_size, 1)
                 .repeat_interleave(patch_size, 2))

    pixel_loss = to_pixels(loss.float())
    pixel_valid = to_pixels(valid.bool())

    target = torch.zeros(batch, grid_h * grid_w, device=loss.device)
    target_valid = torch.zeros(batch, grid_h * grid_w, dtype=torch.bool, device=loss.device)
    for b in range(batch):
        ids = labels[b].reshape(-1).long()
        keep = pixel_valid[b].reshape(-1)
        count = int(ids.max().item()) + 1
        total = torch.bincount(ids[keep], weights=pixel_loss[b].reshape(-1)[keep],
                               minlength=count)
        n = torch.bincount(ids[keep], minlength=count).float()
        defined = n > 0
        mean = torch.where(defined, total / n.clamp_min(1.0), torch.zeros_like(total))

        region_mean = mean[ids].reshape(height, width)
        has_mean = defined[ids].reshape(height, width).float()
        numerator = (region_mean * has_mean).reshape(grid_h, patch_size, grid_w, patch_size).sum((1, 3))
        denominator = has_mean.reshape(grid_h, patch_size, grid_w, patch_size).sum((1, 3))
        target[b] = (numerator / denominator.clamp_min(1.0)).reshape(-1)
        target_valid[b] = (denominator > 0).reshape(-1)

    if shrinkage < 1.0:
        blended = shrinkage * target + (1.0 - shrinkage) * loss.float()
        target = torch.where(valid.bool(), blended, target)
    return target, target_valid
