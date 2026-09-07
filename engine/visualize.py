"""Mask and reconstruction visualisation.

The figure this produces -- image, mask overlay, masked input, reconstruction,
in a row per sample -- is what makes a masking policy legible. A table of
numbers cannot show that a learned mask lands on the object and a random one
does not.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless: these run on compute nodes with no display
import matplotlib.pyplot as plt
import torch

from data.datasets import IMAGENET_MEAN, IMAGENET_STD
from models.patchify import unpatchify, unpatchify_scalar


def denormalize(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


@torch.no_grad()
def mask_figure(images: torch.Tensor, is_masked: torch.Tensor,
                prediction: torch.Tensor | None, patch_size: int,
                grid_size: tuple[int, int], target: torch.Tensor | None = None,
                norm_pix_loss: bool = True, max_samples: int = 6, title: str = ""):
    """Build the image / overlay / masked-input / reconstruction figure.

    When `norm_pix_loss` is on, the prediction lives in per-patch standardised
    space, so it is un-standardised with the target's own per-patch statistics
    before display. Skipping that step renders a washed-out image that looks
    like a broken decoder even when the model is healthy.
    """
    num = min(max_samples, images.shape[0])
    images = images[:num].float()
    is_masked = is_masked[:num].float()
    rgb = denormalize(images).cpu()

    pixel_mask = unpatchify_scalar(is_masked, patch_size, grid_size).cpu()
    masked_input = rgb * (1 - pixel_mask)
    # Grey rather than black for the hidden region: black reads as image content.
    masked_input = masked_input + pixel_mask * 0.5

    columns = [("image", rgb), ("mask", pixel_mask.repeat(1, 3, 1, 1)),
               ("masked input", masked_input)]

    if prediction is not None:
        pred = prediction[:num].float()
        if norm_pix_loss and target is not None:
            tgt = target[:num].float()
            mean = tgt.mean(dim=-1, keepdim=True)
            std = tgt.std(dim=-1, keepdim=True, unbiased=False)
            pred = pred * (std + 1e-6) + mean
        pred_img = denormalize(unpatchify(pred, patch_size, grid_size)).cpu()
        # Show the model's output only where it was actually asked to predict;
        # visible patches come from the original image, as at evaluation time.
        composite = rgb * (1 - pixel_mask) + pred_img * pixel_mask
        columns.append(("reconstruction", composite))

    fig, axes = plt.subplots(num, len(columns),
                             figsize=(2.1 * len(columns), 2.1 * num), squeeze=False)
    for row in range(num):
        for col, (name, tensor) in enumerate(columns):
            ax = axes[row][col]
            ax.imshow(tensor[row].permute(1, 2, 0).numpy().clip(0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(name, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


@torch.no_grad()
def frequency_figure(frequency_map: torch.Tensor, grid_size: tuple[int, int],
                     ratio_target: float, title: str = ""):
    """Per-patch masking frequency as a heatmap over the patch grid.

    A uniform map at r(t) is what random masking gives. Structure in this map is
    the policy expressing a spatial preference; a near-binary map means it has
    fixated on a fixed set of positions regardless of content.
    """
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    grid = frequency_map.reshape(*grid_size).cpu().numpy()
    image = ax.imshow(grid, cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{title}\nper-patch mask freq (r(t)={ratio_target:.2f})", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig
