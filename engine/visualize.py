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
                grid_size: tuple[int, int],
                patch_mean: torch.Tensor | None = None,
                patch_std: torch.Tensor | None = None,
                max_samples: int = 6, title: str = ""):
    """Build the image / overlay / masked-input / reconstruction figure.

    Under norm_pix_loss the prediction lives in per-patch standardised space and
    must be returned to pixel space with the statistics of the RAW patches --
    `patch_mean` and `patch_std` from the model's forward output.

    An earlier version recomputed those statistics from the model's `target`,
    which is itself already standardised, so the correction was the no-op
    `pred * 1 + 0`. Standardised values were then passed to a denormaliser
    expecting pixel-space input, and reconstructions rendered as flat blue or
    orange casts that looked like a broken decoder while the model was training
    perfectly well.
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
        if patch_mean is not None and patch_std is not None:
            pred = pred * patch_std[:num].float() + patch_mean[:num].float()
        pred_img = denormalize(unpatchify(pred, patch_size, grid_size)).cpu()
        # Show the model's output only where it was actually asked to predict;
        # visible patches come from the original image, as at evaluation time.
        composite = rgb * (1 - pixel_mask) + pred_img * pixel_mask
        # Named for what it actually is. Under norm_pix_loss the prediction
        # is un-standardised with the TARGET's per-patch mean and std, so a
        # recognisable image appears here even from a random prediction.
        label = "recon (+target patch stats)" if patch_mean is not None else "reconstruction"
        columns.append((label, composite))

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
