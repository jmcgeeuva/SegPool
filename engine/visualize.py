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
import numpy as np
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


def region_sizes(labels: torch.Tensor, patch_size: int) -> np.ndarray:
    """Area of every region of one (H, W) label map, in patches."""
    counts = torch.bincount(labels.reshape(-1).long()).cpu().numpy()
    return counts[counts > 0] / patch_size ** 2


def _region_boundaries(labels: np.ndarray) -> np.ndarray:
    """Pixels whose right or lower neighbour lies in another region."""
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return edge


@torch.no_grad()
def segpool_figure(images: torch.Tensor, labels: torch.Tensor, is_masked: torch.Tensor,
                   loss: torch.Tensor, target: torch.Tensor, target_valid: torch.Tensor,
                   patch_size: int, shrinkage: float, segmenter: str = "",
                   max_samples: int = 8, title: str = ""):
    """What segpool trains against, one row per image, five panels:

        image | regions | mask | L_rec on masked patches | target G

    Panel 4 greys out visible patches: the encoder saw them, so their error is
    not a measurement. Panel 5 is panel 2's regions merged with panel 4's
    losses -- each region's mean over its masked pixels, average-pooled back to
    patches, then blended with each masked patch's own loss by `shrinkage`.
    Panels 4 and 5 share one colour scale, the measured range rather than zero
    up: early in training every loss sits in a narrow band, and a 0-based scale
    would paint both flat.

    Drawn by scripts/segpool_pass.py, and at the end of every segpool epoch for
    that epoch's last training batch (engine/pretrain._log_segpool).
    """
    num = min(max_samples, images.shape[0])
    rgb = denormalize(images[:num].float()).permute(0, 2, 3, 1).cpu().numpy()
    labels = labels[:num].cpu().numpy()
    is_masked = is_masked[:num].bool().cpu().numpy()
    loss = loss[:num].float().cpu().numpy()
    target = target[:num].float().cpu().numpy()
    target_valid = target_valid[:num].bool().cpu().numpy()

    grid = rgb.shape[1] // patch_size
    lines = range(patch_size, rgb.shape[1], patch_size)
    measured_all = loss[is_masked]
    low, peak = ((float(measured_all.min()), float(measured_all.max()))
                 if measured_all.size else (0.0, 1.0))
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#9aa0a6")                      # no value, not a low value
    name = segmenter or "segmentation"

    fig, axes = plt.subplots(num, 5, figsize=(17, 3.4 * num), squeeze=False)
    for r in range(num):
        ids = labels[r]
        colours = np.random.default_rng(0).random((int(ids.max()) + 1, 3))
        mask_px = np.kron(is_masked[r].reshape(grid, grid),
                          np.ones((patch_size, patch_size))).astype(bool)

        axes[r][0].imshow(rgb[r])
        axes[r][0].set_title(f"image {r}", fontsize=8)

        regions = colours[ids]
        regions[_region_boundaries(ids)] = 1.0
        axes[r][1].imshow(regions)
        sizes = region_sizes(torch.as_tensor(ids), patch_size)
        axes[r][1].set_title(f"{name} regions: {len(sizes)} ({int((sizes >= 1).sum())} >= 1 patch)\n"
                             f"median {np.median(sizes):.1f}p, largest {sizes.max():.0f}p",
                             fontsize=8)

        shown = rgb[r].copy()
        shown[mask_px] = 0.5 * shown[mask_px] + 0.25
        axes[r][2].imshow(shown)
        axes[r][2].set_title(f"learned mask\n{int(is_masked[r].sum())}/{grid * grid} "
                             f"masked (greyed)", fontsize=8)

        measured = np.where(is_masked[r], loss[r], np.nan).reshape(grid, grid)
        im3 = axes[r][3].imshow(np.ma.masked_invalid(measured), cmap=cmap,
                                vmin=low, vmax=peak, interpolation="nearest")
        axes[r][3].set_title("L_rec per patch\nmasked only; visible = grey", fontsize=8)
        fig.colorbar(im3, ax=axes[r][3], fraction=0.046)

        pooled = np.where(target_valid[r], target[r], np.nan).reshape(grid, grid)
        im4 = axes[r][4].imshow(np.ma.masked_invalid(pooled), cmap=cmap,
                                vmin=low, vmax=peak, interpolation="nearest")
        axes[r][4].set_title(f"segpool target G, shrinkage={shrinkage:g}\n"
                             f"defined on {int(target_valid[r].sum())}/{grid * grid} patches",
                             fontsize=8)
        fig.colorbar(im4, ax=axes[r][4], fraction=0.046)

        for c, ax in enumerate(axes[r]):
            if c < 3:
                for g in lines:
                    ax.axhline(g - 0.5, color="w", lw=0.3, alpha=0.5)
                    ax.axvline(g - 0.5, color="w", lw=0.3, alpha=0.5)
            ax.set_xticks([]); ax.set_yticks([])

    if title:
        fig.suptitle(title, fontsize=10)
    # Reserve a fixed half inch for the suptitle; tight_layout alone lets it
    # land on the first row's panel titles.
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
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
